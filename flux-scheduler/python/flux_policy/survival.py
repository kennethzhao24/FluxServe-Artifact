# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Train-free remaining-activity predictor. numpy only.

A request is observed at block boundaries. After ``b`` finished blocks it has step counts ``s_1..s_b``
(each including the KV-refresh forward) and, per block, the largest EOS mass seen over its denoising
steps (``z_1..z_b``). The scheduler decides at a boundary, before the next block's first step, so S3
uses ``z_b`` of the *finished* block (AUC about 0.77 for "the next block is the last" on the calibration traces; the
0.96 of the current block's first step is only available inside a block).

Everything is counted from calibration traces:

* remaining blocks ``R = n - b`` given ``n > b``: a count table per key, shrunk towards its parent
  ``(b, z_bin, s_bin) -> (b, z_bin) -> (b,)`` with pseudo-count ``kappa``. The level flags choose
  which keys are used: S0 = ``(b,)``, S3 adds ``z_bin``, S2 adds ``s_bin`` (bin of mean steps so far);
* steps per future block: mean of last and of non-last blocks, per ``s_bin`` for S2 (slow denoisers
  stay slow), else pooled.

At ``b = 0`` (a waiting request) only the S0 prior applies. S1 (prompt length) is not modelled: it
gave no gain on the calibration traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEVELS = ("S0", "S2", "S3")


@dataclass
class RequestState:
    """What the scheduler knows about a request at a block boundary."""

    steps: list = field(default_factory=list)      # s_1..s_b of finished blocks
    eos: list = field(default_factory=list)        # z_1..z_b: max EOS mass per finished block (None allowed)
    feats: list = field(default_factory=list)      # per finished block: neighbors.block_features(...) (kNN only)
    prompt_tokens: int = 0
    emb: object = None                             # prefill embedding of the prompt (NeighborModel only)
    prompt_prior: float | None = None              # cached admission prior from ``emb`` (NeighborModel)
    next0: dict | None = None                      # first-step record of the next block, known when its
                                                   # first step ran with this block's refresh

    @property
    def blocks_done(self) -> int:
        return len(self.steps)


def trace_request(n_steps_per_block, eos_per_block):
    """Calibration record: the full block history of one finished request."""
    return {"s": [int(x) for x in n_steps_per_block], "z": list(eos_per_block)}


def _bin(x, edges):
    return int(np.searchsorted(edges, x, side="right")) if x is not None else -1


class SurvivalModel:
    def __init__(self, n_max, z_edges, s_edges, levels, kappa):
        self.n_max = n_max
        self.z_edges = np.asarray(z_edges, float)
        self.s_edges = np.asarray(s_edges, float)
        self.levels = tuple(levels)
        self.kappa = kappa
        self.counts = {}                   # key -> counts over R = 1..n_max
        self.step_mean = {}                # ("last"|"mid", s_bin or None) -> (sum, count)

    # ------------------------------------------------------------------ keys
    def _keys(self, steps, eos):
        """Keys from coarse to fine for a state with b = len(steps) finished blocks."""
        b = len(steps)
        keys = [(b,)]
        if b == 0:
            return keys
        z = _bin(eos[-1], self.z_edges) if "S3" in self.levels else None
        s = _bin(float(np.mean(steps)), self.s_edges) if "S2" in self.levels else None
        if z is not None:
            keys.append((b, "z", z))
        if s is not None:
            keys.append((b, "z", z, "s", s) if z is not None else (b, "s", s))
        return keys

    def _s_bin(self, steps):
        return _bin(float(np.mean(steps)), self.s_edges) if steps and "S2" in self.levels else None

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, traces, levels=LEVELS, z_bins=4, s_bins=4, kappa=10.0):
        traces = list(traces)
        n_max = max(len(t["s"]) for t in traces)
        zs = [z for t in traces for z in t["z"][:-1] if z is not None]
        ss = [float(np.mean(t["s"][: b + 1])) for t in traces for b in range(len(t["s"]) - 1)]
        q = lambda v, k: np.quantile(v, np.arange(1, k) / k) if len(v) else np.array([])
        model = cls(n_max, q(zs, z_bins), q(ss, s_bins), levels, kappa)
        for t in traces:
            n = len(t["s"])
            for b in range(n):                       # state after b finished blocks, still running
                for key in model._keys(t["s"][:b], t["z"][:b]):
                    c = model.counts.setdefault(key, np.zeros(n_max))
                    c[n - b - 1] += 1
            for b, steps in enumerate(t["s"]):
                kind = "last" if b == n - 1 else "mid"
                for sb in {None, model._s_bin(t["s"][:b])}:
                    acc = model.step_mean.setdefault((kind, sb), [0.0, 0])
                    acc[0] += steps
                    acc[1] += 1
        return model

    # ------------------------------------------------------------------ prediction
    def cache_key(self, state: RequestState):
        """Predictions depend on the state only through this key (used by GittinsPolicy's table)."""
        return (self._keys(state.steps, state.eos)[-1], self._s_bin(state.steps))

    def remaining_blocks_pmf(self, state: RequestState) -> np.ndarray:
        """P(R = j | state) for j = 1..n_max (index j-1); zero beyond n_max - b."""
        b = state.blocks_done
        pmf = None
        for key in self._keys(state.steps, state.eos):
            c = self.counts.get(key)
            if pmf is None:                          # root: counts at b, or uniform if never seen
                pmf = c / c.sum() if c is not None and c.sum() else self._uniform(b)
            elif c is not None and c.sum():
                pmf = (c + self.kappa * pmf) / (c.sum() + self.kappa)
        return pmf

    def _uniform(self, b):
        p = np.zeros(self.n_max)
        p[: max(1, self.n_max - b)] = 1.0
        return p / p.sum()

    def block_steps(self, state: RequestState):
        """Expected steps of a future (non-last, last) block for this request."""
        sb = self._s_bin(state.steps)
        out = []
        for kind in ("mid", "last"):
            acc = self.step_mean.get((kind, sb)) or self.step_mean.get((kind, None))
            if acc is None or acc[1] == 0:
                acc = self.step_mean.get(("mid", None), [1.0, 1])
            out.append(acc[0] / acc[1])
        return tuple(out)

    def remaining_cost_given_blocks(self, state: RequestState) -> np.ndarray:
        """Expected remaining steps if exactly j more blocks run (index j-1)."""
        mid, last = self.block_steps(state)
        j = np.arange(1, self.n_max + 1)
        return (j - 1) * mid + last

    def expected_remaining_steps(self, state: RequestState) -> float:
        return float(self.remaining_blocks_pmf(state) @ self.remaining_cost_given_blocks(state))

    def p_next_is_last(self, state: RequestState) -> float:
        return float(self.remaining_blocks_pmf(state)[0])

    def next_block_steps(self, state: RequestState) -> float:
        """Expected steps of the next block (used for straggler-aware grouping)."""
        mid, last = self.block_steps(state)
        p = self.p_next_is_last(state)
        return p * last + (1.0 - p) * mid
