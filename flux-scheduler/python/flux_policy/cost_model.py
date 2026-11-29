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

"""Per-step cost model for block-diffusion serving. numpy only.

DWS (arXiv 2610.00499) fits cell costs from request-level latency. The FluxServe decode trace
(``FLUX_DECODE_TRACE``) records every forward, so here the cell cost is fitted directly on steps:

    ms(step) = w0 + w_s[min(s, S-1)] + w_b * b + w_m * (m - m_ref) + w_r * (rows - 1)

where s is the within-block step index (0 = first forward of the block; the last forward of a block is
its KV refresh), b the output-block index, m the prompt length in tokens and rows the batch size of the
forward. Prefill is ``a0 + a1 * m``. A request's denoise cost is the sum of its cells, so a
predicted activity (block count and steps per block) maps to milliseconds through ``request_ms``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CellCostModel:
    max_step_bucket: int = 16           # S: within-block step indices >= S-1 share one coefficient
    m_ref: float = 0.0                  # prompt-length centre
    w0: float = 0.0
    w_s: list = field(default_factory=list)
    w_b: float = 0.0
    w_m: float = 0.0
    w_r: float = 0.0
    prefill: tuple = (0.0, 0.0)         # (a0, a1): prefill_ms = a0 + a1 * prompt_tokens
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ features
    def _features(self, s, b, m, rows):
        s = np.minimum(np.asarray(s), self.max_step_bucket - 1)
        onehot = np.zeros((len(s), self.max_step_bucket - 1))
        nz = s > 0                                  # step 0 is the reference level folded into w0
        onehot[np.nonzero(nz)[0], s[nz] - 1] = 1.0
        return np.column_stack([np.ones(len(s)), onehot, np.asarray(b, float),
                                np.asarray(m, float) - self.m_ref, np.asarray(rows, float) - 1.0])

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, steps, prefills=(), max_step_bucket: int = 16, ridge: float = 1e-3, meta=None):
        """``steps``: iterable of (s, b, prompt_tokens, rows, ms). ``prefills``: (prompt_tokens, ms)."""
        arr = np.asarray(list(steps), float)
        model = cls(max_step_bucket=max_step_bucket, m_ref=float(np.mean(arr[:, 2])), meta=meta or {})
        X = model._features(arr[:, 0].astype(int), arr[:, 1], arr[:, 2], arr[:, 3])
        y = arr[:, 4]
        reg = ridge * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        coef = np.linalg.solve(X.T @ X + reg, X.T @ y)
        model.w0 = float(coef[0])
        model.w_s = [0.0] + [float(c) for c in coef[1:max_step_bucket]]
        model.w_b, model.w_m, model.w_r = (float(c) for c in coef[max_step_bucket:max_step_bucket + 3])
        if len(prefills):
            p = np.asarray(list(prefills), float)
            a = np.linalg.lstsq(np.column_stack([np.ones(len(p)), p[:, 0]]), p[:, 1], rcond=None)[0]
            model.prefill = (float(a[0]), float(a[1]))
        return model

    # ------------------------------------------------------------------ prediction
    def step_ms(self, s, b, m, rows=1):
        s, b, m, rows = (np.atleast_1d(np.asarray(v)) for v in (s, b, m, rows))
        n = max(len(s), len(b), len(m), len(rows))
        s, b, m, rows = (np.broadcast_to(v, (n,)) for v in (s, b, m, rows))
        coef = np.array([self.w0, *self.w_s[1:], self.w_b, self.w_m, self.w_r])
        return self._features(s.astype(int), b, m, rows) @ coef

    def request_ms(self, steps_per_block, prompt_tokens, rows=1, include_prefill=True):
        """Cost of a request with the given steps per block (each count includes the refresh forward)."""
        s_idx, b_idx = [], []
        for b, n_steps in enumerate(steps_per_block):
            s_idx.extend(range(int(n_steps)))
            b_idx.extend([b] * int(n_steps))
        total = float(self.step_ms(np.array(s_idx), np.array(b_idx), prompt_tokens, rows).sum()) if s_idx else 0.0
        if include_prefill:
            total += self.prefill[0] + self.prefill[1] * prompt_tokens
        return total

    # ------------------------------------------------------------------ io
    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        d["prefill"] = tuple(d["prefill"])
        return cls(**d)
