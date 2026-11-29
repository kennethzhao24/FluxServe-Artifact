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

"""Nearest-neighbour remaining-activity predictor. numpy only.

Train-free like ``SurvivalModel``: it counts outcomes among the calibration states closest to the
query instead of in fixed buckets, so several in-block signals can be combined. A state after b
finished blocks is described by

    [s_b, mean(s_1..s_b), conf_min_b, conf_mean_b, commit_max_b, eos_mass_max_b, eos_max_b, log prompt]

(``ENTROPY_FEATURES`` adds the block's mean and max predictive entropy over masked positions)

where the ``_b`` features summarise the denoising steps of the last finished block
(``block_features``). Calibration states with the same b are rank-transformed per feature (empirical
CDF), and the k nearest by L1 distance give the prediction: their mean remaining steps, and, for the Gittins
index, their remaining-block histogram (shrunk to the b-level histogram with pseudo-count ``kappa``) and
their mean steps per future block. States with
b = 0 (waiting requests) get the b-level prior. A 10-fold cross-validation on the calibration traces: Kendall tau
within b (b >= 1) 0.41-0.42 versus 0.31 for the count tables.
"""

from __future__ import annotations

import math

import numpy as np

from flux_policy.survival import RequestState

PROMPT_FEATURE = "prompt_prior"                          # log of PromptNeighbors' predicted total steps
FEATURES = ("steps", "mean_steps", "conf_min", "conf_mean", "commit_max", "eos_mass_max", "eos_max", "log_prompt")
ENTROPY_FEATURES = FEATURES + ("ent_mean", "ent_max")   # needs traces with ent_mean / ent_max per step
# Lookahead: the next block's first denoising step, run in the same forward as this block's
# refresh. Needs states with ``next0`` (``first_step_features``) and an engine that fuses the two.
NEXT_KEYS = ("committed", "conf_min", "conf_mean", "eos_mass", "eos_max", "ent_mean", "ent_max")
LOOKAHEAD_FEATURES = tuple(f"nx_{k}" for k in NEXT_KEYS)


def block_features(step_records) -> dict:
    """Summary of one finished block from its per-step records (decode-trace format: ``masks``,
    ``committed``, ``conf_min``, ``conf_mean``, ``eos_mass``, ``eos_max``; the refresh forward has
    ``masks == 0`` and is ignored except in the step count)."""
    live = [x for x in step_records if x["masks"] > 0 and x.get("eos_mass") is not None] or list(step_records[:1])

    def vals(k):
        v = [x[k] for x in live if x.get(k) is not None]
        return v or [0.0]

    return {
        "steps": len(step_records),
        "conf_min": float(np.mean(vals("conf_min"))),
        "conf_mean": float(np.mean(vals("conf_mean"))),
        "commit_max": float(max(vals("committed"))),
        "eos_mass_max": float(max(vals("eos_mass"))),
        "eos_max": float(max(vals("eos_max"))),
        "ent_mean": float(np.mean(vals("ent_mean"))),
        "ent_max": float(max(vals("ent_max"))),
    }


def first_step_features(step_records) -> dict:
    """The first denoising step of a block (``nx_`` features of the state at the boundary before it)."""
    x = step_records[0]
    return {f"nx_{k}": float(x.get(k) or 0.0) for k in NEXT_KEYS}


def state_vector(state: RequestState, names=FEATURES, prompt_prior=None) -> np.ndarray:
    last = state.feats[-1]
    derived = {"mean_steps": float(np.mean(state.steps)), "log_prompt": math.log(max(state.prompt_tokens, 1)),
               PROMPT_FEATURE: math.log(max(prompt_prior or 1.0, 1.0))}
    nxt = state.next0 or {}
    return np.array([derived[k] if k in derived else nxt[k] if k.startswith("nx_") else last[k] for k in names],
                    float)


def neighbor_trace(step_records_per_block, prompt_tokens, emb=None) -> dict:
    """Calibration record of one finished request for ``NeighborModel.fit``; ``emb`` is the optional
    prefill embedding (serving model's final hidden state, pooled over the prompt)."""
    feats = [block_features(st) for st in step_records_per_block]
    return {"s": [f["steps"] for f in feats], "f": feats, "prompt": int(prompt_tokens), "emb": emb}


class PromptNeighbors:
    """Admission-time prior from prompt vectors (prefill hidden state, input-embedding average, ...): the
    calibration prompts with the most similar vector (cosine) and their outcomes. Train-free retrieval.

    ``n_pc``: None leaves vectors as they are; 0 subtracts the calibration mean; d > 0 also projects out
    the top d principal directions of the centred calibration vectors ("all-but-the-top"). Only the
    calibration *inputs* are used for this, never outcomes."""

    def __init__(self, embs, totals, k: int = 20, n_pc=None, blocks=None, mids=None, lasts=None):
        E = np.asarray(embs, float)
        self.mu = E.mean(0) if n_pc is not None else None
        self.pcs = None
        if n_pc is not None:
            E = E - self.mu
            if n_pc > 0:
                self.pcs = np.linalg.svd(E, full_matrices=False)[2][:n_pc]
                E = E - (E @ self.pcs.T) @ self.pcs
        self.E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        self.totals = np.asarray(totals, float)
        self.blocks = None if blocks is None else np.asarray(blocks, int)
        self.mids, self.lasts = mids, (None if lasts is None else np.asarray(lasts, float))
        self.k = k

    def transform(self, emb) -> np.ndarray:
        q = np.asarray(emb, float)
        if self.mu is not None:
            q = q - self.mu
            if self.pcs is not None:
                q = q - (q @ self.pcs.T) @ self.pcs
        return q / max(np.linalg.norm(q), 1e-12)

    def neighbors(self, emb, exclude=None) -> np.ndarray:
        sim = self.E @ self.transform(emb)
        if exclude is not None:
            sim[exclude] = -np.inf
        k = min(self.k, len(sim) - (exclude is not None))
        return np.argpartition(-sim, k - 1)[:k]

    def predict_total(self, emb, exclude=None) -> float:
        return float(self.totals[self.neighbors(emb, exclude)].mean())


class GrowingPrior:
    """Admission prior that keeps learning while serving. Train-free in the
    sense of D1/D8: retrieval plus one least-squares readout, no gradient descent.

    Starts from the calibration prompts of a ``PromptNeighbors`` (whose centring and removed directions stay
    fixed, so old and new vectors are comparable); every completed request joins the base with its prompt
    vector and the denoising steps it took (``add``). The prediction is the mean of
      * the similarity-weighted mean total of the ``k`` nearest base prompts (cosine), and
      * a ridge regression of the total on the top ``dims`` principal directions of the calibration
        vectors, refitted every ``refit`` additions; its weight is chosen by leave-one-out error on the base.
    ``version`` increases with every refit: cached predictions of waiting requests can be refreshed then."""

    def __init__(self, prompts: PromptNeighbors, k: int = 20, dims: int = 256, refit: int = 200, ridge: bool = True):
        self.prompts, self.k, self.refit, self.ridge = prompts, k, refit, ridge
        n = len(prompts.E)
        self.E = np.empty((max(2 * n, 1024), prompts.E.shape[1]), np.float32)
        self.E[:n] = prompts.E
        self.y = np.empty(len(self.E), np.float64)
        self.y[:n] = prompts.totals
        self.n, self.fitted, self.version = n, 0, 0
        self.V = np.linalg.svd(prompts.E, full_matrices=False)[2][: min(dims, n - 1)].astype(np.float32)
        self._fit()

    def _fit(self) -> None:
        self.fitted, self.version = self.n, self.version + 1
        if not self.ridge:
            return
        X, y = (self.E[: self.n] @ self.V.T).astype(np.float64), self.y[: self.n]
        self.sd = X.std(0) + 1e-12
        X = X / self.sd
        self.mx, self.my = X.mean(0), float(y.mean())
        U, s, Vt = np.linalg.svd(X - self.mx, full_matrices=False)
        z, yc, best = U.T @ (y - self.my), y - self.my, None
        for lam in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
            d = s * s / (s * s + lam)
            loo = (yc - U @ (d * z)) / (1.0 - (U * U) @ d - 1.0 / self.n)
            err = float((loo * loo).mean())
            if best is None or err < best[0]:
                best = (err, Vt.T @ (z * s / (s * s + lam)))
        self.beta = best[1]
        self.lo, self.hi = float(y.min()), float(y.max())

    def add(self, emb, total: float) -> None:
        if self.n == len(self.E):
            self.E = np.concatenate([self.E, np.empty_like(self.E)])
            self.y = np.concatenate([self.y, np.empty_like(self.y)])
        self.E[self.n] = self.prompts.transform(emb)
        self.y[self.n] = float(total)
        self.n += 1
        if self.n - self.fitted >= self.refit:
            self._fit()

    def add_many(self, embs, totals) -> None:
        refit, self.refit = self.refit, 1 << 60
        for e, t in zip(embs, totals):
            self.add(e, t)
        self.refit = refit
        self._fit()

    def predict(self, emb) -> float:
        return float(self.predict_many([emb])[0])

    def predict_many(self, embs) -> np.ndarray:
        Q = np.stack([self.prompts.transform(e) for e in embs]).astype(np.float32)
        sim = Q @ self.E[: self.n].T
        k = min(self.k, self.n)
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        w = np.maximum(np.take_along_axis(sim, idx, 1), 1e-6).astype(np.float64)
        near = (w * self.y[idx]).sum(1) / w.sum(1)
        if not self.ridge:
            return near
        line = ((Q @ self.V.T) / self.sd - self.mx) @ self.beta + self.my
        return 0.5 * (near + np.clip(line, self.lo, self.hi))


def block_icc(step_lists) -> float:
    """Intra-class correlation of the forward passes of a request's non-final blocks (one-way random effects
    with unequal group sizes, over requests with at least two non-final blocks): the share of the variance of a
    block's forward passes that belongs to its request, rho of the shrinkage weight w_b = b rho / (1 + (b - 1)
    rho)."""
    groups = [np.asarray(s[:-1], float) for s in step_lists if len(s) >= 3]
    if len(groups) < 2:
        return 0.0
    n, k = sum(len(g) for g in groups), len(groups)
    mean = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - mean) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb, msw = ssb / (k - 1), ssw / max(n - k, 1)
    k0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    denom = msb + (k0 - 1) * msw
    return float(min(max((msb - msw) / denom, 0.0), 1.0)) if denom > 0 else 0.0



def rank_agreement(est, truth, pairs: int = 400_000, seed: int = 0) -> float:
    """Kendall's tau between ``est`` and ``truth`` over ``pairs`` random pairs of positions (fixed seed, so that
    estimators compared on the same requests are compared on the same pairs); pairs tied in either sequence are
    left out. It scores the estimates and calibrates the blend."""
    a, b = np.asarray(est, float), np.asarray(truth, float)
    if len(a) < 2:
        return 0.0
    i = np.random.default_rng(seed).integers(0, len(a), (int(pairs), 2))
    da, db = np.sign(a[i[:, 0]] - a[i[:, 1]]), np.sign(b[i[:, 0]] - b[i[:, 1]])
    m = (da != 0) & (db != 0)
    return float((da[m] * db[m]).mean()) if m.any() else 0.0


BLEND_GRID = tuple(round(0.05 * i, 2) for i in range(21))   # candidate weights of the retrieved estimate
BLEND_BLOCKS = 6                                             # boundaries from the sixth block on share one weight

def gittins_of_samples(values, weights=None) -> float:
    """Gittins index of a remaining-work distribution given as weighted samples:
    G = min over quanta D of E[min(X, D)] / P(X <= D), D running over the sample values (between them the ratio
    only grows); lower runs first. SageSched's rule for a retrieved distribution (arXiv 2603.07917). A point
    mass gives its value; a mass split between short and long work gives about the short value over its share."""
    x = np.asarray(values, float)
    w = np.full(len(x), 1.0 / len(x)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    p = np.cumsum(w)                                 # P(X <= x_j)
    done = np.cumsum(w * x)                          # E[X; X <= x_j]
    expected = done + (1.0 - p) * x                  # E[min(X, x_j)]
    return float(np.min(expected / np.maximum(p, 1e-12)))


def cvar_score(values, weights=None, beta: float = 0.3, alpha: float = 0.9) -> float:
    """E[X] + beta * CVaR_alpha[X] of a weighted sample: the mean inflated by the mean of
    its upper 1 - alpha tail (TIE, arXiv 2604.00499, with a fixed beta)."""
    x = np.asarray(values, float)
    w = np.full(len(x), 1.0 / len(x)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    order = np.argsort(x, kind="stable")[::-1]       # largest first
    x, w = x[order], w[order]
    tail = 1.0 - alpha
    take = np.minimum(w, np.maximum(tail - (np.cumsum(w) - w), 0.0))
    cvar = float(np.sum(take * x) / tail)
    return float(np.sum(w * x)) + beta * cvar


class NeighborModel:
    def __init__(self, n_max, k, kappa, features=FEATURES, prompts: PromptNeighbors | None = None):
        self.n_max, self.k, self.kappa, self.features = n_max, k, kappa, tuple(features)
        self.prompts = prompts
        # The training traces' block_icc, and with blend_rho (the request policy's --policy-blend) the estimate
        # after b blocks weighs the prior less the forwards spent and the retrieved estimate by 1 - w_b and w_b.
        self.icc = 0.0
        self.blend_rho = None
        # Calibrated blend: w_b for b = 1 .. BLEND_BLOCKS, the last
        # for every later boundary; set by the request policy from calibrate_blend(). Takes precedence over blend_rho.
        self.blend_weights = None
        self.traces = None            # the training traces and fit()'s arguments, for calibrate_blend()
        self.fit_args = None
        self.by_b = {}            # b -> dict(X sorted columns, R ranks, rem blocks, mid/last steps)
        self.prior = {}           # b -> remaining-block pmf (counts over all states at b)
        self.prior_steps = (1.0, 1.0)
        self.first_steps = 1.0

    @classmethod
    def fit(cls, traces, k: int = 20, kappa: float = 5.0, features=FEATURES, prompt_k: int | None = None,
            prompt_pcs=None):
        """``prompt_k``: also build an admission-time prior from the traces' prefill embeddings (``emb``)
        and, if ``PROMPT_FEATURE`` is in ``features``, use it as a kNN feature. A training request's own
        prior is computed without itself, so the feature does not leak its outcome."""
        traces = list(traces)
        n_max = max(len(t["s"]) for t in traces)
        prompts = None
        if prompt_k:
            prompts = PromptNeighbors([t["emb"] for t in traces], [sum(t["s"]) for t in traces], k=prompt_k,
                                      n_pc=prompt_pcs, blocks=[len(t["s"]) for t in traces],
                                      mids=[t["s"][:-1] for t in traces], lasts=[t["s"][-1] for t in traces])
        model = cls(n_max, k, kappa, features, prompts)
        model.icc = block_icc([t["s"] for t in traces])
        model.traces = traces
        model.fit_args = {"k": k, "kappa": kappa, "features": features, "prompt_k": prompt_k, "prompt_pcs": prompt_pcs}
        rows = {}
        mids, lasts = [], []
        # A trace may carry its own admission prior ("prior": an external predictor's out-of-fold estimate, e.g. the
        # DWS baseline's trained predictor); otherwise its prompt neighbours' estimate
        # without itself.
        own_prior = [t["prior"] if t.get("prior") is not None else
                     (prompts.predict_total(t["emb"], exclude=i) if prompts else None) for i, t in enumerate(traces)]
        for ti, t in enumerate(traces):
            n = len(t["s"])
            mids += t["s"][:-1]
            lasts.append(t["s"][-1])
            for b in range(n):
                c = model.prior.setdefault(b, np.zeros(n_max))
                c[n - b - 1] += 1
                if b == 0:
                    continue
                st = RequestState(steps=t["s"][:b], feats=t["f"][:b], prompt_tokens=t["prompt"], emb=t.get("emb"),
                                  next0=t["f0"][b] if "f0" in t else None)
                fut = t["s"][b:]
                rows.setdefault(b, []).append((state_vector(st, model.features, own_prior[ti]), n - b, fut[:-1], fut[-1], sum(fut), fut[0]))
        model.prior = {b: c / c.sum() for b, c in model.prior.items()}
        model.first_steps = float(np.mean([t["s"][0] for t in traces]))
        model.prior_steps = (float(np.mean(mids)) if mids else float(np.mean(lasts)), float(np.mean(lasts)))
        for b, rs in rows.items():
            X = np.array([r[0] for r in rs])
            model.by_b[b] = {
                "cols": np.sort(X, axis=0),
                "U": model._ranks(np.sort(X, axis=0), X),
                "rem": np.array([r[1] for r in rs]),
                "mid": [r[2] for r in rs],
                "last": np.array([r[3] for r in rs], float),
                "rem_steps": np.array([r[4] for r in rs], float),
                "next_steps": np.array([r[5] for r in rs], float),
            }
        return model

    @staticmethod
    def _ranks(cols, X):
        n = len(cols)
        U = np.empty_like(X, dtype=float)
        for j in range(X.shape[1]):
            lo = np.searchsorted(cols[:, j], X[:, j], side="left")
            hi = np.searchsorted(cols[:, j], X[:, j], side="right")
            U[:, j] = (lo + hi) / 2.0 / max(n, 1)                 # mid-rank ECDF, ties share a value
        return U

    def _neighbors(self, state: RequestState):
        b = state.blocks_done
        tab = self.by_b.get(b)
        if b == 0 or tab is None or not state.feats:
            return None, None
        u = self._ranks(tab["cols"], state_vector(state, self.features, self._prompt_prior(state))[None, :])[0]
        d = np.abs(tab["U"] - u).sum(axis=1)
        idx = np.argsort(d, kind="stable")[: self.k]
        return tab, idx

    def _prompt_prior(self, state: RequestState):
        if state.prompt_prior is not None:      # retrieved once per request, or set from an external table
            return state.prompt_prior
        if self.prompts is None or state.emb is None:
            return None
        state.prompt_prior = self.prompts.predict_total(state.emb)   # the admission vector is fixed
        return state.prompt_prior

    # ------------------------------------------------------------------ same interface as SurvivalModel
    def cache_key(self, state: RequestState):
        if state.blocks_done == 0 and (self.prompts is None or state.emb is None):
            return ("b", 0)
        return None

    def _prior(self, b):
        p = self.prior.get(b)
        if p is None:
            p = np.zeros(self.n_max)
            p[: max(1, self.n_max - b)] = 1.0
            p /= p.sum()
        return p

    def _prompt_idx(self, state: RequestState):
        if state.blocks_done == 0 and self.prompts is not None and state.emb is not None:
            return self.prompts.neighbors(state.emb)
        return None

    def remaining_blocks_pmf(self, state: RequestState) -> np.ndarray:
        prior = self._prior(state.blocks_done)
        pidx = self._prompt_idx(state)
        if pidx is not None:                      # admission: block counts of the prompt neighbours
            c = np.bincount(self.prompts.blocks[pidx] - 1, minlength=self.n_max)[: self.n_max].astype(float)
            return (c + self.kappa * prior) / (c.sum() + self.kappa)
        tab, idx = self._neighbors(state)
        if tab is None:
            return prior
        c = np.bincount(tab["rem"][idx] - 1, minlength=self.n_max)[: self.n_max].astype(float)
        return (c + self.kappa * prior) / (c.sum() + self.kappa)

    def block_steps(self, state: RequestState):
        pidx = self._prompt_idx(state)
        if pidx is not None:
            mids = [x for i in pidx for x in self.prompts.mids[i]]
            mid = float(np.mean(mids)) if mids else self.prior_steps[0]
            return mid, float(self.prompts.lasts[pidx].mean())
        tab, idx = self._neighbors(state)
        if tab is None:
            return self.prior_steps
        mids = [x for i in idx for x in tab["mid"][i]]
        mid = float(np.mean(mids)) if mids else self.prior_steps[0]
        return mid, float(np.mean(tab["last"][idx]))

    def expected_remaining_steps(self, state: RequestState) -> float:
        """Mean remaining steps of the neighbours (keeps the correlation between block count and steps
        per block); for b = 0 the prompt-neighbour prior if available, else the b-level prior."""
        if state.blocks_done == 0 and self._prompt_prior(state) is not None:
            return self._prompt_prior(state)
        tab, idx = self._neighbors(state)
        j = np.arange(1, self.n_max + 1)
        if tab is None:
            return float(self._prior(state.blocks_done) @ ((j - 1) * self.prior_steps[0] + self.prior_steps[1]))
        retrieved = float(tab["rem_steps"][idx].mean())
        blending = self.blend_weights is not None or self.blend_rho is not None
        prior = self._prompt_prior(state) if blending else None
        if prior is None:
            return retrieved
        w = self._blend_weight(state.blocks_done)
        return (1.0 - w) * max(prior - float(sum(state.steps)), 1.0) + w * retrieved

    def remaining_samples(self, state: RequestState):
        """The remaining forwards as weighted samples (values, weights summing to 1): the distribution whose mean is
        ``expected_remaining_steps``. Before the first block, the totals of the prompt
        neighbours (with the mask vectors as prompts once the first forward ran); at a block boundary the remaining
        forwards of the state neighbours, and with the blend their mixture with the prompt neighbours' totals less
        the forwards spent, at weights w_b and 1 - w_b. A point mass at the mean where no neighbours exist."""
        spent = float(sum(state.steps))
        prior = None
        if self.prompts is not None and state.emb is not None:
            prior = self.prompts.totals[self.prompts.neighbors(state.emb)].astype(float)
        if state.blocks_done == 0:
            if prior is not None:
                return prior, np.full(len(prior), 1.0 / len(prior))
            return np.array([self.expected_remaining_steps(state)]), np.ones(1)
        tab, idx = self._neighbors(state)
        if tab is None:
            return np.array([self.expected_remaining_steps(state)]), np.ones(1)
        rem = tab["rem_steps"][idx].astype(float)
        blending = self.blend_weights is not None or self.blend_rho is not None
        if not blending or prior is None:
            return rem, np.full(len(rem), 1.0 / len(rem))
        w = self._blend_weight(state.blocks_done)
        left = np.maximum(prior - spent, 1.0)
        return (np.concatenate([left, rem]),
                np.concatenate([np.full(len(left), (1.0 - w) / len(left)), np.full(len(rem), w / len(rem))]))

    def _blend_weight(self, b: int) -> float:
        """w_b of the blend at boundary b: the calibrated weights per boundary, or random-effects shrinkage."""
        if self.blend_weights is not None:
            return float(self.blend_weights[min(b, len(self.blend_weights)) - 1])
        rho = self.blend_rho
        return b * rho / (1.0 + (b - 1) * rho)

    def calibrate_blend(self, folds: int = 10, seed: int = 0, grid=BLEND_GRID, blocks: int = BLEND_BLOCKS,
                        min_states: int = 30):
        """The weights w_1 .. w_blocks of the blend (1 - w_b) max(prior - spent, 1) + w_b retrieved,
        chosen on the training traces themselves. Every trace is estimated at every block
        boundary by models fitted on the other folds (out of fold), and w_b is the grid value whose blend has the
        highest Kendall tau (``rank_agreement``) with the true remaining forwards among the states at boundary b.
        Boundaries from ``blocks`` on share one weight; a boundary with fewer than ``min_states`` states shares the
        weight of the next ones. Since 0 (the prior less the forwards spent) and 1 (the retrieval) are on the grid,
        the blend is never worse on these estimates than either alone. Returns (weights, table): the table has, per
        group of boundaries, the states and the tau of the prior, of the retrieval and of the chosen blend."""
        if self.traces is None or self.prompts is None:
            raise ValueError("calibrate_blend needs a model fitted with an admission prior (prompt_k)")
        traces = self.traces
        rows = []                               # (b, prior less spent, retrieved, true remaining forwards)
        for test in np.array_split(np.random.default_rng(seed).permutation(len(traces)), folds):
            held = {int(i) for i in test}
            sub = NeighborModel.fit([t for i, t in enumerate(traces) if i not in held], **self.fit_args)
            for i in test:
                t = traces[int(i)]
                own = t.get("prior")              # an external predictor's out-of-fold estimate, if given
                prior = own if own is not None else sub.prompts.predict_total(t["emb"])
                for b in range(1, len(t["s"])):
                    st = RequestState(steps=list(t["s"][:b]), feats=list(t["f"][:b]),
                                      prompt_tokens=int(t["prompt"] or 1), emb=t["emb"], prompt_prior=own)
                    rows.append((b, max(prior - float(sum(t["s"][:b])), 1.0), sub.expected_remaining_steps(st),
                                 float(sum(t["s"][b:]))))
        rows = np.array(rows, float).reshape(-1, 4)
        grid = [float(w) for w in grid]
        weights, table, pending = [1.0] * int(blocks), [], []
        for b in range(1, int(blocks) + 1):
            pending.append(b)
            sel = np.isin(rows[:, 0], pending) | ((rows[:, 0] >= blocks) & (blocks in pending))
            if sel.sum() < min_states and b < blocks:
                continue
            P, R, y = rows[sel, 1], rows[sel, 2], rows[sel, 3]
            if len(y) >= 2:
                taus = [rank_agreement((1.0 - w) * P + w * R, y) for w in grid]
                best = int(np.argmax(taus))
                for g in pending:
                    weights[g - 1] = grid[best]
                table.append({"blocks": list(pending), "states": int(len(y)), "tau_prior": taus[0],
                              "tau_retrieved": taus[-1], "tau_blend": taus[best], "w": grid[best]})
            pending = []
        return weights, table

    def p_next_is_last(self, state: RequestState) -> float:
        return float(self.remaining_blocks_pmf(state)[0])

    def next_block_steps(self, state: RequestState) -> float:
        """Mean steps of the neighbours' next block (straggler-aware grouping); the mean first-block steps
        for a waiting request."""
        tab, idx = self._neighbors(state)
        return self.first_steps if tab is None else float(tab["next_steps"][idx].mean())
