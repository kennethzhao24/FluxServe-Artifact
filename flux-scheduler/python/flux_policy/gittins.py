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

"""Gittins index over block quanta. numpy only.

For a request whose remaining block count R has pmf ``p_j`` (j = 1..J) and whose future blocks cost
``mid`` (non-last) and ``last`` steps:

    G = max_{D >= 1}  P(R <= D) / E[min(remaining cost, cost of the next D blocks)]
    E[...] = sum_{j <= D} p_j ((j - 1) mid + last) + P(R > D) D mid

Higher G runs first. All D are evaluated at once with cumulative sums (the optimal-stopping recursion
over the block dimension). The pmf is the predictor's current conditional distribution, held fixed over
the horizon, so signals revealed by future blocks are not anticipated. With S0 only (state = attained
blocks) this is the exact Gittins index of the age-based problem; with S2/S3 it is the usual
fixed-belief approximation. Costs are in steps; multiply by a per-step ms to compare backends.
"""

from __future__ import annotations

import numpy as np

from flux_policy.survival import RequestState


def gittins_index(pmf, mid: float, last: float) -> tuple[float, int]:
    """Index and the maximising horizon D (in blocks) for remaining-block pmf ``pmf`` (index j-1)."""
    p = np.asarray(pmf, float)
    J = int(np.max(np.nonzero(p)[0])) + 1 if p.any() else 1
    p = p[:J] / p[:J].sum()
    j = np.arange(1, J + 1)
    finish = np.cumsum(p)                                    # P(R <= D)
    done_cost = np.cumsum(p * ((j - 1) * mid + last))        # sum_{j<=D} p_j cost_j
    expected = done_cost + (1.0 - finish) * j * mid          # D = j
    ratio = finish / np.maximum(expected, 1e-12)
    d = int(np.argmax(ratio))
    return float(ratio[d]), d + 1


class GittinsPolicy:
    """Gittins priorities from a predictor (SurvivalModel or NeighborModel). Predictors with a discrete
    ``cache_key`` get an index table filled on first use; others are evaluated per state."""

    def __init__(self, model):
        self.model = model
        self._table: dict = {}

    def index(self, state: RequestState) -> float:
        key = self.model.cache_key(state)
        hit = self._table.get(key) if key is not None else None
        if hit is None:
            mid, last = self.model.block_steps(state)
            hit = gittins_index(self.model.remaining_blocks_pmf(state), mid, last)[0]
            if key is not None:
                self._table[key] = hit
        return hit

    def rank(self, states) -> list[int]:
        """Indices of ``states`` from highest to lowest priority (stable for ties)."""
        g = [self.index(s) for s in states]
        return sorted(range(len(g)), key=lambda i: -g[i])
