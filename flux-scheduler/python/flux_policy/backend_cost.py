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

"""Per-backend plan cost from measured forward curves.

The engine is block-synchronous: a plan runs one block for each of its rows and steps until its slowest
row is done, so forward k has as many rows as there are rows with at least k steps. With a measured
per-forward curve ``f_be(rows)`` per backend,

    plan_ms_be = sum_k f_be(#rows with s >= k)

Activity (steps per block) is backend-invariant in distribution (Section 10.2), so the same predicted
steps are priced on every backend. The curves come from batched calibration traces
(``BackendCost.from_forwards``); a ``max_model_len`` term is not modelled because the calibration runs
use one fixed length (FA4's growth with it is in Section 10.3).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BackendCost:
    def __init__(self, curves: dict):
        """``curves``: backend -> array with ms of one forward by row count (index = rows, entry 0 unused)."""
        self.curves = {be: np.asarray(c, float) for be, c in curves.items()}

    @classmethod
    def from_forwards(cls, forwards: dict, max_rows: int):
        """``forwards``: backend -> iterable of (rows, ms) per forward. Mean ms per observed row count,
        linearly interpolated (and held constant outside the observed range) over 1..max_rows."""
        curves = {}
        for be, fw in forwards.items():
            by = {}
            for rows, ms in fw:
                by.setdefault(int(rows), []).append(float(ms))
            ks = np.array(sorted(by), float)
            vals = np.array([np.mean(by[int(k)]) for k in ks])
            curves[be] = np.interp(np.arange(max_rows + 1), ks, vals)
        return cls(curves)

    @property
    def max_rows(self) -> int:
        return min(len(c) for c in self.curves.values()) - 1

    def plan_ms(self, block_steps, backend: str) -> float:
        """Duration of one plan whose rows need ``block_steps`` forwards each (refresh included)."""
        s = np.sort(np.asarray(block_steps, int))
        if len(s) == 0:
            return 0.0
        active = len(s) - np.searchsorted(s, np.arange(s[-1]), side="right")
        curve = self.curves[backend]
        return float(curve[np.minimum(active, len(curve) - 1)].sum())

    def plan_ms_all(self, block_steps) -> dict:
        return {be: self.plan_ms(block_steps, be) for be in self.curves}

    def best_backend(self, block_steps) -> str:
        costs = self.plan_ms_all(block_steps)
        return min(costs, key=costs.get)

    # ------------------------------------------------------------------ io
    def save(self, path):
        Path(path).write_text(json.dumps({be: c.tolist() for be, c in self.curves.items()}))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))
