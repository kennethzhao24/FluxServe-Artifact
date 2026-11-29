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

"""Where a decode step's time goes: FLUX_STEP_PROFILE=<prefix> makes the paged
Nemotron and Diffusion-Gemma runners split every plan into named parts (forward, decoder step, statistics, ...).
Each ``mark`` waits for the GPU and charges the wall time since the previous mark to a part, so a part holds its
kernels and its host work; the synchronizations slow the run, which serves only this measurement. One JSON line
per plan: the milliseconds per part, the plan's wall time, the forwards and the rows they carried."""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import torch

_PROFILE = None
_INITIALIZED = False


def get_step_profile() -> Optional["StepProfile"]:
    global _PROFILE, _INITIALIZED
    if not _INITIALIZED:
        _INITIALIZED = True
        prefix = os.environ.get("FLUX_STEP_PROFILE")
        if prefix:
            _PROFILE = StepProfile(f"{prefix}.{os.getpid()}.jsonl")
    return _PROFILE


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StepProfile:
    def __init__(self, path: str):
        self.path = path
        self._file = open(path, "a", buffering=1)
        self._reset()

    def _reset(self) -> None:
        self.parts: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self._last = None
        self._plan_start = None

    def begin_plan(self) -> None:
        _sync()
        self._reset()
        self._plan_start = time.perf_counter()

    def begin(self) -> None:
        """Start of a measured stretch: the time before it is charged to nothing."""
        _sync()
        self._last = time.perf_counter()

    def mark(self, part: str) -> None:
        _sync()
        now = time.perf_counter()
        if self._last is not None:
            self.parts[part] = self.parts.get(part, 0.0) + (now - self._last) * 1000.0
        self._last = now

    def count(self, name: str, value: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(value)

    def end_plan(self, **info) -> None:
        _sync()
        total = (time.perf_counter() - self._plan_start) * 1000.0 if self._plan_start is not None else None
        self._file.write(json.dumps({"t": time.time(), **info, "plan_ms": None if total is None else round(total, 4),
                                     **{f"{k}_ms": round(v, 4) for k, v in self.parts.items()},
                                     **self.counts}) + "\n")
        self._reset()
