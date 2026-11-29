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

"""Which kernels a forward plan's time goes to: FLUX_TORCH_PROFILE=<prefix>
profiles a window of the scheduler's forward plans with torch.profiler (CPU and CUDA activities; CUPTI also records
the kernels that CUDA graphs replay). The window is plans K+1 .. K+N among those executed while the engine holds at
least M requests (FLUX_TORCH_PROFILE_SKIP=K, default 30; FLUX_TORCH_PROFILE_PLANS=N, default 10;
FLUX_TORCH_PROFILE_MIN_STATES=M, default 48, so that a warm-up at concurrency 32 is left out). It writes
<prefix>.<pid>.json (the window's wall time, plans, rows, forwards, and per kernel name the calls and device
microseconds), <prefix>.<pid>.txt (torch's tables by device time, the CPU operators also by input shape) and
<prefix>.<pid>.trace.json.gz (the timeline). One window per server; off unless the variable is set. The profiler's
overhead falls on the window only; the kernels' durations are what it measures, not the plans' wall time."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import time
from typing import Optional

import torch

_PROFILER = None
_INITIALIZED = False


def get_plan_profiler() -> Optional["PlanProfiler"]:
    global _PROFILER, _INITIALIZED
    if not _INITIALIZED:
        _INITIALIZED = True
        prefix = os.environ.get("FLUX_TORCH_PROFILE")
        if prefix:
            _PROFILER = PlanProfiler(
                f"{prefix}.{os.getpid()}",
                skip=int(os.environ.get("FLUX_TORCH_PROFILE_SKIP", "30")),
                plans=int(os.environ.get("FLUX_TORCH_PROFILE_PLANS", "10")),
                min_states=int(os.environ.get("FLUX_TORCH_PROFILE_MIN_STATES", "48")),
            )
    return _PROFILER


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _forwards(executor) -> Optional[int]:
    runner = getattr(executor, "runner", None)
    if runner is None:                      # the distributed executor wraps the local one
        runner = getattr(getattr(executor, "base_executor", None), "runner", None)
    value = getattr(runner, "num_forwards", None)
    return int(value) if value is not None else None


def _device_us(evt, total: bool = False) -> float:
    names = ("device_time_total", "cuda_time_total") if total else ("self_device_time_total", "self_cuda_time_total")
    for name in names:
        value = getattr(evt, name, None)
        if value is not None:
            return float(value)
    return 0.0


def _is_device_event(evt) -> bool:
    return str(getattr(evt, "device_type", "")).split(".")[-1] in ("CUDA", "PrivateUse1")


class PlanProfiler:
    def __init__(self, path: str, *, skip: int, plans: int, min_states: int):
        self.path = path
        self.skip, self.plans, self.min_states = int(skip), max(1, int(plans)), int(min_states)
        self.qualified = 0              # plans seen while the engine held at least min_states requests
        self.done = 0                   # plans inside the window
        self.finished = False
        self.prof = None
        self.rows: list[int] = []
        self.ops: list[str] = []
        self.states: list[int] = []

    @property
    def active(self) -> bool:
        return self.prof is not None

    def before_plan(self, num_states: int, op, executor) -> None:
        if self.finished or self.prof is not None:
            return
        if num_states < self.min_states:
            return
        self.qualified += 1
        if self.qualified <= self.skip:
            return
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        _sync()
        self.forwards0 = _forwards(executor)
        self.prof = torch.profiler.profile(activities=activities, record_shapes=True)
        self.prof.__enter__()
        self.t0 = time.perf_counter()

    def after_plan(self, num_states: int, op, executor) -> None:
        if self.prof is None:
            return
        self.done += 1
        self.rows.append(len(getattr(op, "request_ids", ()) or ()))
        self.ops.append(type(op).__name__)
        self.states.append(int(num_states))
        if self.done < self.plans:
            return
        _sync()
        wall_s = time.perf_counter() - self.t0
        forwards1 = _forwards(executor)
        prof, self.prof = self.prof, None
        prof.__exit__(None, None, None)
        self.finished = True
        self._write(prof, wall_s, forwards1)

    def _write(self, prof, wall_s: float, forwards1: Optional[int]) -> None:
        averages = prof.key_averages()
        kernels = []
        for evt in averages:
            if _is_device_event(evt):
                kernels.append({"name": evt.key, "calls": int(evt.count), "us": round(_device_us(evt), 3)})
        kernels.sort(key=lambda k: -k["us"])
        forwards = None
        if self.forwards0 is not None and forwards1 is not None:
            forwards = forwards1 - self.forwards0
        summary = {
            "pid": os.getpid(),
            "wall_s": round(wall_s, 6),
            "plans": self.done,
            "rows": self.rows,
            "ops": sorted(set(self.ops)),
            "states": self.states,
            "forwards": forwards,
            "kernel_us": round(sum(k["us"] for k in kernels), 3),
            "skip": self.skip,
            "min_states": self.min_states,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "kernels": kernels,
        }
        with open(self.path + ".json", "w") as f:
            json.dump(summary, f)
        sort_key = "self_device_time_total"
        try:
            table = averages.table(sort_by=sort_key, row_limit=120)
        except (AttributeError, KeyError, ValueError):
            sort_key = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
            table = averages.table(sort_by=sort_key, row_limit=120)
        try:
            shapes = prof.key_averages(group_by_input_shape=True).table(
                sort_by=sort_key.replace("self_", ""), row_limit=80
            )
        except (AttributeError, KeyError, ValueError):
            shapes = "(no table by input shape)"
        with open(self.path + ".txt", "w") as f:
            f.write(f"window: {self.done} plans, {wall_s:.3f} s wall, forwards {forwards}, rows {self.rows}\n\n")
            f.write(table)
            f.write("\n\nCPU operators by input shape (kernels replayed by CUDA graphs have no CPU operator)\n")
            f.write(shapes)
        trace = self.path + ".trace.json"
        try:
            prof.export_chrome_trace(trace)
            with open(trace, "rb") as src, gzip.open(trace + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.remove(trace)
        except Exception:  # noqa: BLE001 - the timeline is optional; the summary above is written
            pass
