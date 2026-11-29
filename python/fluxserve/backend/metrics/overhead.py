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

"""Where a plan's host and device time goes. FLUX_OVERHEAD_TIMING=1 adds "parts" to
each FLUX_PLAN_TIMING record:

  w_*     the worker thread that runs the plan (``DistributedGenerationExecutor`` offloads it): its CPU time
          (``w_cpu``) and the wall time of the plan's segments (forward launches, the per-forward syncs, finished blocks,
          the results);
  g_*     device time from CUDA events: the prefill, and per decode forward the graph replay and the eager work after it
          (read once the events have completed, so no synchronization is added; a plan's late events go to the next
          record);
  m_cpu   the CPU time, while the plan ran, of the thread that called the executor: the engine thread by default
          (its arrivals and deferred policy updates during the plan's waits included), the main thread with
          FLUX_ENGINE_THREAD=0 (HTTP handlers, arrivals), whose Python competes for the GIL;
  a_*     the policy adapter after the plan (mask vectors, finished blocks, the policy log, the native scheduler);
  p_*     the adapter's next_plan (priorities sent, admission, the native plan, the contention price);
  s_*     arrivals since the last record (admission vector, policy admit, policy log), on the thread that submits
          them: the engine thread by default, the main thread with FLUX_ENGINE_THREAD=0.

Every value is in ms, summed over the plan, with counts under n_*. Off unless the variable is set; the timers then cost
nothing. FLUX_GIL_SWITCH_US (sys.setswitchinterval) and FLUX_FORCE_MASK_VECTOR_LAYER are read where they act."""

from __future__ import annotations

import os
import time
from collections import defaultdict

ENABLED = bool(os.environ.get("FLUX_OVERHEAD_TIMING"))


class Parts:
    """Named sums of milliseconds and counts, taken (and reset) once per record."""

    def __init__(self):
        self.ms = defaultdict(float)
        self.n = defaultdict(int)

    def add(self, name: str, ms: float, count: int = 1) -> None:
        self.ms[name] += ms
        self.n[name] += count

    def take(self) -> dict:
        out = {k: round(v, 3) for k, v in self.ms.items()}
        out.update({f"n_{k}": v for k, v in self.n.items()})
        self.ms.clear()
        self.n.clear()
        return out


WORKER = Parts()        # the plan's worker thread (runner); read by the engine after the plan
ADAPTER = Parts()       # the policy adapter: after the plan (a_*) and in next_plan (p_*)
SUBMIT = Parts()        # arrivals, on the thread that submits them (s_*)


class Clock:
    """``with Clock(parts, "name"):`` adds the block's wall time; a no-op unless ENABLED."""

    __slots__ = ("parts", "name", "t0")

    def __init__(self, parts: Parts, name: str):
        self.parts, self.name = parts, name

    def __enter__(self):
        if ENABLED:
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if ENABLED:
            self.parts.add(self.name, (time.perf_counter() - self.t0) * 1000.0)
        return False


class GpuEvents:
    """Pairs of CUDA events on the current stream; ``harvest`` adds the elapsed time of every pair whose end has completed
    (``Event.query``, no synchronization) to WORKER under its name, and keeps the others for a later harvest."""

    def __init__(self):
        self.pending = []

    def start(self):
        if not ENABLED:
            return None
        import torch

        if not torch.cuda.is_available():
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def stop(self, name: str, start) -> None:
        if start is None:
            return
        import torch

        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.pending.append((name, start, end))

    def mark(self):
        """An event between a start and a stop (e.g. after a graph replay, before the eager work)."""
        return self.start()

    def add_pair(self, name: str, start, end) -> None:
        if start is not None and end is not None:
            self.pending.append((name, start, end))

    def harvest(self) -> None:
        keep = []
        for name, start, end in self.pending:
            if end.query():
                WORKER.add(name, start.elapsed_time(end))
            else:
                keep.append((name, start, end))
        self.pending = keep


GPU = GpuEvents()


def apply_gil_switch() -> None:
    """FLUX_GIL_SWITCH_US=<us>: the interpreter's switch interval (default 5000 us)."""
    us = os.environ.get("FLUX_GIL_SWITCH_US")
    if us:
        import sys

        sys.setswitchinterval(float(us) / 1e6)


def forced_mask_vector_layer() -> int:
    """FLUX_FORCE_MASK_VECTOR_LAYER=<n>: tap layer n whatever the request policy (0: not forced)."""
    try:
        return int(os.environ.get("FLUX_FORCE_MASK_VECTOR_LAYER", "0") or 0)
    except ValueError:
        return 0
