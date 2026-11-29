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

"""Each finished request's block statistics (``--request-stats-file``; the synthetic benchmark, fluxserve bench_synthetic).

One JSON line a request, written when it finishes:

    rid, prompt_tokens, completion_tokens, blocks, block_steps (the forwards of each finished block, the converged one
    included, as the runner's block statistics count them), planned_block_steps (the request's forced plan, or null),
    plan_followed (true, false, or null without a plan), block_end_s (each block's end, seconds after the request was
    created), first_plan_s (its first plan), end_s, finish_reason.

Times are the engine's wall clock (``time.time()``) when the plan that finished a block returned, so blocks finished in
the same plan share their end time."""

from __future__ import annotations

import json
import threading
import time


class RequestStatsRecorder:
    def __init__(self, path: str):
        self.path = str(path)
        self._file = open(self.path, "a", buffering=1)
        self._lock = threading.Lock()
        self._blocks: dict[str, list[tuple[int, float]]] = {}

    def on_blocks(self, rid: str, steps, now: float | None = None) -> None:
        now = time.time() if now is None else now
        rows = self._blocks.setdefault(rid, [])
        rows.extend((int(s), now) for s in steps)

    def on_finish(self, state, now: float | None = None) -> None:
        now = time.time() if now is None else now
        blocks = self._blocks.pop(state.rid, [])
        created = float(state.created_time)
        planned = list(state.block_steps) if getattr(state, "block_steps", None) else None
        steps = [s for s, _ in blocks]
        record = {
            "rid": state.rid,
            "prompt_tokens": len(state.input_ids),
            "completion_tokens": len(state.output_ids),
            "blocks": len(steps),
            "block_steps": steps,
            "planned_block_steps": planned,
            "plan_followed": (steps == planned) if planned is not None else None,
            "block_end_s": [round(t - created, 6) for _, t in blocks],
            "first_plan_s": (round(state.execution_start_time - created, 6)
                             if getattr(state, "execution_start_time", None) is not None else None),
            "end_s": round(now - created, 6),
            "finish_reason": state.finished_reason,
        }
        with self._lock:
            self._file.write(json.dumps(record) + "\n")

    def forget(self, rid: str) -> None:
        self._blocks.pop(rid, None)

    def close(self) -> None:
        with self._lock:
            self._file.close()
