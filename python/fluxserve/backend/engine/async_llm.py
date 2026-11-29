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

"""
    Asnync frontend for FluxServe.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator

from fluxserve.backend.engine.detokenizer import IncrementalDetokenizer
from fluxserve.backend.engine.executor import GenerationExecutor
from fluxserve.backend.engine.io_struct import GenerateReqInput, GenerateReqOutput
from fluxserve.backend.engine.processor import InputProcessor, OutputProcessor
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.engine.scheduler_adapter import DefaultSchedulerAdapter
from fluxserve.backend.metrics.engine import EngineMetrics
from fluxserve.backend.metrics.torch_profile import get_plan_profiler
from fluxserve.backend.metrics import overhead as _ovh
from fluxserve.backend.utils.server_args import ServerArgs

logger = logging.getLogger(__name__)
# FLUX_PLAN_TIMING: block-buffered, flushed at exit, at most once a second, and when the server goes idle
_PLAN_TIMING = (open(os.environ["FLUX_PLAN_TIMING"], "a", buffering=1 << 16)
                if os.environ.get("FLUX_PLAN_TIMING") else None)
if _PLAN_TIMING is not None:
    import atexit

    atexit.register(lambda f=_PLAN_TIMING: f.closed or f.flush())
_PLAN_TIMING_FLUSHED = [time.monotonic()]


def _flush_plan_timing() -> None:
    if _PLAN_TIMING is not None:
        with contextlib.suppress(OSError):
            _PLAN_TIMING.flush()
        _PLAN_TIMING_FLUSHED[0] = time.monotonic()


def _retractions(op) -> int:
    """The retractions a write-back op carries: its ``is_retract`` holds one flag per operation merged into it (a
    finished request's write-back has False), not one flag for the op."""
    flags = getattr(op, "is_retract", False)
    if isinstance(flags, (bool, int)):
        return int(bool(flags))
    return sum(1 for flag in flags if flag)


def _flat(pages) -> list[int]:
    """A cache operation's pages: one list per operation id in the native scheduler's flat ops."""
    out = []
    for item in pages:
        if isinstance(item, (int, float)):
            out.append(int(item))
        else:
            out.extend(int(p) for p in item)
    return out


class AsyncLLM:
    # Plan-timing state since the last record: the last plan's scheduling time, the host tier's copies (None: none), and
    # the requests --preempt-recompute preempted with the denoising steps of their open canvases
    _plan_ms: float = 0.0
    _kv_host_counts: dict | None = None
    _preempted: int = 0
    _preempted_steps: int = 0
    # the deferred policy updates of the plan that runs: drained while it waits on the device, or after it
    _drain_pending: bool = False

    def __init__(
        self,
        server_args: ServerArgs,
        executor: GenerationExecutor,
        tokenizer=None,
        scheduler=None,
    ):
        self.server_args = server_args
        self.executor = executor
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                server_args.model_name,
                trust_remote_code=server_args.trust_remote_code,
            )
        self.tokenizer = tokenizer
        self.scheduler = (
            DefaultSchedulerAdapter(server_args.max_num_seqs)
            if scheduler is None
            else scheduler
        )
        self.input_processor = InputProcessor(server_args, self.tokenizer)
        self.output_processor = OutputProcessor()
        self.metrics = EngineMetrics()
        # --request-stats-file (the synthetic benchmark): each finished request's block statistics
        stats_path = getattr(server_args, "request_stats_file", None)
        if stats_path:
            from fluxserve.backend.metrics.request_stats import RequestStatsRecorder

            self.request_stats = RequestStatsRecorder(stats_path)
        else:
            self.request_stats = None
        self._states: dict[str, RequestState] = {}
        self._new_request_event = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._closed = False
        self._plan_waiters: list = []               # futures resolved at the end of each plan (migrate_out's "at")
        self._executor_lock = asyncio.Lock()
        # The engine thread (stage A): with an executor that offloads its CUDA work, the plan
        # loop runs in a thread of its own with its own event loop and calls the executor inline, so no thread hop and
        # no HTTP work stands between two plans. The HTTP loop hands requests and aborts over through these queues and
        # gets each request's outputs through call_soon_threadsafe. FLUX_ENGINE_THREAD=0 keeps the plan loop on the
        # HTTP loop (the executor in a worker thread per call, as before).
        self._engine_thread: threading.Thread | None = None
        self._engine_loop: asyncio.AbstractEventLoop | None = None
        self._main_loop: asyncio.AbstractEventLoop | None = None
        self._arrivals: deque[RequestState] = deque()
        self._input_pool = None
        # Why the plan loop is gone, once it is: every request then fails at once and /health answers 503
        self.dead: str | None = None
        # Deferred policy updates that raised (the run goes on with the priorities it has; the count is in /metrics)
        self.policy_errors = 0
        # FLUX_PLAN_TIMING records that could not be written (e.g. a full disk; logged, counted in /metrics)
        self.timing_errors = 0
        self._timing_error_logged = 0.0

    async def _execute(self, method, *args):
        """Run synchronous CUDA/NCCL coroutine bodies away from the HTTP loop."""
        async with self._executor_lock:
            return await self._execute_unlocked(method, *args)

    async def _execute_unlocked(self, method, *args):
        if not getattr(self.executor, "offload_execution", False) or self._on_engine_thread():
            result = method(*args)
            return await result if inspect.isawaitable(result) else result

        def run():
            result = method(*args)
            if inspect.isawaitable(result):
                return asyncio.run(result)
            return result

        task = asyncio.create_task(asyncio.to_thread(run))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Cancelling the await does not stop its worker. Keep the lock
            # until it exits so request cleanup cannot race CUDA/KV writes.
            await task
            raise

    async def start(self) -> None:
        if self._task is None and self._engine_thread is None:
            _ovh.apply_gil_switch()                     # FLUX_GIL_SWITCH_US
            if getattr(self.executor, "offload_execution", False) and os.environ.get("FLUX_ENGINE_THREAD", "1") != "0":
                self._main_loop = asyncio.get_running_loop()
                ready = threading.Event()
                self._engine_thread = threading.Thread(target=self._engine_main, args=(ready,), name="engine-core",
                                                       daemon=True)
                self._engine_thread.start()
                ready.wait()
            else:
                self._task = asyncio.create_task(self._run_loop())
                self._task.add_done_callback(self._on_loop_done)

    def _engine_main(self, ready: threading.Event) -> None:
        """The engine thread: its own event loop runs the plan loop; the executor runs inline."""
        async def main():
            self._engine_loop = asyncio.get_running_loop()
            self._new_request_event = asyncio.Event()   # the engine loop's own: the HTTP loop sets it thread-safely
            self._executor_lock = asyncio.Lock()
            ready.set()
            try:
                await self._run_loop()
            except Exception as exc:  # noqa: BLE001
                logger.exception("the engine thread's plan loop failed")
                await self._die(f"engine failure: {exc}")

        asyncio.run(main())

    def _on_loop_done(self, task: asyncio.Task) -> None:
        """Without the engine thread, nothing awaits the plan loop's task: a loop that ended on an error kills the
        engine here."""
        if task.cancelled() or task.exception() is None:
            return
        logger.error("the plan loop failed", exc_info=task.exception())
        asyncio.ensure_future(self._die(f"engine failure: {task.exception()}"))

    async def _die(self, reason: str) -> None:
        """The plan loop is gone: the requests in it and those handed to it fail, and so does every later one
        (``dead`` makes ``generate_request`` fail at once and /health answer 503)."""
        self.dead = reason
        self._fail_arrivals(reason)
        await self._fail_all_active(reason)

    def _fail_arrivals(self, error: str) -> None:
        """Fail the requests handed over to the engine thread and not yet registered by it."""
        while True:
            try:
                state = self._arrivals.popleft()
            except IndexError:
                return
            if not state.finished:
                self._reject(state, error, submitted=False)

    def _on_engine_thread(self) -> bool:
        return self._engine_thread is not None and threading.current_thread() is self._engine_thread

    def _wake_engine(self) -> None:
        """From the HTTP loop: the engine loop's event, set on its own thread."""
        loop = self._engine_loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._new_request_event.set)

    def _emit(self, state: RequestState, output: GenerateReqOutput) -> None:
        """An output for the request's stream, which lives on the HTTP loop (the queue is unbounded)."""
        if self._on_engine_thread():
            self._main_loop.call_soon_threadsafe(state.queue.put_nowait, output)
        else:
            state.queue.put_nowait(output)

    def _take_arrivals(self) -> None:
        """The engine thread registers the requests the HTTP loop handed over and submits them: at each plan boundary,
        and while each forward of a plan runs on the GPU (``_plan_wait_work``)."""
        if not self._arrivals:
            return
        states = []
        while self._arrivals:
            state = self._arrivals.popleft()
            if self._register(state):
                states.append(state)
        if states:
            with _ovh.Clock(_ovh.SUBMIT, "s_engine"):
                self._submit(states)

    def _register(self, state: RequestState) -> bool:
        """Make a new request the engine's. A request id already in flight is refused: the new request fails and the
        running one keeps its id, its state and its outputs."""
        if state.rid in self._states:
            self._reject(state, f"request id {state.rid!r} is already in flight", submitted=False)
            return False
        self._states[state.rid] = state
        self.metrics.record_submitted(state.prompt_token_count)
        return True

    def _submit(self, states: list[RequestState]) -> None:
        """Hand registered requests to the scheduler. A request it refuses fails on its own; the others go on (a batch
        that raises is submitted again one request at a time)."""
        if getattr(getattr(self.scheduler, "policy", None), "session", None) is not None:
            # a session order prices an agent's next round by the service of its earlier rounds, whose finish is
            # among the deferred policy updates: apply them first (otherwise the round is admitted a round late)
            self._drain_deferred_now()
        try:
            self.scheduler.submit(states)
            return
        except Exception:  # noqa: BLE001
            if len(states) == 1:
                logger.exception("the scheduler refused request %s", states[0].rid)
                self._reject(states[0], "the scheduler refused this request", submitted=True)
                return
        for state in states:
            try:
                self.scheduler.submit([state])
            except Exception as exc:  # noqa: BLE001
                logger.exception("the scheduler refused request %s", state.rid)
                self._reject(state, f"the scheduler refused this request: {exc}", submitted=True)

    def _reject(self, state: RequestState, error: str, *, submitted: bool) -> None:
        """Fail a request that holds nothing in the runner: one refused at submission, or handed over to a dead
        engine. ``submitted``: it was registered (counted as waiting) and may be known to the scheduler."""
        output = self.output_processor.make_error_output(state, error)
        if not submitted:
            self.metrics.record_failed_before_submit()
            self._emit(state, output)
            return
        with contextlib.suppress(Exception):
            self.scheduler.abort(state.rid)
        self._retire(state, output, "failed")

    def _retire(self, state: RequestState, output: GenerateReqOutput, outcome: str, *, now: float | None = None) -> None:
        """A request leaves the engine: its last output, its metrics and its block statistics change together, and the
        engine forgets it. ``outcome``: "finished", "aborted", "failed" or "migrated". The caller tells the scheduler and the
        runner (a plan's finishes go to them in one batch)."""
        if self._states.get(state.rid) is state:
            self._states.pop(state.rid, None)
        if outcome == "finished":
            self.metrics.record_finished(state)
            if self.request_stats is not None:
                self.request_stats.on_finish(state, time.time() if now is None else now)
        elif outcome == "migrated":                     # handed to another server (cross-GPU preemption)
            self.metrics.record_migrated(state)
            if self.request_stats is not None:
                self.request_stats.forget(state.rid)
        else:
            (self.metrics.record_aborted if outcome == "aborted" else self.metrics.record_failed)(state)
            if self.request_stats is not None:
                self.request_stats.forget(state.rid)
        self._emit(state, output)

    def _plan_wait_work(self) -> None:
        """The engine thread's work while a forward of the plan runs on the GPU (the runner's ``plan_wait_hook``, called
        after every launch): the arrivals since the last call and, once per plan, the policy's deferred updates."""
        self._take_arrivals()
        self._drain_policy_updates()

    async def startup_executor(self) -> None:
        startup = getattr(self.executor, "startup", None)
        if startup is not None:
            await self._execute(startup)

    async def shutdown(self) -> None:
        self._closed = True
        if self._engine_thread is not None:
            self._wake_engine()
            await asyncio.get_running_loop().run_in_executor(None, self._engine_thread.join, 60.0)
            return
        self._new_request_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    def _prepare(self, obj: GenerateReqInput) -> list[RequestState]:
        """A request's states: the tokenization and, for one state, the admission vector (the mean of the prompt's
        embedding rows, tens of ms for a long prompt). In the input pool, so that the
        HTTP loop stays light."""
        states = self.input_processor.make_states(obj)
        vectorizer = getattr(self.scheduler, "vectorizer", None)
        if vectorizer is not None and len(states) == 1:
            states[0].admission_vector = vector = vectorizer(states[0].input_ids)
            prior = getattr(self.scheduler, "admission_prior", None)
            if prior is not None:                       # the prompt neighbours' estimate, here rather than at submit
                states[0].admission_prior = prior(vector)
        return states

    async def generate_request(self, obj: GenerateReqInput) -> AsyncIterator[GenerateReqOutput]:
        await self.start()
        if self._input_pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._input_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="request-input")
        try:
            states = await asyncio.get_running_loop().run_in_executor(self._input_pool, self._prepare, obj)
        except Exception as exc:  # noqa: BLE001
            self.metrics.record_failed_before_submit()
            yield GenerateReqOutput(rid="", error=str(exc), finish_reason="error")
            return

        if len(states) != 1:
            outputs = await asyncio.gather(*[self._collect_one(state) for state in states])
            for output in outputs:
                yield output
            return

        state = states[0]
        state.mark_queued()
        if self.dead is not None:
            self.metrics.record_failed_before_submit()
            yield GenerateReqOutput(rid=state.rid, error=self.dead, finish_reason="error")
            return
        if self._engine_thread is not None:             # the engine thread registers and submits it
            self._arrivals.append(state)
            self._wake_engine()
            if self.dead is not None:                   # the engine died while it was handed over
                self._fail_arrivals(self.dead)
        elif self._register(state):
            self._submit([state])
            self._new_request_event.set()
        # The text of each chunk, from the request's whole output so far (a character can straddle two chunks); here
        # on the HTTP loop, off the engine thread
        async for output in self._outputs(state, IncrementalDetokenizer(self.tokenizer)):
            yield output

    async def _outputs(self, state: RequestState, detokenizer) -> AsyncIterator[GenerateReqOutput]:
        """The request's outputs as the engine emits them, each with the text its tokens add. A request handed to
        another server ends here with finish reason "migrated": its text is not flushed (the other server goes on from
        the detokenizer's offsets, which that output's meta carries)."""
        try:
            while True:
                output = await state.queue.get()
                if output.error is None:
                    migrated = output.finish_reason == "migrated"
                    output.text = detokenizer.step(output.token_ids, final=output.finished and not migrated)
                    state.decoded_text += output.text
                    if migrated:
                        output.meta = {**output.meta, "detok": [detokenizer.prefix_offset, detokenizer.read_offset]}
                yield output
                if output.finished:
                    break
        except asyncio.CancelledError:
            await self.abort(state.rid, "client disconnected")
            raise

    # -- cross-GPU preemption ------------------------------------------------------------------------------------
    #
    # A request preempted for recompute keeps nothing on the device that its return cannot rebuild, so it may return
    # on another server (another GPU): ``migrate_out`` takes it out of this one between two plans with its token state
    # (prompt, output and committed tokens, the runner's open canvas, generator and seed, the policy's state of it) and
    # ends its stream here with finish reason "migrated"; ``migrate_in`` on the other server takes that state, prefills
    # the prompt and committed tokens again, and goes on with the canvas at the step it reached. No KV moves.

    async def migrate_out(self, rid: str, at=None) -> dict | None:
        """Takes request ``rid`` out of this server with its token state (None when it is not here or has finished).
        ``at`` = (canvas, forwards): not before the plan boundary at which the request has reached that many forwards
        into that canvas (or a later canvas), a point that repeats from run to run where its plans do (a check of the
        mechanism: the same point on one GPU and across two)."""
        if self._engine_thread is not None and not self._on_engine_thread():
            future = asyncio.run_coroutine_threadsafe(self._migrate_out_on_engine(rid, at), self._engine_loop)
            return await asyncio.wrap_future(future)
        return await self._migrate_out_on_engine(rid, at)

    def _check_migration(self) -> None:
        if not self._recompute_preemption() or not getattr(self.executor, "supports_migration", False) \
                or not hasattr(self.scheduler, "adopt"):
            raise RuntimeError("cross-GPU preemption needs --preempt-recompute, the paged scheduler and a runner that "
                               "hands its token state over (Diffusion-Gemma), one rank a server")

    async def _migrate_out_on_engine(self, rid: str, at=None) -> dict | None:
        """Between two plans, on the engine loop (as an abort)."""
        self._check_migration()
        self._take_arrivals()
        state = self._states.get(rid)
        if state is None or state.finished:
            return None
        if at is not None:
            target = (int(at[0]), int(at[1]))
            while (int(state.current_decode_block), int(getattr(state, "partial_block_forwards", 0) or 0)) < target:
                fut = asyncio.get_running_loop().create_future()
                self._plan_waiters.append(fut)
                await fut
                state = self._states.get(rid)
                if state is None or state.finished:
                    return None
        self._drain_deferred_now()                      # the policy's pending updates first: its state goes along
        sched = self.scheduler.export_request(rid)
        runner = await self._execute(self.executor.export_request_state, rid)
        self.scheduler.abort(rid)                       # the native scheduler frees its pages; the policy forgets it
        await self._release_executor_requests([rid])    # its slot, canvas, generator and seed here
        now = time.time()
        payload = {
            "rid": rid, "input_ids": [int(t) for t in state.input_ids],
            "output_ids": [int(t) for t in state.output_ids], "max_new_tokens": int(state.max_new_tokens),
            "ignore_eos": bool(state.ignore_eos), "prompt_text": state.prompt_text,
            "sampling_params": dict(state.sampling_params),
            "current_decode_block": int(state.current_decode_block),
            "partial_block_forwards": int(getattr(state, "partial_block_forwards", 0) or 0),
            "partial_block_fused": int(getattr(state, "partial_block_fused", 0) or 0),
            "age": now - state.created_time,
            "queued_age": None if state.queued_time is None else now - state.queued_time,
            "scheduled_age": None if state.scheduled_time is None else now - state.scheduled_time,
            "admission_vector": getattr(state, "admission_vector", None),
            "admission_prior": getattr(state, "admission_prior", None),
            "scheduler": sched, "runner": runner,
        }
        canvas = (runner or {}).get("canvas") if isinstance(runner, dict) else None
        logger.info("migrate_out %s: %d output tokens, canvas %s", rid, len(state.output_ids),
                    "none" if not canvas else f"{canvas.get('block')} {canvas.get('phase')} step {canvas.get('steps')}")
        state.finished_reason = "migrated"
        state.completed_time = now
        self._retire(state, GenerateReqOutput(rid=rid, finish_reason="migrated", meta={"migrated": True}),
                     "migrated")
        return payload

    def _state_from_migration(self, payload: dict) -> RequestState:
        now = time.time()
        state = RequestState(
            rid=str(payload["rid"]), input_ids=[int(t) for t in payload["input_ids"]],
            max_new_tokens=int(payload["max_new_tokens"]), ignore_eos=bool(payload["ignore_eos"]),
            prompt_text=str(payload.get("prompt_text") or ""), sampling_params=dict(payload["sampling_params"]),
            created_time=now - float(payload.get("age") or 0.0),
            output_ids=[int(t) for t in payload["output_ids"]],
            current_decode_block=int(payload["current_decode_block"]),
            partial_block_forwards=int(payload.get("partial_block_forwards") or 0),
            partial_block_fused=int(payload.get("partial_block_fused") or 0),
        )
        if payload.get("queued_age") is not None:
            state.queued_time = now - float(payload["queued_age"])
        if payload.get("scheduled_age") is not None:     # its execution began on the first server
            state.scheduled_time = state.execution_start_time = now - float(payload["scheduled_age"])
        state.admission_vector = payload.get("admission_vector")
        state.admission_prior = payload.get("admission_prior")
        return state

    async def migrate_in(self, payload: dict, detok=None) -> AsyncIterator[GenerateReqOutput]:
        """Takes a request from another server (its ``migrate_out``) and yields its further outputs. ``detok``: the
        other server's detokenizer offsets (prefix, read) over the request's output tokens, so that the text goes on
        where the client's ends."""
        await self.start()
        self._check_migration()
        if self.dead is not None:
            yield GenerateReqOutput(rid=str(payload.get("rid", "")), error=self.dead, finish_reason="error")
            return
        state = self._state_from_migration(payload)
        if self._engine_thread is not None:
            future = asyncio.run_coroutine_threadsafe(self._adopt_on_engine(state, payload), self._engine_loop)
            await asyncio.wrap_future(future)
        else:
            await self._adopt_on_engine(state, payload)
        detokenizer = IncrementalDetokenizer(self.tokenizer)
        detokenizer.token_ids = list(state.output_ids)
        if detok is not None:
            detokenizer.prefix_offset, detokenizer.read_offset = int(detok[0]), int(detok[1])
        else:                                           # the whole output was read there
            detokenizer.read_offset = len(state.output_ids)
            detokenizer.prefix_offset = max(0, detokenizer.read_offset - 6)
        async for output in self._outputs(state, detokenizer):
            yield output

    async def _adopt_on_engine(self, state: RequestState, payload: dict) -> None:
        """Between two plans, on the engine loop: the runner takes the token state, the scheduler the request."""
        if not self._register(state):                   # its id is in flight here: it failed with an error output
            return
        try:
            await self._execute(self.executor.import_request_state, state.rid, payload["runner"])
            self.scheduler.adopt(state, payload["scheduler"])
        except Exception as exc:  # noqa: BLE001
            logger.exception("request %s could not be taken from another server", state.rid)
            with contextlib.suppress(Exception):
                await self._release_executor_requests([state.rid])
            self._reject(state, f"migration failed: {exc}", submitted=True)
            return
        self.metrics.migrated_in += 1
        self._new_request_event.set()

    def sched_view(self) -> dict:
        """The scheduling state a data-parallel front reads to place requests (``/internal/sched_state``): the
        latest snapshot the engine took between two plans, asked for again with each read."""
        self._view_wanted = time.monotonic()
        view = self._view
        if view is None or (not self._states and view.get("requests")):
            view = self._take_view()
        return view

    _view: dict | None = None
    _view_wanted: float = float("-inf")
    _view_at: float = float("-inf")

    def _note_view(self) -> None:
        """After a plan, on the engine loop: a new snapshot at most every 5 ms while a front reads them."""
        now = time.monotonic()
        if now - self._view_wanted > 5.0 or now - self._view_at < 0.005:
            return
        self._view_at = now
        self._view = self._take_view()

    def _take_view(self) -> dict:
        sch = self.scheduler
        phase = getattr(sch, "phase", None)
        view = getattr(sch, "view", None)
        now = time.time()
        reqs = []
        for rid, st in list(self._states.items()):
            if st.finished:
                continue
            prio, work = view(rid) if view is not None else (None, None)
            reqs.append({"rid": rid, "phase": phase(rid) if phase is not None else "run", "prio": prio, "work": work,
                         "blocks": int(st.current_decode_block),
                         "in_block": int(getattr(st, "partial_block_forwards", 0) or 0),
                         "tokens": len(st.input_ids) + len(st.output_ids), "age": round(now - st.created_time, 4)})
        free = None
        if hasattr(sch, "_free_pages"):
            with contextlib.suppress(Exception):
                free = int(sch._free_pages()[0])
        return {"t": now, "bf": int(self.server_args.max_forward_batch or self.server_args.max_num_seqs),
                "r": int(self.server_args.max_num_seqs), "page": int(getattr(sch, "page_size", 0) or 0),
                "free_pages": free, "requests": reqs, "migrated_out": self.metrics.migrated_out,
                "migrated_in": self.metrics.migrated_in}

    async def abort(self, rid: str, reason: str = "aborted") -> None:
        if self._engine_thread is not None and not self._on_engine_thread():
            # The engine loop owns the scheduler and the executor: the abort runs there, between plans,
            # and survives the caller's cancellation.
            future = asyncio.run_coroutine_threadsafe(self._abort_on_engine(rid, reason), self._engine_loop)
            try:
                await asyncio.shield(asyncio.wrap_future(future))
            except asyncio.CancelledError:
                future.add_done_callback(lambda f: f.cancelled() or (f.exception() and logger.error(
                    "request cleanup after abort failed", exc_info=f.exception())))
                raise
            return
        # Tell the scheduler on the spot, before yielding: one plan call is
        # enough to schedule a request that is already going away.
        self.scheduler.abort(rid)
        # The rest has to survive the caller. A disconnecting request aborts
        # itself from inside its own cancelled task, and releasing waits on the
        # executor lock behind an in-flight forward. `Lock.acquire` is a
        # checkpoint, so a re-delivered cancel would abandon the release and
        # leave the request holding its runner slot for the life of the server.
        task = asyncio.ensure_future(self._abort(rid, reason))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._report_abort_failure)
            raise

    async def _abort_on_engine(self, rid: str, reason: str) -> None:
        self._take_arrivals()                           # a request still in the hand-over queue is aborted as well
        self.scheduler.abort(rid)
        await self._abort(rid, reason)

    async def _abort(self, rid: str, reason: str) -> None:
        state = self._states.get(rid)
        if state is not None and not state.finished:
            self._retire(state, self.output_processor.make_abort_output(state, reason), "aborted")
        await self._release_executor_requests([rid])

    @staticmethod
    def _report_abort_failure(task: asyncio.Task) -> None:
        """Nobody awaits a detached cleanup, so surface its failure here."""
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("request cleanup after abort failed", exc_info=error)

    def get_metrics_snapshot(self) -> dict[str, int | float]:
        snapshot = self.metrics.snapshot()
        stats = getattr(self.executor, "cuda_graph_stats", None)
        if stats is not None:
            snapshot.update({f"cuda_graph_{k}": v for k, v in stats().items()})
        runner_stats = getattr(self.executor, "runner_stats", None)
        if runner_stats is not None:
            snapshot.update(runner_stats())
        snapshot["policy_errors"] = self.policy_errors
        snapshot["timing_errors"] = self.timing_errors
        snapshot["dead"] = int(self.dead is not None)
        totals = getattr(self.scheduler, "prefix_totals", None)
        if totals is not None and getattr(self.scheduler, "prefix_mirror", None) is not None:
            snapshot.update({f"prefix_cache_{k}": v for k, v in totals.items()})
            snapshot["prefix_cache_mirror_pages"] = len(self.scheduler.prefix_mirror)
        return snapshot

    async def metrics_snapshot(self) -> dict[str, int | float]:
        """/metrics: the snapshot taken on the engine thread when there is one, between two plans. The scheduler's
        prefix-cache state and the runner's device counters belong to that thread: read from the HTTP thread, a dict
        could change size while it was read, and a device counter synchronized the GPU there."""
        loop = self._engine_loop
        if self._engine_thread is not None and self.dead is None and loop is not None and not loop.is_closed():
            async def take():
                return self.get_metrics_snapshot()

            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(take(), loop))
        return self.get_metrics_snapshot()

    async def _collect_one(self, state: RequestState) -> GenerateReqOutput:
        output = None
        async for chunk in self.generate_request(
            GenerateReqInput(
                input_ids=state.input_ids,
                sampling_params=state.sampling_params,
                rid=state.rid,
                stream=False,
            )
        ):
            if output is None:
                output = chunk
            else:
                output.text += chunk.text
                output.token_ids.extend(chunk.token_ids)
                output.finish_reason = chunk.finish_reason
                output.error = chunk.error
        assert output is not None
        return output

    async def _run_loop(self) -> None:
        if getattr(self.scheduler, "uses_execution_plans", False):
            await self._run_execution_plan_loop()
            return
        await self._run_fifo_loop()

    async def _run_fifo_loop(self) -> None:
        while not self._closed:
            batch = self.scheduler.next_batch()
            if batch is None:
                self._new_request_event.clear()
                await self._new_request_event.wait()
                continue

            states = [self._states[rid] for rid in batch.request_ids if rid in self._states]
            if not states:
                continue
            for state in states:
                state.mark_scheduled()
            self.metrics.record_scheduled(len(states))
            try:
                results = await self._execute(self.executor.execute_batch, states)
            except Exception as exc:  # noqa: BLE001
                logger.exception("online generation batch failed")
                for state in states:
                    state.mark_execution_done()
                    self.scheduler.finish(state.rid)
                    self._retire(state, self.output_processor.make_error_output(state, str(exc)), "failed")
                continue

            for state in states:
                state.mark_execution_done()
            states_by_id = {state.rid: state for state in states}
            for result in results:
                state = states_by_id.get(result.rid)
                if state is None:
                    continue
                if self._states.get(state.rid) is not state or state.finished:
                    continue
                output = self.output_processor.make_output(state, result.token_ids, result.finish_reason)
                self.scheduler.finish(state.rid)
                self._retire(state, output, "finished")

    async def _run_execution_plan_loop(self) -> None:
        while not self._closed:
            # between two plans: the loop's callbacks (wake-ups, aborts, moves of requests between servers) run here
            await asyncio.sleep(0)
            if self._engine_thread is not None:
                self._take_arrivals()
            if not self._states:
                self._new_request_event.clear()
                if self._arrivals:                      # handed over after the take above
                    continue
                _flush_plan_timing()                    # an idle server's records reach the file
                await self._new_request_event.wait()
                continue

            rows: list[str] = []                        # the plan's rows, once they are known
            try:
                await self._run_plan(rows)
                self._note_view()                       # a data-parallel front's snapshot (sched_view)
                self._wake_plan_waiters()
            except Exception as exc:  # noqa: BLE001
                # A plan that fails fails its rows' requests (every resident one when it failed before its rows were
                # known, e.g. in the scheduler or a host-tier copy), and the engine goes on with the next plan
                logger.exception("a plan failed; its requests fail and the engine goes on")
                await self._fail_states([self._states[rid] for rid in (rows or list(self._states)) if rid in self._states],
                                        f"engine failure: {exc}")
                # rows that finished in the plan before it failed: the failure may have come before their finish
                # reached the scheduler and the runner
                await self._forget([rid for rid in rows if rid not in self._states])

    def _wake_plan_waiters(self) -> None:
        """A plan ended: the coroutines waiting for a plan boundary go on before the next plan starts (they run at the
        loop's ``sleep(0)``)."""
        waiters, self._plan_waiters = self._plan_waiters, []
        for fut in waiters:
            if not fut.done():
                fut.set_result(None)

    async def _forget(self, request_ids: list[str]) -> None:
        """Make sure the scheduler and the runner hold nothing more of these requests (no-ops where they do not)."""
        for rid in request_ids:
            try:
                self.scheduler.abort(rid)
            except Exception:  # noqa: BLE001
                logger.exception("the scheduler could not forget request %s", rid)
        try:
            await self._release_executor_requests(request_ids)
        except Exception:  # noqa: BLE001
            logger.exception("the runner could not release requests %s", request_ids)

    async def _run_plan(self, rows: list[str]) -> None:
        """One plan: the scheduler's next one, its dropped requests, its host-tier copies and its forward ops. Fills
        ``rows`` with the plan's request ids before its forwards run."""
        t_plan = time.perf_counter()
        plan = self.scheduler.next_plan()
        self._plan_ms = (time.perf_counter() - t_plan) * 1000.0
        # The scheduler drops a request without a word when the KV pool
        # runs out (see PagedSchedulerAdapter.take_dropped). Fail those
        # before running this plan: it may already reuse their slots.
        await self._fail_dropped()
        cache_ops = list(plan.cache)
        if cache_ops and not await self._execute_cache_ops(cache_ops):
            await self._fail_all_active(
                "paged scheduler emitted cache operations, which are not "
                "supported by the Python execution plane yet"
            )
            return

        # An idle scheduler still returns one forward op, with no requests.
        forward_ops = [op for op in plan.forward if list(op.request_ids)]
        if not forward_ops:
            self._new_request_event.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._new_request_event.wait(), timeout=0.001)
            return

        rows.extend(str(rid) for op in forward_ops for rid in op.request_ids)
        for op in forward_ops:
            await self._execute_forward_op(op)

    async def _execute_cache_ops(self, cache_ops) -> bool:
        """The host tier of the KV cache (--kv-host-pages): write device pages back
        to host pages (a retraction, or the prefix cache's spill) and report each write-back done, then load host
        pages into device pages before this plan's forwards read them. On a GPU the copies are only issued here,
        in this order on one stream, and the forwards wait for them on the device, so a write-back is reported done
        when it is issued: whatever later reuses its pages runs behind it. Returns False for operations this
        execution plane cannot run (no host tier in the runner, or the storage tier's prefetch and backup)."""
        if not getattr(self.executor, "supports_kv_host_tier", False):
            return False
        kinds = {type(op).__name__ for op in cache_ops}
        if not kinds <= {"WriteBackOp", "LoadBackOp"}:
            return False
        done = []
        if self._kv_host_counts is None:
            self._kv_host_counts = {"wb_pages": 0, "lb_pages": 0, "retracts": 0, "ms": 0.0}
        counts = self._kv_host_counts
        t0 = time.perf_counter()
        for op in cache_ops:
            if type(op).__name__ == "WriteBackOp":
                src = _flat(op.src_pages)
                await self._execute(self.executor.copy_kv_pages, src, _flat(op.dst_pages), True)
                done.extend(int(i) for i in op.op_ids)
                counts["wb_pages"] += len(src)
                counts["retracts"] += _retractions(op)
        if done:
            self.scheduler.cache_ops_done(done)
        for op in cache_ops:
            if type(op).__name__ == "LoadBackOp":
                src = _flat(op.src_pages)
                await self._execute(self.executor.copy_kv_pages, src, _flat(op.dst_pages), False)
                counts["lb_pages"] += len(src)
        counts["ms"] += (time.perf_counter() - t0) * 1000.0
        # the copies run on the device behind the host: their device time arrives
        # as they finish
        take = getattr(self.executor, "kv_host_copy_ms", None)
        if take is not None:
            gpu_ms, running = await self._execute(take)
            counts["gpu_ms"] = counts.get("gpu_ms", 0.0) + float(gpu_ms)
            counts["running"] = int(running)
        return True

    async def _execute_forward_op(self, op) -> None:
        states_by_id = {
            rid: self._states[rid]
            for rid in list(op.request_ids)
            if rid in self._states
        }
        if not states_by_id:
            return

        first_scheduled = [
            state for state in states_by_id.values() if state.scheduled_time is None
        ]
        # --enable-prefix-cache: the prompt tokens the cache served each request, known at its first plan
        cached = self.scheduler.cached_tokens if getattr(self.scheduler, "prefix_mirror", None) is not None else None
        for state in states_by_id.values():
            state.mark_scheduled()
            if cached is not None and state.cached_tokens is None and state.rid in cached:
                state.cached_tokens = cached[state.rid]
        if first_scheduled:
            self.metrics.record_scheduled(len(first_scheduled))

        profiler = get_plan_profiler()          # FLUX_TORCH_PROFILE: kernels of a window of plans
        if profiler is not None:
            profiler.before_plan(len(self._states), op, self.executor)
        t_exec = time.perf_counter()
        m_cpu0 = time.thread_time() if _ovh.ENABLED else 0.0      # FLUX_OVERHEAD_TIMING (metrics/overhead.py)
        # Without the engine thread, the deferred policy updates run on the main thread while the
        # worker thread waits on the device (the runner calls ``plan_wait_hook`` after each launch, so that the two
        # threads do not take turns at the GIL while the worker launches); their priorities go out with the next plan.
        # A plan that never waits (no decode rows) drains after it.
        runner = getattr(getattr(self.executor, "base_executor", self.executor), "runner", None)
        if runner is not None and getattr(self.server_args, "decode_plan_forwards_busy", 0):
            # --decode-plan-forwards-busy: the requests outside this plan (paused residents, waiting arrivals)
            runner.plan_queue = max(0, len(self._states) - len(states_by_id))
        if runner is not None and getattr(self.server_args, "decode_plan_forwards_queued", 0):
            # --decode-plan-forwards-queued: the live requests beyond the resident places, which wait for one
            runner.plan_waiting = max(0, len(self._states) - int(self.server_args.max_num_seqs))
        if self._on_engine_thread() and runner is not None:
            # The engine thread itself waits on the device; meanwhile it takes the arrivals and drains the
            # policy's deferred updates (inline: the runner calls the hook after each launch)
            if getattr(self.scheduler, "defer_policy", False):
                self.scheduler.overlap_policy = True
                self._drain_pending = True
            runner.plan_wait_hook = self._plan_wait_work
        elif getattr(self.scheduler, "defer_policy", False) and getattr(self.executor, "offload_execution", False) \
                and runner is not None:
            self.scheduler.overlap_policy = True
            self._drain_pending = True
            loop = asyncio.get_running_loop()
            runner.plan_wait_hook = lambda: loop.call_soon_threadsafe(self._drain_policy_updates)
        try:
            results = await self._execute(
                self.executor.execute_forward_plan, op, states_by_id
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("online paged forward op failed")
            await self._fail_states(states_by_id.values(), str(exc))
            return
        if _ovh.ENABLED:
            t_ret = time.perf_counter()
            ovh_parts = {"m_cpu": round((time.thread_time() - m_cpu0) * 1000.0, 3),
                         "e_call": round((t_ret - t_exec) * 1000.0, 3)}
            if profiler is not None and profiler.active:
                ovh_parts["prof"] = 1                   # a plan inside the torch.profiler window
        if profiler is not None:
            profiler.after_plan(len(self._states), op, self.executor)
        if runner is not None:
            runner.plan_wait_hook = None
        if self._drain_pending:                         # deferred policy updates: the plan never waited on the device
            self._drain_policy_updates()

        token_results: dict[str, list[int]] = {}
        reserve_tokens: dict[str, int] = {}
        block_stats: dict[str, tuple | list] = {}
        block_progress: dict[str, int] = {}
        # --block-boundary-rows: every unfinished row's forwards into the block the plan left it in (0: at a boundary)
        keep_rows = bool(getattr(self.scheduler, "block_boundary_rows", False))
        block_open: dict[str, int] = {}
        mask_vectors: dict[str, object] = {}
        finished_ids: list[str] = []
        failed_rows: list[tuple[RequestState, str]] = []

        stats_now = time.time() if self.request_stats is not None else None
        for result in results:
            state = self._states.get(result.rid)
            if state is None or state.finished:
                continue
            if result.error is not None:                # the runner ended this row alone and released its slot
                failed_rows.append((state, result.error))
                continue
            if result.mask_vector is not None:
                mask_vectors[result.rid] = result.mask_vector

            if result.finished:
                state.mark_execution_done()
            output = self.output_processor.make_output(
                state, result.token_ids, result.finish_reason if result.finished else None)
            if result.decode_blocks is not None:      # fixed-length plan: any number of finished blocks
                for _ in range(result.decode_blocks):
                    state.mark_decode_block_done()
                if result.blocks_stats:
                    block_stats[result.rid] = list(result.blocks_stats)
                if result.blocks_stats is not None and not result.finished:
                    block_progress[result.rid] = result.block_forwards
                if keep_rows and not result.finished:
                    # a block whose first forward also committed the block before it (--decode-fuse-commit) is at a
                    # block boundary until it takes a forward of its own
                    block_open[result.rid] = result.block_forwards - result.block_fused_start
            elif result.decode_block_completed:
                state.mark_decode_block_done()
                if result.block_stats is not None:
                    block_stats[result.rid] = result.block_stats
            if self.request_stats is not None:
                if result.decode_blocks is not None and result.blocks_stats:
                    self.request_stats.on_blocks(result.rid, [st[0] for st in result.blocks_stats], stats_now)
                elif result.decode_blocks is None and result.decode_block_completed and result.block_stats is not None:
                    self.request_stats.on_blocks(result.rid, [result.block_stats[0]], stats_now)
            # the scheduler counts what the KV holds (a Gemma canvas's pads too: kv_token_ids), the client the output
            kv_tokens = result.kv_token_ids if result.kv_token_ids is not None else result.token_ids
            if kv_tokens:
                token_results[result.rid] = kv_tokens

            if result.finished:
                finished_ids.append(result.rid)             # the scheduler and the runner hear of it with the plan
                self._retire(state, output, "finished", now=stats_now)
            else:
                if result.reserve_tokens > 0 or result.update_reserve:
                    reserve_tokens[result.rid] = result.reserve_tokens
                if output.token_ids:                   # every chunk with tokens reaches the client
                    self._emit(state, output)

        t_post = time.perf_counter()
        self.scheduler.advance_forward(
            token_results=token_results,
            reserve_tokens=reserve_tokens,
            finished_ids=finished_ids,
            **({"block_stats": block_stats} if block_stats else {}),
            **({"block_progress": block_progress} if block_progress else {}),
            **({"mask_vectors": mask_vectors} if mask_vectors else {}),
            **({"block_open": block_open} if block_open else {}),
        )
        if _ovh.ENABLED:
            t_adv = time.perf_counter()
            ovh_parts["e_results"] = round((t_post - t_ret) * 1000.0, 3)
            ovh_parts["e_adv"] = round((t_adv - t_post) * 1000.0, 3)
        await self._release_executor_requests(finished_ids)
        for state, error in failed_rows:                # the op's other rows went on
            logger.error("request %s failed in the runner: %s", state.rid, error)
            await self._fail_states([state], error)
        if _ovh.ENABLED:
            ovh_parts["e_release"] = round((time.perf_counter() - t_adv) * 1000.0, 3)
        if _PLAN_TIMING is not None:                    # FLUX_PLAN_TIMING=<path>: per forward op, where the time goes
            self._write_plan_timing(self._plan_record(op, results, block_stats, first_scheduled, cached, t_exec,
                                                      t_post, ovh_parts if _ovh.ENABLED else None))

    def _plan_record(self, op, results, block_stats, first_scheduled, cached, t_exec: float, t_post: float,
                     ovh_parts: dict | None) -> dict:
        """One forward op's FLUX_PLAN_TIMING record; it takes the host tier's and the preemptions' counts since the last
        record."""
        kv_host, self._kv_host_counts = self._kv_host_counts, None
        preempted, preempted_steps = self._preempted, self._preempted_steps
        self._preempted = self._preempted_steps = 0
        return {
            "t": t_exec, "rows": len(op.request_ids), "prefill": int(op.num_extends()),
            "plan_ms": round(self._plan_ms, 3),
            "exec_ms": round((t_post - t_exec) * 1000.0, 3),
            "post_ms": round((time.perf_counter() - t_post) * 1000.0, 3),
            # forwards of the op; "work" = row-forwards (fixed-length plans report them per row)
            "steps": max((r.forwards for r in results), default=0) or max(
                (st[0] for st in block_stats.values() if isinstance(st, tuple)), default=0),
            "work": sum(r.forwards for r in results),
            "blocks": sum(r.decode_blocks or 0 for r in results),
            # --decode-fuse-commit: blocks whose commit ran in the forward of the next block's first step, and next-block
            # steps dropped (the commit's forward edited the block, or the request ended with it)
            **({"fused": sum(r.fused_blocks for r in results), "fused_dropped": sum(r.fused_dropped for r in results)}
               if any(r.fused_blocks or r.fused_dropped for r in results) else {}),
            # prefill rows: [tokens computed, tokens before them (cached or earlier chunks)]
            **({"prefill_rows": [[int(n), int(p)] for n, p in zip(
                list(op.input_lengths)[: int(op.num_extends())], op.extend_prefix_lens)]}
               if int(op.num_extends()) else {}),
            # requests in their first plan, with the prompt tokens the prefix cache served them
            **({"first_cached": [[s.rid, s.cached_tokens] for s in first_scheduled]}
               if first_scheduled and cached is not None else {}),
            # the host tier since the last record: pages written back and loaded back, retractions, copy ms
            **({"kv_host": kv_host} if kv_host is not None else {}),
            # --preempt-recompute since the last record: requests preempted and requeued, and the denoising steps
            # of their open canvases (kept, or discarded with --preempt-discard-canvas)
            **({"preempted": preempted, "preempted_steps": preempted_steps} if preempted else {}),
            # the native scheduler's device pages after this plan, free and held by the residents (to compare the
            # admission's bound against what the residents use)
            **(dict(zip(("kv_free", "kv_active"), self.scheduler.kv_pages())) if hasattr(self.scheduler, "kv_pages")
               else {}),
            # --kv-admission predictive: the adapter's admission state (waiting, residents, bound)
            **({"admission": self.scheduler.admission_record()}
               if getattr(self.scheduler, "admission", None) is not None else {}),
            # --kv-admission memory: held new requests, residents, retracted ones, the free pages it counted, and
            # the counts since the start
            **({"memory_adm": self.scheduler.memory_record()}
               if getattr(self.scheduler, "memory_admission", False) else {}),
            # FLUX_OVERHEAD_TIMING (metrics/overhead.py): where the plan's host and device time went
            **({"parts": {**ovh_parts, **_ovh.WORKER.take(), **_ovh.ADAPTER.take(), **_ovh.SUBMIT.take()}}
               if ovh_parts is not None else {}),
        }

    def _drain_deferred_now(self) -> None:
        drain = getattr(self.scheduler, "drain_deferred", None)
        if drain is None:
            return
        try:
            drain()
        except Exception:  # noqa: BLE001
            self.policy_errors += 1
            logger.exception("deferred policy updates failed")

    def _write_plan_timing(self, record: dict) -> None:
        """One FLUX_PLAN_TIMING record, flushed at most once a second. A record that cannot be written is counted
        (timing_errors in /metrics) and logged at most once a minute; the requests go on."""
        try:
            _PLAN_TIMING.write(json.dumps(record) + "\n")
            now = time.monotonic()
            if now - _PLAN_TIMING_FLUSHED[0] >= 1.0:
                _PLAN_TIMING.flush()
                _PLAN_TIMING_FLUSHED[0] = now
        except OSError:
            self.timing_errors += 1
            if time.monotonic() - self._timing_error_logged >= 60.0:
                self._timing_error_logged = time.monotonic()
                logger.exception("FLUX_PLAN_TIMING: %d record(s) could not be written", self.timing_errors)

    def _drain_policy_updates(self) -> None:
        """The deferred policy updates: the scheduler's queued ones; an error is logged and the run
        goes on with the priorities it has (the updates are estimates, not state the plans need)."""
        if not self._drain_pending:
            return
        self._drain_pending = False
        try:
            with _ovh.Clock(_ovh.ADAPTER, "a_deferred"):
                self.scheduler.drain_deferred()
        except Exception:  # noqa: BLE001
            self.policy_errors += 1
            logger.exception("deferred policy updates failed")

    def _recompute_preemption(self) -> bool:
        return (bool(getattr(self.server_args, "preempt_recompute", False))
                and hasattr(self.scheduler, "requeue")
                and bool(getattr(self.executor, "supports_recompute_preemption", False)))

    async def _fail_dropped(self) -> None:
        take_dropped = getattr(self.scheduler, "take_dropped", None)
        if take_dropped is None:
            return
        dropped = [self._states[rid] for rid in take_dropped() if rid in self._states]
        if dropped and self._recompute_preemption():
            # --preempt-recompute: the native scheduler dropped these when its pool ran
            # out; the runner gives back their slots and keeps their open canvases, and they come back through
            # the adapter with their prompt and committed tokens as one prefill.
            preempt = [st for st in dropped if not st.finished]
            if preempt:
                steps = await self._execute(self.executor.preempt_requests, [st.rid for st in preempt])
                for st in preempt:
                    self.scheduler.requeue(st)
                self._preempted += len(preempt)
                self._preempted_steps += int(steps or 0)
                logger.info("KV pool full: %d request(s) preempted for recompute", len(preempt))
            dropped = [st for st in dropped if st.finished]
        if dropped:
            logger.warning("KV cache exhausted: the scheduler dropped %d request(s)", len(dropped))
            await self._fail_states(dropped, self._drop_reason())

    def _drop_reason(self) -> str:
        """What a request the scheduler dropped is told. The scheduler drops a request when its device pool is full and
        it cannot keep the request (no host tier, a full host tier, or nothing the retraction would free), and does
        not say which; the message names what makes room."""
        host = int(getattr(self.server_args, "kv_host_pages", 0) or 0)
        tier = f"the host tier (--kv-host-pages {host})" if host > 0 else "no host tier"
        return (f"KV cache exhausted: the scheduler dropped this request; its device pool was full and it could not "
                f"keep the request ({tier}). A larger pool or host tier, fewer residents (--max-num-seqs) or shorter "
                "outputs (max_tokens) make room.")

    async def _fail_states(self, states, error: str) -> None:
        """Fail requests the engine holds: each gets the error, leaves the scheduler (an abort that raises is logged,
        and the rest still fail) and gives back its runner state."""
        failed_ids = []
        for state in list(states):
            if state.finished:
                continue
            state.mark_execution_done()
            try:
                self.scheduler.abort(state.rid)
            except Exception:  # noqa: BLE001
                logger.exception("the scheduler could not abort failed request %s", state.rid)
            self._retire(state, self.output_processor.make_error_output(state, error), "failed")
            failed_ids.append(state.rid)
        try:
            await self._release_executor_requests(failed_ids)
        except Exception:  # noqa: BLE001
            logger.exception("the runner could not release failed requests %s", failed_ids)

    async def _release_executor_requests(self, request_ids) -> None:
        release = getattr(self.executor, "release_requests", None)
        if release is not None and request_ids:
            await self._execute(release, request_ids)

    async def _fail_all_active(self, error: str) -> None:
        await self._fail_states(list(self._states.values()), error)
