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
    Distributed executor.

Rank 0 runs the engine and broadcasts every plan; the other ranks run the same plan on their shard of the model.
With plans of T forwards (``--decode-plan-forwards``) a block can be paused between plans, and the plan loop keeps
the paused block on the device per KV slot, recognising its owner by the request object (``plan_decode.PlanState``).
So the other ranks keep one ``RequestState`` per request for as long as it is resident, updated in place from each
plan's payload (``_WorkerStates``), as vLLM's workers keep ``CachedRequestState`` per request and update it from the
scheduler's output (``vllm/v1/worker/gpu_model_runner.py``, ``_update_states``); the payload carries the forwards a
paused block has had. The KV cache's host tier copies pages on every rank (each rank holds its heads of a page), so
rank 0 broadcasts each copy before it issues its own, as a plan is broadcast.

The commands go over a CPU (gloo) group, as vLLM's scheduler output goes to its workers over a shared-memory message
queue on the host (``vllm/distributed/device_communicators/shm_broadcast.py``): a broadcast over NCCL would be queued
on rank 0's CUDA stream behind the forward in flight, so the other ranks would receive the next plan only when rank
0's GPU had finished the previous one, and could not launch ahead. A request known to the other ranks is sent as a
delta (vLLM's ``CachedRequestData`` against ``NewRequestData``): its new output tokens and its counters, without its
prompt or its text. ``FLUX_PLAN_BCAST=nccl`` sends full payloads over the default group, as before.
"""


from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch.distributed as dist

from fluxserve.backend.distributed.launch import DistributedContext
from fluxserve.backend.engine.executor import ExecutionResult, GenerationExecutor
from fluxserve.backend.engine.request import RequestState

logger = logging.getLogger(__name__)

_CMD_GENERATE = "generate"
_CMD_FORWARD_PLAN = "forward_plan"
_CMD_RELEASE_REQUESTS = "release_requests"
_CMD_COPY_KV = "copy_kv_pages"
_CMD_STARTUP = "startup"
_CMD_SHUTDOWN = "shutdown"


@dataclass
class ForwardPlanPayload:
    request_ids: list[str]
    input_ids: list[int]
    input_lengths: list[int]
    extend_prefix_lens: list[int]
    occupied_pages: list[list[int]]
    num_extends_value: int

    def num_extends(self) -> int:
        return self.num_extends_value


class DistributedGenerationExecutor:
    offload_execution = True

    def __init__(self, base_executor: GenerationExecutor, context: DistributedContext):
        self.base_executor = base_executor
        self.context = context
        # every rank constructs the executor at the same point: the CPU group is made collectively here
        self.delta = os.environ.get("FLUX_PLAN_BCAST", "gloo") != "nccl"
        _set_command_group(dist.new_group(backend="gloo")
                           if context.is_distributed and self.delta else None)
        self._sent: dict[str, tuple[int, int, int]] = {}    # rank 0: rid -> (prompt tokens, output tokens, last token)

    async def startup(self) -> dict[str, int | float]:
        if self.context.is_distributed:
            _broadcast_command({"kind": _CMD_STARTUP})
        startup = getattr(self.base_executor, "startup", None)
        return await startup() if startup is not None else {}

    def cuda_graph_stats(self) -> dict[str, int | float]:
        stats = getattr(self.base_executor, "cuda_graph_stats", None)
        return stats() if stats is not None else {}

    def runner_stats(self) -> dict[str, int | float]:
        stats = getattr(self.base_executor, "runner_stats", None)
        return stats() if stats is not None else {}

    async def execute_batch(self, requests: list[RequestState]) -> list[ExecutionResult]:
        if not self.context.is_distributed:
            return await self.base_executor.execute_batch(requests)
        if not self.context.is_rank0:
            raise RuntimeError("execute_batch must only be called on rank 0.")
        _broadcast_command(_make_generate_command(requests))
        return await self.base_executor.execute_batch(requests)

    async def execute_forward_plan(self, op, states_by_id):
        if self.context.is_distributed:
            if not self.context.is_rank0:
                raise RuntimeError("execute_forward_plan must only be called on rank 0.")
            command = _make_forward_plan_command(op, states_by_id, self._sent if self.delta else None)
            # The plan's length may follow the engine's counts (--decode-plan-forwards-busy, -queued), which only
            # rank 0 has: they go with the plan, so that every rank runs the same number of forwards
            counts = _plan_counts(getattr(self.base_executor, "runner", None))
            if counts:
                command["plan_counts"] = counts
            _broadcast_command(command)
        return await self.base_executor.execute_forward_plan(op, states_by_id)

    async def release_requests(self, request_ids) -> None:
        request_ids = list(request_ids)
        if not request_ids:
            return
        if self.context.is_distributed:
            if not self.context.is_rank0:
                raise RuntimeError("release_requests must only be called on rank 0.")
            _broadcast_command({"kind": _CMD_RELEASE_REQUESTS, "request_ids": request_ids})
            for rid in request_ids:
                self._sent.pop(str(rid), None)
        release = getattr(self.base_executor, "release_requests", None)
        if release is not None:
            await release(request_ids)

    @property
    def supports_recompute_preemption(self) -> bool:
        """Recompute preemption on one rank: with TP every rank's runner would have to
        give back the slot as releases are broadcast."""
        return (bool(getattr(self.base_executor, "supports_recompute_preemption", False))
                and not self.context.is_distributed)

    async def preempt_requests(self, request_ids) -> None:
        if self.context.is_distributed:
            raise RuntimeError("recompute preemption (--preempt-recompute) runs with one rank only")
        return await self.base_executor.preempt_requests(request_ids)

    @property
    def supports_migration(self) -> bool:
        """Cross-GPU preemption moves a request between servers of one rank each (data parallelism)."""
        return not self.context.is_distributed and bool(getattr(self.base_executor, "supports_migration", False))

    async def export_request_state(self, request_id) -> dict:
        if self.context.is_distributed:
            raise RuntimeError("cross-GPU preemption runs with one rank a server")
        return await self.base_executor.export_request_state(request_id)

    async def import_request_state(self, request_id, state: dict) -> None:
        if self.context.is_distributed:
            raise RuntimeError("cross-GPU preemption runs with one rank a server")
        return await self.base_executor.import_request_state(request_id, state)

    @property
    def supports_kv_host_tier(self) -> bool:
        """The host tier's copies; with TP every rank copies its heads of the pages."""
        return bool(getattr(self.base_executor, "supports_kv_host_tier", False))

    async def copy_kv_pages(self, src_pages, dst_pages, to_host: bool) -> None:
        if self.context.is_distributed:
            if not self.context.is_rank0:
                raise RuntimeError("copy_kv_pages must only be called on rank 0.")
            _broadcast_command({"kind": _CMD_COPY_KV, "src": [int(p) for p in src_pages],
                                "dst": [int(p) for p in dst_pages], "to_host": bool(to_host)})
        await self.base_executor.copy_kv_pages(src_pages, dst_pages, to_host)

    def kv_host_copy_ms(self) -> tuple[float, int]:
        """Device milliseconds of the host tier's copies finished since the last call, and the copies running."""
        take = getattr(self.base_executor, "kv_host_copy_ms", None)
        return take() if take is not None else (0.0, 0)

    async def run_worker_loop(self) -> None:
        if not self.context.is_distributed:
            return
        if self.context.is_rank0:
            raise RuntimeError("run_worker_loop must only be called on nonzero ranks.")

        states = _WorkerStates()
        while True:
            command = _receive_command()
            kind = command.get("kind")
            if kind == _CMD_SHUTDOWN:
                shutdown = getattr(self.base_executor, "shutdown", None)
                if shutdown is not None:
                    await shutdown()
                logger.info("distributed worker rank=%s received shutdown", self.context.rank)
                return
            if kind == _CMD_STARTUP:
                startup = getattr(self.base_executor, "startup", None)
                if startup is not None:
                    await startup()
                continue
            if kind == _CMD_FORWARD_PLAN:
                op = _forward_plan_from_payload(command["plan"])
                plan_states = [states.update(item) for item in command["requests"]]
                _set_plan_counts(getattr(self.base_executor, "runner", None), command.get("plan_counts"))
                await self.base_executor.execute_forward_plan(
                    op, {state.rid: state for state in plan_states}
                )
                continue
            if kind == _CMD_RELEASE_REQUESTS:
                states.drop(command["request_ids"])
                release = getattr(self.base_executor, "release_requests", None)
                if release is not None:
                    await release(command["request_ids"])
                continue
            if kind == _CMD_COPY_KV:
                await self.base_executor.copy_kv_pages(command["src"], command["dst"], command["to_host"])
                continue
            if kind != _CMD_GENERATE:
                raise RuntimeError(f"Unknown distributed executor command: {kind!r}")
            requests = [_state_from_payload(item) for item in command["requests"]]
            await self.base_executor.execute_batch(requests)

    async def shutdown_workers(self) -> None:
        if self.context.is_distributed and self.context.is_rank0 and dist.is_initialized():
            _broadcast_command({"kind": _CMD_SHUTDOWN})
        shutdown = getattr(self.base_executor, "shutdown", None)
        if shutdown is not None:
            await shutdown()


_COMMAND_GROUP: Optional[dist.ProcessGroup] = None


def _set_command_group(group) -> None:
    global _COMMAND_GROUP
    _COMMAND_GROUP = group


def _broadcast_command(command: dict[str, Any]) -> None:
    payload = [command]
    dist.broadcast_object_list(payload, src=0, group=_COMMAND_GROUP)


def _receive_command() -> dict[str, Any]:
    payload: list[Any] = [None]
    dist.broadcast_object_list(payload, src=0, group=_COMMAND_GROUP)
    command = payload[0]
    if not isinstance(command, dict):
        raise RuntimeError(f"Invalid distributed executor command payload: {command!r}")
    return command


_PLAN_COUNTS = ("plan_queue", "plan_waiting")


def _plan_counts(runner) -> dict[str, int]:
    """Rank 0's counts that choose a plan's length (the engine sets them on its runner before each plan)."""
    counts = {}
    for name in _PLAN_COUNTS:
        value = getattr(runner, name, None) if runner is not None else None
        if value is not None:
            counts[name] = int(value)
    return counts


def _set_plan_counts(runner, counts) -> None:
    """Another rank takes rank 0's counts for the plan it is about to run; a count rank 0 did not send is unknown
    here too, as on rank 0."""
    if runner is None:
        return
    counts = counts or {}
    for name in _PLAN_COUNTS:
        value = counts.get(name)
        setattr(runner, name, None if value is None else int(value))


def _make_generate_command(requests: list[RequestState]) -> dict[str, Any]:
    return {
        "kind": _CMD_GENERATE,
        "requests": [_state_to_payload(req) for req in requests],
    }


def _make_forward_plan_command(op, states_by_id, sent: Optional[dict] = None) -> dict[str, Any]:
    """``sent`` (rank 0's record of what the other ranks hold, updated here): requests they hold go as deltas."""
    request_ids = [str(rid) for rid in op.request_ids]
    payload = _state_to_payload if sent is None else (lambda req: _state_to_delta(req, sent))
    return {
        "kind": _CMD_FORWARD_PLAN,
        "plan": {
            "request_ids": request_ids,
            "input_ids": [int(x) for x in op.input_ids],
            "input_lengths": [int(x) for x in op.input_lengths],
            "extend_prefix_lens": [int(x) for x in op.extend_prefix_lens],
            "occupied_pages": [[int(x) for x in pages] for pages in op.occupied_pages],
            "num_extends": int(op.num_extends()),
        },
        # a row whose request left the engine after the plan was made (an abort between the plan and its forward) has
        # no state: every rank's runner skips it, as rank 0's does
        "requests": [payload(states_by_id[rid]) for rid in request_ids if rid in states_by_id],
    }


def _forward_plan_from_payload(payload: dict[str, Any]) -> ForwardPlanPayload:
    request_ids = [str(x) for x in payload["request_ids"]]
    occupied_pages = [[int(x) for x in pages] for pages in payload["occupied_pages"]]
    input_lengths = [int(x) for x in payload["input_lengths"]]
    num_extends = int(payload["num_extends"])
    if len(occupied_pages) != len(request_ids) or len(input_lengths) != len(request_ids):
        raise ValueError("Forward plan row metadata must match request_ids length.")
    if num_extends < 0 or num_extends > len(request_ids):
        raise ValueError("Forward plan num_extends is out of range.")
    return ForwardPlanPayload(
        request_ids=request_ids,
        input_ids=[int(x) for x in payload["input_ids"]],
        input_lengths=input_lengths,
        extend_prefix_lens=[int(x) for x in payload["extend_prefix_lens"]],
        occupied_pages=occupied_pages,
        num_extends_value=num_extends,
    )


def _state_to_payload(req: RequestState) -> dict[str, Any]:
    return {
        "rid": req.rid,
        "input_ids": list(req.input_ids),
        "max_new_tokens": req.max_new_tokens,
        "ignore_eos": req.ignore_eos,
        "prompt_text": req.prompt_text,
        "sampling_params": dict(req.sampling_params),
        "output_ids": list(req.output_ids),
        "decoded_text": req.decoded_text,
        "plan_prefill_done": req.plan_prefill_done,
        "current_decode_block": req.current_decode_block,
        "partial_block_forwards": int(getattr(req, "partial_block_forwards", 0) or 0),
        "partial_block_fused": int(getattr(req, "partial_block_fused", 0) or 0),
        "block_steps": list(req.block_steps) if getattr(req, "block_steps", None) else None,
    }


def _state_to_delta(req: RequestState, sent: dict) -> dict[str, Any]:
    """A request the other ranks hold with the same prompt and the first ``n`` output tokens (the last of them
    unchanged): only what changed since; otherwise the full payload. ``sent`` is updated."""
    rid = str(req.rid)
    n_in, n_out = len(req.input_ids), len(req.output_ids)
    last = int(req.output_ids[-1]) if n_out else -1
    known = sent.get(rid)
    sent[rid] = (n_in, n_out, last)
    if (known is None or known[0] != n_in or known[1] > n_out
            or (known[1] and int(req.output_ids[known[1] - 1]) != known[2])):
        return _state_to_payload(req)
    return {
        "rid": rid,
        "delta": True,
        "out_from": known[1],
        "output_tail": [int(x) for x in req.output_ids[known[1]:]],
        "max_new_tokens": req.max_new_tokens,
        "ignore_eos": req.ignore_eos,
        "plan_prefill_done": req.plan_prefill_done,
        "current_decode_block": req.current_decode_block,
        "partial_block_forwards": int(getattr(req, "partial_block_forwards", 0) or 0),
        "partial_block_fused": int(getattr(req, "partial_block_fused", 0) or 0),
    }


def _state_from_payload(payload: dict[str, Any]) -> RequestState:
    state = RequestState(
        rid=str(payload["rid"]),
        input_ids=[int(x) for x in payload["input_ids"]],
        max_new_tokens=int(payload["max_new_tokens"]),
        ignore_eos=bool(payload["ignore_eos"]),
        prompt_text=str(payload.get("prompt_text", "")),
        sampling_params=dict(payload.get("sampling_params", {})),
        block_steps=[int(x) for x in payload["block_steps"]] if payload.get("block_steps") else None,
    )
    state.output_ids = [int(x) for x in payload.get("output_ids", [])]
    state.decoded_text = str(payload.get("decoded_text", ""))
    state.plan_prefill_done = bool(payload.get("plan_prefill_done", False))
    state.current_decode_block = int(payload.get("current_decode_block", 0))
    state.partial_block_forwards = int(payload.get("partial_block_forwards", 0))
    state.partial_block_fused = int(payload.get("partial_block_fused", 0))
    return state


class _WorkerStates:
    """The requests of a non-zero rank's forward plans, one ``RequestState`` per request id, kept until rank 0
    releases the request and updated in place from every plan's payload (see the module docstring)."""

    def __init__(self) -> None:
        self.by_rid: dict[str, RequestState] = {}

    def update(self, payload: dict[str, Any]) -> RequestState:
        if payload.get("delta"):
            state = self.by_rid.get(str(payload["rid"]))
            if state is None or len(state.output_ids) < int(payload["out_from"]):
                raise RuntimeError(f"plan delta for request {payload['rid']} that this rank does not hold")
            del state.output_ids[int(payload["out_from"]):]
            state.output_ids.extend(int(x) for x in payload["output_tail"])
            state.max_new_tokens, state.ignore_eos = int(payload["max_new_tokens"]), bool(payload["ignore_eos"])
            state.plan_prefill_done = bool(payload["plan_prefill_done"])
            state.current_decode_block = int(payload["current_decode_block"])
            state.partial_block_forwards = int(payload["partial_block_forwards"])
            state.partial_block_fused = int(payload["partial_block_fused"])
            return state
        fresh = _state_from_payload(payload)
        state = self.by_rid.get(fresh.rid)
        if state is None or list(state.input_ids) != list(fresh.input_ids):
            self.by_rid[fresh.rid] = fresh
            return fresh
        state.max_new_tokens, state.ignore_eos = fresh.max_new_tokens, fresh.ignore_eos
        state.prompt_text, state.sampling_params = fresh.prompt_text, fresh.sampling_params
        state.output_ids, state.decoded_text = fresh.output_ids, fresh.decoded_text
        state.plan_prefill_done = fresh.plan_prefill_done
        state.current_decode_block = fresh.current_decode_block
        state.partial_block_forwards = fresh.partial_block_forwards
        state.partial_block_fused = fresh.partial_block_fused
        return state

    def drop(self, request_ids) -> None:
        for rid in request_ids:
            self.by_rid.pop(str(rid), None)
