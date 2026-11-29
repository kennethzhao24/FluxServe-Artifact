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
    Base executor.
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from fluxserve.backend.engine.request import RequestState


@dataclass
class ExecutionResult:
    rid: str
    token_ids: list[int]
    text: str
    finish_reason: str = "length"


@dataclass
class ForwardStepResult:
    rid: str
    token_ids: list[int]
    # Unused by the engine, which detokenizes each request's whole output incrementally (a character whose
    # bytes span two plans would not survive decoding each plan's tokens on their own)
    text: str = ""
    finished: bool = False
    finish_reason: str | None = None
    reserve_tokens: int = 0
    decode_block_completed: bool = False
    # (steps, features) of the finished decode block when the runner collects them (request policy)
    block_stats: tuple | None = None
    # Fixed-length plans (runners/llada/plan_decode.py): a row may finish several blocks in one plan, or none.
    decode_blocks: int | None = None        # blocks finished in this plan (None: decode_block_completed says)
    blocks_stats: list | None = None        # (steps, features) of each of them, in order
    update_reserve: bool = False            # send reserve_tokens to the scheduler even when it is 0
    forwards: int = 0                       # forwards this row ran in the plan
    block_forwards: int = 0                 # forwards already spent in the block the row was paused in
    # the request's mask vector from the first denoising step of its first block, once (runners with
    # mask_vector_layer; numpy float32 [hidden])
    mask_vector: object | None = None
    # the tokens this plan wrote into the request's KV, when they differ from token_ids (Diffusion-Gemma's
    # committed canvases with their pads; --gemma-paged-kv): the scheduler counts these, the client gets token_ids
    kv_token_ids: list[int] | None = None
    # Set when this row failed inside the runner (a block that cannot finish, a count the device disagrees
    # with): the engine fails only this request with this message, and the runner has already released the
    # row's slot; token_ids are not sent
    error: str | None = None
    # --decode-fuse-commit (runners/llada/plan_decode.py, runners/diffusion_gemma/plan.py): the blocks of this row
    # whose commit ran in the forward of the next block's first step; the next block's first steps that were
    # dropped (an editing decoder changed the block in that forward); 1 when the block the plan left the row in
    # began with such a step, a forward that cost the row's path nothing (--block-boundary-rows does not count it)
    fused_blocks: int = 0
    fused_dropped: int = 0
    block_fused_start: int = 0


class GenerationExecutor(Protocol):
    async def execute_batch(self, requests: list[RequestState]) -> list[ExecutionResult]:
        ...


class PlanExecutor(Protocol):
    async def execute_forward_plan(
        self, op, states_by_id: dict[str, RequestState]
    ) -> list[ForwardStepResult]:
        ...


class BlockDiffusionExecutor:
    def __init__(self, runner, tokenizer):
        self.runner = runner
        self.tokenizer = tokenizer

    async def startup(self) -> dict[str, int | float]:
        prepare = getattr(self.runner, "prepare_online_cuda_graphs", None)
        return prepare() if prepare is not None else {}

    async def shutdown(self) -> None:
        shutdown = getattr(self.runner, "shutdown_cuda_graphs", None)
        if shutdown is not None:
            shutdown()

    def cuda_graph_stats(self) -> dict[str, int | float]:
        stats = getattr(self.runner, "cuda_graph_stats", None)
        return stats() if stats is not None else {}

    def runner_stats(self) -> dict[str, int | float]:
        # generated_tokens / num_forwards is the tokens-per-forward of a
        # diffusion decode, which is what a throughput comparison between two
        # diffusion models actually turns on.
        stats = {"num_forwards": int(getattr(self.runner, "num_forwards", 0))}
        overflow = getattr(self.runner, "fused_overflow", None)
        if overflow is not None:            # --decode-fused-step: 0 means every decision is the reference's
            stats["fused_exact_overflow"] = int(overflow.item())
        head = getattr(self.runner, "head_positions", None)
        if head is not None:                # --decode-head-masked: the share of the positions the head computed
            stats["head_masked_positions"], stats["head_forward_positions"] = int(head[0]), int(head[1])
        # Runners whose steps commit a variable number of tokens add their own
        # per-request accounting.
        decode_stats = getattr(self.runner, "decode_stats", None)
        if decode_stats is not None:
            stats.update(decode_stats())
        return stats

    async def execute_batch(self, requests: list[RequestState]) -> list[ExecutionResult]:
        if not requests:
            return []
        device = getattr(self.runner, "device", "cuda")
        mask_id = self.runner.decoder.mask_id
        prompt_ids = [req.input_ids + req.output_ids for req in requests]
        max_prompt = max(len(ids) for ids in prompt_ids)
        prompt = torch.full(
            (len(requests), max_prompt),
            mask_id,
            dtype=torch.long,
            device=device,
        )
        for i, ids in enumerate(prompt_ids):
            prompt[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        original_gen_length = self.runner.runner_config.gen_length
        original_early_stop = self.runner.early_stop
        self.runner.runner_config.gen_length = max(req.max_new_tokens for req in requests)
        if not getattr(self.runner, "supports_request_sampling", False) and any(
            req.ignore_eos for req in requests
        ):
            self.runner.early_stop = False
        try:
            if getattr(self.runner, "requires_prompt_lengths", False):
                extra = {}
                if getattr(self.runner, "supports_request_sampling", False):
                    extra = {
                        "sampling_params": [
                            {**req.sampling_params, "ignore_eos": req.ignore_eos}
                            for req in requests
                        ],
                        "generation_lengths": [req.max_new_tokens for req in requests],
                    }
                output = self.runner.generate(
                    prompt, prompt_lengths=[len(ids) for ids in prompt_ids], **extra
                )
            else:
                output = self.runner.generate(prompt)
        finally:
            self.runner.runner_config.gen_length = original_gen_length
            self.runner.early_stop = original_early_stop

        results = []
        eos_ids = tuple(
            getattr(self.runner.decoder, "eos_ids", (self.runner.decoder.eos_id,))
        )
        eos_id_set = set(eos_ids)
        mask_id = self.runner.decoder.mask_id
        # A runner given the prompt lengths returns each row's output after the padded prompt; LLaDA's block diffusion
        # (no prompt lengths) decodes each row from its own prompt's end
        aligned = bool(getattr(self.runner, "requires_prompt_lengths", False))
        for i, req in enumerate(requests):
            row = output[i].detach().cpu().tolist()
            start = max_prompt if aligned else len(prompt_ids[i])
            generated = row[start : start + req.max_new_tokens]
            first_eos = next(
                (index for index, token in enumerate(generated) if token in eos_id_set),
                None,
            )
            if not req.ignore_eos and first_eos is not None:
                generated = generated[:first_eos]
                finish_reason = "stop"
            else:
                finish_reason = "length"
            if req.ignore_eos:
                generated = [tok for tok in generated if tok != mask_id]
            else:
                generated = [
                    tok for tok in generated if tok != mask_id and tok not in eos_id_set
                ]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            results.append(
                ExecutionResult(
                    rid=req.rid,
                    token_ids=generated,
                    text=text,
                    finish_reason=finish_reason,
                )
            )
        return results

    async def execute_forward_plan(
        self, op, states_by_id: dict[str, RequestState]
    ) -> list[ForwardStepResult]:
        if hasattr(self.runner, "execute_paged_forward_plan"):
            return await self.runner.execute_paged_forward_plan(
                op,
                states_by_id,
                self.tokenizer,
            )
        raise RuntimeError(
            "paged scheduler_policy requires a runner with paged KV execution."
        )

    async def release_requests(self, request_ids) -> None:
        release = getattr(self.runner, "release_paged_requests", None)
        if release is not None:
            release(request_ids)

    @property
    def supports_recompute_preemption(self) -> bool:
        return hasattr(self.runner, "preempt_paged_requests")

    async def preempt_requests(self, request_ids) -> None:
        """Recompute preemption: the runner gives back the requests' slots and keeps
        what their restart needs (``runner.preempt_paged_requests``)."""
        preempt = getattr(self.runner, "preempt_paged_requests", None)
        if preempt is None:
            raise RuntimeError("the runner cannot preempt a request and keep its state (--preempt-recompute)")
        return preempt(list(request_ids))

    @property
    def supports_migration(self) -> bool:
        return hasattr(self.runner, "export_paged_request") and hasattr(self.runner, "preempt_paged_requests")

    async def export_request_state(self, request_id) -> dict:
        """Cross-GPU preemption: the request's token state in the runner (``runner.export_paged_request``)."""
        export = getattr(self.runner, "export_paged_request", None)
        if export is None:
            raise RuntimeError("the runner cannot hand a request's token state to another GPU")
        return export(str(request_id))

    async def import_request_state(self, request_id, state: dict) -> None:
        """Cross-GPU preemption: a request's token state from another GPU's runner (``runner.import_paged_request``)."""
        take = getattr(self.runner, "import_paged_request", None)
        if take is None:
            raise RuntimeError("the runner cannot take a request's token state from another GPU")
        take(str(request_id), state)


    @property
    def supports_kv_host_tier(self) -> bool:
        return hasattr(self.runner, "copy_kv_pages")

    async def copy_kv_pages(self, src_pages, dst_pages, to_host: bool) -> None:
        """The host tier's copies of KV pages (``runner.copy_kv_pages``)."""
        copy = getattr(self.runner, "copy_kv_pages", None)
        if copy is None:
            raise RuntimeError("the runner has no host tier for its KV pages (--kv-host-pages)")
        copy(list(src_pages), list(dst_pages), to_host=bool(to_host))

    def kv_host_copy_ms(self) -> tuple[float, int]:
        """Device milliseconds of the host tier's copies finished since the last call, and the copies running."""
        take = getattr(self.runner, "kv_host_copy_ms", None)
        return take() if take is not None else (0.0, 0)
