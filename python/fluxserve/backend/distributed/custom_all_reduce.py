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
    The tensor-parallel group's all-reduce over NVLink (``--tp-allreduce``).

NCCL's all-reduce is the default. ``flashinfer`` runs messages up to ``--tp-allreduce-max-mb`` through FlashInfer's
TensorRT-LLM IPC all-reduce (``flashinfer.comm.allreduce_fusion`` with the ``kAllReduce`` pattern on a
``TRTLLMAllReduceFusionWorkspace``: one-shot Lamport for small messages, two-shot reduce-scatter + all-gather above,
chosen by its heuristic), and larger ones through NCCL, as vLLM and SGLang dispatch between their custom all-reduce
and NCCL by message size. ``symm`` runs them through PyTorch's symmetric memory (one-shot, the input copied into the
symmetric buffer first, as vLLM's SymmMemCommunicator does). Both are captured into CUDA graphs: their buffers are
allocated once, at start-up, and every rank of the group creates them at the same point (a collective rendezvous).

The result is a new tensor (out of place); every caller of ``tensor_model_parallel_all_reduce`` uses the returned
tensor. The sums are those of NCCL's up to the order of the BF16 additions (TRT-LLM's kernel accumulates in the
input's dtype unless ``fp32_acc``; NCCL's ring order differs), so outputs are not bitwise those of NCCL.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

BACKENDS = ("nccl", "flashinfer", "symm")


class FlashInferAllReduce:
    """FlashInfer's TRT-LLM IPC all-reduce for messages up to ``max_bytes``."""

    name = "flashinfer"

    def __init__(self, group, rank: int, world: int, max_bytes: int, dtype: torch.dtype, hidden: int,
                 oneshot: Optional[bool] = None):
        from flashinfer.comm import AllReduceFusionPattern, allreduce_fusion, create_allreduce_fusion_workspace

        self._fusion = allreduce_fusion
        self._pattern = AllReduceFusionPattern.kAllReduce
        self.dtype, self.hidden, self.oneshot = dtype, int(hidden), oneshot
        elem = torch.empty(0, dtype=dtype).element_size()
        self.max_tokens = max(1, int(max_bytes) // (elem * self.hidden))
        self.max_elems = self.max_tokens * self.hidden
        self.workspace = create_allreduce_fusion_workspace(backend="trtllm", world_size=world, rank=rank,
                                                           max_token_num=self.max_tokens, hidden_dim=self.hidden,
                                                           dtype=dtype, group=group)

    def fits(self, t: torch.Tensor) -> bool:
        return t.dtype == self.dtype and t.is_cuda and t.dim() >= 1 and t.numel() <= self.max_elems \
            and t.shape[-1] % 8 == 0 and t.numel() > 0

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        x = t.contiguous().view(-1, t.shape[-1])
        out = torch.empty_like(x)
        self._fusion(input=x, workspace=self.workspace, pattern=self._pattern, launch_with_pdl=True, output=out,
                     use_oneshot=self.oneshot)
        return out.view(t.shape)


class SymmMemAllReduce:
    """PyTorch symmetric memory's one-shot all-reduce for messages up to ``max_bytes``."""

    name = "symm"

    def __init__(self, group, rank: int, world: int, max_bytes: int, dtype: torch.dtype, hidden: int,
                 oneshot: Optional[bool] = None):
        import torch.distributed._symmetric_memory as symm_mem

        del rank, world, hidden
        self.dtype = dtype
        elem = torch.empty(0, dtype=dtype).element_size()
        self.max_elems = int(max_bytes) // elem
        self.group_name = group.group_name
        self.buffer = symm_mem.empty(self.max_elems, dtype=dtype, device=torch.device("cuda", torch.cuda.current_device()))
        symm_mem.rendezvous(self.buffer, group=self.group_name)
        self.oneshot = True if oneshot is None else bool(oneshot)

    def fits(self, t: torch.Tensor) -> bool:
        return t.dtype == self.dtype and t.is_cuda and 0 < t.numel() <= self.max_elems

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        view = self.buffer[: t.numel()].view(t.shape)
        view.copy_(t)
        if self.oneshot:
            return torch.ops.symm_mem.one_shot_all_reduce(view, "sum", self.group_name)
        torch.ops.symm_mem.two_shot_all_reduce_(view, "sum", self.group_name)
        return view.clone()


def make_all_reduce(backend: str, group, rank: int, world: int, max_bytes: int, dtype: torch.dtype, hidden: int,
                    oneshot: Optional[bool] = None):
    """The custom all-reduce of ``backend`` for the group, or None for NCCL. A backend that cannot be set up on this
    machine raises: a server asked for it should not fall back silently."""
    if backend not in BACKENDS:
        raise ValueError(f"--tp-allreduce takes one of {BACKENDS}, got {backend!r}")
    if backend == "nccl" or world <= 1:
        return None
    cls = FlashInferAllReduce if backend == "flashinfer" else SymmMemAllReduce
    comm = cls(group, rank, world, max_bytes, dtype, hidden, oneshot=oneshot)
    dist.barrier(group=group)
    logger.info("--tp-allreduce %s: messages up to %.1f MiB on %d ranks (larger ones on NCCL)", backend,
                max_bytes / 2**20, world)
    return comm
