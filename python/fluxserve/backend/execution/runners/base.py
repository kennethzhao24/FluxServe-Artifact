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
    Shared runner setup and model forwarding.
"""

import logging
import time
from typing import Optional

import torch

from fluxserve.backend.configs.model_config import ModelConfig
from fluxserve.backend.distributed import (
    get_moe_expert_parallel_world_size,
    get_tp_group,
    set_custom_all_reduce,
)
from fluxserve.backend.execution.cuda_graph_runner import CudaGraphRunner
from fluxserve.backend.execution.decoders import load_decoder
from fluxserve.backend.execution.forward_batch_info import (
    ForwardBatch,
    RunnerConfig,
)
from fluxserve.backend.layers.dp_attention import (
    get_attention_tp_size,
)
from fluxserve.backend.managers.kvcache import KVCache
from fluxserve.backend.model_loader import get_model
from fluxserve.backend.utils.runtime_utils import (
    get_available_gpu_memory,
    require_nvidia_cuda,
)
from fluxserve.backend.utils.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _is_flex_block_mask(attention_mask) -> bool:
    return attention_mask is not None and attention_mask.__class__.__name__ == "BlockMask"


class BlockDiffusionRunner:
    """Shared model setup and model forwarding."""

    def __init__(
        self,
        model_config: ModelConfig,
        server_args: ServerArgs,
        runner_config: RunnerConfig | None = None,
        device: str | torch.device = "cuda",
    ):
        self.model_config = model_config
        self.server_args = server_args
        self.runner_config = runner_config or RunnerConfig()
        # Fused MoE tile tables (--moe-tuned-configs): process-wide, set before any forward.
        from fluxserve.backend.layers.moe.fused_moe_triton.fused_moe_triton_config import set_moe_tuned_configs

        set_moe_tuned_configs(bool(getattr(server_args, "moe_tuned_configs", False)))
        # NVFP4 experts through FlashInfer's b12x kernels (--moe-fp4): the experts are
        # quantized when the model is loaded (model_loader.get_model).
        from fluxserve.backend.layers.moe.fp4_b12x import resolve_moe_fp4_backend, set_moe_fp4, workspace_tokens

        # --decode-fuse-commit: an eager forward (Diffusion-Gemma's commit forwards) may hold --decode-fuse-rows rows
        # above --max-forward-batch
        from fluxserve.backend.execution.plan_loop import fused_forward_rows

        block = max(int(self.runner_config.block_length or 0), int(getattr(self.runner_config, "canvas_length", 0) or 0))
        fused = fused_forward_rows(server_args) * block
        moe_fp4 = getattr(server_args, "moe_fp4", None)
        backend = str(getattr(server_args, "moe_fp4_backend", "auto") or "auto")
        if backend == "auto":
            # b12x on SM120, the CUTLASS MoE elsewhere, by the current device (the server sets it to this rank's GPU
            # before it builds the runner); written back so that the start-up banner names the kernel
            backend = resolve_moe_fp4_backend(backend, moe_fp4, torch.cuda.get_device_capability()
                                              if torch.cuda.is_available() else (12, 0))
            server_args.moe_fp4_backend = backend
            if moe_fp4 is not None:
                logger.info("--moe-fp4-backend auto: the NVFP4 experts run on %s", backend)
        if getattr(server_args, "moe_autotune_cache", None) and backend != "cutlass" \
                and getattr(server_args, "moe_bf16_backend", "triton") != "cutlass":
            logger.warning("--moe-autotune-cache is not used: the experts run on %s, not the CUTLASS MoE", backend)
        set_moe_fp4(moe_fp4,
                    workspace_tokens(self.runner_config, max(fused, int(getattr(server_args, "max_scheduled_tokens", 0)
                                                                        or 0))),
                    backend=backend,
                    bf16_backend=getattr(server_args, "moe_bf16_backend", "triton"),
                    autotune_cache=getattr(server_args, "moe_autotune_cache", None))
        # --linear-fp8: the linear layers are quantized to E4M3 when the model is loaded (model_loader.get_model)
        from fluxserve.backend.layers.quantization.fp8_linear import set_linear_fp8

        set_linear_fp8(getattr(server_args, "linear_fp8", None),
                       str(getattr(server_args, "linear_fp8_backend", "scaled_mm") or "scaled_mm"),
                       str(getattr(server_args, "linear_fp8_layers", "all") or "all"))
        # --random-weights (the synthetic benchmark): the model is loaded with random values in the checkpoint's shapes
        from fluxserve.backend.model_loader.random_weights import set_random_weights

        set_random_weights(bool(getattr(server_args, "random_weights", False)),
                           getattr(server_args, "random_weights_manifest", None))
        # Fused layer kernels (--fused-ops): process-wide, before any forward.
        from fluxserve.backend.layers.fused_ops import set_fused_ops

        set_fused_ops(getattr(server_args, "fused_ops", None))
        from fluxserve.backend.layers.fused_ops import set_sc_topk

        set_sc_topk(getattr(server_args, "gemma_sc_topk", 0), getattr(server_args, "gemma_sc_tail", "none"))
        require_nvidia_cuda(device)
        self.device, self.gpu_id = self._normalize_device(device)

        self.block_length = self.runner_config.block_length
        self.prefilling_limit = self.runner_config.prefilling_limit
        self.prefill_lengths = list(self.runner_config.prefill_lengths)
        self.cache_lengths = list(self.runner_config.cache_lengths)
        self.max_length = max(self.runner_config.max_length, max(self.cache_lengths))
        self.decoding_lengths = list(self.runner_config.decoding_lengths)
        self.supported_batch_sizes = list(self.runner_config.supported_batch_sizes)
        self.enable_flashinfer_attention_graph = bool(
            self.runner_config.enable_cuda_graph
            and self.runner_config.attention_backend == "flashinfer"
            and self.runner_config.kv_cache_layout == "paged"
            and self.runner_config.flashinfer_cache_mode == "paged"
            and self.runner_config.flashinfer_prefill_mode == "paged"
            # one rank, or tensor parallelism with the experts split as the heads (TP = EP, any size)
            and get_attention_tp_size() == get_moe_expert_parallel_world_size()
        )
        self.enable_fa4_decode_graph = bool(
            self.runner_config.attention_backend == "fa4"
            and self.runner_config.enable_decode_cuda_graph
        )
        if (
            self.runner_config.attention_backend == "flashinfer"
            and self.runner_config.enable_cuda_graph
            and not self.enable_flashinfer_attention_graph
            and not self.enable_fa4_decode_graph
        ):
            logger.info(
                "Disabling CUDA graph because attention_backend='flashinfer' "
                "uses dynamic ragged decode metadata."
            )
            self.runner_config.enable_cuda_graph = False
        if (
            self.runner_config.kv_cache_layout == "paged"
            and self.runner_config.enable_cuda_graph
            and not self.enable_flashinfer_attention_graph
            and not self.enable_fa4_decode_graph
        ):
            logger.info(
                "Disabling CUDA graph because kv_cache_layout='paged' "
                "uses dynamic attention metadata for this backend."
            )
            self.runner_config.enable_cuda_graph = False
        self.enable_cuda_graph = bool(
            self.runner_config.enable_cuda_graph
            and not self.enable_flashinfer_attention_graph
            and not self.enable_fa4_decode_graph
        )
        self.enable_compile = self.runner_config.enable_compile
        self.use_cross_block = self.runner_config.use_cross_block
        self.early_stop = self.runner_config.early_stop
        self.num_forwards = 0

        self.init_model()
        self.init_decoder()
        self.tp_group = get_tp_group()
        set_custom_all_reduce(True)
        self._init_tp_all_reduce()

        self.warmup_run()
        self.init_device_graphs()

    def _init_tp_all_reduce(self) -> None:
        """--tp-allreduce: the tensor-parallel group's custom all-reduce, set up on every rank before the warm-up and the
        CUDA graphs (its buffers are captured into them)."""
        backend = str(getattr(self.server_args, "tp_allreduce", "nccl") or "nccl")
        if backend == "nccl" or get_attention_tp_size() <= 1:
            return
        from fluxserve.backend.distributed import init_tp_all_reduce

        config = getattr(self.model_config, "hf_config", self.model_config)     # the checkpoint's config
        config = getattr(config, "text_config", None) or config
        hidden = int(getattr(config, "hidden_size", 0) or 4096)
        max_mb = float(getattr(self.server_args, "tp_allreduce_max_mb", 64.0) or 64.0)
        init_tp_all_reduce(backend, int(max_mb * 2**20), torch.bfloat16, hidden)

    def _normalize_device(self, device: str | torch.device):
        device_str = str(device)
        if device_str.startswith("cuda:"):
            return "cuda", int(device_str.split(":", 1)[1])
        if device_str == "cuda":
            return "cuda", torch.cuda.current_device()
        if device_str.isdigit():
            return f"cuda:{device_str}", int(device_str)
        raise RuntimeError(
            f"FluxServe backend supports NVIDIA CUDA only, got device {device_str!r}."
        )

    def init_model(self):
        quant_config = getattr(self.model_config, "quant_config", None)
        # The positions a request can reach: its longest context plus one block, since a block (Diffusion-Gemma's
        # canvas, whose length init_decoder sets later) is written whole when the request ends inside it
        block = max(int(self.block_length), int(getattr(self.runner_config, "canvas_length", 0) or 0),
                    int(getattr(self.model_config, "canvas_length", 0) or 0))
        self.model = get_model(
            model_config=self.model_config,
            device=self.device,
            quant_config=quant_config,
            max_positions=int(self.max_length) + block,
        )

    def init_decoder(self):
        self.decoder = load_decoder(self.runner_config)

    def warmup_run(self):
        if not self.enable_cuda_graph:
            return
        x = torch.arange(
            self.block_length,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)
        self.forward_normal(x, use_cache=True)

    def init_device_graphs(self):
        self.graph_runner = None
        self.graph_mem_usage = 0
        if not self.enable_cuda_graph:
            return

        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)
        logger.info(
            "Capture %s graph begin. avail mem=%.2f GB",
            "cuda",
            before_mem,
        )
        self.graph_runner = CudaGraphRunner(self)

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        self.graph_mem_usage = before_mem - after_mem
        logger.info(
            "Capture %s graph end. Time elapsed: %.2f s. mem usage=%.2f GB. avail mem=%.2f GB.",
            "cuda",
            time.perf_counter() - tic,
            self.graph_mem_usage,
            after_mem,
        )

    def forward_normal(
        self,
        input_ids: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[torch.Tensor] = None,
        past_key_values=None,
        replace_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        backup_ca_comm = self.tp_group.ca_comm
        if (
            attention_mask is not None
            and not _is_flex_block_mask(attention_mask)
            and past_key_values is not None
        ):
            attention_mask_partial = torch.zeros(
                (
                    attention_mask.shape[0],
                    attention_mask.shape[1],
                    past_key_values.shape[4],
                ),
                dtype=torch.bool,
                device=attention_mask.device,
            )
            attention_mask_partial[:, :, : attention_mask.shape[2]] = attention_mask
            attention_mask = attention_mask_partial

        ret = self.model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            past_key_values=past_key_values,
            replace_position=replace_position,
            use_cache=use_cache,
            attention_mask=attention_mask,
            forward_batch=forward_batch,
        )
        self.tp_group.ca_comm = backup_ca_comm
        return ret

    def forward(
        self,
        input_ids: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[torch.Tensor] = None,
        past_key_values=None,
        replace_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = False,
        attention_mask: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        if attention_mask is not None and not _is_flex_block_mask(attention_mask):
            attention_mask = attention_mask.bool()
        if isinstance(past_key_values, KVCache):
            past_key_values = past_key_values._data

        is_decode_phase = (
            input_ids is not None and use_cache is True and past_key_values is not None
        )
        length = input_ids.shape[1]
        cache_length = past_key_values.shape[4] if past_key_values is not None else 0

        can_run_graph = bool(
            self.graph_runner
            and self.graph_runner.can_run(
                input_ids,
                position_ids,
                past_key_values,
                is_decode_phase,
                length,
                cache_length,
            )
        )
        if can_run_graph and self.enable_cuda_graph and forward_batch is None:
            logger.debug("run cuda graph")
            return self.graph_runner.replay(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                is_decode_phase=is_decode_phase,
                length=length,
                attention_mask=attention_mask,
                cache_length=cache_length,
            )

        logger.debug("run normal")
        return self.forward_normal(
            input_ids,
            position_ids,
            inputs_embeds,
            pp_proxy_tensors,
            past_key_values,
            replace_position,
            use_cache,
            attention_mask,
            forward_batch,
        )

    @torch.no_grad()
    def prefill(self, *args, **kwargs):
        raise NotImplementedError

    @torch.no_grad()
    def decode(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
