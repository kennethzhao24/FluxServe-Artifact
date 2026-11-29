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
    LLaDA FA4 block-diffusion runner.
"""

from __future__ import annotations

import logging
import os
import time

import torch
import torch.distributed as dist

from fluxserve.backend.distributed import get_tp_group
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.forward_batch_info import ForwardBatch, ForwardMode
from fluxserve.backend.execution.decoders.llada.fused_step import threshold_step_supported
from fluxserve.backend.execution.runners.llada.forced_plan import forced_advance, has_forced_rows
from fluxserve.backend.execution.plan_loop import block_completion, device_index
from fluxserve.backend.execution.runners.llada.paged import LLaDAPagedRunner
from fluxserve.backend.execution.runners.llada.plan_decode import (
    PlanTokenArray, fuse_settings, release_plan_slot, run_decode_plan, take_slot)
from fluxserve.backend.execution.runners.llada.utils import (
    gather_blocks,
    generated_eos_hit,
    mask_vectors,
    select_batch_sequences_by_mask_number,
)
from fluxserve.backend.layers.attention.fa4 import (
    fa4_supports_fp8,
    fa4_supports_sm120_paged_kv,
    validate_fa4_runtime,
)
from fluxserve.backend.layers.attention.fa4_sm100 import fa4_supports_sm100_fp8
from fluxserve.backend.layers.attention.fi8 import (
    configure_fi8,
    fi8_precompile,
    fi8_supported,
    fp8_table_entry,
    load_fi8,
    load_fp8_attention_table,
    resolve_fp8_attention,
)
from fluxserve.backend.layers.attention.metadata import (
    build_block_diffusion_paged_metadata,
)
from fluxserve.backend.layers.dp_attention import get_attention_tp_size
from fluxserve.backend.layers.moe import get_moe_a2a_backend
from fluxserve.backend.managers.kvcache import PagedKVCache
from fluxserve.backend.managers.kvcache.paged import kv_cache_torch_dtype
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator
from fluxserve.backend.metrics.decode_trace import get_decode_tracer
from fluxserve.backend.metrics import overhead as _ovh


_VOCAB_EXTRAS = ("_block_stats_n", "_block_stats", "_overflow")


def _take_vocab_extras(fused_step):
    """Splits --decode-fused-vocab's extras off a graph step: (step without them, (n_mask, stats, overflow) or None).
    The step's fifth element is the decoder's row state (LLaDA2.2) or only the extras (LLaDA2.1)."""
    if fused_step is None or len(fused_step) != 5 or "_block_stats" not in fused_step[4]:
        return fused_step, None
    rest = dict(fused_step[4])
    extras = tuple(rest.pop(name) for name in _VOCAB_EXTRAS)
    return tuple(fused_step[:4]) + ((rest,) if rest else ()), extras

logger = logging.getLogger(__name__)


class FA4DiffusionRunner(LLaDAPagedRunner):
    """LLaDA 2.x runner backed directly by standalone FlashAttention-4."""

    # Architecture keys this runner will serve. A subclass that implements a
    # different block contract on the same paging overrides it rather than
    # removing the check.
    supported_architecture_keys: tuple[str, ...] = ("llada2",)
    supported_architecture_label: str = "LLaDA 2.x"
    # The flags of --decode-fused-step and --decode-head-masked are LLaDAPagedRunner's; with the fused step this
    # runner's decode graphs return the logits in the head's dtype (``fused_decode_logits``).
    fused_vocab_step = False    # --decode-fused-vocab: the editing decoders' graph step from one read (joint_vocab.py)
    own_masked_head = False     # a subclass applies the masked head in its own plan (Nemotron) and checks its own needs
    # --decode-fuse-commit: why a subclass's plans cannot run a block's commit with the next block's first step (None:
    # they can)
    no_fused_commit: str | None = None
    mask_vector_layer = 0   # > 0: every decode forward leaves the rows' mask vectors of that layer in last_mask_vector
    last_mask_vector = None
    plan_editing_decoders = True    # --decode-plan-forwards with joint_threshold / levenshtein_joint (plan_decode.py)

    @classmethod
    def _validate_architecture(cls, model_config) -> None:
        architecture_names = " ".join(
            str(name).lower()
            for name in (getattr(model_config, "architectures", ()) or ())
        )
        model_type = str(getattr(model_config, "model_type", "")).lower()
        haystack = f"{architecture_names} {model_type}"
        if not any(key in haystack for key in cls.supported_architecture_keys):
            raise ValueError(
                f"{cls.__name__} currently supports "
                f"{cls.supported_architecture_label} only."
            )

    fp8_family = "llada"                # this runner's entry in the --fp8-attention-table

    def _configure_fp8_attention_kernel(self, server_args, config, page_size: int) -> None:
        """--fp8-attention-kernel fi8: every attention call on FlashInfer's SM120 FP8 FMHA,
        adapted, in place of FA4's E4M3 kernel (the same numerics); auto: per forward the faster of
        the two by --fp8-attention-table, by rows and keys (decode graphs: fixed per bucket at capture, the SplitKV
        graph by itself). fi8's variants are compiled here, before any decode graph is captured. Needs the E4M3 cache
        (``config``: the layers' attention config, None without it). auto without a table reads the one shipped for this
        GPU, and is FA4 in every call where fi8 does not run (SM100) or no table exists (``resolve_fp8_attention``); the
        choice is written back to ``server_args`` for the start-up banner."""
        kernel = str(getattr(server_args, "fp8_attention_kernel", "fa4") or "fa4")
        if kernel == "auto" and config is not None:
            table_path = str(getattr(server_args, "fp8_attention_table", "") or "")
            kernel, table_path, why = resolve_fp8_attention(
                kernel, table_path, capability=torch.cuda.get_device_capability(self.gpu_id),
                device_name="" if table_path else torch.cuda.get_device_name(self.gpu_id))
            logger.info("--fp8-attention-kernel auto: %s", why)
            server_args.fp8_attention_kernel, server_args.fp8_attention_table = kernel, table_path
        if kernel == "fa4":
            configure_fi8(False)
            return
        if kernel not in ("fi8", "auto"):
            raise ValueError(f"--fp8-attention-kernel: unknown {kernel!r} (fa4, fi8, auto)")
        if config is None:
            raise ValueError("--fp8-attention-kernel fi8 needs --kv-cache-dtype fp8_e4m3")
        if torch.cuda.get_device_capability(self.gpu_id) != (12, 0) or not fi8_supported():
            fi = load_fi8()
            raise RuntimeError(f"--fp8-attention-kernel fi8 runs on SM120; the loaded flux_kernel.attention.sm120_fp8 "
                               f"({os.path.dirname(fi.__file__)}) lacks a feature the engine calls")
        table = None
        if kernel == "auto":
            path = str(getattr(server_args, "fp8_attention_table", "") or "")
            if not path:
                raise ValueError("--fp8-attention-kernel auto needs --fp8-attention-table")
            tables = load_fp8_attention_table(path)
            key, table = fp8_table_entry(tables, self.fp8_family, page_size)
            if table is None:
                raise ValueError(f"--fp8-attention-table {path} has no {self.fp8_family!r} entry")
            # the table's rows are forwards of that many queries a row: the block, which an entry records (a page's
            # worth where it does not)
            block = int(self.block_length)
            want = [int(config.num_heads), int(config.num_kv_heads), int(config.head_dim), int(page_size), block]
            have = [int(x) for x in table["heads"]] + [int(table["page"]), int(table.get("block", table["page"]))]
            if have != want:
                raise ValueError(f"--fp8-attention-table {path}'s {key!r} was measured for {table['heads']} heads, "
                                 f"pages of {have[3]} and blocks of {have[4]}; this model has {want[:3]}, pages of "
                                 f"{page_size} and blocks of {block} (an entry {self.fp8_family}@{page_size} measured "
                                 f"at that page and block serves it)")
        started = time.time()
        variants = fi8_precompile(num_qo_heads=config.num_heads, num_kv_heads=config.num_kv_heads,
                                  head_dim=config.head_dim, page_size=page_size, device=self.device)
        configure_fi8(True, mode=kernel, table=table,
                      split_min=int(getattr(server_args, "fa4_split_kv_min_len", 0) or 0))
        logger.info("--fp8-attention-kernel %s: %d variants compiled in %.1f s (%d / %d heads x %d, pages of %d)",
                    kernel, variants, time.time() - started, config.num_heads, config.num_kv_heads, config.head_dim,
                    page_size)

    def __init__(self, *args, **kwargs):
        runner_config = kwargs.get("runner_config")
        if runner_config is None and len(args) >= 3:
            runner_config = args[2]
        device = kwargs.get("device", args[3] if len(args) >= 4 else "cuda")
        model_config = kwargs.get("model_config", args[0] if args else None)
        page_size = int(runner_config.page_size or runner_config.block_length) if runner_config is not None else 0
        server_args = kwargs.get("server_args", args[1] if len(args) > 1 else None)
        if runner_config is None or runner_config.attention_backend != "fa4":
            raise ValueError("FA4DiffusionRunner requires attention_backend='fa4'.")
        if runner_config.kv_cache_layout != "paged":
            raise ValueError("FA4DiffusionRunner requires kv_cache_layout='paged'.")
        if runner_config.enable_prefill_cuda_graph:
            raise ValueError("FA4 supports --use-decode-cuda-graph; prefill graph is unsupported")
        if runner_config.enable_decode_cuda_graph:
            if any(int(getattr(server_args, name, 1)) != 1 for name in ("dp_size", "pp_size")):
                raise ValueError("FA4 decode CUDA graph currently requires DP/PP=1")
            tp_size = int(getattr(server_args, "tp_size", 1))
            ep_size = int(getattr(server_args, "ep_size", 1))
            if tp_size < 1 or tp_size != ep_size:
                raise ValueError("FA4 decode CUDA graph requires TP=EP >= 1")
            if not get_moe_a2a_backend().is_none():
                raise ValueError("FA4 decode CUDA graph requires moe_a2a_backend='none'")
            if runner_config.decode_cuda_graph_mode != "padded":
                raise ValueError("FA4 decode CUDA graph requires --cuda-graph-decode-mode padded")
            if page_size != int(runner_config.block_length):
                raise ValueError("FA4 decode graph requires page_size == block_length")
            sizes = runner_config.cuda_graph_capture_batch_sizes or runner_config.supported_batch_sizes
            max_forward_batch = int(getattr(server_args, "max_forward_batch", 0) or server_args.max_num_seqs)
            if max(sizes) < max_forward_batch:
                raise ValueError("FA4 decode graph buckets must cover max_forward_batch")
        if page_size % 16 != 0:
            raise ValueError("FA4 page_size must be a multiple of 16.")
        self._validate_architecture(model_config)
        validate_fa4_runtime(device)
        super().__init__(*args, **kwargs)
        server_args = getattr(self, "server_args", server_args)
        self._init_paged_state(server_args)
        # --decode-fuse-commit (runners/llada/plan_decode.py): a block's commit runs in the forward of the next block's
        # first step, as a second row of the request's KV slot, its state in a lane after the slots
        self.fuse_max_rows, self.fuse_lanes = fuse_settings(server_args, runner_config)
        self.fuse_commit = self.fuse_lanes > 0
        if self.fuse_commit and self.no_fused_commit:
            raise ValueError(f"--decode-fuse-commit: {self.no_fused_commit}")
        # Per-block decode statistics for the request policy; off unless a policy needs them.
        self.block_stats = (
            BlockStatsAccumulator(int(server_args.max_num_seqs) + self.fuse_lanes, self.device)
            if getattr(server_args, "collect_block_stats", False) else None
        )
        # --fa4-sm120-paged-kv: on sm_120, FA4 reads the KV pages itself instead of a dense
        # copy of max_model_len tokens per row and layer. Set before any decode graph is captured.
        self.fa4_sm120_paged_kv = bool(getattr(server_args, "fa4_sm120_paged_kv", False)) and (
            torch.cuda.get_device_capability(self.gpu_id)[0] == 12
        )
        # --kv-cache-dtype fp8_e4m3: the paged KV cache in E4M3 (scale 1, saturated at 448) and
        # every attention call in FP8, through FA4's E4M3 kernel with FP8 paged KV (the FA4 vendored in
        # flux-kernel/python/flash_attn): FA4 then reads the pages itself, BF16 paged KV is not in that tree.
        # On SM100 (B200) the flash-attn-dllm fork's E4M3 forward reads the same cache (fa4_supports_sm100_fp8).
        # The KV host tier (--kv-host-pages) keeps E4M3 pages too and copies them as bytes (managers/kvcache/paged.py).
        # --fp8-attention-kernel chooses that cache's kernel from the layers' attention config (None without the cache).
        if self.kv_cache_dtype == torch.float8_e4m3fn:
            import flash_attn.cute

            major = torch.cuda.get_device_capability(self.gpu_id)[0]
            if not (fa4_supports_sm100_fp8() if major == 10 else major == 12 and fa4_supports_fp8()):
                raise RuntimeError(
                    "--kv-cache-dtype fp8_e4m3 runs FA4's E4M3 kernel on SM120 (flux-kernel's vendored FA4) or SM100 "
                    "(FLX-OSS's flash-attn-dllm fork); the loaded flash_attn.cute "
                    f"({os.path.dirname(flash_attn.cute.__file__)}) has none for compute capability {major}.x"
                )
            if str(getattr(server_args, "scheduler_policy", "paged")) != "paged":
                raise ValueError("--kv-cache-dtype fp8_e4m3 needs the paged scheduler (--scheduler-policy paged)")
            fp8_config = self._read_kv_pages_in_fa4("--kv-cache-dtype fp8_e4m3")[0].config
        else:
            fp8_config = None
            if self.fa4_sm120_paged_kv:
                if not fa4_supports_sm120_paged_kv():
                    import flash_attn.cute

                    raise RuntimeError(
                        "--fa4-sm120-paged-kv: the loaded flash_attn.cute "
                        f"({os.path.dirname(flash_attn.cute.__file__)}) has no paged KV on SM120; build it with "
                        "docker/fa4_paged_overlay.sh and put the output first on PYTHONPATH"
                    )
                self._read_kv_pages_in_fa4("--fa4-sm120-paged-kv")
        self._configure_fp8_attention_kernel(server_args, fp8_config, page_size)
        # One read of the logits per decode step (decoders/llada/fused_step.py). The decode
        # graphs then leave the logits in the head's dtype; FLUX_DECODE_LOGITS_FP32=1 keeps the fp32 copy
        # (a diagnostic: it separates the two effects).
        self.fused_decode = bool(getattr(server_args, "decode_fused_step", False))
        if self.fused_decode and not threshold_step_supported(self.decoder):
            raise ValueError("--decode-fused-step needs the threshold decoder at temperature 0 (--parallel-decoding threshold)")
        self.fused_decode_logits = self.fused_decode and not os.environ.get("FLUX_DECODE_LOGITS_FP32")
        if self.fused_decode:
            self.fused_overflow = torch.zeros((), dtype=torch.long, device=self.device)
        # The editing decoders' step (LLaDA2.1 joint threshold, LLaDA2.2 Levenshtein joint) from one read of the
        # logits inside the decode graph (decoders/llada/joint_vocab.py).
        self.fused_vocab_step = bool(getattr(server_args, "decode_fused_vocab", False))
        if self.fused_vocab_step:
            if not (getattr(self.decoder, "graph_fused_step", False) and hasattr(type(self.decoder), "fused_vocab")):
                raise ValueError("--decode-fused-vocab needs an editing decoder (joint_threshold, levenshtein_joint)")
            if not runner_config.enable_decode_cuda_graph:
                raise ValueError("--decode-fused-vocab needs --use-decode-cuda-graph")
            self.decoder.fused_vocab = True
            if self.fused_overflow is None:
                self.fused_overflow = torch.zeros((), dtype=torch.long, device=self.device)
        # The vocabulary head for the masked positions only: the decode graphs end at the
        # hidden states and the fused step applies the head to the rows it reads.
        # A subclass that applies the head in its own plan (Nemotron: ``own_masked_head``) checks its own
        # needs after this; LLaDA's masked head needs the fused step and the decode graphs.
        self.head_masked = bool(getattr(server_args, "decode_head_masked", False)) and not self.own_masked_head
        if self.head_masked and not (self.fused_decode and runner_config.enable_decode_cuda_graph):
            raise ValueError("--decode-head-masked needs --decode-fused-step and --use-decode-cuda-graph")
        if self.head_masked:
            self.head_positions = [0, 0]
            self.head_min_rows = int(os.environ.get("FLUX_HEAD_MIN_ROWS", self.head_min_rows))
        self.fa4_graph_runner = None
        if runner_config.enable_decode_cuda_graph:
            from fluxserve.backend.execution.fa4_cuda_graph_runner import (
                FA4CudaGraphRunner,
            )
            split_min = int(getattr(server_args, "fa4_split_kv_min_len", 0) or 0)   # --fa4-split-kv-min-len
            self.fa4_graph_runner = FA4CudaGraphRunner(
                runner_config.cuda_graph_capture_batch_sizes or runner_config.supported_batch_sizes,
                **({"split_kv_min_len": split_min} if split_min > 0 else {}),
            )

    def _read_kv_pages_in_fa4(self, option: str) -> list:
        """Every FA4 attention layer reads the KV pages through the page table itself (``sm120_page_table``) instead
        of a dense copy of each row's KV; the layers' adapters. ``option`` names the flag that needs it."""
        adapters = [
            module.attention_forward.fa4_paged
            for module in self.model.modules()
            if hasattr(getattr(module, "attention_forward", None), "fa4_paged")
        ]
        if not adapters:
            raise RuntimeError(f"{option}: no FA4 attention layer in the model")
        for adapter in adapters:
            adapter.sm120_page_table = True
        return adapters

    def _init_paged_state(self, server_args) -> None:
        """What the paged plan path reads whatever the attention backend: the KV slots, the KV cache's dtype
        (--kv-cache-dtype) and the request policy's mask-vector tap (the model keeps the residual stream after that
        layer, and a decode forward returns its mean over each row's mask positions; set before any decode graph is
        captured). A runner on another backend that skips this constructor (Nemotron's and I-DLM's FlashInfer
        runners) calls it after its own."""
        self._paged_request_slots: dict[str, int] = {}
        self.kv_cache_dtype = kv_cache_torch_dtype(server_args)
        self.mask_vector_layer = int(getattr(server_args, "mask_vector_layer", 0) or 0) or _ovh.forced_mask_vector_layer()
        if self.mask_vector_layer:
            self.model.model.tap_layer = self.mask_vector_layer

    def _use_unbounded_paged_prefill(self) -> bool:
        return True

    def _paged_slot(self, request_id: str, keep=()) -> int:
        # Without the host tier a slot is taken until its request finishes; with it, retracted requests may
        # hold slots that a plan's new requests need (plan_decode.take_slot).
        return take_slot(self, self._paged_request_slots, self.__dict__.setdefault("_paged_slot_used", {}),
                         request_id, int(self.server_args.max_num_seqs), keep)

    def _release_paged_slot(self, request_id: str) -> None:
        self.__dict__.setdefault("_paged_slot_used", {}).pop(request_id, None)
        release_plan_slot(self, self._paged_request_slots.pop(request_id, None))

    HOST_STAGING_BYTES = 128 * 1_310_720        # LLaDA's 128 FP8 pages of 64 tokens: about 168 MB

    def _ensure_host_tier(self) -> None:
        """With --kv-host-pages, the pinned host pages and the copies' staging buffer are allocated at the first plan
        rather than inside the first copy: the first retraction comes under load, and pinning a host tier of 20 GiB
        stalls the engine thread for seconds. The staging buffer holds HOST_STAGING_BYTES (128 of LLaDA's FP8 pages,
        64 of Nemotron's), within 8 to 128 pages."""
        num_host = int(getattr(self.server_args, "kv_host_pages", 0) or 0)
        cache = self.past_key_values
        if num_host <= 0 or getattr(cache, "_host_ready", False):
            return
        data = cache.data
        page_bytes = data.element_size() * data[:, :, 0].numel()
        cache.host_staging_pages = max(8, min(128, self.HOST_STAGING_BYTES // max(1, page_bytes)))
        cache.ensure_host_pages(num_host)
        cache.ensure_host_staging()
        cache._host_ready = True

    def copy_kv_pages(self, src_pages, dst_pages, *, to_host: bool) -> None:
        """The host tier's copies: ``to_host`` writes device pages back to host
        pages (a retraction, or the prefix cache's spill), otherwise host pages are loaded into device pages. On a
        GPU the copy is issued on a stream of its own and returns at once; the forwards issued later wait for it on
        the device."""
        num_host = int(getattr(self.server_args, "kv_host_pages", 0) or 0)
        if num_host <= 0:
            raise RuntimeError("the KV cache has no host tier (--kv-host-pages)")
        self.ensure_paged_kv_cache(num_device_pages=int(self.server_args.scheduler_num_device_pages))
        self.past_key_values.ensure_host_pages(num_host)
        if to_host:
            self.past_key_values.copy_pages_to_host(src_pages, dst_pages)
        else:
            self.past_key_values.copy_pages_to_device(src_pages, dst_pages)

    def kv_host_copy_ms(self) -> tuple[float, int]:
        """Device milliseconds of the host tier's copies finished since the last call, and the copies running."""
        cache = getattr(self, "past_key_values", None)
        if cache is None or not hasattr(cache, "host_copy_ms"):
            return 0.0, 0
        return cache.host_copy_ms()

    def _make_paged_batch(
        self,
        *,
        seq_ids: torch.Tensor,
        q_offsets: torch.Tensor,
        q_lens: torch.Tensor,
        max_input_len: int,
        is_prefill: bool,
        forward_batch: ForwardBatch | None = None,
        causal: bool = False,
    ) -> ForwardBatch:
        if not isinstance(self.past_key_values, PagedKVCache):
            raise RuntimeError("FA4 requires FluxServe PagedKVCache.")
        if forward_batch is None:
            forward_batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND if is_prefill else ForwardMode.DECODE
            )
        selected_page_table = self.past_key_values.page_table.index_select(
            0, seq_ids.to(device=self.past_key_values.device, dtype=torch.long)
        )
        forward_batch.paged_attention_metadata = build_block_diffusion_paged_metadata(
            phase="prefill" if is_prefill else "decode",
            q_offsets=q_offsets,
            q_lens=q_lens,
            page_table=selected_page_table,
            max_input_len=max_input_len,
            block_length=int(self.block_length),
            page_size=int(self.past_key_values.page_size),
            causal=causal,
        )
        return forward_batch

    def _prefill_batches(
        self,
        x,
        prefilling_lengths,
        non_mask_number,
        attention_mask,
        pos_ids,
        num_layers,
        mini_batch_size,
    ):
        del non_mask_number, attention_mask
        prefilling_flag = prefilling_lengths > 0
        while torch.any(prefilling_flag):
            seq_ids = select_batch_sequences_by_mask_number(
                x, prefilling_flag, self.decoder.mask_id, mini_batch_size
            )
            q_lens = prefilling_lengths[seq_ids].to(torch.long)
            max_q_len = int(torch.max(q_lens).item())
            prefilling_x = x.select_seqs(seq_ids)
            forward_batch = self._make_forward_batch(
                len(seq_ids) * max_q_len,
                is_prefill=True,
            )
            forward_batch = self._make_paged_batch(
                seq_ids=seq_ids,
                q_offsets=torch.zeros_like(q_lens),
                q_lens=q_lens,
                max_input_len=max_q_len,
                is_prefill=True,
                forward_batch=forward_batch,
            )
            self.model(
                prefilling_x[:, :max_q_len].contiguous(),
                use_cache=False,                        # the forward writes the paged KV; no layer's K/V returned
                attention_mask=None,
                position_ids=pos_ids[seq_ids, :max_q_len].contiguous(),
                past_key_values=[
                    self.past_key_values.layer_paged_kv(layer_id)
                    for layer_id in range(num_layers)
                ],
                forward_batch=forward_batch,
            )
            self.num_forwards += 1
            prefilling_flag[seq_ids] = False

    def _make_decode_forward_batch(
        self,
        seq_ids: torch.Tensor,
        decoding_start: torch.Tensor,
        slots: torch.Tensor | None = None,
    ) -> ForwardBatch:
        """The decode rows of ``seq_ids`` (each row's block from ``decoding_start``) over the KV pages of ``slots``
        (default: ``seq_ids``; ``_decode_selected_batch``)."""
        forward_batch = self._make_forward_batch(
            len(seq_ids) * self.block_length,
            is_prefill=False,
        )
        q_offsets = decoding_start[seq_ids].to(torch.long)
        q_lens = torch.full_like(q_offsets, int(self.block_length))
        return self._make_paged_batch(
            seq_ids=seq_ids if slots is None else slots,
            q_offsets=q_offsets,
            q_lens=q_lens,
            max_input_len=int(self.block_length),
            is_prefill=False,
            forward_batch=forward_batch,
        )

    def _decode_batches(
        self,
        x,
        decoding_start,
        total_length,
        pos_ids,
        num_layers,
        mini_batch_size,
        prompt_lengths=None,
    ):
        edit_budget, row_state = self._make_decode_loop_state(decoding_start.shape[0])
        decode_lengths = getattr(x, "decode_lengths", total_length)
        decoding_flag = (decoding_start + self.block_length) <= decode_lengths
        while torch.any(decoding_flag):
            seq_ids = self._select_decode_sequences(
                x, decoding_flag, self.decoder.mask_id, mini_batch_size
            )
            self._decode_selected_batch(
                x,
                seq_ids,
                decoding_start,
                total_length,
                pos_ids,
                num_layers,
                prompt_lengths=prompt_lengths,
                edit_budget=edit_budget,
                row_state=row_state,
            )
            decoding_flag = decoding_flag & (
                (decoding_start + self.block_length) <= decode_lengths
            )

    def _decode_selected_batch(
        self,
        x,
        seq_ids,
        decoding_start,
        total_length,
        pos_ids,
        num_layers,
        prompt_lengths=None,
        edit_budget=None,
        row_state=None,
        slots=None,
        pairs=None,
    ):
        """One decode forward over the rows ``seq_ids``. A row's state (its block start in ``decoding_start``, its
        prompt length, the edit budget, the decoder's row state, the block statistics) is indexed by ``seq_ids``; its
        tokens and KV pages by ``slots`` (default: ``seq_ids``), so two rows of one request (``plan_decode.py``: a
        block's commit next to the next block's first step) can share a KV slot while each keeps a state row of its
        own. Every decoder writes only inside a row's block, so the forward writes back only the blocks. ``pairs``:
        (commit rows, next-block rows), positions in the forward; a next-block row's step is written back only when
        its commit row finished the block (an editing decoder may change the block instead), else its block stays the
        masks it was."""
        tracer = get_decode_tracer()
        step_start = tracer.event() if tracer is not None else None
        token_slots = seq_ids if slots is None else slots
        decoding_x = x.select_seqs(token_slots)
        decoding_block = gather_blocks(
            decoding_x.data, decoding_start[seq_ids], self.block_length
        )
        decoding_pos_ids = (
            torch.arange(self.block_length, device=self.device, dtype=torch.long)
            .unsqueeze(0)
            .repeat(seq_ids.shape[0], 1)
        )
        decoding_pos_ids += decoding_start[seq_ids].unsqueeze(1)
        graph_runner = getattr(self, "fa4_graph_runner", None)
        fused_step = hidden = step_stats = None
        if graph_runner is not None:
            prompt_positions = allow_edit = None
            replay_kwargs = {}
            if getattr(self.decoder, "graph_fused_step", False):
                if prompt_lengths is None or edit_budget is None:
                    raise RuntimeError("Joint decode graph requires prompt_lengths and edit_budget")
                prompt_positions = decoding_pos_ids < prompt_lengths[seq_ids, None]
                allow_edit = edit_budget.allow_edit(seq_ids)
            if getattr(self.decoder, "graph_extra_state", False):
                if row_state is None:
                    raise RuntimeError("Levenshtein decode graph requires row state")
                replay_kwargs["extra_inputs"] = self.decoder.graph_inputs(
                    row_state, seq_ids, decoding_start[seq_ids], decoding_block,
                    self.block_length,
                )
            # --fa4-split-kv-min-len: the split variant of the bucket when the rows' KV covers reach the threshold
            # (total_length: the plan's longest cover, a host int, so the choice costs no device read)
            split_min = getattr(graph_runner, "split_kv_min_len", 0)
            if split_min and isinstance(total_length, int) and total_length >= split_min:
                replay_kwargs["long_kv"] = True
            replay = graph_runner.replay(
                self, decoding_block, decoding_pos_ids, token_slots, prompt_positions,
                allow_edit, **replay_kwargs,
            )
            if _ovh.ENABLED:                                # FLUX_OVERHEAD_TIMING: the replay ends here on the device
                self._ovh_mid = _ovh.GPU.mark()
            logits, fused_step = replay.logits, replay.step
            fused_step, step_stats = _take_vocab_extras(fused_step)
            if step_stats is not None:                      # --decode-fused-vocab
                self.fused_overflow += step_stats[2][:1].sum()
            hidden = getattr(replay, "hidden", None)        # with head_masked the graph returns no logits
            self.last_mask_vector = getattr(replay, "mask_vector", None)
            if hidden is not None and tracer is not None:   # the trace reads every position's logits
                logits, hidden = self.model._get_logits(hidden[: len(seq_ids)]), None
        else:
            forward_batch = (self._make_decode_forward_batch(seq_ids, decoding_start) if slots is None
                             else self._make_decode_forward_batch(seq_ids, decoding_start, slots=token_slots))
            output = self.model(
                decoding_block,
                use_cache=False,                        # the forward writes the paged KV; no layer's K/V returned
                position_ids=decoding_pos_ids,
                past_key_values=[
                    self.past_key_values.layer_paged_kv(layer_id)
                    for layer_id in range(num_layers)
                ],
                forward_batch=forward_batch,
            )
            logits = output.logits[: len(seq_ids)]
            if self.mask_vector_layer:
                self.last_mask_vector = mask_vectors(self.model.model.tap, decoding_block, self.decoder.mask_id)
        # The decoder's step inside the decode graph (joint_threshold, levenshtein_joint) leaves the graph's
        # logits readable: the trace and the block statistics read them as they read the eager logits.
        if tracer is not None and logits is not None:
            tracer.on_logits(seq_ids, decoding_block, logits, step_start,
                             self.decoder.mask_id, self.decoder.eos_ids)
        after = None
        forced_ps = getattr(self, "_plan_state", None)          # forced block plans (forced_plan.py)
        forced_done = False
        if self.fused_decode and fused_step is None and tracer is None:
            after = self._fused_threshold_step(seq_ids, decoding_block, logits, hidden, forced_ps, decoding_x,
                                               decoding_pos_ids)
            forced_done = True
        elif self.block_stats is not None:
            if step_stats is not None:                  # the graph's step read the vocabulary already
                with _ovh.Clock(_ovh.WORKER, "w_stats"):
                    self.block_stats.on_stats(seq_ids, step_stats[0], step_stats[1])
            elif logits is None:
                raise RuntimeError("block statistics need the logits; this decode graph does not return them")
            else:
                self.block_stats.on_logits(seq_ids, decoding_block, logits,
                                           self.decoder.mask_id, self.decoder.eos_ids)
        # ``after`` set: the fused threshold step above decided the block already
        if after is None and fused_step is not None:
            if has_forced_rows(forced_ps):
                raise RuntimeError("block_steps (forced block plans) need the threshold decoder's step, not a decode "
                                   "graph's fused step")
            updated, had_mask, changed, block_finished = fused_step[:4]
            extra = fused_step[4] if len(fused_step) == 5 else None
            # Every rank must take the same decode-loop branches after replay.
            # Synchronize both tokens and predicates before updating edit budgets
            # or choosing the next batch (which determines collective shapes).
            tp_group = get_tp_group()
            if tp_group.world_size > 1:
                src = dist.get_global_rank(tp_group.device_group, 0)
                dist.broadcast(updated, src=src, group=tp_group.device_group)
                predicates = torch.stack((had_mask, changed, block_finished))
                dist.broadcast(predicates, src=src, group=tp_group.device_group)
                had_mask, changed, block_finished = predicates.unbind(0)
                if extra is not None:
                    for value in extra.values():
                        dist.broadcast(value, src=src, group=tp_group.device_group)
            if extra is not None:
                self.decoder.commit_row_state(row_state, seq_ids, extra)
            decoding_x.data.scatter_(1, decoding_pos_ids, updated)
        elif after is None and callable(getattr(self.decoder, "batch_decode", None)):
            self.decoder.batch_decode(
                logits, decoding_start[seq_ids], decoding_x, self.block_length,
                **self._decoder_editing_kwargs(seq_ids, prompt_lengths, edit_budget, row_state),
            )
        elif after is None:
            # HierarchyDecoder exposes a single-request decode API. Keep its
            # B=1 semantics even when the model forward batches requests.
            for row, start in enumerate(decoding_start[seq_ids].tolist()):
                single = decoding_x.select_seqs(slice(row, row + 1))
                self.decoder.decode(
                    logits[row : row + 1], start, start + self.block_length, single
                )
                decoding_x[row : row + 1] = single.data

        if fused_step is None:
            after, had_mask, changed, block_finished = self._step_outcome(
                seq_ids, decoding_block, after, decoding_x, decoding_start, decoding_pos_ids, forced_ps, forced_done,
                tracer)
        else:                                           # the graph's step: its block after the step is ``updated``
            if tracer is not None:
                tracer.on_step_end(updated, self.decoder.mask_id)
            if self.block_stats is not None:
                with _ovh.Clock(_ovh.WORKER, "w_stats"):
                    self.block_stats.on_step_end(updated, self.decoder.mask_id)
        if edit_budget is not None:
            edit_budget.update(seq_ids, had_mask, changed, block_finished)
        forced_advance(forced_ps, seq_ids, block_finished)
        decoding_start[seq_ids] += block_finished.long() * self.block_length
        final = updated if fused_step is not None else after
        if pairs is not None:
            commit_rows, next_rows = pairs
            stands = block_finished.index_select(0, commit_rows).unsqueeze(1)
            final = final.index_copy(0, next_rows, torch.where(
                stands, final.index_select(0, next_rows), decoding_block.index_select(0, next_rows)))
        # the blocks only: the rest of a row is what it was (the decoders write inside the block)
        x.data[token_slots.unsqueeze(1), decoding_pos_ids] = final
        if self.early_stop:
            eos_mask = generated_eos_hit(
                x[token_slots], self.decoder.eos_ids,
                prompt_lengths[seq_ids] if prompt_lengths is not None else None,
                decoding_start[seq_ids],
            ) & block_finished
            if eos_mask.any():
                stop_seq_ids = seq_ids[eos_mask.nonzero(as_tuple=True)[0]]
                decoding_start[stop_seq_ids] = total_length
        self.num_forwards += 1

    def ensure_paged_kv_cache(self, *, num_device_pages: int) -> None:
        config = self.model.model.config
        max_num_seqs = int(self.server_args.max_num_seqs)
        if (
            isinstance(getattr(self, "past_key_values", None), PagedKVCache)
            and getattr(self.past_key_values, "scheduler_num_pages", 0) >= int(num_device_pages)
            and self.past_key_values.batch_size >= max_num_seqs
        ):
            return
        num_heads = int(config.num_attention_heads)
        head_dim = int(getattr(config, "head_dim", config.hidden_size // num_heads))
        graph_runner = getattr(self, "fa4_graph_runner", None)
        if graph_runner is not None:
            graph_runner.invalidate()
        self.past_key_values = PagedKVCache(
            num_layers=int(config.num_hidden_layers),
            batch_size=max_num_seqs,
            local_kv_heads=max(
                1, int(config.num_key_value_heads) // get_attention_tp_size()
            ),
            max_length=self.max_length,
            head_dim=head_dim,
            page_size=int(self.runner_config.page_size),
            num_pages=int(num_device_pages),
            reserve_dummy_page=max(graph_runner.batch_sizes) if graph_runner is not None else 0,
            dtype=self.kv_cache_dtype,                  # --kv-cache-dtype
            device=self.device,
        )
        self.past_key_values.scheduler_num_pages = int(num_device_pages)

    def prepare_online_cuda_graphs(self) -> dict[str, int | float]:
        if self.fa4_graph_runner is None:
            return {}
        self.ensure_paged_kv_cache(num_device_pages=int(self.server_args.scheduler_num_device_pages))
        self.fa4_graph_runner.capture(self)
        return self.cuda_graph_stats()

    def cuda_graph_stats(self) -> dict[str, int | float]:
        graph_runner = getattr(self, "fa4_graph_runner", None)
        return graph_runner.stats() if graph_runner is not None else {}

    def shutdown_cuda_graphs(self, *, log: bool = True) -> None:
        del log
        graph_runner = getattr(self, "fa4_graph_runner", None)
        if graph_runner is not None:
            graph_runner.invalidate()

    def _plan_cache(self, op):
        self.ensure_paged_kv_cache(num_device_pages=self._plan_pool_pages(op))
        self._ensure_host_tier()
        return self.past_key_values

    def _plan_prefill(self, op, num_prefill, slots, states_by_id, cache) -> None:
        tracer = get_decode_tracer()
        prefill_start = tracer.event() if tracer is not None else None
        ovh_ev = _ovh.GPU.start()
        with _ovh.Clock(_ovh.WORKER, "w_prefill"):
            self._execute_paged_prefill(op, num_prefill, slots)
        _ovh.GPU.stop("g_prefill", ovh_ev)
        if tracer is not None:
            prefill_end = tracer.event()
            torch.cuda.synchronize()
            tracer.record_prefill(list(op.request_ids[:num_prefill]), [int(x) for x in op.input_lengths[:num_prefill]],
                                  prefill_start.elapsed_time(prefill_end))

    @torch.no_grad()
    def _execute_paged_prefill(
        self,
        op,
        num_prefill: int,
        slot_indices: list[int],
    ) -> None:
        input_lengths = [int(x) for x in op.input_lengths[:num_prefill]]
        q_offsets_cpu = [int(x) for x in op.extend_prefix_lens]
        if len(q_offsets_cpu) != num_prefill:
            raise RuntimeError("paged prefill metadata does not match num_extends")
        if not input_lengths or any(length <= 0 for length in input_lengths):
            raise RuntimeError("FA4 paged prefill requires positive query lengths")
        input_ids = list(map(int, op.input_ids))
        chunks = []
        cursor = 0
        for length in input_lengths:
            chunks.append(input_ids[cursor : cursor + length])
            cursor += length
        if cursor != len(input_ids):
            raise RuntimeError("paged prefill input_ids length mismatch")

        max_q_len = max(input_lengths)
        tokens = torch.full(
            (num_prefill, max_q_len),
            int(self.decoder.mask_id),
            dtype=torch.long,
            device=self.device,
        )
        for row, chunk in enumerate(chunks):
            tokens[row, : len(chunk)] = torch.tensor(
                chunk, dtype=torch.long, device=self.device
            )
        seq_ids = torch.tensor(
            slot_indices[:num_prefill], dtype=torch.long, device=self.device
        )
        q_offsets = torch.tensor(q_offsets_cpu, dtype=torch.long, device=self.device)
        q_lens = torch.tensor(input_lengths, dtype=torch.long, device=self.device)
        positions = q_offsets.unsqueeze(1) + torch.arange(
            max_q_len, dtype=torch.long, device=self.device
        )
        last_positions = (q_offsets + q_lens - 1).unsqueeze(1)
        positions = torch.minimum(positions, last_positions)
        forward_batch = self._make_forward_batch(
            num_prefill * max_q_len, is_prefill=True
        )
        forward_batch = self._make_paged_batch(
            seq_ids=seq_ids,
            q_offsets=q_offsets,
            q_lens=q_lens,
            max_input_len=max_q_len,
            is_prefill=True,
            forward_batch=forward_batch,
        )
        num_layers = self.model.model.config.num_hidden_layers
        # The backbone only: a prefill writes KV, and nothing reads its logits. The vocabulary head over every
        # row padded to the longest prompt was a float32 tensor of rows x max_q_len x 157k (11 GiB in
        # one run, which ran out of memory).
        hidden_states, _ = self.model.model(
            tokens,
            positions,
            [self.past_key_values.layer_paged_kv(layer_id) for layer_id in range(num_layers)],
            None,
            use_cache=False,    # the forward writes the paged KV; every layer's K/V kept to its end was 1-2 GiB more
            attention_mask=None,
            forward_batch=forward_batch,
        )
        tracer = get_decode_tracer()
        if tracer is not None:
            tracer.record_prefill_embedding(
                list(op.request_ids[:num_prefill]), hidden_states, input_lengths, q_offsets_cpu
            )
        self.num_forwards += 1

    @torch.no_grad()
    def _execute_paged_decode(
        self,
        op,
        decode_start_row: int,
        slot_indices: list[int],
        states_by_id: dict[str, RequestState],
        tokenizer,
    ):
        from fluxserve.backend.engine.executor import ForwardStepResult

        plan_forwards = self._plan_length(op, decode_start_row)
        if plan_forwards > 0:                   # plans of T forwards, or the length the load gives (plan_decode.py)
            def forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget,
                             row_state, slots=None, pairs=None):
                self._decode_selected_batch(x, seq_ids, decoding_start, total_length, None, num_layers,
                                            prompt_lengths=prompt_lengths, edit_budget=edit_budget,
                                            row_state=row_state, slots=slots, pairs=pairs)
            return run_decode_plan(self, op, decode_start_row, slot_indices, states_by_id, tokenizer, forward_step,
                                   max_forwards=plan_forwards,
                                   lookahead=int(getattr(self.server_args, "decode_plan_lookahead", 2)))

        request_ids = list(op.request_ids)
        active_rows = [
            row
            for row in range(decode_start_row, len(request_ids))
            if request_ids[row] in states_by_id
            and not states_by_id[request_ids[row]].finished
        ]
        if not active_rows:
            return []

        block_length = int(self.block_length)
        seq_ids = torch.tensor(
            [slot_indices[row] for row in active_rows],
            dtype=torch.long,
            device=self.device,
        )
        block_starts = []
        for row in active_rows:
            state = states_by_id[request_ids[row]]
            block_starts.append(
                state.aligned_prefill_length(block_length)
                + state.current_decode_block * block_length
            )
        max_total_len = max(start + block_length for start in block_starts)
        decode_tokens = torch.full(
            (int(self.server_args.max_num_seqs), max_total_len),
            int(self.decoder.mask_id),
            dtype=torch.long,
            device=self.device,
        )
        for row in active_rows:
            state = states_by_id[request_ids[row]]
            seq_id = slot_indices[row]
            values = state.input_ids + state.output_ids
            decode_tokens[seq_id, : len(values)] = torch.tensor(
                values, dtype=torch.long, device=self.device
            )
        decoding_start = torch.zeros(
            decode_tokens.shape[0], dtype=torch.long, device=self.device
        )
        for seq_id, start in zip(seq_ids.tolist(), block_starts, strict=True):
            decoding_start[int(seq_id)] = int(start)

        x = PlanTokenArray(decode_tokens, self.decoder.mask_id, self.decoder.eos_id)
        num_layers = self.model.model.config.num_hidden_layers
        prompt_lengths = torch.zeros_like(decoding_start)
        for row in active_rows:
            prompt_lengths[slot_indices[row]] = len(states_by_id[request_ids[row]].input_ids)
        edit_budget, row_state = self._make_decode_loop_state(decode_tokens.shape[0])
        pending = seq_ids
        if self.block_stats is not None:
            self.block_stats.begin(seq_ids)
        # the request policy's mask vector, reported with a request's first block as the plans report it: the first
        # forward's, which every row of the plan takes part in, in the plan's row order
        firsts = ([k for k, row in enumerate(active_rows)
                   if int(states_by_id[request_ids[row]].current_decode_block) == 0] if self.mask_vector_layer else [])
        vectors: dict = {}
        for _ in range(edit_budget.max_block_iters):
            before = decoding_start[pending].clone()
            self._decode_selected_batch(
                x,
                pending,
                decoding_start,
                max_total_len,
                None,
                num_layers,
                prompt_lengths=prompt_lengths,
                edit_budget=edit_budget,
                row_state=row_state,
            )
            if firsts and not vectors and self.last_mask_vector is not None:
                taken = self.last_mask_vector.index_select(0, device_index(firsts, self.last_mask_vector.device))
                vectors = dict(zip(firsts, taken.float().cpu().numpy()))
            unfinished = decoding_start[pending] == before
            if not torch.any(unfinished):
                break
            pending = pending[unfinished]
        else:
            raise RuntimeError("FA4 paged decode block did not finish")

        results = []
        block_stats = self.block_stats.collect(seq_ids) if self.block_stats is not None else None
        eos_ids = frozenset(int(t) for t in self.decoder.eos_ids)
        mask_id = int(self.decoder.mask_id)
        for local_idx, row in enumerate(active_rows):
            rid = request_ids[row]
            state = states_by_id[rid]
            block_start = block_starts[local_idx]
            remaining = max(0, state.max_new_tokens - len(state.output_ids))
            generated_start = max(block_start, len(state.input_ids))
            generated = (
                x.data[slot_indices[row], generated_start : block_start + block_length]
                .detach()
                .cpu()
                .tolist()[:remaining]
            )
            generated, finish_reason = block_completion(generated, ignore_eos=state.ignore_eos, eos_ids=eos_ids,
                                                        drop_id=mask_id)
            finished = (
                finish_reason == "stop"
                or len(state.output_ids) + len(generated) >= state.max_new_tokens
            )
            if finished and finish_reason is None:
                finish_reason = "length"
            results.append(
                ForwardStepResult(
                    rid=rid,
                    token_ids=generated,
                    finished=finished,
                    finish_reason=finish_reason,
                    reserve_tokens=0 if finished else block_length,
                    decode_block_completed=True,
                    block_stats=block_stats[local_idx] if block_stats is not None else None,
                    mask_vector=vectors.get(local_idx),
                )
            )
        return results
