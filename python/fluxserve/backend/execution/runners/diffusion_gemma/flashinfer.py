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
    Diffusion-Gemma Flashinfer runner.
"""
from __future__ import annotations

import logging
import os
import time

import torch

from fluxserve.backend.execution.flashinfer_cuda_graph_runner import (
    FlashInferCudaGraphRunner,
)
from fluxserve.backend.execution.forward_batch_info import ForwardBatch, ForwardMode
from fluxserve.backend.layers.attention import fa4_sm100
from fluxserve.backend.layers.attention.fa4_sm100 import TMA_PAGE
from fluxserve.backend.execution.runners.diffusion_gemma.serving import (
    DiffusionGemmaServingMixin,
    _k_from_v_dim,
    _page_size,
)
from fluxserve.backend.managers.kvcache.paged import kv_cache_torch_dtype
from fluxserve.backend.execution.runners.diffusion_gemma.block_diffusion import (
    DiffusionGemmaRunner,
)
from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
    DiffusionGemmaLayerGeometry,
    DiffusionGemmaPagedKVCache,
    configure_gemma_full_fp8,
    configure_gemma_full_mla,
    configure_gemma_k_from_v,
    configure_gemma_sliding_attention,
    gemma_full_k_from_v,
    gemma_full_mla,
    gemma_mixed_graph_ok,
    gemma_sliding_fa4_sm100,
    load_gemma_sliding_table,
    probe_diffusion_gemma_fa4,
    probe_diffusion_gemma_fa4_mla,
    probe_diffusion_gemma_flashinfer,
    require_diffusion_gemma_flashinfer,
)

logger = logging.getLogger(__name__)


def _one_sliding_window(geometries, layers, flag: str):
    """The sliding-window layers as (geometry, window) pairs and the one window they share, which the option ``flag``
    needs."""
    sliding = [(geometry, layer.self_attn.sliding_window)
               for geometry, layer in zip(geometries, layers, strict=True)
               if layer.self_attn.sliding_window is not None]
    windows = {window for _, window in sliding}
    if len(windows) != 1:
        raise ValueError(f"{flag} needs one sliding window, got {sorted(windows)}")
    return sliding, windows.pop()


def _require_fa4_sm100(flag: str, kv_cache_dtype, page_size: int, why_bf16: str) -> None:
    """What both SM100 FA4 kernels of Diffusion-Gemma (the sliding layers', the full layers' MLA) need: the
    flash-attn-dllm fork, the BF16 cache, and pages of whole TMA pages."""
    fa4_sm100.load_fa4_sm100_fwd()                  # through the module: the fork's check, replaceable in tests
    if kv_cache_dtype != torch.bfloat16:
        raise ValueError(f"{flag} runs the BF16 cache ({why_bf16}); got {kv_cache_dtype}")
    if page_size % TMA_PAGE:
        raise ValueError(f"{flag} needs a page size that is a multiple of {TMA_PAGE} (the kernel's TMA page), "
                         f"got {page_size}")


class DiffusionGemmaFlashInferRunner(DiffusionGemmaServingMixin, DiffusionGemmaRunner):
    """Diffusion-Gemma with paged FlashInfer attention; static request batches, or continuous batching on the
    paged native scheduler (``serving.py``)."""

    _supports_flashinfer = True

    def __init__(self, model_config, server_args, runner_config=None, device="cuda"):
        if runner_config is None or runner_config.attention_backend != "flashinfer":
            raise ValueError("DiffusionGemmaFlashInferRunner requires FlashInfer")
        if not (
            runner_config.flashinfer_prefill_mode == "paged"
            and runner_config.flashinfer_cache_mode == "paged"
            and runner_config.kv_cache_layout == "paged"
        ):
            raise ValueError(
                "Diffusion-Gemma FlashInfer requires paged prefill, paged "
                "cache mode, and paged KV layout"
            )
        require_diffusion_gemma_flashinfer()
        # --kv-cache-dtype fp8_e4m3: the paged KV cache in E4M3 with scale 1, written
        # saturated at 448 and read by FlashInfer's FA2 prefill with BF16 queries (its choice on SM120); a page then
        # takes half the bytes, so a pool profiled from the memory holds twice the pages
        self.kv_cache_dtype = kv_cache_torch_dtype(server_args)
        super().__init__(model_config, server_args, runner_config, device)
        # The request policy's canvas vector: the model keeps the residual stream after this
        # layer; set before any decode graph is captured (graphs are captured at their first use).
        self.mask_vector_layer = int(getattr(server_args, "mask_vector_layer", 0) or 0)
        if self.mask_vector_layer:
            self.model.model.tap_layer = self.mask_vector_layer
        # The fused sampler reads the head's raw output and applies the softcap itself; also set
        # before any graph is captured, so the graphs' logits are that output.
        self.gemma_fused_sampler = bool(getattr(server_args, "gemma_fused_sampler", False))
        if self.gemma_fused_sampler:
            from fluxserve.backend.execution.decoders.diffusion_gemma_fused import MAX_STEPS

            if int(self.decoder.config.max_denoising_steps) > MAX_STEPS:
                raise ValueError("--gemma-fused-sampler keeps the step in 8 bits of its counter")
            self.model.sampler_raw_logits = True
            self._enable_vocab_parallel_sampler()
        geometries = [
            (
                layer.self_attn.num_heads,
                layer.self_attn.num_kv_heads,
                layer.self_attn.head_dim,
            )
            for layer in self.model.model.layers
        ]
        probe_diffusion_gemma_flashinfer(geometries, self.device)
        self._configure_sliding_attention(server_args, geometries)
        self._configure_full_k_from_v(server_args)
        self._configure_full_mla(server_args)
        self._configure_full_fp8(server_args)
        self._configure_mixed_graphs(server_args, runner_config)
        self._persistent_gemma_paged_cache = None
        self.flashinfer_graph_runner = (
            FlashInferCudaGraphRunner(
                self.device,
                log_callback=self.runner_config.cuda_graph_log_callback,
                decode_capture_batch_sizes=(
                    self.runner_config.cuda_graph_capture_batch_sizes
                    or self.runner_config.supported_batch_sizes
                ),
                model_runner=self,
                model_family="diffusion_gemma",
            )
            if runner_config.enable_decode_cuda_graph
            else None
        )

    def _configure_sliding_attention(self, server_args, geometries) -> None:
        """--gemma-sliding-attention: the sliding-window layers on FlashInfer, or on FA4: on SM120 our FA4 with the
        E4M3 cache, on SM100 the flash-attn-dllm fork's head_dim-256 2CTA kernel with the BF16 cache (its 128-token TMA
        pages a view of the cache's pages); set before any forward, and FA4's kernels compiled now, before any decode
        graph is captured. The full-attention layers keep attn512 and FlashInfer either way."""
        backend = str(getattr(server_args, "gemma_sliding_attention", "flashinfer") or "flashinfer")
        if str(getattr(server_args, "fp8_attention_kernel", "fa4") or "fa4") in ("fi8", "auto"):   # sliding: fi8
            if backend not in ("flashinfer", "fi8"):    # the CLI refuses the pair too
                raise ValueError(f"--fp8-attention-kernel fi8 with --gemma-sliding-attention {backend}")
            backend = "fi8"
        self.gemma_sliding_attention = backend
        if backend == "flashinfer":
            configure_gemma_sliding_attention(backend)
            logger.info("Diffusion-Gemma sliding-window layers on FlashInfer")
            return
        if backend == "fi8":
            self._configure_sliding_fi8(geometries)
            return
        from fluxserve.backend.layers.attention.fa4 import (
            fa4_supports_fp8_paged_kv,
            validate_fa4_runtime,
        )

        page_size = _page_size(self)
        major = torch.cuda.get_device_capability(self.device)[0]
        if major == 12:                                 # our SM120 FA4: E4M3 query and cache, pages as they are
            validate_fa4_runtime(self.device)
            if self.kv_cache_dtype != torch.float8_e4m3fn:
                raise ValueError(f"--gemma-sliding-attention {backend} on SM120 needs --kv-cache-dtype fp8_e4m3")
            if not fa4_supports_fp8_paged_kv():
                raise RuntimeError(f"--gemma-sliding-attention {backend} needs FA4 with E4M3 paged KV on SM120 "
                                   "(flux-kernel's vendored flash_attn.cute, flash-attention PRs #2980 and #2954)")
            kv_dtype, tma_page = torch.float8_e4m3fn, None
        elif major == 10:                               # the fork's SM100 hd256 2CTA kernel: BF16, TMA pages
            _require_fa4_sm100(f"--gemma-sliding-attention {backend} on SM100", self.kv_cache_dtype, page_size,
                               "the fork's head_dim-256 kernel takes no descales and is checked with BF16 only")
            kv_dtype, tma_page = torch.bfloat16, TMA_PAGE
        else:
            raise RuntimeError(f"--gemma-sliding-attention {backend} runs FA4 on SM120 (E4M3) or SM100 (BF16); this "
                               f"GPU is SM{major}x")
        sliding, window = _one_sliding_window(geometries, self.model.model.layers,
                                              f"--gemma-sliding-attention {backend}")
        table_path = str(getattr(server_args, "gemma_sliding_table", "") or "") or None
        table = load_gemma_sliding_table(table_path) if table_path else None
        if table is not None and "geometry" in table:   # the table's model: heads, KV heads, head_dim, window
            want = sorted([*geometry, window] for geometry, _ in sliding)[0]
            if [int(x) for x in table["geometry"]] != [int(x) for x in want]:
                raise ValueError(f"--gemma-sliding-table {table_path} was measured for {table['geometry']}, "
                                 f"the sliding layers are {want}")
        configure_gemma_sliding_attention(backend, window=window, table=table, kv_dtype=kv_dtype, tma_page=tma_page)
        for heads, kv_heads, head_dim in sorted({geometry for geometry, _ in sliding}):
            probe_diffusion_gemma_fa4(heads, kv_heads, head_dim, page_size=page_size, device=self.device)
        logger.info("Diffusion-Gemma sliding-window layers on %s (%s FA4 or FlashInfer, window %d, %d layers, "
                    "page %d%s, table %s): probes passed", backend, "SM100 BF16" if major == 10 else "SM120 E4M3",
                    window, len(sliding), page_size, f" read as {tma_page}-token TMA pages" if tma_page else "",
                    table_path)
        if table is not None:
            for kind in ("decode", "prefill"):
                logger.info("Diffusion-Gemma sliding-layer table, %s: %s", kind,
                            ", ".join(f">={u} x{table['canvas']}: {k}" + (f"/{s}" if s > 1 else "")
                                      for u, k, s in table[kind]))

    def _configure_sliding_fi8(self, geometries) -> None:
        """--gemma-sliding-attention fi8 (--fp8-attention-kernel fi8 sets it): the sliding-window
        layers on FlashInfer's SM120 FP8 FMHA, adapted (256-token pages read in place, the window, mixed rows in one
        launch), in every forward, decode graphs included; the query cast to E4M3 as FA4's path. Its variants are
        compiled now, before any decode graph is captured."""
        from fluxserve.backend.layers.attention.fi8 import fi8_precompile, fi8_supported, load_fi8

        if torch.cuda.get_device_capability(self.device) != (12, 0) or not fi8_supported():
            raise RuntimeError("--gemma-sliding-attention fi8 runs on SM120 with flux_kernel.attention.sm120_fp8 "
                               f"(loaded: {load_fi8().__file__})")
        if self.kv_cache_dtype != torch.float8_e4m3fn:
            raise ValueError("--gemma-sliding-attention fi8 needs --kv-cache-dtype fp8_e4m3")
        sliding, window = _one_sliding_window(geometries, self.model.model.layers, "--gemma-sliding-attention fi8")
        configure_gemma_sliding_attention("fi8", window=window)
        page_size = _page_size(self)
        started, variants = time.time(), 0
        for heads, kv_heads, head_dim in sorted({geometry for geometry, _ in sliding}):
            variants += fi8_precompile(num_qo_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
                                       page_size=page_size, device=self.device, window_left=window - 1)
        logger.info("Diffusion-Gemma sliding-window layers on fi8 (window %d, %d layers, page %d): %d variants "
                    "compiled in %.1f s", window, len(sliding), page_size, variants, time.time() - started)

    @torch.no_grad()
    def _capture_gemma_buckets(self, graph_runner, bucket_sizes) -> None:
        """Every bucket's denoising graph at start-up, largest first (the graphs share a pool and one logits buffer:
        ``FlashInferCudaGraphRunner._gemma_shared_logits``), over rows of the spare sequence (the dummy pages), so that a
        forward of n rows replays its bucket's graph and no capture stalls a measured run; with buckets of every row
        count no forward is padded. Without the shared logits (no fused sampler) nothing is captured here: each graph is
        captured at the first forward that asks for it."""
        canvas = int(self.decoder.config.canvas_length)
        if graph_runner._gemma_shared_logits(self, max(bucket_sizes), canvas) is None:
            return
        cache = self._serving_cache()
        spare = self._serving_slots()
        forwards = self.num_forwards
        mixed = getattr(self, "gemma_mixed_graphs", False)
        for rows in sorted(set(int(b) for b in bucket_sizes), reverse=True):
            ids = torch.full((rows, canvas), int(self.decoder.pad_id), dtype=torch.long, device=self.device)
            for phase in ("denoise", "mixed") if mixed else ("denoise",):
                # a mixed graph is captured with a committing row first; its views take each replay's rows
                phases = ("commit",) + ("denoise",) * (rows - 1) if phase == "mixed" else None
                metadata = cache.build_metadata(phase=phase, phases=phases, seq_ids=(spare,) * rows,
                                                q_offsets=(0,) * rows, q_lens=(canvas,) * rows,
                                                kv_lens=(canvas,) * rows, max_q_len=canvas)
                self._gemma_decode_forward(
                    phase=phase, input_ids=ids, inputs_embeds=self.model.embed_with_self_conditioning(ids, None),
                    position_ids=torch.arange(canvas, device=self.device).repeat(rows, 1), cache=cache,
                    metadata=metadata, dummy_seq_id=spare)
        if torch.device(self.device).type == "cuda":    # the runners keep the device as a string
            torch.cuda.synchronize(self.device)
        self.num_forwards = forwards
        graph_runner.log("Diffusion-Gemma decode graphs captured at start-up: %d buckets (%s)%s",
                         len(set(bucket_sizes)), ",".join(map(str, sorted(set(int(b) for b in bucket_sizes)))),
                         ", each with its mixed graph" if mixed else "")

    def _configure_full_fp8(self, server_args) -> None:
        """--gemma-full-attention-fp8: the full-attention layers (head_dim 512) attend with
        attn512's E4M3 products in every forward, decode graphs included: the query cast to E4M3 in the kernel, K and V
        as the E4M3 cache holds them, P scaled by 256 before its cast (the sliding layers' FA4 and LLaDA's / Nemotron's
        FA4 do the same). Set before any decode graph is captured."""
        if not bool(getattr(server_args, "gemma_full_attention_fp8", False)):
            configure_gemma_full_fp8(False)
            return
        if self.kv_cache_dtype != torch.float8_e4m3fn:
            raise ValueError("--gemma-full-attention-fp8 needs --kv-cache-dtype fp8_e4m3")
        if bool(getattr(server_args, "gemma_full_k_from_v", False)):
            raise ValueError("--gemma-full-attention-fp8 does not combine with --gemma-full-k-from-v")
        taken = []
        for layer in self.model.model.layers:
            attn = layer.self_attn
            if attn.layer_type == "full_attention" and int(attn.head_dim) == 512:
                attn.paged_attention.full_fp8 = True
                taken.append(attn)
        if not taken:
            raise ValueError("--gemma-full-attention-fp8: no full-attention layer of head_dim 512")
        configure_gemma_full_fp8(True, num_heads=int(taken[0].num_heads), num_kv_heads=int(taken[0].num_kv_heads))
        logger.info("Diffusion-Gemma full layers with E4M3 products (attn512): %s", [a.layer_id for a in taken])

    def _configure_full_k_from_v(self, server_args) -> None:
        """--gemma-full-k-from-v: a full-attention layer whose k_norm weight is one scalar c
        and whose RoPE turns the pairs (0..63, 256..319) only keeps K = c * RoPE(v-hat) as RoPE(v-hat) on those pairs, 128
        wide, and attn512 attends it in every forward. A layer that does not meet both keeps its full K. Set before the
        serving cache is made and before any decode graph is captured."""
        layers = self.model.model.layers
        if not bool(getattr(server_args, "gemma_full_k_from_v", False)):
            configure_gemma_k_from_v(False)
            return
        if self.kv_cache_dtype != torch.float8_e4m3fn and self.kv_cache_dtype != torch.bfloat16:
            raise ValueError("--gemma-full-k-from-v needs a BF16 or E4M3 KV cache")
        taken, refused = [], []
        for layer in layers:
            attn = layer.self_attn
            if attn.layer_type != "full_attention" or int(attn.head_dim) != 512:
                continue
            weight = attn.k_norm.weight.detach().float().reshape(-1)
            cache = attn.rotary_emb.cos_sin_cache
            sin = cache[:, cache.shape[-1] // 2:].abs().amax(0)
            rotated = torch.nonzero(sin > 0).reshape(-1).tolist()
            if bool((weight == weight[0]).all()) and rotated == list(range(64)):
                attn.paged_attention.k_from_v = float(weight[0])
                taken.append((attn.layer_id, round(float(weight[0]), 5)))
            else:
                refused.append(attn.layer_id)
        if not taken:
            raise ValueError("--gemma-full-k-from-v: no full-attention layer has a scalar k_norm and RoPE on 64 pairs")
        first = next(layer.self_attn for layer in layers if layer.self_attn.paged_attention.k_from_v is not None)
        configure_gemma_k_from_v(True, num_heads=int(first.num_heads), num_kv_heads=int(first.num_kv_heads))
        logger.info("Diffusion-Gemma full layers with K from V (attn512, 128-wide K): %s; full K kept: %s",
                    taken, refused or "none")

    def _configure_full_mla(self, server_args) -> None:
        """--gemma-full-mla: the full layers whose K comes from V (--gemma-full-k-from-v) attend as FA4 MLA on the
        flash-attn-dllm fork's 2CTA kernel (SM100, the BF16 cache, pages of whole 128-token TMA pages) instead of
        attn512; its kernels are compiled now, before any decode graph is captured."""
        if not bool(getattr(server_args, "gemma_full_mla", False)):
            configure_gemma_full_mla(False)
            return
        major = torch.cuda.get_device_capability(self.device)[0]
        if major != 10:
            raise RuntimeError(f"--gemma-full-mla runs the flash-attn-dllm fork's SM100 MLA kernel; this GPU is "
                               f"SM{major}x")
        page_size = _page_size(self)
        _require_fa4_sm100("--gemma-full-mla", self.kv_cache_dtype, page_size,
                           "the 2CTA MLA kernel has no E4M3 path")
        taken = [layer.self_attn for layer in self.model.model.layers
                 if layer.self_attn.paged_attention.k_from_v is not None]
        if not taken:
            raise ValueError("--gemma-full-mla needs --gemma-full-k-from-v and a full layer it takes")
        configure_gemma_full_mla(True)
        for heads, kv_heads in sorted({(int(a.num_heads), int(a.num_kv_heads)) for a in taken}):
            probe_diffusion_gemma_fa4_mla(heads, kv_heads, page_size=page_size, device=self.device)
        logger.info("Diffusion-Gemma full layers with K from V on FA4 MLA (SM100 2CTA, page %d read as %d-token TMA "
                    "pages): %s; probes passed", page_size, TMA_PAGE, [a.layer_id for a in taken])

    def _configure_mixed_graphs(self, server_args, runner_config) -> None:
        """--gemma-mixed-graphs: a forward whose rows commit, alone or next to denoising rows (the end of every block,
        and with --decode-fuse-commit the next canvas's first step), replays a decode graph of its own instead of
        running eagerly: at a row's block end the eager forward cost about 34 ms of a single row's 46 ms cycle against
        12 for a graph. The graph's attention takes each row's causality at every replay, so every layer needs a
        kernel that does: the sliding layers on SM100's FA4 (--gemma-sliding-attention fa4) and the full layers on FA4
        MLA or attn512, both with K from V (--gemma-full-k-from-v). Each bucket's mixed graph is captured at start-up
        next to its denoising graph (``_capture_gemma_buckets``)."""
        self.gemma_mixed_graphs = bool(getattr(server_args, "gemma_mixed_graphs", False))
        if not self.gemma_mixed_graphs:
            return
        if not runner_config.enable_decode_cuda_graph:
            raise ValueError("--gemma-mixed-graphs needs --use-decode-cuda-graph")
        if not gemma_sliding_fa4_sm100():
            raise ValueError("--gemma-mixed-graphs needs the sliding layers on SM100's FA4 (--gemma-sliding-attention "
                             "fa4 on an SM100 GPU), which takes each row's causality in a graph")
        if not gemma_full_k_from_v():
            raise ValueError("--gemma-mixed-graphs needs --gemma-full-k-from-v: the full layers on FA4 MLA or attn512, "
                             "which take each row's causality in a graph")
        logger.info("Diffusion-Gemma forwards with committing rows replay decode graphs of their own (full layers on "
                    "%s)", "FA4 MLA" if gemma_full_mla() else "attn512")

    def _enable_vocab_parallel_sampler(self) -> None:
        """Tensor parallelism: the head's output stays on its rank, a [rows, canvas, vocabulary / TP] shard, and the
        sampler's one-read pass runs on each rank's shard with the ranks' partial results merged by one small
        all-gather, instead of gathering the whole [rows, canvas, vocabulary] output (4 GiB at 32 canvases) and
        sampling it on every rank. Needs the one-read pass (the softcap with --gemma-sc-topk or --fused-ops onepass)
        and the shards in token order; FLUX_GEMMA_VOCAB_PARALLEL=0 gathers as before."""
        from fluxserve.backend.distributed import get_tensor_model_parallel_world_size
        from fluxserve.backend.layers.fused_ops import fused as fused_op
        from fluxserve.backend.layers.fused_ops import sc_topk

        if get_tensor_model_parallel_world_size() <= 1 or os.environ.get("FLUX_GEMMA_VOCAB_PARALLEL", "1") == "0":
            return
        softcap = getattr(self.model, "final_logit_softcapping", None)
        if softcap is None or not (sc_topk() > 0 or fused_op("onepass")):
            logger.info("Diffusion-Gemma TP: the sampler gathers the vocabulary (no one-read pass)")
            return
        if not getattr(self.model, "vocab_shards_in_order", False):
            logger.info("Diffusion-Gemma TP: the sampler gathers the vocabulary (shards out of token order)")
            return
        self.model.vocab_parallel_logits = True
        logger.info("Diffusion-Gemma TP: the vocabulary-parallel sampler (each rank samples its shard of the head)")

    def _sampler_softcap(self):
        """The softcap the decoder applies: the model's when it returns the head's raw output, else None."""
        if getattr(self.model, "sampler_raw_logits", False):
            return getattr(self.model, "final_logit_softcapping", None)
        return None

    def shutdown_cuda_graphs(self, *, log: bool = True) -> None:
        if self.flashinfer_graph_runner is not None:
            self.flashinfer_graph_runner.shutdown_gemma(
                self.tp_group.device_group, log=log
            )

    def cuda_graph_stats(self) -> dict[str, int | float]:
        if self.flashinfer_graph_runner is None:
            return {}
        return self.flashinfer_graph_runner.stats()

    def prepare_online_cuda_graphs(self) -> dict[str, int | float]:
        """Allocate stable serving state. With the paged scheduler and graph capture on, ``_capture_gemma_buckets``
        captures every bucket's decode graph here when it can; any other graph is captured at the first forward that
        asks for it."""
        graph_runner = self.flashinfer_graph_runner
        if graph_runner is None:
            return {}
        started = time.perf_counter()
        max_batch_size = int(self.server_args.max_num_seqs)
        bucket_sizes = list(graph_runner.decode_capture_batch_sizes)
        self.supported_batch_sizes = bucket_sizes
        self.runner_config.supported_batch_sizes = tuple(bucket_sizes)
        # with the paged scheduler, one sequence more: the decode graphs' padding rows write there (serving.py)
        paged = getattr(self.server_args, "scheduler_policy", "default") == "paged"
        if paged:
            self._serving_cache()                   # the serving cache itself (a page pool with --gemma-paged-kv)
        else:
            self._paged_cache(self.max_length, batch_size=max_batch_size)
        torch.cuda.synchronize(self.device)
        graph_runner.gemma_max_entries = max(        # --gemma-mixed-graphs: a mixed graph a bucket too
            graph_runner.gemma_max_entries, len(bucket_sizes) * (2 if getattr(self, "gemma_mixed_graphs", False) else 1)
        )
        # FLUX_TRACE_LAYERS reads forward hooks, which do not fire in a graph replay: such a run decodes eagerly on
        # the FlashInfer runner (continuous batching needs the runner, not its graphs)
        from fluxserve.backend.metrics.decode_trace import get_decode_tracer

        tracer = get_decode_tracer()
        graph_runner.gemma_capture_enabled = not (tracer is not None and getattr(tracer, "layers_enabled", False))
        if paged and graph_runner.gemma_capture_enabled:
            self._capture_gemma_buckets(graph_runner, bucket_sizes)
        graph_runner.capture_time_s = time.perf_counter() - started
        graph_runner.log(
            "Diffusion-Gemma CUDA graph online startup complete: "
            "lazy_batch_buckets=%s max_length=%d",
            ",".join(map(str, bucket_sizes)),
            int(self.max_length),
        )
        graph_runner.reset_serving_counts()
        return graph_runner.stats()

    def _paged_cache(
        self, max_length: int, batch_size: int = 1, num_pages: int | None = None, window_pages: int | None = None
    ) -> DiffusionGemmaPagedKVCache:
        """``num_pages``: a pool of pages the native scheduler hands out (``--gemma-paged-kv``); None: fixed
        ``max_length`` positions per sequence id. ``window_pages``: the sliding-window layers' own pool
        (--gemma-window-kv)."""
        geometries = [
            DiffusionGemmaLayerGeometry(
                layer.self_attn.num_kv_heads, layer.self_attn.head_dim, _k_from_v_dim(layer.self_attn),
                getattr(layer.self_attn, "sliding_window", None),
            )
            for layer in self.model.model.layers
        ]
        existing = getattr(self, "_persistent_gemma_paged_cache", None)
        if (
            existing is not None
            and existing.max_length >= int(max_length)
            and existing.batch_size >= int(batch_size)
            and existing.page_size == _page_size(self)
            and existing.layer_geometries == tuple(geometries)
            and existing.paged_by_scheduler == (num_pages is not None)
            and (num_pages is None or existing.pool_pages == int(num_pages))
            and existing.window_pages == int(window_pages or 0)
        ):
            return existing
        cache = DiffusionGemmaPagedKVCache(
            layer_geometries=geometries,
            max_length=max_length,
            page_size=_page_size(self),
            dtype=getattr(self, "kv_cache_dtype", torch.bfloat16),     # runners built without __init__ (tests)
            device=self.device,
            batch_size=batch_size,
            num_pages=num_pages,
            window_pages=window_pages,
        )
        self._persistent_gemma_paged_cache = cache
        graph_runner = getattr(self, "flashinfer_graph_runner", None)
        if graph_runner is not None:
            graph_runner.invalidate_gemma(
                "Diffusion-Gemma KV cache allocation changed"
            )
        return cache

    @staticmethod
    def _paged_batch(metadata, *, prefill: bool) -> ForwardBatch:
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND if prefill else ForwardMode.DECODE,
            diffusion_gemma_phase=metadata.phase,
            diffusion_gemma_attention_metadata=metadata,
        )

    def _generate_flashinfer_batch(
        self,
        prompts: torch.Tensor,
        prompt_lengths: list[int],
        generation_lengths: list[int],
        sampling_params=None,
    ) -> torch.Tensor:
        batch_size, padded_prompt_len = prompts.shape
        device = prompts.device
        # Per-request sampling parameters (supports_request_sampling): ignore_eos per row, and with seeds one
        # generator per request, as in continuous batching (serving.py), so that the two decode alike.
        stop_on_eos = [self.early_stop] * batch_size
        generators = None
        if sampling_params is not None:
            stop_on_eos = [not params["ignore_eos"] if "ignore_eos" in params else self.early_stop
                           for params in sampling_params]
            if any(params.get("seed") is not None for params in sampling_params):
                generators = [self._seeded_generator(params.get("seed")) for params in sampling_params]
        canvas_length = self.decoder.config.canvas_length
        padded_generations = [
            ((length + canvas_length - 1) // canvas_length) * canvas_length
            for length in generation_lengths
        ]
        max_length = max(
            prompt_len + padded_generation
            for prompt_len, padded_generation in zip(
                prompt_lengths, padded_generations, strict=True
            )
        )
        cache = self._paged_cache(max_length, batch_size=batch_size)
        seq_ids = tuple(range(batch_size))
        prompt_positions = torch.arange(
            padded_prompt_len, device=device, dtype=torch.long
        ).unsqueeze(0).expand(batch_size, -1)
        prefill_metadata = cache.build_metadata(
            phase="prefill",
            seq_ids=seq_ids,
            q_offsets=(0,) * batch_size,
            q_lens=tuple(prompt_lengths),
            kv_lens=tuple(prompt_lengths),
            max_q_len=padded_prompt_len,
        )
        self._forward_model(
            input_ids=prompts,
            position_ids=prompt_positions,
            past_key_values=cache,
            use_cache=True,
            attention_mask=None,
            forward_batch=self._paged_batch(prefill_metadata, prefill=True),
        )

        emitted: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        remaining = list(generation_lengths)
        denoising_steps = [0] * batch_size
        active_rows = [idx for idx, length in enumerate(remaining) if length > 0]
        embed = self.model.model.embed_tokens
        shard = embed.shard_indices
        while active_rows:
            prefix_lengths = [
                prompt_lengths[idx] + sum(item.shape[0] for item in emitted[idx])
                for idx in active_rows
            ]
            active_batch = len(active_rows)
            positions = torch.stack(
                [
                    torch.arange(
                        prefix_len,
                        prefix_len + canvas_length,
                        device=device,
                        dtype=torch.long,
                    )
                    for prefix_len in prefix_lengths
                ]
            )
            metadata_args = dict(
                seq_ids=tuple(active_rows),
                q_offsets=tuple(prefix_lengths),
                q_lens=(canvas_length,) * active_batch,
                kv_lens=tuple(prefix + canvas_length for prefix in prefix_lengths),
                max_q_len=canvas_length,
            )
            denoise_metadata = cache.build_metadata(phase="denoise", **metadata_args)
            row_generators = None if generators is None else [generators[idx] for idx in active_rows]
            state = self.decoder.new_batch_state(active_batch, device, generators=row_generators)
            for _ in range(self.decoder.config.max_denoising_steps):
                inputs_embeds = self.model.embed_with_self_conditioning(
                    state.canvas, state.soft_embeds
                )
                output = self._gemma_decode_forward(
                    phase="denoise",
                    input_ids=state.canvas,
                    inputs_embeds=inputs_embeds,
                    position_ids=positions,
                    cache=cache,
                    metadata=denoise_metadata,
                )
                self.decoder.step_batch(
                    output.logits,
                    state,
                    embed.weight,
                    shard.org_vocab_start_index,
                    shard.org_vocab_end_index,
                    self.model.model.normalizer,
                    generators=row_generators,
                    row_chunk=None if row_generators is None else self.gemma_row_chunk,
                    softcap=self._sampler_softcap(),
                )
                if bool((~state.active).all().item()):
                    break

            step_counts = state.steps.detach().cpu().tolist()
            for local_idx, row_idx in enumerate(active_rows):
                denoising_steps[row_idx] += int(step_counts[local_idx])

            commit_metadata = cache.build_metadata(phase="commit", **metadata_args)
            self._gemma_decode_forward(
                phase="commit",
                input_ids=state.argmax_canvas,
                inputs_embeds=None,
                position_ids=positions,
                cache=cache,
                metadata=commit_metadata,
            )
            next_active = []
            for local_idx, row_idx in enumerate(active_rows):
                take = min(remaining[row_idx], canvas_length)
                block = state.argmax_canvas[local_idx, :take]
                emitted[row_idx].append(block)
                remaining[row_idx] -= take
                stopped = stop_on_eos[row_idx] and self.decoder.contains_eos(block)
                if remaining[row_idx] > 0 and not stopped:
                    next_active.append(row_idx)
            active_rows = next_active

        padded_generation_len = max(generation_lengths, default=0)
        result = torch.full(
            (batch_size, padded_prompt_len + padded_generation_len),
            self.decoder.pad_id,
            dtype=prompts.dtype,
            device=device,
        )
        for row_idx in range(batch_size):
            result[row_idx, : prompt_lengths[row_idx]] = prompts[
                row_idx, : prompt_lengths[row_idx]
            ]
            if emitted[row_idx]:
                generated = torch.cat(emitted[row_idx])
                result[
                    row_idx,
                    padded_prompt_len : padded_prompt_len + generated.shape[0],
                ] = generated
        self.last_denoising_steps = denoising_steps
        return result

    def _gemma_decode_forward(
        self,
        *,
        phase: str,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache: DiffusionGemmaPagedKVCache,
        metadata,
        dummy_seq_id: int | None = None,
    ):
        graph_runner = self.flashinfer_graph_runner

        def eager(**head):
            """The forward as it was handed in, without a graph (every call is ahead of the padding below)."""
            return self._forward_model(
                input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=position_ids, past_key_values=cache,
                use_cache=True, attention_mask=None, forward_batch=self._paged_batch(metadata, prefill=False), **head)

        # Commit runs once per canvas and retaining a full logits graph for it
        # roughly doubles graph memory with little replay benefit. A forward whose rows commit (with or without
        # denoising rows next to them: phase "mixed") replays graphs of its own with --gemma-mixed-graphs when its layers
        # can take each row's causality in a graph (gemma_mixed_graph_ok); otherwise it runs eagerly.
        mixed = phase == "mixed"
        if mixed and (graph_runner is None or not getattr(self, "gemma_mixed_graphs", False)
                      or not gemma_mixed_graph_ok(metadata)):
            return eager()
        if graph_runner is None or phase == "commit":
            from fluxserve.backend.layers.fused_ops import fused

            # a committing forward's logits are not read (--fused-ops rows)
            return eager(**({"skip_logits": True} if phase == "commit" and fused("rows") else {}))
        actual_batch = input_ids.shape[0]
        bucket = next(
            (size for size in self.supported_batch_sizes if size >= actual_batch),
            actual_batch,
        )
        if bucket > actual_batch:
            active_seq_ids = set(metadata.seq_ids)
            if dummy_seq_id is not None:    # continuous batching: the spare sequence, never a resident's
                dummy_seq_ids = [int(dummy_seq_id)] * (bucket - actual_batch)
            else:
                dummy_seq_ids = [
                    idx for idx in range(cache.batch_size) if idx not in active_seq_ids
                ][: bucket - actual_batch]
            if len(dummy_seq_ids) != bucket - actual_batch:
                return eager()
            canvas = input_ids.shape[1]
            padded_metadata = cache.build_metadata(
                phase=phase,
                # a mixed forward's padding rows denoise the spare sequence, as the denoising graphs' do
                phases=None if not mixed else tuple(metadata.phases) + ("denoise",) * len(dummy_seq_ids),
                seq_ids=metadata.seq_ids + tuple(dummy_seq_ids),
                q_offsets=metadata.q_offsets + (0,) * len(dummy_seq_ids),
                q_lens=metadata.q_lens + (canvas,) * len(dummy_seq_ids),
                kv_lens=metadata.kv_lens + (canvas,) * len(dummy_seq_ids),
                max_q_len=canvas,
            )
            dummy_ids = torch.full(
                (len(dummy_seq_ids), canvas),
                self.decoder.pad_id,
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            input_ids = torch.cat((input_ids, dummy_ids), dim=0)
            dummy_positions = torch.arange(
                canvas, dtype=position_ids.dtype, device=position_ids.device
            ).unsqueeze(0).repeat(len(dummy_seq_ids), 1)
            position_ids = torch.cat((position_ids, dummy_positions), dim=0)
            if inputs_embeds is not None:
                inputs_embeds = torch.cat(
                    (
                        inputs_embeds,
                        torch.zeros(
                            len(dummy_seq_ids),
                            canvas,
                            inputs_embeds.shape[-1],
                            dtype=inputs_embeds.dtype,
                            device=inputs_embeds.device,
                        ),
                    ),
                    dim=0,
                )
            metadata = padded_metadata
        self.num_forwards += 1
        cache_ptr = cache.layer_paged_kv(0)[0].data_ptr()
        key = (
            phase,
            tuple(input_ids.shape),
            None if inputs_embeds is None else tuple(inputs_embeds.shape),
            cache_ptr,
            input_ids.dtype,
            self.device.index,
        )
        result = graph_runner.run_gemma_decode(
            key=key,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            metadata=metadata,
        )
        if result is None:
            return self.model(
                input_ids=input_ids[:actual_batch],
                inputs_embeds=(
                    None if inputs_embeds is None else inputs_embeds[:actual_batch]
                ),
                position_ids=position_ids[:actual_batch],
                past_key_values=cache,
                use_cache=True,
                attention_mask=None,
                forward_batch=self._paged_batch(
                    cache.build_metadata(
                        phase=phase,
                        phases=None if not mixed else tuple(metadata.phases[:actual_batch]),
                        seq_ids=metadata.seq_ids[:actual_batch],
                        q_offsets=metadata.q_offsets[:actual_batch],
                        q_lens=metadata.q_lens[:actual_batch],
                        kv_lens=metadata.kv_lens[:actual_batch],
                        max_q_len=input_ids.shape[1],
                    ),
                    prefill=False,
                ),
            )
        if result.logits.shape[0] != actual_batch:
            result.logits = result.logits[:actual_batch]
        return result


__all__ = ["DiffusionGemmaFlashInferRunner"]
