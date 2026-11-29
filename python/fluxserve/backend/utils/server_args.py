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
    FluxServe server arguments.
"""

from dataclasses import dataclass
from fluxserve.backend.configs.model_config import ModelConfig


@dataclass
class ServerArgs:
    model_name: str = ""
    model_config: ModelConfig = None
    device: str = "cuda"
    enable_dp_attention: bool = False
    trust_remote_code: bool = True
    tp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    pp_size: int = 1
    moe_dense_tp_size: int | None = None
    moe_a2a_backend: str = "none"
    moe_runner_backend: str = "auto"
    deepep_mode: str = "auto"
    deepep_config: str = ""
    enable_two_batch_overlap: bool = False
    enable_single_batch_overlap: bool = False
    tbo_token_distribution_threshold: float = 0.48
    enable_cudagraph_gc: bool = False
    enable_dp_lm_head: bool = False
    enable_fp32_lm_head: bool = False
    enable_flashinfer_allreduce_fusion: bool = False
    debug_tensor_dump_output_folder: str | None = None
    multi_item_scoring_delimiter: int | None = None
    speculative_algorithm: str | None = None
    host: str = "0.0.0.0"
    port: int = 8000
    apply_template: bool = False
    # --reasoning-parser: the chat endpoint returns a model's thinking apart from its answer. None = one text.
    reasoning_parser: str | None = None
    max_num_seqs: int = 8
    # Per-block decode statistics in the runners: the request policies srpt, gittins, oracle and mlfq read them, and
    # --collect-block-stats and --request-stats-file ask for them.
    collect_block_stats: bool = False
    # > 0: the runner reports each request's mask vector of this layer after its first denoising step
    # (--policy-mask-profile's layer, or that of --policy-session srpt's profile).
    mask_vector_layer: int = 0
    # --policy-session-ttl: Continuum's time-to-live in seconds (0: off)
    policy_session_ttl: float = 0.0
    # The synthetic benchmark (fluxserve bench_synthetic): requests may carry block plans (``block_steps``, LLaDA with
    # plans of forwards only; runners/llada/forced_plan.py); every finished request's block statistics go to this JSONL
    # file; the model's weights are random (shapes from the checkpoint's safetensors headers or a manifest file).
    block_plans: bool = False
    request_stats_file: str | None = None
    random_weights: bool = False
    random_weights_manifest: str | None = None
    # Rows per forward plan (B_f); None = max_num_seqs. Paged scheduler only.
    max_forward_batch: int | None = None
    # Paged runners (every model family): forwards per plan (0 = one block per row and plan) and KV blocks reserved
    # ahead.
    decode_plan_forwards: int = 0
    decode_plan_lookahead: int = 2
    # --decode-plan-forwards-idle: forwards of a plan that leaves forward rows free (0 = every plan runs
    # decode_plan_forwards)
    decode_plan_forwards_idle: int = 0
    # --decode-plan-forwards-busy / --decode-plan-busy-queue: forwards of a plan with every row taken while at least
    # that many requests wait outside it (0 = decode_plan_forwards; a queue of 0 = max_forward_batch)
    decode_plan_forwards_busy: int = 0
    decode_plan_busy_queue: int = 0
    # --decode-plan-forwards-queued: forwards of a plan while more requests are live than max_num_seqs, so that some
    # wait for a resident place (0 = off)
    decode_plan_forwards_queued: int = 0
    # --decode-plan-forwards-prefill: forwards of a plan that admits requests (prefill rows in its operation; 0 = off)
    decode_plan_forwards_prefill: int = 0
    # --decode-plan-prefill-max: only plans that admit fewer than this many requests take that length (0 = any)
    decode_plan_prefill_max: int = 0
    # --block-boundary-rows: a request left inside a block keeps its row until the block ends
    block_boundary_rows: bool = False
    # --decode-fuse-commit: a converged block's commit runs in the forward of the next block's first step;
    # --decode-fuse-rows: rows a forward may hold above max_forward_batch for those steps
    decode_fuse_commit: bool = False
    decode_fuse_rows: int = 0
    # The paged KV cache's dtype (FA4 path, its host tier, Diffusion-Gemma's FlashInfer path): "auto" (the model's,
    # BF16) or "fp8_e4m3" (E4M3, scale 1).
    kv_cache_dtype: str = "auto"
    # Paged scheduler, LLaDA2.x: the native prefix cache serves prompt blocks that finished requests left in its
    # device pages (with kv_host_pages, also in the host pages it evicts them to).
    enable_prefix_cache: bool = False
    # Host pages of the KV cache's host tier (--kv-host-pages); 0 = none.
    kv_host_pages: int = 0
    # --kv-host-keep-device: finished requests keep their device copy after the host write-back
    kv_host_keep_device: bool = False
    # Diffusion-Gemma's KV as a pool of scheduler pages by length instead of max_model_len per slot
    # (--gemma-paged-kv); a request dropped when the pool runs out is preempted and recomputed with its open
    # canvas kept (--preempt-recompute).
    gemma_paged_kv: bool = False
    preempt_recompute: bool = False
    # ablation of the above: drop the open canvas too, as vLLM's Diffusion-Gemma does (--preempt-discard-canvas)
    preempt_discard_canvas: bool = False
    # Diffusion-Gemma's sliding-window layers keep only their window, in a pool of their own held by request; the
    # scheduler's pages hold the full layers. Pages of that pool (0: every slot's window
    # and canvas and a step's prefill chunks), its host pages (0: with --kv-host-pages as many as the pool's), and the
    # scheduler's pages from a memory budget given in pages of the plain one-pool layout (0: the scheduler's own count)
    gemma_window_kv: bool = False
    gemma_window_pages: int = 0
    gemma_window_host_pages: int = 0
    gemma_kv_budget_pages: int = 0
    # FA4 on sm_120: the page table goes to FA4's kernel (paged KV of flash-attention PR #2348) instead of a
    # dense copy of max_model_len tokens per row and layer.
    fa4_sm120_paged_kv: bool = False
    # FA4 SplitKV in the decode graphs of LLaDA2.x and of Nemotron's threshold decoding: 0 = off; else the plans whose
    # rows' KV covers reach this many positions replay the split variant of their bucket (buckets up to 32 rows).
    fa4_split_kv_min_len: int = 0
    # The E4M3 attention kernel of LLaDA2.x and Nemotron (and Diffusion-Gemma's sliding layers): "fa4" (flash-attention
    # PR #2980) or "fi8", FlashInfer's SM120 FP8 FMHA adapted (flux_kernel.attention.sm120_fp8)
    fp8_attention_kernel: str = "fa4"
    # with fp8_attention_kernel "auto": the per-forward table of the two kernels' times, measured on the GPU ("": the
    # table shipped for the GPU, which the runner writes here; FA4 in every call where there is none)
    fp8_attention_table: str = ""
    # Fused layer kernels (layers/fused_ops.py lists them): a comma list of their names or "all" (None: none).
    fused_ops: str | None = None
    decode_fused_step: bool = False
    decode_fused_vocab: bool = False
    decode_head_masked: bool = False
    # Fused MoE kernel: the tuned tile tables under fused_moe_triton/configs/ instead of the default tiles.
    moe_tuned_configs: bool = False
    # NVFP4 experts: "w4a16" or "w4a4" (None: BF16 experts); b12x on SM120, CUTLASS (w4a4) on SM100 and SM120.
    moe_fp4: str | None = None
    # With moe_fp4 "w4a4": FlashInfer's b12x kernels or its CUTLASS grouped-GEMM MoE; "auto": b12x on SM120 / SM121,
    # CUTLASS on any other GPU (the runner writes the kernel it chose here)
    moe_fp4_backend: str = "auto"
    # BF16 experts (moe_fp4 None): the fused MoE Triton kernel ("triton") or FlashInfer's CUTLASS MoE ("cutlass").
    moe_bf16_backend: str = "triton"
    # Tensor parallelism's all-reduce: NCCL, or FlashInfer's TRT-LLM IPC all-reduce / PyTorch's symmetric memory for
    # messages up to tp_allreduce_max_mb (NCCL above); one all-reduce for a layer's dense MLP and experts.
    tp_allreduce: str = "nccl"
    tp_allreduce_max_mb: float = 64.0
    # The CUTLASS MoE's tactics (either backend "cutlass"): FlashInfer's autotune JSON file, read and extended at
    # warm-up (None: tuned at every start).
    moe_autotune_cache: str | None = None
    # Nemotron's linear layers as W8A8 FP8 GEMMs ("w8a8"; None: BF16), and the GEMM: torch._scaled_mm ("scaled_mm") or
    # FlashInfer's bmm_fp8 backend ("cutlass", "cublas", "cudnn").
    linear_fp8: str | None = None
    linear_fp8_backend: str = "scaled_mm"
    linear_fp8_layers: str = "all"      # "all", "mlp" or "attention"
    gemma_fused_sampler: bool = False
    # Diffusion-Gemma's self-conditioning from the k most likely tokens (0: the whole vocabulary; approximate) and the
    # stand-in for the rest of the vocabulary ("none" or "mean"; layers/fused_ops.py).
    gemma_sc_topk: int = 0          # the CLI serves with 64 (cli/launch.py); 0 here keeps library use exact
    gemma_sc_tail: str = "none"
    # Diffusion-Gemma's sliding-window layers: "flashinfer"; "fa4", FA4 on the cache the GPU's FA4 reads (E4M3 on
    # SM120, BF16 on SM100); "auto", per forward the faster of the two by gemma_sliding_table; "fi8", FlashInfer's
    # SM120 FP8 FMHA (layers/attention/diffusion_gemma_flashinfer.py)
    gemma_sliding_attention: str = "flashinfer"
    gemma_sliding_table: str = ""
    # Diffusion-Gemma's full layers keep K = c * RoPE(V) as RoPE(V) on its rotated pairs and attend with attn512, split-KV
    # included
    gemma_full_k_from_v: bool = False
    # with gemma_full_k_from_v on SM100 and the BF16 cache: those layers attend as FA4 MLA instead of attn512
    gemma_full_mla: bool = False
    # Diffusion-Gemma's full layers attend with attn512's E4M3 products in every forward
    gemma_full_attention_fp8: bool = False
    # Diffusion-Gemma's forwards with committing rows replay decode graphs of their own (SM100 FA4, K from V)
    gemma_mixed_graphs: bool = False
    max_scheduled_tokens: int = 512
    max_model_len: int = 2048
    # the output cap of a request that gives no max_tokens (--max-new-tokens)
    default_max_tokens: int = 128
    generation_block_size: int = 1
    sampling_defaults: dict | None = None
    # Which model's rules validate request sampling once sampling_defaults is
    # set: "idlm", or None for Nemotron's.
    sampling_family: str | None = None
    speculative_context_margin: int = 0
    scheduler_policy: str = "default"
    scheduler_page_size: int | None = None
    scheduler_num_device_pages: int = 0
    gpu_memory_utilization: float = 0.90
    gpu_memory_safety_reserve: float = 0.05


_GLOBAL_SERVER_ARGS = ServerArgs()


def set_global_server_args_for_scheduler(server_args: ServerArgs):
    global _GLOBAL_SERVER_ARGS
    _GLOBAL_SERVER_ARGS = server_args


def get_global_server_args() -> ServerArgs:
    return _GLOBAL_SERVER_ARGS
