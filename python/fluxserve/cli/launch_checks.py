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
    The server's cross-flag checks: one pure validation of the parsed flags against the model family.

``validate`` runs after the family's normalization and before the tokenizer, the model or the GPU is touched, so a
configuration the server cannot run fails at once with what to change. A rule is (exception, violated(args, family),
message); a message may name flags as ``{a.<flag>}``. The checks that parse a value or count something are functions in
the same table. The table's order is the order the errors are reported in.
"""

from __future__ import annotations

import logging
import os

from flux_policy.policy import parse_boost, parse_context_cost, parse_prefill_cost, parse_row_contention

from fluxserve.cli.common import check_block_routing_alignment, reject_unsupported_quantization

logger = logging.getLogger(__name__)


def _paged_backend(a) -> bool:
    return (a.attention_backend == "fa4" and a.kv_cache_layout == "paged") or (
        a.attention_backend == "flashinfer" and a.kv_cache_layout == "paged"
        and a.flashinfer_cache_mode == "paged" and a.flashinfer_prefill_mode == "paged")


def _forward_batch(a) -> int:
    return int(a.max_forward_batch or a.max_num_seqs)


def fused_graph_rows(a, f) -> int:
    """Decode-graph rows above --max-forward-batch for the next blocks' first steps (--decode-fuse-rows): LLaDA's
    forwards that carry them replay a graph; Diffusion-Gemma's are mixed with a commit and run eagerly."""
    return int(a.decode_fuse_rows) if a.decode_fuse_commit and not f.other else 0


def prefill_graph_sizes(a) -> tuple[int, ...]:
    """The prefill CUDA graphs' sequence lengths: the --cuda-graph-capture-sizes that are multiples of the block and
    within --max-model-len."""
    return tuple(int(s) for s in a.cuda_graph_capture_sizes
                 if 0 < int(s) <= int(a.max_model_len) and int(s) % int(a.block_length) == 0)


def _nemotron_tier(a, f) -> bool:
    # Nemotron's FA4 runner inherits the copy hooks and keeps its plan state by request; its self-speculation keeps
    # draft state per slot and stays without the tier
    return f.nemotron and a.parallel_decoding != "self_speculation"


def _gemma_tier(a, f) -> bool:
    # Diffusion-Gemma's runner copies its per-layer pages with the page pool (--gemma-paged-kv)
    return f.gemma and bool(a.gemma_paged_kv)


def check_session_args(a, f=None) -> None:
    """--policy-session and its options."""
    if a.policy_session is not None:       # agent rounds by session
        if a.request_policy != "fcfs":
            raise ValueError("--policy-session replaces the request policy's priority: use --request-policy fcfs")
        if a.policy_session == "srpt" and not a.policy_session_profile:
            raise ValueError("--policy-session srpt needs --policy-session-profile")
        if a.policy_session == "oracle" and not a.policy_session_rounds:
            raise ValueError("--policy-session oracle needs --policy-session-rounds")
        if a.policy_boost and a.policy_session not in ("srpt", "oracle"):
            raise ValueError("--policy-boost with --policy-session needs the session order srpt or oracle")
        if a.policy_mask_profile or a.policy_aging:
            raise ValueError("--policy-session excludes --policy-mask-profile and --policy-aging")
        if not float(a.policy_session_round_ms) > 0:
            raise ValueError("--policy-session-round-ms must be positive")
    elif a.policy_session_profile or a.policy_session_rounds:
        raise ValueError("--policy-session-profile / --policy-session-rounds need --policy-session")


def check_step_ms(a, f=None) -> None:
    """delta (--policy-boost-step-ms) is given wherever the policy divides by it or multiplies by it: the prefill and
    context costs (ms into forwards of one row) and the guard's work (forwards into seconds). A session order's guard
    counts in rounds, where delta cancels."""
    step = a.policy_boost_step_ms
    users = [flag for flag, on in (("--policy-prefill-cost", a.policy_prefill_cost is not None),
                                   ("--policy-context-cost", a.policy_context_cost is not None),
                                   ("--policy-boost", bool(a.policy_boost) and a.policy_session is None)) if on]
    if users and step is None:
        raise ValueError(f"{', '.join(users)} needs --policy-boost-step-ms (delta, ms per forward of one row, measured "
                         "for the model and workload); there is no default")
    if step is not None and not float(step) > 0:
        raise ValueError(f"--policy-boost-step-ms must be positive, got {step}")


def check_ignored_flags(a, f) -> None:
    """Flags that would do nothing without their prerequisite: refused where the flag asks for something the server
    would not do (random weights, a kernel, a backend), warned where it only carries a policy's setting that the chosen
    policy does not read."""
    if a.random_weights_manifest and not a.random_weights:
        raise ValueError("--random-weights-manifest needs --random-weights")
    if a.random_weights and f.other:
        raise ValueError("--random-weights loads LLaDA2.x checkpoints only (the synthetic benchmark)")
    if a.decode_fused_vocab and (f.other or a.attention_backend != "fa4"):
        raise ValueError("--decode-fused-vocab is the LLaDA2.x FA4 runner's (its decode graphs' editing step)")
    if a.moe_fp4_backend == "cutlass" and a.moe_fp4 != "w4a4":
        raise ValueError(f"--moe-fp4-backend {a.moe_fp4_backend} needs --moe-fp4 w4a4")
    if a.moe_bf16_backend != "triton" and a.moe_fp4 is not None:
        raise ValueError(f"--moe-bf16-backend {a.moe_bf16_backend} runs BF16 experts; with --moe-fp4 {a.moe_fp4} they "
                         "are NVFP4 (--moe-fp4-backend chooses their kernel)")
    if a.linear_fp8 and not f.nemotron:
        raise ValueError("--linear-fp8 quantizes Nemotron-Labs-Diffusion's linear layers; this model's are not checked "
                         "with it")
    if a.linear_fp8_backend != "scaled_mm" and not a.linear_fp8:
        raise ValueError(f"--linear-fp8-backend {a.linear_fp8_backend} needs --linear-fp8 w8a8")
    if a.linear_fp8_layers != "all" and not a.linear_fp8:
        raise ValueError(f"--linear-fp8-layers {a.linear_fp8_layers} needs --linear-fp8 w8a8")
    # --moe-fp4-backend auto is the CUTLASS MoE on a GPU without b12x (SM100); on SM120 the runner warns that the
    # file goes unused
    if a.moe_autotune_cache and a.moe_bf16_backend != "cutlass" and not (
            a.moe_fp4 == "w4a4" and a.moe_fp4_backend in ("auto", "cutlass")):
        raise ValueError("--moe-autotune-cache keeps the CUTLASS MoE's tactics: it needs --moe-bf16-backend cutlass or "
                         "--moe-fp4 w4a4 with --moe-fp4-backend cutlass (or auto, on SM100)")
    policy = a.request_policy
    unused = []
    if a.policy_profile and policy not in ("srpt", "gittins", "oracle") and a.kv_admission != "predictive":
        unused.append("--policy-profile")
    if a.policy_oracle and policy != "oracle":
        unused.append("--policy-oracle")
    if (a.policy_prior != "static" or a.policy_prior_base) and policy != "srpt":
        unused.append("--policy-prior / --policy-prior-base")
    if a.policy_mlfq_quantum != 64 and policy != "mlfq":
        unused.append("--policy-mlfq-quantum")
    if (a.kv_admission_eps != 0.05 or a.kv_admission_margin != -1) and a.kv_admission != "predictive":
        unused.append("--kv-admission-eps / --kv-admission-margin")
    for flag in unused:
        logger.warning("%s has no effect with --request-policy %s and --kv-admission %s", flag, policy, a.kv_admission)


def _parse(name: str, parse):
    def check(a, f) -> None:
        value = getattr(a, name)
        if value is not None:
            parse(value)
    return check


def _check_max_forward_batch(a, f) -> None:
    if not 0 < _forward_batch(a) <= int(a.max_num_seqs):
        raise ValueError(f"--max-forward-batch must be in [1, --max-num-seqs={a.max_num_seqs}], got {_forward_batch(a)}")


def _check_paged_geometry(a, f) -> None:
    if a.scheduler_policy != "paged":
        return
    if int(a.page_size or a.block_length) != int(a.block_length):
        raise ValueError("paged block diffusion requires page_size == block_length")
    if int(a.max_model_len) % int(a.block_length) != 0:
        raise ValueError("paged block diffusion requires max_model_len to be divisible by block_length")
    if int(a.max_scheduled_tokens) % int(a.block_length) != 0:
        raise ValueError("paged block diffusion requires max_scheduled_tokens to be divisible by block_length")


def _check_graph_sizes(a, f) -> None:
    sizes = prefill_graph_sizes(a)
    if a.use_cuda_graph and not sizes:
        raise ValueError("CUDA graph capture sizes must include at least one block-aligned length no greater than "
                         "max_model_len")
    most = _forward_batch(a) + fused_graph_rows(a, f)
    if a.cuda_graph_capture_bs and any(int(s) > most for s in a.cuda_graph_capture_bs):
        raise ValueError(f"CUDA graph capture batch sizes cannot exceed max_forward_batch={_forward_batch(a)}"
                         f"{' plus --decode-fuse-rows' if fused_graph_rows(a, f) else ''}: got "
                         f"{tuple(a.cuda_graph_capture_bs)}")


V, R = ValueError, RuntimeError
RULES = [
    (V, lambda a, f: f.nemotron and a.decode_plan_forwards and a.attention_backend != "fa4",
     "--decode-plan-forwards with Nemotron-Labs-Diffusion needs --attention-backend fa4 (its plans commit some rows next "
     "to the others' denoising steps, one causal flag per row)"),
    # continuous batching (runners/diffusion_gemma/serving.py) runs on the FlashInfer runner, which Diffusion-Gemma
    # gets with --use-decode-cuda-graph
    (R, lambda a, f: f.gemma and a.scheduler_policy == "paged" and not a.use_decode_cuda_graph,
     "Diffusion-Gemma with scheduler_policy='paged' requires --use-decode-cuda-graph (the FlashInfer runner)."),
    "checkpoint",                                       # the checkpoint's own checks (quantization, routing)
    (R, lambda a, f: a.scheduler_policy == "paged" and not _paged_backend(a),
     "scheduler_policy='paged' requires either FA4 with paged KV, or FlashInfer paged prefill and paged KV."),
    _check_max_forward_batch,
    (V, lambda a, f: _forward_batch(a) < int(a.max_num_seqs) and a.scheduler_policy != "paged",
     "--max-forward-batch below --max-num-seqs requires --scheduler-policy paged"),
    (V, lambda a, f: a.request_policy is not None and a.scheduler_policy != "paged",
     "--request-policy requires --scheduler-policy paged"),
    (V, lambda a, f: a.request_policy in ("srpt", "gittins") and not a.policy_profile,
     "--request-policy {a.request_policy} requires --policy-profile"),
    (V, lambda a, f: a.decode_head_masked and not (a.decode_fused_step or (f.nemotron and int(a.decode_plan_forwards) > 0)),
     "--decode-head-masked requires --decode-fused-step (LLaDA2.x), or Nemotron with --decode-plan-forwards (its "
     "plan's step applies the head)"),
    check_ignored_flags,
    (V, lambda a, f: a.decode_fused_vocab and a.decode_fused_step,
     "--decode-fused-vocab is for the editing decoders; --decode-fused-step for the threshold decoder"),
    (V, lambda a, f: a.fa4_sm120_paged_kv and a.attention_backend != "fa4",
     "--fa4-sm120-paged-kv requires --attention-backend fa4"),
    (V, lambda a, f: a.decode_plan_forwards < 0 or a.decode_plan_lookahead < 1,
     "--decode-plan-forwards must be >= 0 and --decode-plan-lookahead >= 1"),
    (V, lambda a, f: a.decode_plan_forwards and a.scheduler_policy != "paged",
     "--decode-plan-forwards requires --scheduler-policy paged"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_idle", 0) or 0) != 0 and not (
        0 < int(a.decode_plan_forwards) < int(a.decode_plan_forwards_idle)),
     "--decode-plan-forwards-idle needs --decode-plan-forwards T > 0 and a larger value than T"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_idle", 0) or 0) > 0 and f.idlm,
     "--decode-plan-forwards-idle is wired for LLaDA2.x, Diffusion-Gemma and Nemotron, not I-DLM"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_busy", 0) or 0) != 0 and not (
        0 < int(a.decode_plan_forwards_busy) < int(a.decode_plan_forwards)),
     "--decode-plan-forwards-busy needs --decode-plan-forwards T and a value from 1 to T - 1"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_busy", 0) or 0) > 0 and f.idlm,
     "--decode-plan-forwards-busy is wired for LLaDA2.x, Diffusion-Gemma and Nemotron, not I-DLM"),
    (V, lambda a, f: int(getattr(a, "decode_plan_busy_queue", 0) or 0) < 0,
     "--decode-plan-busy-queue must be >= 0"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_queued", 0) or 0) != 0 and not (
        0 < int(a.decode_plan_forwards) < int(a.decode_plan_forwards_queued)),
     "--decode-plan-forwards-queued needs --decode-plan-forwards T > 0 and a larger value than T"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_queued", 0) or 0) > 0 and f.idlm,
     "--decode-plan-forwards-queued is wired for LLaDA2.x, Diffusion-Gemma and Nemotron, not I-DLM"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_prefill", 0) or 0) != 0 and not (
        0 < int(a.decode_plan_forwards) < int(a.decode_plan_forwards_prefill)),
     "--decode-plan-forwards-prefill needs --decode-plan-forwards T > 0 and a larger value than T"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_prefill", 0) or 0) > 0
     and not a.scheduler_decode_with_prefill,
     "--decode-plan-forwards-prefill needs --scheduler-decode-with-prefill (without it a decode plan has no prefill "
     "rows)"),
    (V, lambda a, f: int(getattr(a, "decode_plan_prefill_max", 0) or 0) < 0
     or (int(getattr(a, "decode_plan_prefill_max", 0) or 0) > 0
         and int(getattr(a, "decode_plan_forwards_prefill", 0) or 0) <= 0),
     "--decode-plan-prefill-max needs --decode-plan-forwards-prefill and a value >= 0"),
    (V, lambda a, f: int(getattr(a, "decode_plan_forwards_prefill", 0) or 0) > 0 and f.idlm,
     "--decode-plan-forwards-prefill is wired for LLaDA2.x, Diffusion-Gemma and Nemotron, not I-DLM"),
    (V, lambda a, f: bool(os.environ.get("FLUX_DECODE_TRACE")) and int(a.decode_plan_forwards) > 0,
     "FLUX_DECODE_TRACE records one block per row and plan: run it without --decode-plan-forwards (with plans every "
     "request would fail)"),
    (V, lambda a, f: a.scheduler_decode_with_prefill and a.scheduler_mixed_prefill_decode,
     "--scheduler-decode-with-prefill and --scheduler-mixed-prefill-decode exclude each other"),
    (V, lambda a, f: a.request_policy == "oracle" and not a.policy_oracle,
     "--request-policy oracle requires --policy-oracle"),
    (V, lambda a, f: a.policy_blend and (a.request_policy != "srpt" or not a.policy_profile),
     "--policy-blend requires --request-policy srpt and --policy-profile"),
    (V, lambda a, f: a.policy_blend_weights is not None and not a.policy_blend,
     "--policy-blend-weights requires --policy-blend"),
    (V, lambda a, f: a.policy_estimate != "mean" and (a.request_policy != "srpt" or not a.policy_profile
                                                       or a.policy_prior_table),
     "--policy-estimate gittins / cvar requires --request-policy srpt and --policy-profile, without "
     "--policy-prior-table"),
    (V, lambda a, f: a.policy_prior_table and (a.request_policy != "srpt" or not a.policy_profile
                                                or a.policy_prior != "static"),
     "--policy-prior-table requires --request-policy srpt and --policy-profile, and the static --policy-prior"),
    (V, lambda a, f: (getattr(a, "policy_first_step", False) or float(getattr(a, "policy_unmasked_factor", 1.0)) != 1.0)
     and (a.request_policy != "srpt" or not a.policy_mask_profile),
     "--policy-first-step and --policy-unmasked-factor require --request-policy srpt and --policy-mask-profile"),
    (V, lambda a, f: not float(getattr(a, "policy_unmasked_factor", 1.0)) >= 1.0,
     "--policy-unmasked-factor must be at least 1, got {a.policy_unmasked_factor}"),
    (V, lambda a, f: a.enable_prefix_cache and (a.scheduler_policy != "paged" or a.attention_backend != "fa4"),
     "--enable-prefix-cache requires --scheduler-policy paged and --attention-backend fa4"),
    (V, lambda a, f: a.enable_prefix_cache and f.other,
     "--enable-prefix-cache supports LLaDA2.x only (block-causal prefill from position 0)"),
    (V, lambda a, f: a.enable_prefix_cache and int(a.page_size or a.block_length) != int(a.block_length),
     "--enable-prefix-cache needs page = block (a cached page must be a whole block), got page {a.page_size} and "
     "block {a.block_length}"),
    (V, lambda a, f: a.policy_prefill_cost is not None and a.request_policy not in ("srpt", "oracle")
     and not (a.request_policy == "spf" and a.policy_boost),
     "--policy-prefill-cost requires --request-policy srpt or oracle, or spf with --policy-boost"),
    _parse("policy_prefill_cost", parse_prefill_cost),
    (V, lambda a, f: a.policy_row_contention is not None and (a.request_policy not in ("srpt", "oracle")
                                                               or a.policy_prefill_cost is None),
     "--policy-row-contention requires --request-policy srpt or oracle with --policy-prefill-cost"),
    (V, lambda a, f: a.policy_row_contention is not None and (a.policy_session is not None
                                                               or a.policy_estimate != "mean"),
     "--policy-row-contention prices the mean estimate of requests (no --policy-session, --policy-estimate mean)"),
    _parse("policy_row_contention", lambda value: parse_row_contention(value, 1)),
    (V, lambda a, f: int(a.kv_host_pages) < 0, "--kv-host-pages must be >= 0, got {a.kv_host_pages}"),
    # --fa4-split-kv-min-len reaches the FA4 runners of LLaDA2.x and Nemotron; any other runner would ignore it
    (V, lambda a, f: int(a.fa4_split_kv_min_len) > 0 and (
        a.attention_backend != "fa4" or f.gemma or f.idlm
        or (f.nemotron and a.parallel_decoding == "self_speculation")),
     "--fa4-split-kv-min-len needs --attention-backend fa4 and LLaDA2.x or Nemotron's threshold decoding (the runners "
     "whose decode graphs split the KV)"),
    (V, lambda a, f: f.nemotron and a.attention_backend == "flashinfer" and a.kv_cache_dtype == "fp8_e4m3",
     "Nemotron's FlashInfer attention serves a BF16 KV cache only, not fp8_e4m3; an FP8 KV cache needs "
     "--attention-backend fa4"),
    (V, lambda a, f: int(a.kv_host_pages) > 0 and (a.scheduler_policy != "paged"
                                                   or (a.attention_backend != "fa4" and not _gemma_tier(a, f))
                                                   or (f.gemma and not _gemma_tier(a, f))
                                                   or (f.nemotron and not _nemotron_tier(a, f)) or f.idlm),
     "--kv-host-pages needs --scheduler-policy paged and LLaDA2.x or Nemotron's threshold decoding on "
     "--attention-backend fa4, or Diffusion-Gemma with --gemma-paged-kv (the runners that copy KV pages to and from "
     "the host)"),
    # the native admission checks a request's first chunk only: under long prompts the scheduler retracts every
    # resident, none fits back, and it runs empty plans forever without an error
    (V, lambda a, f: int(a.kv_host_pages) > 0 and a.kv_admission != "memory",
     "--kv-host-pages needs --kv-admission memory (the admission that keeps room for retracted requests to come "
     "back)"),
    (V, lambda a, f: a.retract_by_priority and ((int(a.kv_host_pages) <= 0 and not a.preempt_recompute)
                                                 or (a.request_policy not in ("srpt", "oracle", "spf")
                                                     and a.policy_session is None)),
     "--retract-by-priority needs --kv-host-pages or --preempt-recompute, and --request-policy srpt, oracle or spf or "
     "a --policy-session order"),
    (V, lambda a, f: a.gemma_paged_kv and (not f.gemma or a.scheduler_policy != "paged"),
     "--gemma-paged-kv needs Diffusion-Gemma with --scheduler-policy paged"),
    (V, lambda a, f: a.gemma_full_k_from_v and not f.gemma,
     "--gemma-full-k-from-v is for Diffusion-Gemma"),
    (V, lambda a, f: a.gemma_full_attention_fp8 and (not f.gemma or a.kv_cache_dtype != "fp8_e4m3"),
     "--gemma-full-attention-fp8 is for Diffusion-Gemma with --kv-cache-dtype fp8_e4m3"),
    (V, lambda a, f: a.gemma_full_attention_fp8 and a.gemma_full_k_from_v,
     "--gemma-full-attention-fp8 does not combine with --gemma-full-k-from-v"),
    (V, lambda a, f: a.gemma_full_mla and not a.gemma_full_k_from_v,
     "--gemma-full-mla needs --gemma-full-k-from-v (MLA reads its 128-wide K cache)"),
    (V, lambda a, f: a.gemma_full_mla and a.kv_cache_dtype == "fp8_e4m3",
     "--gemma-full-mla runs the BF16 cache (the 2CTA MLA kernel has no E4M3 path)"),
    (V, lambda a, f: a.gemma_mixed_graphs
     and (not f.gemma or not a.use_decode_cuda_graph or a.gemma_sliding_attention != "fa4"
          or not a.gemma_full_k_from_v),
     "--gemma-mixed-graphs needs Diffusion-Gemma with --use-decode-cuda-graph, --gemma-sliding-attention fa4 and "
     "--gemma-full-k-from-v (each layer must take each row's causality in a graph)"),
    (V, lambda a, f: (a.gemma_window_kv or int(a.gemma_kv_budget_pages) > 0) and not a.gemma_paged_kv,
     "--gemma-window-kv and --gemma-kv-budget-pages need --gemma-paged-kv"),
    (V, lambda a, f: not a.gemma_window_kv and (int(a.gemma_window_pages) > 0 or int(a.gemma_window_host_pages) > 0),
     "--gemma-window-pages and --gemma-window-host-pages need --gemma-window-kv"),
    (V, lambda a, f: int(a.gemma_kv_budget_pages) > 0 and int(a.scheduler_num_device_pages or 0) > 0,
     "--gemma-kv-budget-pages sizes the scheduler's pages: give it or --scheduler-num-device-pages"),
    # auto without a table takes the one shipped for the GPU (the runner resolves it, FA4 where there is none)
    (V, lambda a, f: bool(a.fp8_attention_table) and a.fp8_attention_kernel != "auto" and not f.gemma,
     "--fp8-attention-table needs --fp8-attention-kernel auto"),
    (V, lambda a, f: a.fp8_attention_kernel in ("fi8", "auto") and a.kv_cache_dtype != "fp8_e4m3",
     "--fp8-attention-kernel {a.fp8_attention_kernel} needs --kv-cache-dtype fp8_e4m3"),
    # Gemma: its sliding layers take the kernel (normalize_fp8_kernel sets them, unless another kernel was given)
    (V, lambda a, f: f.gemma and a.fp8_attention_kernel in ("fi8", "auto") and a.gemma_sliding_attention != "fi8",
     "--fp8-attention-kernel fi8 sets --gemma-sliding-attention fi8; give one of them"),
    # fa4 / auto take the cache the GPU's FA4 reads, which the runner checks: E4M3 on SM120, BF16 on SM100
    (V, lambda a, f: a.gemma_sliding_attention != "flashinfer" and not f.gemma,
     "--gemma-sliding-attention {a.gemma_sliding_attention} needs Diffusion-Gemma"),
    (V, lambda a, f: a.gemma_sliding_attention == "fi8" and a.kv_cache_dtype != "fp8_e4m3",
     "--gemma-sliding-attention fi8 needs --kv-cache-dtype fp8_e4m3 (FlashInfer's SM120 FP8 FMHA)"),
    (V, lambda a, f: a.gemma_sliding_attention == "auto" and not a.gemma_sliding_table,
     "--gemma-sliding-attention auto needs --gemma-sliding-table"),
    (V, lambda a, f: a.gemma_sliding_table and a.gemma_sliding_attention in ("flashinfer", "fi8"),
     "--gemma-sliding-table needs --gemma-sliding-attention auto or fa4"),
    (V, lambda a, f: a.preempt_recompute and (not a.gemma_paged_kv or int(a.kv_host_pages) > 0),
     "--preempt-recompute needs --gemma-paged-kv (the runner that keeps a preempted request's canvas) and no "
     "--kv-host-pages"),
    (V, lambda a, f: a.preempt_discard_canvas and not a.preempt_recompute,
     "--preempt-discard-canvas is an ablation of --preempt-recompute"),
    (V, lambda a, f: a.kv_admission == "memory" and a.scheduler_policy != "paged",
     "--kv-admission memory needs --scheduler-policy paged"),
    (V, lambda a, f: a.kv_admission == "memory" and a.preempt_recompute,
     "--kv-admission memory excludes --preempt-recompute (both admit on their own)"),
    (V, lambda a, f: a.kv_admission == "predictive" and (a.scheduler_policy != "paged" or a.request_policy is None
                                                          or not a.policy_profile),
     "--kv-admission predictive needs --scheduler-policy paged, a --request-policy and --policy-profile (the kNN "
     "model of the remaining blocks)"),
    (V, lambda a, f: a.kv_admission == "predictive" and not 0.0 < float(a.kv_admission_eps) < 1.0,
     "--kv-admission-eps must be in (0, 1), got {a.kv_admission_eps}"),
    (V, lambda a, f: a.policy_context_cost is not None and a.request_policy not in ("srpt", "oracle"),
     "--policy-context-cost requires --request-policy srpt or oracle"),
    _parse("policy_context_cost", parse_context_cost),
    check_session_args,
    (V, lambda a, f: float(a.policy_session_ttl) > 0 and (a.policy_session != "fcfs" or not a.enable_prefix_cache),
     "--policy-session-ttl needs --policy-session fcfs (Continuum's order) and --enable-prefix-cache"),
    (V, lambda a, f: a.kv_host_keep_device and int(a.kv_host_pages) <= 0,
     "--kv-host-keep-device needs --kv-host-pages"),
    (V, lambda a, f: a.block_boundary_rows and (a.scheduler_policy != "paged" or a.request_policy is None
                                                or int(a.decode_plan_forwards) <= 0),
     "--block-boundary-rows needs --scheduler-policy paged, a --request-policy and --decode-plan-forwards > 0 (plans "
     "that can end inside a block)"),
    (V, lambda a, f: a.decode_fuse_commit and (a.scheduler_policy != "paged" or int(a.decode_plan_forwards) <= 0),
     "--decode-fuse-commit needs --scheduler-policy paged and --decode-plan-forwards > 0 (a plan's forwards carry the "
     "next blocks' first steps)"),
    (V, lambda a, f: a.decode_fuse_commit and f.nemotron,
     "--decode-fuse-commit is not for Nemotron-Labs-Diffusion: its next block starts from a token sampled from the "
     "commit forward's logits, so that block cannot take a step in the forward that commits"),
    (V, lambda a, f: a.decode_fuse_commit and f.idlm,
     "--decode-fuse-commit is for LLaDA2.x and Diffusion-Gemma, not I-DLM"),
    (V, lambda a, f: a.decode_fuse_commit and not f.other and a.attention_backend != "fa4",
     "--decode-fuse-commit with LLaDA2.x needs --attention-backend fa4 (two rows of one request share its KV slot)"),
    (V, lambda a, f: a.decode_fuse_commit and f.gemma and a.gemma_window_kv,
     "--decode-fuse-commit excludes --gemma-window-kv (its window pool evicts pages by each row's start, and a commit "
     "and the next canvas are two rows of one request)"),
    (V, lambda a, f: int(a.decode_fuse_rows) < 0 or (int(a.decode_fuse_rows) > 0 and not a.decode_fuse_commit),
     "--decode-fuse-rows must be >= 0 and needs --decode-fuse-commit"),
    check_step_ms,
    (V, lambda a, f: a.policy_boost and a.request_policy not in ("srpt", "oracle")
     and a.policy_session not in ("srpt", "oracle") and not (a.request_policy == "spf" and a.policy_prefill_cost),
     "--policy-boost requires --request-policy srpt or oracle, or spf with --policy-prefill-cost (SPF's size for the "
     "guard)"),
    (V, lambda a, f: a.policy_boost and a.policy_aging, "--policy-boost excludes --policy-aging"),
    _parse("policy_boost", parse_boost),
    (V, lambda a, f: a.policy_session == "srpt" and not (a.attention_backend == "fa4" and a.decode_plan_forwards),
     "--policy-session srpt requires --attention-backend fa4 with --decode-plan-forwards >= 1 (the LLaDA plans report "
     "the mask vector)"),
    # LLaDA reports the mask vector from its plans of T forwards; Nemotron-Labs-Diffusion from its block loop, which
    # serves one block per plan; Diffusion-Gemma from its serving runner
    (V, lambda a, f: a.policy_mask_profile and (a.request_policy != "srpt" or not (
        (a.attention_backend == "fa4" and (a.decode_plan_forwards or f.nemotron))
        or (f.gemma and a.scheduler_policy == "paged"))),
     "--policy-mask-profile requires --request-policy srpt and --attention-backend fa4 with --decode-plan-forwards "
     ">= 1 (LLaDA) or a Nemotron-Labs-Diffusion model, or Diffusion-Gemma with --scheduler-policy paged"),
    (V, lambda a, f: a.request_policy is not None and a.enable_dp_attention,
     "--request-policy with --enable-dp-attention is not built (the admission vectors gather the embedding table over "
     "the tensor-parallel group)"),
    _check_paged_geometry,
    _check_graph_sizes,
]


def normalize_fp8_kernel(args, family) -> None:
    """Diffusion-Gemma with --fp8-attention-kernel fi8 or auto: its sliding layers take fi8, unless the flags gave
    them another kernel (which ``validate`` refuses)."""
    if family.gemma and args.fp8_attention_kernel in ("fi8", "auto") \
            and args.gemma_sliding_attention in ("flashinfer", "fi8"):
        args.gemma_sliding_attention = "fi8"


def validate(args, family, model_config) -> None:
    """Every cross-flag check of ``fluxserve launch``, in order; raises the first violated rule's error. Pure apart
    from the warnings of flags that the chosen policy does not read."""
    for rule in RULES:
        if rule == "checkpoint":
            reject_unsupported_quantization(model_config)
            check_block_routing_alignment(model_config, args.block_length)
            continue
        if callable(rule):
            rule(args, family)
            continue
        exc, violated, message = rule
        if violated(args, family):
            raise exc(message.format(a=args))
