#!/usr/bin/env bash
set -euo pipefail

# FCFS on one B200 at tp1_gemma_vllm.sh's limit of 32 requests at a time (R = B_f = 32, so nothing is preempted), as
# flux_fcfs_gemma.sh, with the B200's MoE kernels and the current baselines' execution (the 2026-11-08 design: plans of
# 2 forwards with decode with prefill). BF16 KV; NVFP4 experts unless MOE says otherwise.
#   MOE=w4a4 (default)     NVFP4 W4A4 experts on the CUTLASS MoE (--moe-fp4 w4a4 --moe-fp4-backend cutlass): other
#                          outputs than BF16's, GSM8K the same
#   MOE=cutlass            BF16 experts on FlashInfer's CUTLASS MoE (--moe-bf16-backend cutlass), the kernel vLLM runs
#                          for this model on a B200: vLLM's numerics
#   MOE=tuned              BF16 experts on the Triton kernel with its B200 table (--moe-tuned-configs; the table comes
#                          from experiments/vllm/tune_moe_gemma_b200.sbatch)
#   MOE=triton             BF16 experts on the Triton kernel's default tiles (flux_fcfs_gemma.sh's experts)
#   MOE_TACTICS=<file>     the CUTLASS MoE's tactics (--moe-autotune-cache): tuned and written at the first start,
#                          read at the next ones
#   PLANFW=2, DWP=1        forwards per plan and decode with prefill (PLANFW=1 DWP=0: flux_fcfs_gemma.sh's execution)
#   GRAPHBS=all (default)  decode graphs at every row count to B_f (no forward padded to the next power of two);
#                          GRAPHBS="1 2 4 8 16 32" for the powers of two
#   GMU=0.8                --gpu-memory-utilization: the KV pool fills it, so a larger B_f needs a smaller one (at R = B_f
#                          = 64 the eager forwards' activations ran out of memory at 0.8; GSM8K holds ~4 pages a request)
#   POLICY=fs              the request scheduler FS instead of FCFS (flux_fs_gemma_b200.sh): 128 residents share the
#                          forward's rows, ranked by their estimated remaining work (--request-policy srpt with the
#                          model's two profiles, --policy-blend, --policy-row-contention 0.9,5, --retract-by-priority)
#                          and priced with this GPU's and engine's times: BOOSTMS (delta, ms a row-forward), PREFILLCOST
#                          (a,b) and CTXCOST (B), measured on a B200 with these defaults at R = 128, B_f = 32
#                          (capacity.sbatch). Another GPU, or an option here that changes speed, needs its own
#   R=32, BF=$R            residents (--max-num-seqs) and forward rows (--max-forward-batch, B_f); FCFS keeps R = B_f,
#                          so nothing is preempted (POLICY=fs: R=128, BF=32). SCHEDTOK (--max-scheduled-tokens) defaults to max(8192, 256 B_f):
#                          with decode with prefill the decode rows have a budget of their own, a canvas 256 tokens
#   FUSED=1 (default)      the fused layer kernels, --fused-ops all (qkv, norms, gelu, rows, mask, router, sampler,
#                          onepass, attn512: portable Triton, BF16 roundings kept); FUSED=0 for none
#   The defaults (MOE=w4a4 FUSECOMMIT=1 FUSED=1 GRAPHBS=all SLIDING=fa4 KFROMV=1 FULLMLA=1 MIXEDGRAPHS=1) are the
#   fastest configuration measured on a B200. MOE=cutlass gives the same at vLLM's numerics (BF16 experts, BF16 KV;
#   the fused commit keeps the tokens). (Jobs before 2026-11-18 17:30 ran FUSED=0 and the powers of two unless named,
#   jobs before 2026-11-18 23:00 SLIDING=flashinfer, jobs before 2026-11-19 15:00 MOE=cutlass FUSECOMMIT=0 KFROMV=0
#   FULLMLA=0 MIXEDGRAPHS=0 unless named.) FP8 KV takes neither FA4 kernel: with KVFP8=1 the defaults are
#   SLIDING=flashinfer KFROMV=0 FULLMLA=0 MIXEDGRAPHS=0.
#   KVFP8=1                FP8 (E4M3) KV cache, --kv-cache-dtype fp8_e4m3 (changes outputs)
#   GFULL8=1               with KVFP8=1: the full-attention layers on attn512's E4M3 products,
#                          --gemma-full-attention-fp8 (the campaign's GFULL8)
#   KFROMV=1 (default)     the full layers keep K = c*RoPE(V) as RoPE(V) on 128 dims and read a quarter of K,
#                          --gemma-full-k-from-v (on attn512 with split-KV when FULLMLA=0)
#   FUSECOMMIT=1 (default) a converged canvas's commit in the forward of the next canvas's first step,
#                          --decode-fuse-commit [--decode-fuse-rows $FUSEROWS] (tokens unchanged)
#   SLIDING=fa4 (default)  the sliding-window layers on FA4, --gemma-sliding-attention fa4: on a B200 the flash-attn-dllm
#                          fork's head_dim-256 2CTA kernel over the BF16 cache, its 256-token pages read as 128-token TMA
#                          pages (BF16 numerics, another kernel's roundings; needs KVFP8=0); SLIDING=flashinfer: the
#                          sliding layers on FlashInfer, as before 2026-11-18 23:00
#   FULLMLA=1 (default)    with KFROMV=1: the full layers as FA4 MLA on the fork's SM100 2CTA kernel, --gemma-full-mla
#                          (BF16 numerics; needs KVFP8=0)
#   MIXEDGRAPHS=1 (default) forwards with committing rows replay decode graphs of their own, --gemma-mixed-graphs
#                          (needs SLIDING=fa4 and KFROMV=1: each layer takes each row's causality in the graph)
#   TP=1                   tensor parallelism of the server's GPUs (--tp-size = --ep-size = TP: the attention by heads,
#                          the dense MLPs by columns and rows, the experts by expert; CUDA_VISIBLE_DEVICES names them)
#   COMM_ARGS              extra launch flags for TP > 1 (the all-reduce's backend, b200_multi.sbatch's options)
MOE="${MOE:-w4a4}"
TP="${TP:-1}"
read -r -a COMM <<< "${COMM_ARGS:-}"
MOE_TACTICS="${MOE_TACTICS:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
case "$MOE" in
    cutlass) MOE_ARGS=(--moe-bf16-backend cutlass --moe-autotune-cache "$MOE_TACTICS") ;;
    tuned) MOE_ARGS=(--moe-tuned-configs) ;;
    triton) MOE_ARGS=() ;;
    w4a4) MOE_ARGS=(--moe-fp4 w4a4 --moe-fp4-backend cutlass --moe-autotune-cache "$MOE_TACTICS") ;;
    *) echo "MOE must be cutlass, tuned, triton or w4a4, got '$MOE'" >&2; exit 1 ;;
esac
mkdir -p "$(dirname "$MOE_TACTICS")"
SCHED_ARGS=(--decode-plan-forwards "${PLANFW:-2}" --decode-plan-lookahead 2)
if [[ "${DWP:-1}" == 1 ]]; then
    SCHED_ARGS+=(--scheduler-decode-with-prefill)
fi
POLICY_ARGS=()
if [[ "${POLICY:-fcfs}" == fs ]]; then
    R="${R:-128}"
    BF="${BF:-32}"
    PROFILES="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/flux-scheduler/profiles"
    POLICY_ARGS=(--retract-by-priority --request-policy srpt
                 --policy-profile "$PROFILES/profile_gemma_c2k_fi8.npz"
                 --policy-mask-profile "$PROFILES/profile_gemma_c2k_fi8_mask.npz" --policy-blend
                 --policy-boost-step-ms "${BOOSTMS:-2.782}" --policy-prefill-cost "${PREFILLCOST:-0.007844,0.000115}"
                 --policy-context-cost "${CTXCOST:-0.0509}" --policy-row-contention 0.9,5)
elif [[ "${POLICY:-fcfs}" != fcfs ]]; then
    echo "POLICY must be fcfs or fs, got '$POLICY'" >&2; exit 1
fi
R="${R:-32}"
BF="${BF:-$R}"
SCHEDTOK="${SCHEDTOK:-$(( BF * 256 > 8192 ? BF * 256 : 8192 ))}"
if [[ "${GRAPHBS:-all}" == all ]]; then
    read -r -a GRAPH_BS <<< "$(seq -s " " 1 "$BF")"
else
    read -r -a GRAPH_BS <<< "${GRAPHBS:-1 2 4 8 16 32}"
fi
# The attention's defaults follow the cache: BF16 KV takes both SM100 FA4 kernels and mixed graphs, FP8 KV neither.
KVFP8="${KVFP8:-0}"
if [[ "$KVFP8" == 1 ]]; then
    SLIDING="${SLIDING:-flashinfer}"; KFROMV="${KFROMV:-0}"; FULLMLA="${FULLMLA:-0}"
else
    SLIDING="${SLIDING:-fa4}"; KFROMV="${KFROMV:-1}"; FULLMLA="${FULLMLA:-$KFROMV}"
fi
if [[ "$SLIDING" == fa4 && "$KFROMV" == 1 && "$KVFP8" != 1 ]]; then
    MIXEDGRAPHS="${MIXEDGRAPHS:-1}"
else
    MIXEDGRAPHS="${MIXEDGRAPHS:-0}"
fi
GEMMA_ARGS=()
[[ "$KVFP8" == 1 ]] && GEMMA_ARGS+=(--kv-cache-dtype fp8_e4m3)
[[ "${GFULL8:-0}" == 1 ]] && GEMMA_ARGS+=(--gemma-full-attention-fp8)
[[ "$KFROMV" == 1 ]] && GEMMA_ARGS+=(--gemma-full-k-from-v)
[[ "$FULLMLA" == 1 ]] && GEMMA_ARGS+=(--gemma-full-mla)
[[ "$MIXEDGRAPHS" == 1 ]] && GEMMA_ARGS+=(--gemma-mixed-graphs)
[[ "$SLIDING" != flashinfer ]] && GEMMA_ARGS+=(--gemma-sliding-attention "$SLIDING")
if [[ "${FUSECOMMIT:-1}" == 1 ]]; then
    GEMMA_ARGS+=(--decode-fuse-commit)
    [[ "${FUSEROWS:-0}" != 0 ]] && GEMMA_ARGS+=(--decode-fuse-rows "$FUSEROWS")
fi
GRAPH_ARGS=(--use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs "${GRAPH_BS[@]}")
[[ "${GRAPHS:-1}" == 0 ]] && GRAPH_ARGS=()          # GRAPHS=0: every forward eager
FUSED_ARGS=()
if [[ "${FUSED:-1}" == 1 ]]; then
    FUSED_ARGS=(--fused-ops all)
fi

exec fluxserve launch \
    --model google/diffusiongemma-26B-A4B-it \
    --host 127.0.0.1 \
    --port "${PORT:-8001}" \
    --tp-size "$TP" --dp-size 1 --ep-size "$TP" \
    --gpu-memory-utilization "${GMU:-0.8}" \
    --max-num-seqs "$R" \
    --max-forward-batch "$BF" \
    --max-model-len 32768 \
    --max-scheduled-tokens "$SCHEDTOK" \
    --block-length 256 --canvas-length 256 --page-size 256 \
    --attention-backend flashinfer \
    --kv-cache-layout paged \
    --scheduler-policy paged \
    "${GRAPH_ARGS[@]}" \
    --gemma-fused-sampler \
    --gemma-paged-kv \
    --preempt-recompute \
    "${SCHED_ARGS[@]}" \
    "${FUSED_ARGS[@]}" \
    "${GEMMA_ARGS[@]}" \
    "${MOE_ARGS[@]}" \
    "${POLICY_ARGS[@]}" \
    "${COMM[@]}"
