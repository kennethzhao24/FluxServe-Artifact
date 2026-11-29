#!/usr/bin/env bash
set -euo pipefail

# Nemotron-Labs-Diffusion on one GPU, FCFS at R = B_f (nothing is preempted): the research engine's Nemotron lane
# (inside_ov17.sh, MODEL=nemotron) with the current baselines' execution, for a B200 (SM100: the 14B) and an RTX PRO
# 6000 (SM120: the 8B). Diffusion mode without self-speculation: threshold 0.9, blocks and pages of 32 tokens, FA4
# over the paged KV, the paged scheduler, plans of 2 forwards with decode with prefill, decode graphs at every row
# count up to B_f, --fused-ops qkv,norms and the masked head.
#   NEMOHF=<repo>          the checkpoint; by default the GPU's (nemotron_defaults.sh): the 14B on a B200, the 8B on
#                          an RTX PRO 6000 (the paper's Nemotron since 2026-11-08; same architecture)
#   R=64, BF=$R            residents (--max-num-seqs) and forward rows (--max-forward-batch, B_f)
#   KVFP8=1 (default)      the KV cache in E4M3 and every attention call in E4M3 (--kv-cache-dtype fp8_e4m3): on a B200
#                          the flash-attn-dllm fork's FP8 forward, on SM120 flux-kernel's vendored FA4 (first on
#                          PYTHONPATH there); KVFP8=0: BF16 KV and attention
#   FI8=auto               SM120 with KVFP8=1, the default there: --fp8-attention-kernel auto with the RTX PRO 6000
#                          table (fi8 or FA4 per forward); FI8=1: fi8 always; FI8=0: FA4 always. Not on a B200
#   LINFP8=1               the linear layers (QKV and output projections, the MLP) as W8A8 FP8 GEMMs, --linear-fp8 w8a8
#                          (changes every output: check GSM8K); LINFP8BACKEND (--linear-fp8-backend, default scaled_mm).
#                          LINFP8LAYERS=mlp|attention (--linear-fp8-layers): only the MLPs' or only the attention's
#                          projections. Without LINFP8 they are BF16 GEMMs; the vocabulary head is BF16 either way
#   HEADMASK=1 (default)   --decode-head-masked: the plan's step applies the vocabulary head to masked positions only
#   FUSEDOPS=qkv,norms     --fused-ops (default qkv,norms; empty for none)
#   SCHEDTOK               --max-scheduled-tokens, default max(4096, 32 B_f): a decode row takes a block of 32
#   GMU=0.85               --gpu-memory-utilization
#   GRAPHBS=all (default)  decode graphs at every row count to B_f; otherwise a list ("1 2 4 8 16 32 64")
#   GRAPHS=0               no decode graphs (every forward eager: diagnostics that read Python hooks)
#   MAXLEN=8192            --max-model-len
#   PLANFW=2, DWP=1        forwards per plan and decode with prefill
# FA4 on a B200 takes the fork's forward (layers/attention/fa4_sm100.py): rows that commit and rows that denoise as two calls
# into one output, and each forward's later layers replaying its first layer's compiled call. FLUX_FA4_SM100_FORWARD=0
# in the environment keeps flash_attn_varlen_func (two calls and a merge, the interface at every layer), the path
# before 2026-11-19, for comparisons. (This file was flux_fcfs_nemotron_b200.sh in the jobs of 2026-11-19 01:00.)
# shellcheck source=experiments/vllm/configs/nemotron_defaults.sh
source "$(dirname "${BASH_SOURCE[0]}")/nemotron_defaults.sh"     # NEMOHF and FI8 by the GPU
R="${R:-64}"
BF="${BF:-$R}"
SCHEDTOK="${SCHEDTOK:-$(( BF * 32 > 4096 ? BF * 32 : 4096 ))}"
if [[ "${GRAPHBS:-all}" == all ]]; then
    read -r -a GRAPH_BS <<< "$(seq -s " " 1 "$BF")"
else
    read -r -a GRAPH_BS <<< "$GRAPHBS"
fi
SCHED_ARGS=(--decode-plan-forwards "${PLANFW:-2}" --decode-plan-lookahead 2)
[[ "${DWP:-1}" == 1 ]] && SCHED_ARGS+=(--scheduler-decode-with-prefill)
NEMO_ARGS=()
[[ "${KVFP8:-1}" == 1 ]] && NEMO_ARGS+=(--kv-cache-dtype fp8_e4m3)
[[ "${HEADMASK:-1}" == 1 ]] && NEMO_ARGS+=(--decode-head-masked)
FUSEDOPS="${FUSEDOPS-qkv,norms}"
[[ -n "$FUSEDOPS" ]] && NEMO_ARGS+=(--fused-ops "$FUSEDOPS")
if [[ "${LINFP8:-0}" == 1 ]]; then
    NEMO_ARGS+=(--linear-fp8 w8a8 --linear-fp8-backend "${LINFP8BACKEND:-scaled_mm}"
                --linear-fp8-layers "${LINFP8LAYERS:-all}")
fi
case "${FI8:-}" in
    ""|0|off) ;;
    1|fi8) NEMO_ARGS+=(--fp8-attention-kernel fi8) ;;
    auto) FI8TABLE="${FI8TABLE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json}"
          NEMO_ARGS+=(--fp8-attention-kernel auto --fp8-attention-table "$FI8TABLE") ;;
    *) echo "FI8 must be 1 (fi8), auto or 0, got '$FI8'" >&2; exit 1 ;;
esac

GRAPH_ARGS=()
[[ "${GRAPHS:-1}" == 1 ]] && GRAPH_ARGS=(--use-decode-cuda-graph --cuda-graph-decode-mode padded
                                        --cuda-graph-capture-bs "${GRAPH_BS[@]}")
# FLUX_LAUNCH: the launcher, `fluxserve` unless a wrapper of it is given (diag_fp8_linear.py)
exec ${FLUX_LAUNCH:-fluxserve} launch \
    --model "$NEMOHF" \
    --host 127.0.0.1 \
    --port "${PORT:-8001}" \
    --tp-size 1 --dp-size 1 --ep-size 1 \
    --gpu-memory-utilization "${GMU:-0.85}" \
    --max-num-seqs "$R" \
    --max-forward-batch "$BF" \
    --max-model-len "${MAXLEN:-8192}" \
    --max-scheduled-tokens "$SCHEDTOK" \
    --block-length 32 --page-size 32 \
    --parallel-decoding threshold --threshold 0.9 \
    --attention-backend fa4 \
    --kv-cache-layout paged \
    --scheduler-policy paged \
    "${GRAPH_ARGS[@]}" \
    --trust-remote-code \
    "${SCHED_ARGS[@]}" \
    "${NEMO_ARGS[@]}"
