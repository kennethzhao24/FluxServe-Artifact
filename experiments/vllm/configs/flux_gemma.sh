#!/usr/bin/env bash
set -euo pipefail

# Diffusion-Gemma 26B-A4B on one RTX PRO 6000 (SM120): the engine every compared algorithm of the main experiments
# shares, and one algorithm (ARM) on it. The command lines are the main experiments' (experiments/m8/rerun/rr_common.sh's
# Gemma engine string as experiments/m8/fused/inside_ov17.sh expands it, RR_BASE=fdfo; experiments/gemma/README.md):
#   ARM=cap                cap     the capacity reference and the light run: FS's engine without a request policy
#                                  (R = 128 residents, B_f = 32 rows, plans of 2 forwards, decode with prefill)
#                          fcfs    FCFS: R = B_f, one forward a plan, prefill first
#                          dws     DWS as published: block-synchronous (no plans: a plan runs every row's block to
#                                  its end), R = B_f, ranked once at admission by its trained predictor's table
#                                  (MiniLM-L12, the block-by-step surface), aging 0.1 / 30 s, never refreshed. The only
#                                  DWS (user, 2026-11-20: "dws不用保留消融，以后就做dws的块同步版本")
#                          lo      the Length-Oracle: FCFS's execution (one forward a plan, prefill first), ranked once
#                                  by the true output length
#                          mlfq    MLFQ: R residents, one forward a plan, rows change at block boundaries only
#                          fs      FS: ranked by the estimated remaining work, refreshed inside a request
#                          oracle  FS's engine ranked by the true remaining forwards (an upper bound, not a baseline)
#   WORKLOAD=chat          chat, reasoning or mixed: delta's default (FS and the Oracle)
#   R, BF                  residents (--max-num-seqs, default 128; fcfs, dws and lo: B_f) and forward rows
#                          (--max-forward-batch, default 32)
#   BOOSTMS, PREFILLCOST, CTXCOST   delta (--policy-boost-step-ms), --policy-prefill-cost a,b and --policy-context-cost
#                          (defaults: flux-scheduler/profiles/costs.json, one RTX PRO 6000 at 472db54; a capacity run of
#                          this checkout gives its own, experiments/gemma/README.md)
#   PROFILE, MASKPROFILE   FS's profiles (default flux-scheduler/profiles/profile_gemma_c2k_fi8_c854[_mask].npz, the 854
#                          calibration prompts); the Length-Oracle reads the 854's PROFILE too (user, 2026-11-20:
#                          "Length-Oracle也用854条"); DWS (its predictor was trained on the 614) and the Oracle read
#                          profile_gemma_c2k_fi8.npz, the 614
#   PRIORTABLE, ORACLETABLE  DWS's or the Length-Oracle's table and the Oracle's (defaults: the experiments' tables;
#                          experiments/m8/lo/gemma_w3/prior_table_length.json is built by
#                          experiments/gemma/build_lo_table.py from FCFS's runs)
#   GMU, MAXLEN, SCHEDTOK, NUMPAGES  --gpu-memory-utilization (0.8), --max-model-len (32768), --max-scheduled-tokens
#                          (8192), --scheduler-num-device-pages (1088)
#   NOGRAPH=1              no decode graphs (FLUX_TRACE_LAYERS' calibration traces need eager forwards)
#   NOPLAN=1               no --decode-plan-forwards (FLUX_DECODE_TRACE records one block a row and refuses plans)
#   DRY=1                  print the command line and stop
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROFILES="$ROOT/flux-scheduler/profiles"
NAME=gemma_c2k_fi8
ARM="${ARM:-cap}"
WORKLOAD="${WORKLOAD:-chat}"
declare -A DELTA=([chat]=5.523 [reasoning]=5.488 [mixed]=5.527)
PREFILL_RTX=0.017254,0.000504; CTX_RTX=0.12901
[[ -n "${DELTA[$WORKLOAD]:-}" ]] || { echo "WORKLOAD must be chat, reasoning or mixed, got '$WORKLOAD'" >&2; exit 1; }
if [[ -z "${FLUX_GPU:-}" ]]; then
    case "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)" in
        *"RTX PRO 6000"*) FLUX_GPU=rtx6000 ;;
        *) FLUX_GPU=other ;;
    esac
fi
[[ "$FLUX_GPU" == rtx6000 ]] || { echo "flux_gemma.sh is the RTX PRO 6000's engine (FLUX_GPU=rtx6000); on a B200 run" \
                                       "configs/flux_fcfs_gemma_b200.sh" >&2; exit 1; }
BF="${BF:-32}"

# the scheduler's execution and the request policy, per arm
PLAN=(--scheduler-decode-with-prefill --decode-plan-forwards 2 --decode-plan-lookahead 2)   # FS's
ONE=(--decode-plan-forwards 1 --decode-plan-lookahead 2)                                    # one forward, prefill first
POLICY=()
fs_costs() {
    POLICY+=(--policy-boost-step-ms "${BOOSTMS:-${DELTA[$WORKLOAD]}}" --policy-prefill-cost "${PREFILLCOST:-$PREFILL_RTX}"
             --policy-context-cost "${CTXCOST:-$CTX_RTX}" --policy-row-contention 0.9,5 --retract-by-priority)
}
prior_arm() {   # <table> <profile>: ranked once by a table (DWS, the Length-Oracle)
    POLICY=(--request-policy srpt --policy-profile "$2" --policy-blend
            --policy-blend-weights 0 --policy-prior-table "${PRIORTABLE:-$1}")
}
case "$ARM" in
    cap)    R="${R:-128}" ;;
    fcfs)   R="${R:-$BF}"; PLAN=("${ONE[@]}") ;;
    dws)    R="${R:-$BF}"; PLAN=()
            prior_arm "$ROOT/experiments/m8/dws/${NAME}_w3s/prior_table_dws_surface.json" "$PROFILES/profile_$NAME.npz"
            POLICY+=(--policy-aging 0.1/30) ;;
    lo)     R="${R:-$BF}"; PLAN=("${ONE[@]}")
            prior_arm "$ROOT/experiments/m8/lo/gemma_w3/prior_table_length.json" \
                "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}" ;;
    mlfq)   R="${R:-128}"; PLAN=("${ONE[@]}"); POLICY=(--request-policy mlfq --block-boundary-rows) ;;
    fs)     R="${R:-128}"
            POLICY=(--request-policy srpt --policy-profile "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}"
                    --policy-mask-profile "${MASKPROFILE:-$PROFILES/profile_${NAME}_c854_mask.npz}" --policy-blend)
            fs_costs ;;
    oracle) R="${R:-128}"
            POLICY=(--request-policy oracle --policy-profile "$PROFILES/profile_$NAME.npz"
                    --policy-oracle "${ORACLETABLE:-$ROOT/experiments/m5/oracle/oracle_gemma_w3.json}")
            fs_costs ;;
    *) echo "unknown ARM '$ARM'" >&2; exit 1 ;;
esac
[[ "${NOPLAN:-0}" == 1 ]] && PLAN=()
(( R > BF )) && [[ "$ARM" != fs && "$ARM" != oracle && "$ARM" != cap && "$ARM" != mlfq ]] && \
    { echo "ARM=$ARM runs at R = B_f" >&2; exit 1; }

CAPBS=(); for (( b = 1; b <= BF; b *= 2 )); do CAPBS+=("$b"); done       # 1 2 4 8 16 32 at B_f 32
GRAPHS=(--use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs "${CAPBS[@]}")
[[ "${NOGRAPH:-0}" == 1 ]] && GRAPHS=()

CMD=(${FLUX_LAUNCH:-fluxserve} launch
     --model google/diffusiongemma-26B-A4B-it --gpu-memory-utilization "${GMU:-0.8}"
     --max-num-seqs "$R" --max-forward-batch "$BF" --max-model-len "${MAXLEN:-32768}"
     --max-scheduled-tokens "${SCHEDTOK:-8192}" --block-length 256 --canvas-length 256 --page-size 256
     --attention-backend flashinfer --kv-cache-layout paged --scheduler-policy paged
     "${GRAPHS[@]}"
     --gemma-fused-sampler --moe-tuned-configs
     "${PLAN[@]}"
     --gemma-paged-kv --scheduler-num-device-pages "${NUMPAGES:-1088}" --preempt-recompute
     --moe-fp4 w4a4 --moe-fp4-backend cutlass --kv-cache-dtype fp8_e4m3 --fused-ops all --gemma-sc-topk 64
     --fp8-attention-kernel auto --gemma-full-attention-fp8
     --host 127.0.0.1 --port "${PORT:-8001}" --tp-size 1 --dp-size 1 --ep-size 1
     "${POLICY[@]}")
if [[ -n "${DRY:-}" ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi
exec "${CMD[@]}"
