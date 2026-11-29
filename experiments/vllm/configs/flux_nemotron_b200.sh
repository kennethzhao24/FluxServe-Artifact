#!/usr/bin/env bash
set -euo pipefail

# Nemotron-Labs-Diffusion-14B on one B200 (SM100): one compared algorithm (ARM) on the B200's engine, as
# configs/flux_gemma_b200.sh runs Diffusion-Gemma's. The engine is configs/flux_fcfs_nemotron.sh's B200 defaults:
# diffusion mode (threshold 0.9, blocks and pages of 32 tokens), FP8 KV with every attention call in E4M3 on FA4 (the
# flash-attn-dllm fork's SM100 forward), the paged scheduler, --fused-ops qkv,norms, the masked head with plans, BF16
# linear layers (W8A8 stays off), B_f = 64. A server is one GPU; several are a data-parallel deployment behind
# experiments/vllm/dp_router.py (experiments/gemma/dp_arm.sbatch MODEL=nemotron).
#   ARM=cap      the capacity reference: FS's engine without a request policy (R = 1,024 residents, B_f = 64 rows,
#                plans of 2 forwards, decode with prefill)
#       fcfs     FCFS: R = B_f, one forward a plan, prefill first
#       dws      DWS as published: block-synchronous (no plans: a plan runs every row's block to its end), R = B_f,
#                ranked once at admission by its trained predictor's table, aging 0.1 / 30 s, never refreshed. Nemotron's
#                masked head needs plans (the plan's step applies the head), so DWS runs the full head
#       lo       the Length-Oracle: FCFS's execution, ranked once by the true output length
#       mlfq     MLFQ: R residents, one forward a plan, rows change at block boundaries only
#       fs       FS: ranked by the estimated remaining work, refreshed inside a request (the 854's profiles)
#       oracle   FS's engine ranked by the true remaining forwards (an upper bound, not a baseline)
#   No arm retracts by priority: recompute preemption is Diffusion-Gemma's paged runner's (--preempt-recompute needs
#   --gemma-paged-kv), and Nemotron has no host tier here. R = 1,024 residents of the chat and reasoning pools fit the
#   B200's KV pool (FP8: 80 KiB a token, about 1.4 M tokens at GMU 0.85).
#   BOOSTMS, PREFILLCOST, CTXCOST   fs and oracle: delta (--policy-boost-step-ms), --policy-prefill-cost a,b and
#                --policy-context-cost, measured on a B200 with this engine (experiments/vllm/capacity.sbatch
#                CAP=nemob200); required
#   PROFILE, MASKPROFILE   FS's profiles (default flux-scheduler/profiles/profile_nemotron14_b200_c854[_mask].npz, the 854
#                traced on a B200, experiments/gemma/trace_b200.sbatch MODEL=nemotron); the Length-Oracle reads PROFILE
#                too; DWS reads profile_nemotron14_b200.npz (the 614 of them)
#   PRIORTABLE, ORACLETABLE, ORACLEPROFILE   DWS's or the Length-Oracle's table, the Oracle's table and --policy-profile
#   ROWCONT      --policy-row-contention (fs and oracle, default 0.9,5; empty: none)
#   GRAPHBS      the decode graphs' row counts. Default: every row count to B_f for FS, its Oracle and cap (FS's engine
#                optimization), powers of two to B_f for the baselines (the engine's default; user, 2026-11-21: "只有fs
#                用这个，因为别的论文并没有改这个")
#   PLANFW, LOOKAHEAD   FS's, the Oracle's and cap's forwards a plan (T, default 2) and the KV blocks a row may
#                reserve ahead in a plan (default max(2, T), so that a longer plan does not stop a row at its second
#                block); the baselines keep their own (one forward a plan, or block by block)
#   PLANIDLE     FS's, the Oracle's and cap's forwards a plan while its decode rows leave forward rows free
#                (--decode-plan-forwards-idle, more than T; LOOKAHEAD then defaults to max(2, T, PLANIDLE)); empty
#                (default): every plan runs T. An engine setting of FS's own, as its graphs are
#                (develop_doc/dev_note.md §67)
#   PLANBUSY, PLANBUSYQ   FS's, the Oracle's and cap's forwards a plan with every row taken while at least PLANBUSYQ
#                requests wait outside it (--decode-plan-forwards-busy, fewer than T; --decode-plan-busy-queue, default
#                B_f); with PLANIDLE the plan length follows the load in three steps, e.g. PLANIDLE=4 PLANFW=2 PLANBUSY=1
#   PLANPREFILL  FS's, the Oracle's and cap's forwards of a plan that admits requests (prefill rows in its
#                operation; --decode-plan-forwards-prefill, more than T; after PLANQUEUED, before PLANIDLE and
#                PLANBUSY), e.g. PLANFW=4 PLANPREFILL=8 LOOKAHEAD=4
#   PLANPREFILLMAX  with PLANPREFILL: only plans that admit fewer than this many requests run that length
#                (--decode-plan-prefill-max), e.g. PLANFW=4 PLANPREFILL=8 PLANPREFILLMAX=8 LOOKAHEAD=4: FS's setting
#   PLANQUEUED   FS's, the Oracle's and cap's forwards a plan while more requests are live than R, so that some
#                wait for a resident place (--decode-plan-forwards-queued, more than T; it comes before PLANIDLE
#                and PLANBUSY; LOOKAHEAD then defaults to max(2, T, PLANQUEUED)), e.g. PLANFW=4 PLANQUEUED=8
#   PBATCH=N, PBATCHMS=T   any arm: --prefill-batch N --prefill-batch-wait-ms T (new requests prefilled together)
#   NOPLAN=1     block by block without plans, whatever the arm: the calibration and Oracle traces (FLUX_DECODE_TRACE
#                refuses plans; experiments/gemma/trace_b200.sbatch)
#   HEADMASK     1 (default with plans) or 0: --decode-head-masked; never without plans
#   GRAPHS=0     no decode graphs, every forward eager: the calibration trace (FLUX_TRACE_LAYERS reads forward hooks,
#                which do not fire in a graph replay, and Nemotron's runner replays whatever is captured)
#   NEMOHF       the checkpoint (default nvidia/Nemotron-Labs-Diffusion-14B)
#   R, BF, GMU, MAXLEN, PORT, DRY=1   residents, forward rows, --gpu-memory-utilization (0.85), --max-model-len (8192),
#                the port; DRY=1 prints the command line and stops
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROFILES="$ROOT/flux-scheduler/profiles"
NAME=nemotron14_b200
ARM="${ARM:-cap}"
BF="${BF:-64}"
NEMOHF="${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-14B}"

PLANFW="${PLANFW:-2}"                                               # FS's T (forwards a plan)
PLANIDLE="${PLANIDLE:-}"                                            # FS's forwards a plan with free rows (empty: T)
ahead=$(( PLANFW > 2 ? PLANFW : 2 ))
[[ -n "$PLANIDLE" ]] && (( PLANIDLE > ahead )) && ahead=$PLANIDLE
[[ -n "${PLANQUEUED:-}" ]] && (( PLANQUEUED > ahead )) && ahead=$PLANQUEUED
[[ -n "${PLANPREFILL:-}" ]] && (( PLANPREFILL > ahead )) && ahead=$PLANPREFILL
PLAN=(--scheduler-decode-with-prefill --decode-plan-forwards "$PLANFW"
      --decode-plan-lookahead "${LOOKAHEAD:-$ahead}")                                       # FS's
[[ -n "$PLANIDLE" ]] && PLAN+=(--decode-plan-forwards-idle "$PLANIDLE")
[[ -n "${PLANBUSY:-}" ]] && PLAN+=(--decode-plan-forwards-busy "$PLANBUSY")             # FS's forwards when busy
[[ -n "${PLANBUSYQ:-}" ]] && PLAN+=(--decode-plan-busy-queue "$PLANBUSYQ")
[[ -n "${PLANQUEUED:-}" ]] && PLAN+=(--decode-plan-forwards-queued "$PLANQUEUED")       # FS's forwards while requests wait for a place
[[ -n "${PLANPREFILL:-}" ]] && PLAN+=(--decode-plan-forwards-prefill "$PLANPREFILL")    # FS's forwards of a plan that admits requests
[[ -n "${PLANPREFILLMAX:-}" ]] && PLAN+=(--decode-plan-prefill-max "$PLANPREFILLMAX")   # ... only when it admits fewer than this
ONE=(--decode-plan-forwards 1 --decode-plan-lookahead 2)                                    # one forward, prefill first
POLICY=()
fs_costs() {
    if [[ -z "${BOOSTMS:-}" || -z "${PREFILLCOST:-}" || -z "${CTXCOST:-}" ]]; then
        echo "ARM=$ARM needs BOOSTMS, PREFILLCOST and CTXCOST measured on a B200 with this engine (capacity.sbatch" \
             "CAP=nemob200)" >&2
        exit 1
    fi
    POLICY+=(--policy-boost-step-ms "$BOOSTMS" --policy-prefill-cost "$PREFILLCOST" --policy-context-cost "$CTXCOST")
    local rc="${ROWCONT-0.9,5}"
    [[ -n "$rc" ]] && POLICY+=(--policy-row-contention "$rc")
    return 0
}
prior_arm() {   # <table> <profile>: ranked once by a table (DWS, the Length-Oracle)
    POLICY=(--request-policy srpt --policy-profile "$2" --policy-blend
            --policy-blend-weights 0 --policy-prior-table "${PRIORTABLE:-$1}")
}
case "$ARM" in
    cap)    R="${R:-1024}" ;;
    fcfs)   R="${R:-$BF}"; PLAN=("${ONE[@]}") ;;
    dws)    R="${R:-$BF}"; PLAN=()
            prior_arm "$ROOT/experiments/m8/dws/${NAME}_w3s/prior_table_dws_surface.json" "$PROFILES/profile_$NAME.npz"
            POLICY+=(--policy-aging 0.1/30) ;;
    lo)     R="${R:-$BF}"; PLAN=("${ONE[@]}")
            prior_arm "$ROOT/experiments/m8/lo/$NAME/prior_table_length.json" \
                "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}" ;;
    mlfq)   R="${R:-1024}"; PLAN=("${ONE[@]}"); POLICY=(--request-policy mlfq --block-boundary-rows) ;;
    fs)     R="${R:-1024}"
            POLICY=(--request-policy srpt --policy-profile "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}"
                    --policy-mask-profile "${MASKPROFILE:-$PROFILES/profile_${NAME}_c854_mask.npz}" --policy-blend)
            fs_costs ;;
    oracle) R="${R:-1024}"
            POLICY=(--request-policy oracle --policy-profile "${ORACLEPROFILE:-$PROFILES/profile_${NAME}_c854.npz}"
                    --policy-oracle "${ORACLETABLE:-$ROOT/experiments/m5/oracle/oracle_$NAME.json}")
            fs_costs ;;
    *) echo "unknown ARM '$ARM'" >&2; exit 1 ;;
esac
[[ "${NOPLAN:-0}" == 1 ]] && PLAN=()
[[ -n "${PBATCH:-}" ]] && POLICY+=(--prefill-batch "$PBATCH" --prefill-batch-wait-ms "${PBATCHMS:-200}")
(( R > BF )) && [[ "$ARM" != fs && "$ARM" != oracle && "$ARM" != cap && "$ARM" != mlfq ]] && \
    { echo "ARM=$ARM runs at R = B_f" >&2; exit 1; }
HEAD=()
if (( ${#PLAN[@]} )); then
    [[ "${HEADMASK:-1}" == 1 ]] && HEAD=(--decode-head-masked)
elif [[ "${HEADMASK:-0}" == 1 ]]; then
    echo "HEADMASK=1 needs plans (Nemotron's masked head is the plan's step)" >&2; exit 1
fi
pow2=""; for (( b = 1; b <= BF; b *= 2 )); do pow2+="$b "; done
case "$ARM" in
    fs|oracle|cap) graph_default="$(seq -s " " 1 "$BF")" ;;
    *)             graph_default="$pow2" ;;
esac
read -r -a GRAPH_BS <<< "${GRAPHBS:-$graph_default}"
SCHEDTOK="${SCHEDTOK:-$(( BF * 32 > 4096 ? BF * 32 : 4096 ))}"
GRAPH_ARGS=()
[[ "${GRAPHS:-1}" == 1 ]] && GRAPH_ARGS=(--use-decode-cuda-graph --cuda-graph-decode-mode padded
                                        --cuda-graph-capture-bs "${GRAPH_BS[@]}")

CMD=(${FLUX_LAUNCH:-fluxserve} launch
     --model "$NEMOHF" --host 127.0.0.1 --port "${PORT:-8001}"
     --tp-size 1 --dp-size 1 --ep-size 1 --gpu-memory-utilization "${GMU:-0.85}"
     --max-num-seqs "$R" --max-forward-batch "$BF" --max-model-len "${MAXLEN:-8192}" --max-scheduled-tokens "$SCHEDTOK"
     --block-length 32 --page-size 32 --parallel-decoding threshold --threshold 0.9
     --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged
     "${GRAPH_ARGS[@]}"
     --trust-remote-code
     "${PLAN[@]}" --kv-cache-dtype fp8_e4m3 --fused-ops qkv,norms "${HEAD[@]}"
     "${POLICY[@]}")
if [[ -n "${DRY:-}" ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi
exec "${CMD[@]}"
