#!/usr/bin/env bash
set -euo pipefail

# Diffusion-Gemma 26B-A4B on one B200 (SM100): one compared algorithm (ARM) on the B200's engine, as
# configs/flux_gemma.sh runs them on an RTX PRO 6000. The engine is configs/flux_fcfs_gemma_b200.sh's defaults, the
# fastest measured on a B200: BF16 KV with the sliding layers on FA4 and the full layers as FA4 MLA (K from V), mixed
# graphs, the fused commit, --fused-ops all, the fused sampler, NVFP4 W4A4 experts on FlashInfer's CUTLASS MoE, decode
# graphs at every row count to B_f, canvases (blocks, pages) of 256 and recompute preemption. A server is one GPU;
# several are a data-parallel deployment behind experiments/vllm/dp_router.py (experiments/gemma/dp_arm.sbatch).
#   ARM=cap      the capacity reference and the light run: FS's engine without a request policy (R = 128 residents,
#                B_f = 32 rows, plans of 2 forwards, decode with prefill)
#       fcfs     FCFS: R = B_f, one forward a plan, prefill first
#       dws      DWS as published: block-synchronous (no plans: a plan runs every row's block to its end; the fused
#                commit needs plans, so it is off), R = B_f, ranked once at admission by its trained predictor's table
#                (MiniLM-L12, the block-by-step surface), aging 0.1 / 30 s, never refreshed
#       lo       the Length-Oracle: FCFS's execution, ranked once by the true output length
#       mlfq     MLFQ: R residents, one forward a plan, rows change at block boundaries only
#       fs       FS: ranked by the estimated remaining work, refreshed inside a request (the 854's profiles)
#       oracle   FS's engine ranked by the true remaining forwards (an upper bound, not a baseline)
#   BOOSTMS, PREFILLCOST, CTXCOST   fs and oracle: delta (--policy-boost-step-ms), --policy-prefill-cost a,b and
#                --policy-context-cost, measured on a B200 with this engine (experiments/vllm/capacity.sbatch
#                CAP=gemmab200); required, as no default is this engine's
#   PROFILE, MASKPROFILE   FS's profiles (default flux-scheduler/profiles/profile_gemma_c2k_fi8_c854[_mask].npz); the
#                Length-Oracle reads the 854's PROFILE too; DWS and the Oracle read profile_gemma_c2k_fi8.npz, the 614
#   PRIORTABLE, ORACLETABLE  DWS's or the Length-Oracle's table and the Oracle's (defaults: the experiments' tables)
#   ORACLEPROFILE  the Oracle's --policy-profile (default the 614's, profile_gemma_c2k_fi8.npz)
#   FSF=1, UNMASKED=K, ESTIMATE=gittins, ROWCONT   fs only (develop_doc/dev_note.md §62.6): --policy-first-step (a request
#                in a plan runs its first denoising step first), --policy-unmasked-factor K (an estimate without the
#                mask vector counts K times), --policy-estimate gittins (needs ROWCONT= empty: the row contention prices
#                the mean only); ROWCONT is --policy-row-contention (fs and oracle, default 0.9,5; empty: none)
#   GRAPHBS      the decode graphs' row counts. Default: every row count to B_f for FS and its Oracle (FS's engine
#                optimization), the engine's default 1 2 4 8 16 32 for the baselines (fcfs, dws, lo, mlfq), which
#                their published systems and the RTX PRO 6000 campaign run (user, 2026-11-21: "只有fs用这个，因为别的论文
#                并没有改这个"); a block-synchronous plan's shrinking forwards then replay the next larger graph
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
#   NOPLAN=1     block by block without plans (and so without the fused commit), whatever the arm: the calibration and
#                Oracle traces (FLUX_DECODE_TRACE refuses plans; experiments/gemma/trace_b200.sbatch)
#   R, BF, GMU, MOE_TACTICS, PORT, DRY=1   residents, forward rows, --gpu-memory-utilization (0.8), the CUTLASS
#                MoE's tactics file (a private copy a server), the port; DRY=1 prints the command line and stops
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROFILES="$ROOT/flux-scheduler/profiles"
NAME=gemma_c2k_fi8
ARM="${ARM:-cap}"
BF="${BF:-32}"
MOE_TACTICS="${MOE_TACTICS:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"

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
FUSE=(--decode-fuse-commit)
POLICY=()
fs_costs() {
    if [[ -z "${BOOSTMS:-}" || -z "${PREFILLCOST:-}" || -z "${CTXCOST:-}" ]]; then
        echo "ARM=$ARM needs BOOSTMS, PREFILLCOST and CTXCOST measured on a B200 with this engine (capacity.sbatch" \
             "CAP=gemmab200)" >&2
        exit 1
    fi
    POLICY+=(--policy-boost-step-ms "$BOOSTMS" --policy-prefill-cost "$PREFILLCOST" --policy-context-cost "$CTXCOST"
             --retract-by-priority)
    local rc="${ROWCONT-0.9,5}"
    [[ -n "$rc" ]] && POLICY+=(--policy-row-contention "$rc")
    return 0
}
prior_arm() {   # <table> <profile>: ranked once by a table (DWS, the Length-Oracle)
    POLICY=(--request-policy srpt --policy-profile "$2" --policy-blend
            --policy-blend-weights 0 --policy-prior-table "${PRIORTABLE:-$1}")
}
case "$ARM" in
    cap)    R="${R:-128}" ;;
    fcfs)   R="${R:-$BF}"; PLAN=("${ONE[@]}") ;;
    dws)    R="${R:-$BF}"; PLAN=(); FUSE=()
            prior_arm "$ROOT/experiments/m8/dws/${NAME}_w3s/prior_table_dws_surface.json" "$PROFILES/profile_$NAME.npz"
            POLICY+=(--policy-aging 0.1/30) ;;
    lo)     R="${R:-$BF}"; PLAN=("${ONE[@]}")
            prior_arm "$ROOT/experiments/m8/lo/gemma_w3/prior_table_length.json" \
                "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}" ;;
    mlfq)   R="${R:-128}"; PLAN=("${ONE[@]}"); POLICY=(--request-policy mlfq --block-boundary-rows) ;;
    fs)     R="${R:-128}"
            POLICY=(--request-policy srpt --policy-profile "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}"
                    --policy-mask-profile "${MASKPROFILE:-$PROFILES/profile_${NAME}_c854_mask.npz}" --policy-blend)
            fs_costs
            [[ "${FSF:-0}" == 1 ]] && POLICY+=(--policy-first-step)
            [[ -n "${UNMASKED:-}" ]] && POLICY+=(--policy-unmasked-factor "$UNMASKED")
            [[ -n "${ESTIMATE:-}" ]] && POLICY+=(--policy-estimate "$ESTIMATE") ;;
    oracle) R="${R:-128}"
            POLICY=(--request-policy oracle --policy-profile "${ORACLEPROFILE:-$PROFILES/profile_$NAME.npz}"
                    --policy-oracle "${ORACLETABLE:-$ROOT/experiments/m5/oracle/oracle_gemma_w3.json}")
            fs_costs ;;
    *) echo "unknown ARM '$ARM'" >&2; exit 1 ;;
esac
[[ "${NOPLAN:-0}" == 1 ]] && { PLAN=(); FUSE=(); }
[[ -n "${PBATCH:-}" ]] && POLICY+=(--prefill-batch "$PBATCH" --prefill-batch-wait-ms "${PBATCHMS:-200}")
(( R > BF )) && [[ "$ARM" != fs && "$ARM" != oracle && "$ARM" != cap && "$ARM" != mlfq ]] && \
    { echo "ARM=$ARM runs at R = B_f" >&2; exit 1; }
case "$ARM" in
    fs|oracle|cap) graph_default="$(seq -s " " 1 "$BF")" ;;
    *)             graph_default="1 2 4 8 16 32" ;;
esac
read -r -a GRAPH_BS <<< "${GRAPHBS:-$graph_default}"
SCHEDTOK="${SCHEDTOK:-$(( BF * 256 > 8192 ? BF * 256 : 8192 ))}"
mkdir -p "$(dirname "$MOE_TACTICS")"

# Tensor and expert parallelism inside the server (default one GPU): TP GPUs, the experts split by expert (EP = TP).
# The plan's length (PLANQUEUED, PLANBUSY) follows rank 0's counts, which go to the other ranks with each plan.
TP="${TP:-1}"
EP="${EP:-$TP}"
COMM=()
[[ -n "${COMM_ARGS:-}" ]] && read -r -a COMM <<< "$COMM_ARGS"
# MOE=w4a4 (default): NVFP4 W4A4 experts; MOE=cutlass: BF16 experts on the same CUTLASS MoE (vLLM's and SGLang's
# numerics, for comparisons with engines that cannot load quantized experts)
case "${MOE:-w4a4}" in
    w4a4)    MOE_ARGS=(--moe-fp4 w4a4 --moe-fp4-backend cutlass --moe-autotune-cache "$MOE_TACTICS") ;;
    cutlass) MOE_ARGS=(--moe-bf16-backend cutlass --moe-autotune-cache "$MOE_TACTICS") ;;
    *) echo "MOE must be w4a4 or cutlass, got '${MOE}'" >&2; exit 1 ;;
esac

CMD=(${FLUX_LAUNCH:-fluxserve} launch
     --model google/diffusiongemma-26B-A4B-it --host 127.0.0.1 --port "${PORT:-8001}"
     --tp-size "$TP" --dp-size 1 --ep-size "$EP" --gpu-memory-utilization "${GMU:-0.8}" "${COMM[@]}"
     --max-num-seqs "$R" --max-forward-batch "$BF" --max-model-len 32768 --max-scheduled-tokens "$SCHEDTOK"
     --block-length 256 --canvas-length 256 --page-size 256
     --attention-backend flashinfer --kv-cache-layout paged --scheduler-policy paged
     --use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs "${GRAPH_BS[@]}"
     --gemma-fused-sampler --gemma-paged-kv --preempt-recompute
     "${PLAN[@]}" --fused-ops all
     --gemma-full-k-from-v --gemma-full-mla --gemma-mixed-graphs --gemma-sliding-attention fa4 "${FUSE[@]}"
     "${MOE_ARGS[@]}"
     "${POLICY[@]}")
if [[ -n "${DRY:-}" ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi
exec "${CMD[@]}"
