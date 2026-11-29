#!/usr/bin/env bash
set -euo pipefail

# LLaDA2.x-mini on one GPU: the engine every compared algorithm shares (configs/llada2.x-mini.yaml) and one algorithm
# (ARM) on it, on an RTX PRO 6000 (SM120) or a B200 (SM100). The kernels follow the GPU by themselves
# (--fp8-attention-kernel auto, --moe-fp4-backend auto); experiments/llada/README.md has each arm's flags and what was
# measured. DRY=1 prints the command line.
#   MODEL=llada22          llada20 (LLaDA2.0-mini), llada21 (LLaDA2.1-mini in its card's speed mode) or llada22
#                          (LLaDA2.2-mini); the decoding of each is in its config file
#   ARM=cap                cap     the capacity reference: FS's engine without a request policy (R residents, B_f rows,
#                                  plans of 2 forwards, decode with prefill). The engine measure_capacity.py starts
#                          fcfs    FCFS: R = B_f, one forward a plan, prefill first
#                          dws     DWS as published: block-synchronous (a plan runs every row's block to its end),
#                                  ranked once at admission by its trained predictor's table, aging 0.1 / 30 s, never
#                                  refreshed
#                          lo      the Length-Oracle: DWS's execution, ranked by the true output length
#                          mlfq    MLFQ: R residents, one forward a plan, rows change at block boundaries only
#                          fs      FS: ranked by the estimated remaining work, refreshed inside a request
#                          oracle  FS's engine ranked by the true remaining forwards (an upper bound)
#                          With AGENT=1 also: spf (shortest prompt first), continuum (program-level FCFS with a
#                          time-to-live, SESSION_TTL seconds if given) and plas (Autellix's program-level least
#                          attained service); cap is then call-level FCFS
#   WORKLOAD=chat          chat, reasoning or mixed: delta's default on an RTX PRO 6000 (FS and the Oracle)
#   INPUTS=<inputs.json>   FS's and the Oracle's delta and costs from a capacity run of this model and workload
#                          (experiments/vllm/measure_capacity.py); required on a GPU other than an RTX PRO 6000 unless
#                          BOOSTMS, PREFILLCOST and CTXCOST are given
#   BOOSTMS, PREFILLCOST, CTXCOST   delta (--policy-boost-step-ms), --policy-prefill-cost a,b and
#                          --policy-context-cost one by one (they replace INPUTS' values; the defaults are the RTX PRO
#                          6000's)
#   AGENT=1                the agent workload's engine: B_f 128, a window of 65,536, the prefix cache, the host tier
#                          (KVHOST pages, default 16384), admission by memory, FA4's split KV from 4,096 tokens
#   KVHOSTKEEP=1           AGENT=1: a request written back to the host tier keeps its pages on the device
#                          (--kv-host-keep-device)
#   R, BF                  residents (--max-num-seqs, default 1024; fcfs, dws and lo: B_f) and forward rows
#                          (--max-forward-batch, default 256; 128 with AGENT=1)
#   PROFILE, MASKPROFILE   FS's profiles (default flux-scheduler/profiles/profile_<name>_c854[_mask].npz, the 854
#                          calibration prompts; DWS, the Length-Oracle and the Oracle read profile_<name>.npz)
#   PRIORTABLE, ORACLETABLE  DWS's or the Length-Oracle's table and the Oracle's (defaults: the experiments' tables,
#                          which hold the request ids of experiments/data's pools and serve those prompts only)
#   KVFP8=0                a BF16 KV cache and attention instead of E4M3 (default 1)
#   MOEFP4=0               BF16 experts on the Triton kernel instead of NVFP4 (default w4a4; w4a16 on SM120)
#   FI8TABLE=<json>        another per-forward FP8 attention table than the one shipped for the GPU (SM120)
#   GMU, MAXLEN, SCHEDTOK  --gpu-memory-utilization (0.55; 0.65 with AGENT=1), --max-model-len (32768; 65536 with
#                          AGENT=1), --max-scheduled-tokens (8192)
#   PLANFW, LOOKAHEAD      FS's, the Oracle's and cap's forwards a plan (T, default 2) and the KV blocks a row may run
#                          ahead (default the largest of 2, T and the lengths below: a row ends at most one block a
#                          forward). Unset, fs's and the Oracle's plans on a B200 are FS's B200 plans: PLANFW=4
#                          PLANPREFILL=8 PLANPREFILLMAX=8 LOOKAHEAD=4 PBATCH=16 PBATCHMS=1000 (below)
#   PLANIDLE, PLANBUSY, PLANBUSYQ, PLANQUEUED, PLANPREFILL, PLANPREFILLMAX   the plan length that follows the load
#                          (plan_loop.plan_forwards): --decode-plan-forwards-idle (free forward rows), -busy and
#                          --decode-plan-busy-queue (every row taken and a queue), -queued (requests waiting for a
#                          resident place), -prefill and --decode-plan-prefill-max (a plan that admits fewer than that
#                          many requests), e.g. PLANFW=4 PLANPREFILL=8 PLANPREFILLMAX=8
#   PBATCH=N, PBATCHMS=T   any arm: --prefill-batch N --prefill-batch-wait-ms T (new requests prefilled together; not
#                          with AGENT=1's admission by memory)
#   PORT=8001              the server's port (on 127.0.0.1)
#   FLUX_GPU=rtx6000|b200  the GPU family when nvidia-smi does not name it
#   DRY=1                  print the command line and stop
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROFILES="$ROOT/flux-scheduler/profiles"
MODEL="${MODEL:-llada22}"
ARM="${ARM:-cap}"
WORKLOAD="${WORKLOAD:-chat}"
AGENT="${AGENT:-0}"

gpu="${FLUX_GPU:-}"
if [[ -z "$gpu" ]]; then
    case "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)" in
        *B200*) gpu=b200 ;;
        *"RTX PRO 6000"*) gpu=rtx6000 ;;
        *) echo "unknown GPU: set FLUX_GPU=rtx6000 (SM120) or FLUX_GPU=b200 (SM100)" >&2; exit 1 ;;
    esac
fi
case "$gpu" in rtx6000|b200) ;; *) echo "FLUX_GPU must be rtx6000 or b200, got '$gpu'" >&2; exit 1 ;; esac

# per model: the config file, the profiles' name, and the RTX PRO 6000's delta per workload and costs
case "$MODEL" in
    llada20) CONFIG=llada2.0-mini; NAME=llada20_b32
             declare -A DELTA=([chat]=0.202 [reasoning]=0.206 [mixed]=0.204)
             PREFILL_RTX=0.006415,0.000189; CTX_RTX=0.00606 ;;
    llada21) CONFIG=llada2.1-mini; NAME=llada21_b32s
             declare -A DELTA=([chat]=0.234 [reasoning]=0.244 [mixed]=0.238)
             PREFILL_RTX=0.006316,0.000194; CTX_RTX=0.00622 ;;
    llada22) CONFIG=llada2.2-mini; NAME=llada22_b32
             declare -A DELTA=([chat]=0.243 [reasoning]=0.253 [mixed]=0.245)
             PREFILL_RTX=0.006394,0.000199; CTX_RTX=0.00637 ;;
    *) echo "MODEL must be llada20, llada21 or llada22, got '$MODEL'" >&2; exit 1 ;;
esac
[[ -n "${DELTA[$WORKLOAD]:-}" ]] || { echo "WORKLOAD must be chat, reasoning or mixed, got '$WORKLOAD'" >&2; exit 1; }

# a capacity run's delta and costs (measure_capacity.py's inputs.json); a variable that is set wins
if [[ -n "${INPUTS:-}" ]]; then
    vals=$(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
keys = ("delta_ms", "prefill_cost", "context_cost")
missing = [k for k in keys if d.get(k) is None]
if missing:
    sys.exit(f"INPUTS={sys.argv[1]} has no " + ", ".join(missing))
print(*(d[k] for k in keys))' "$INPUTS") || exit 1
    read -r in_delta in_prefill in_ctx <<< "$vals"
    : "${BOOSTMS:=$in_delta}" "${PREFILLCOST:=$in_prefill}" "${CTXCOST:=$in_ctx}"
fi

# the engine: the config file, and what this run changes in it
ENGINE=(--config "$ROOT/configs/$CONFIG.yaml")
if [[ "$AGENT" == 1 ]]; then
    BF="${BF:-128}"; : "${GMU:=0.65}" "${MAXLEN:=65536}"
else
    BF="${BF:-256}"
fi
[[ -n "${GMU:-}" ]] && ENGINE+=(--gpu-memory-utilization "$GMU")
[[ -n "${MAXLEN:-}" ]] && ENGINE+=(--max-model-len "$MAXLEN")
[[ -n "${SCHEDTOK:-}" ]] && ENGINE+=(--max-scheduled-tokens "$SCHEDTOK")
[[ "${KVFP8:-1}" == 1 ]] || ENGINE+=(--kv-cache-dtype auto --fp8-attention-kernel fa4)
[[ "${KVFP8:-1}" == 1 && -n "${FI8TABLE:-}" ]] && ENGINE+=(--fp8-attention-table "$FI8TABLE")
MOEFP4="${MOEFP4:-w4a4}"
if [[ "$MOEFP4" == 0 ]]; then
    ENGINE+=(--moe-fp4 none)
elif [[ "$MOEFP4" != w4a4 ]]; then
    ENGINE+=(--moe-fp4 "$MOEFP4")
fi
[[ "$AGENT" == 1 ]] && ENGINE+=(--fa4-split-kv-min-len 4096 --kv-host-pages "${KVHOST:-16384}"
                                --kv-admission memory --enable-prefix-cache)
[[ "$AGENT" == 1 && "${KVHOSTKEEP:-0}" == 1 ]] && ENGINE+=(--kv-host-keep-device)

# the scheduler's execution and the request policy, per arm
# FS's plans on a B200 (2026-11-25), for fs and the Oracle: FS's setting of 56f5bf2 (T 4, 8 in a plan that admits
# fewer than 8 requests, four blocks ahead) and prefill batching, which holds new requests only while every resident
# place is taken (16 of them or 1,000 ms; not with AGENT=1's admission by memory, which refuses it). On LLaDA2.0-mini
# (chat, Poisson): mean E2E -22% at 1.5 C and -25% at 0.9 C against T 2, GSM8K 0.903 against 0.901, and the same
# texts one request at a time. cap, the baselines and the RTX PRO 6000's lines keep plans of 2. Any variable below
# that is set wins.
if [[ "$gpu" == b200 && ( "$ARM" == fs || "$ARM" == oracle ) ]]; then
    : "${PLANFW:=4}" "${PLANPREFILL:=8}" "${PLANPREFILLMAX:=8}" "${LOOKAHEAD:=4}"
    if [[ "$AGENT" != 1 ]]; then
        : "${PBATCH:=16}" "${PBATCHMS:=1000}"
    fi
fi
PLANFW="${PLANFW:-2}"                                                # FS's T (forwards a plan)
ahead=$(( PLANFW > 2 ? PLANFW : 2 ))                                 # a row ends at most one block a forward
for longer in "${PLANIDLE:-}" "${PLANQUEUED:-}" "${PLANPREFILL:-}"; do
    [[ -n "$longer" ]] && (( longer > ahead )) && ahead=$longer
done
ahead="${LOOKAHEAD:-$ahead}"
PLAN=(--scheduler-decode-with-prefill --decode-plan-forwards "$PLANFW")                    # FS's
(( ahead != 2 )) && PLAN+=(--decode-plan-lookahead "$ahead")                                # 2: the default
[[ -n "${PLANIDLE:-}" ]] && PLAN+=(--decode-plan-forwards-idle "$PLANIDLE")            # with free forward rows
[[ -n "${PLANBUSY:-}" ]] && PLAN+=(--decode-plan-forwards-busy "$PLANBUSY")            # every row taken, a queue
[[ -n "${PLANBUSYQ:-}" ]] && PLAN+=(--decode-plan-busy-queue "$PLANBUSYQ")
[[ -n "${PLANQUEUED:-}" ]] && PLAN+=(--decode-plan-forwards-queued "$PLANQUEUED")      # requests wait for a place
[[ -n "${PLANPREFILL:-}" ]] && PLAN+=(--decode-plan-forwards-prefill "$PLANPREFILL")   # a plan that admits requests
[[ -n "${PLANPREFILLMAX:-}" ]] && PLAN+=(--decode-plan-prefill-max "$PLANPREFILLMAX")  # ... fewer than this many
ONE=(--decode-plan-forwards 1)                                       # one forward, prefill first (look-ahead 2)
POLICY=()
fs_costs() {
    if [[ "$gpu" != rtx6000 && ( -z "${BOOSTMS:-}" || -z "${PREFILLCOST:-}" || -z "${CTXCOST:-}" ) ]]; then
        echo "ARM=$ARM on a $gpu needs delta and the costs measured on it: INPUTS=<the capacity run's inputs.json>," \
             "or BOOSTMS, PREFILLCOST and CTXCOST (experiments/vllm/measure_capacity.py measures them)" >&2
        exit 1
    fi
    POLICY+=(--policy-boost-step-ms "${BOOSTMS:-${DELTA[$WORKLOAD]}}" --policy-prefill-cost "${PREFILLCOST:-$PREFILL_RTX}"
             --policy-context-cost "${CTXCOST:-$CTX_RTX}" --policy-row-contention 0.9,5)
}
prior_arm() {   # <table>: ranked once by a table (DWS, the Length-Oracle)
    POLICY=(--request-policy srpt --policy-profile "$PROFILES/profile_$NAME.npz" --policy-blend
            --policy-blend-weights 0 --policy-prior-table "${PRIORTABLE:-$1}")
}
case "$ARM" in
    cap)    R="${R:-1024}" ;;
    fcfs)   R="${R:-$BF}"; PLAN=("${ONE[@]}") ;;
    dws)    R="${R:-$BF}"; PLAN=()
            prior_arm "$ROOT/experiments/m8/dws/${NAME}_w3s/prior_table_dws_surface.json"
            POLICY+=(--policy-aging 0.1/30) ;;
    lo)     R="${R:-$BF}"; PLAN=("${ONE[@]}")
            prior_arm "$ROOT/experiments/m8/lo/$NAME/prior_table_length.json" ;;
    mlfq)   R="${R:-1024}"; PLAN=("${ONE[@]}"); POLICY=(--request-policy mlfq --block-boundary-rows) ;;
    fs)     R="${R:-1024}"
            if [[ "$AGENT" == 1 && ( -z "${PROFILE:-}" || -z "${MASKPROFILE:-}" || -z "${BOOSTMS:-}"
                                    || -z "${PREFILLCOST:-}" || -z "${CTXCOST:-}" ) ]]; then
                echo "ARM=fs with AGENT=1 needs the agent sessions' PROFILE and MASKPROFILE, and BOOSTMS," \
                     "PREFILLCOST and CTXCOST measured on the agent engine" >&2
                exit 1
            fi
            POLICY=(--request-policy srpt --policy-profile "${PROFILE:-$PROFILES/profile_${NAME}_c854.npz}"
                    --policy-mask-profile "${MASKPROFILE:-$PROFILES/profile_${NAME}_c854_mask.npz}" --policy-blend)
            fs_costs ;;
    oracle) R="${R:-1024}"
            POLICY=(--request-policy oracle --policy-profile "$PROFILES/profile_$NAME.npz"
                    --policy-oracle "${ORACLETABLE:-$ROOT/experiments/m5/oracle/oracle_$NAME.json}")
            fs_costs ;;
    spf|continuum|plas)
            [[ "$AGENT" == 1 ]] || { echo "ARM=$ARM belongs to the agent workload: set AGENT=1" >&2; exit 1; }
            R="${R:-1024}"
            case "$ARM" in
                spf)       POLICY=(--request-policy spf) ;;
                continuum) POLICY=(--retract-by-priority --request-policy fcfs --policy-session fcfs)
                           [[ -n "${SESSION_TTL:-}" ]] && POLICY+=(--policy-session-ttl "$SESSION_TTL") ;;
                plas)      POLICY=(--retract-by-priority --request-policy fcfs --policy-session plas) ;;
            esac ;;
    *) echo "unknown ARM '$ARM'" >&2; exit 1 ;;
esac
[[ "$AGENT" == 1 && "$ARM" == fs ]] && POLICY=(--retract-by-priority "${POLICY[@]}")
[[ -n "${PBATCH:-}" ]] && POLICY+=(--prefill-batch "$PBATCH" --prefill-batch-wait-ms "${PBATCHMS:-200}")

CMD=(${FLUX_LAUNCH:-fluxserve} launch "${ENGINE[@]}" --host 127.0.0.1 --port "${PORT:-8001}"
     --max-num-seqs "$R" --max-forward-batch "$BF" "${PLAN[@]}" "${POLICY[@]}")
if [[ -n "${DRY:-}" ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi
exec "${CMD[@]}"
