#!/usr/bin/env bash
set -euo pipefail

# LLaDA2.0-flash over several GPUs, the attention and dense layers by tensor parallelism and the experts by expert
# parallelism (TP = EP, default 4), and one algorithm (ARM) on it. The engine is flux_llada.sh's LLaDA2.0-mini engine
# (configs/llada2.0-mini.yaml: its decoding, kernels and scheduler) with the flash checkpoint in place of the mini.
# LLaDA2.0-flash holds 102.9 B parameters, 206 GB in BF16, and --moe-fp4 converts the experts only once each rank has
# loaded its own in BF16 (about 52 GB a rank at EP 4), so it does not fit one GPU. With EP > 1 the NVFP4 experts run on
# FlashInfer's CUTLASS MoE, the backend that takes expert parallelism (b12x does not; on a B200 auto picks CUTLASS
# anyway). FS reads step 4b's profiles of LLaDA2.0-flash (scripts/step4b_flash_profiles.sh) by default and the costs
# from INPUTS; dws, lo and the Oracle need tables of flash's requests that no run has built, and refuse to start
# without them, while cap, fcfs and mlfq need nothing. DRY=1 prints the command line.
#   TP=4, EP=4             --tp-size and --ep-size, equal (FA4's decode graphs need TP = EP, and the NVFP4 experts are
#                          not split by columns); the server takes the first TP GPUs of CUDA_VISIBLE_DEVICES
#   ARM=cap                cap, fcfs, dws, lo, mlfq, fs, oracle as in flux_llada.sh; with AGENT=1 also spf, continuum
#                          and plas
#   PROFILE, MASKPROFILE   fs: its profiles traced on LLaDA2.0-flash (default step 4b's
#                          flux-scheduler/profiles/profile_llada20-flash_b32_c854[_mask].npz; with AGENT=1 the agent
#                          sessions' own, required); dws, lo and oracle: PROFILE, required
#   PRIORTABLE             dws and lo: DWS's or the Length-Oracle's table of LLaDA2.0-flash's requests
#   ORACLETABLE            oracle: the true remaining forwards of LLaDA2.0-flash's requests
#   INPUTS=<inputs.json>   fs and oracle: delta and the costs from a capacity run of this engine
#                          (experiments/vllm/measure_capacity.py), or BOOSTMS, PREFILLCOST and CTXCOST one by one
#   AGENT=1, KVHOST, KVHOSTKEEP=1, SESSION_TTL   the agent workload's engine, as in flux_llada.sh
#   R, BF                  residents (--max-num-seqs, default 1024; fcfs, dws and lo: B_f) and forward rows
#                          (--max-forward-batch, default 256; 128 with AGENT=1)
#   BLOCK                  --block-length (default the config's 32; FluxServe's own flash commands use 64)
#   GMU                    --gpu-memory-utilization (default 0.8: the mini's 0.55 leaves flash a small KV pool)
#   KVFP8=0, MOEFP4=0, FI8TABLE, MAXLEN, SCHEDTOK   as in flux_llada.sh
#   PLANFW, LOOKAHEAD, PLANIDLE, PLANBUSY, PLANBUSYQ, PLANQUEUED, PLANPREFILL, PLANPREFILLMAX, PBATCH, PBATCHMS
#                          as in flux_llada.sh, except that every arm runs plans of 2 unless they are set: FS's B200
#                          plans (T 4) were measured on LLaDA2.0-mini on one GPU
#   PORT=8001              the server's port (on 127.0.0.1)
#   DRY=1                  print the command line and stop
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ARM="${ARM:-cap}"
AGENT="${AGENT:-0}"
TP="${TP:-4}"
EP="${EP:-4}"
[[ "$TP" == "$EP" ]] || { echo "TP ($TP) and EP ($EP) must be equal: FA4's decode graphs need TP = EP" >&2; exit 1; }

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

# the engine: the mini's config file with the flash checkpoint over TP x EP GPUs, and what this run changes in it
ENGINE=(--config "$ROOT/configs/llada2.0-mini.yaml" --model inclusionAI/LLaDA2.0-flash
        --tp-size "$TP" --ep-size "$EP" --dp-size 1)
if [[ "$AGENT" == 1 ]]; then
    BF="${BF:-128}"; : "${MAXLEN:=65536}"
else
    BF="${BF:-256}"
fi
ENGINE+=(--gpu-memory-utilization "${GMU:-0.8}")
[[ -n "${MAXLEN:-}" ]] && ENGINE+=(--max-model-len "$MAXLEN")
[[ -n "${SCHEDTOK:-}" ]] && ENGINE+=(--max-scheduled-tokens "$SCHEDTOK")
[[ -n "${BLOCK:-}" ]] && ENGINE+=(--block-length "$BLOCK")
[[ "${KVFP8:-1}" == 1 ]] || ENGINE+=(--kv-cache-dtype auto --fp8-attention-kernel fa4)
[[ "${KVFP8:-1}" == 1 && -n "${FI8TABLE:-}" ]] && ENGINE+=(--fp8-attention-table "$FI8TABLE")
MOEFP4="${MOEFP4:-w4a4}"
case "$MOEFP4" in
    0)    ENGINE+=(--moe-fp4 none) ;;                                       # BF16 experts on Triton, split by EP
    w4a4) (( EP > 1 )) && ENGINE+=(--moe-fp4-backend cutlass) ;;           # the config's w4a4
    *)    echo "MOEFP4 must be w4a4 (the default) or 0 with EP > 1: --moe-fp4 $MOEFP4 runs on b12x only" >&2; exit 1 ;;
esac
[[ "$AGENT" == 1 ]] && ENGINE+=(--fa4-split-kv-min-len 4096 --kv-host-pages "${KVHOST:-16384}"
                                --kv-admission memory --enable-prefix-cache)
[[ "$AGENT" == 1 && "${KVHOSTKEEP:-0}" == 1 ]] && ENGINE+=(--kv-host-keep-device)

# the scheduler's execution and the request policy, per arm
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
need() {   # <what>... -- <variable>...: inputs this arm reads; -- ends the message (one word without it)
    local what=$1 missing=() v
    shift
    if [[ " $* " == *" -- "* ]]; then
        while [[ "$1" != -- ]]; do what+=" $1"; shift; done
        shift
    fi
    for v; do [[ -n "${!v:-}" ]] || missing+=("$v"); done
    if (( ${#missing[@]} )); then
        echo "ARM=$ARM on LLaDA2.0-flash needs ${missing[*]}: $what" >&2
        exit 1
    fi
}
fs_costs() {
    need "delta and the costs measured on this engine (INPUTS=<the capacity run's inputs.json>;" \
         "experiments/vllm/measure_capacity.py measures them)" -- BOOSTMS PREFILLCOST CTXCOST
    POLICY+=(--policy-boost-step-ms "$BOOSTMS" --policy-prefill-cost "$PREFILLCOST"
             --policy-context-cost "$CTXCOST" --policy-row-contention 0.9,5)
}
prior_arm() {   # ranked once by a table (DWS, the Length-Oracle)
    need "the profile and the table of LLaDA2.0-flash's requests" PROFILE PRIORTABLE
    POLICY=(--request-policy srpt --policy-profile "$PROFILE" --policy-blend
            --policy-blend-weights 0 --policy-prior-table "$PRIORTABLE")
}
case "$ARM" in
    cap)    R="${R:-1024}" ;;
    fcfs)   R="${R:-$BF}"; PLAN=("${ONE[@]}") ;;
    dws)    R="${R:-$BF}"; PLAN=()
            prior_arm
            POLICY+=(--policy-aging 0.1/30) ;;
    lo)     R="${R:-$BF}"; PLAN=("${ONE[@]}")
            prior_arm ;;
    mlfq)   R="${R:-1024}"; PLAN=("${ONE[@]}"); POLICY=(--request-policy mlfq --block-boundary-rows) ;;
    fs)     R="${R:-1024}"
            if [[ "$AGENT" != 1 ]]; then       # step 4b's profiles (the agent workload needs its sessions' own)
                : "${PROFILE:=$ROOT/flux-scheduler/profiles/profile_llada20-flash_b32_c854.npz}"
                : "${MASKPROFILE:=$ROOT/flux-scheduler/profiles/profile_llada20-flash_b32_c854_mask.npz}"
            fi
            need "FS's profiles traced on LLaDA2.0-flash" PROFILE MASKPROFILE
            for f in "$PROFILE" "$MASKPROFILE"; do
                if [[ ! -f "$f" ]]; then
                    echo "ARM=fs: no $f (scripts/step4b_flash_profiles.sh builds it)" >&2
                    exit 1
                fi
            done
            POLICY=(--request-policy srpt --policy-profile "$PROFILE" --policy-mask-profile "$MASKPROFILE"
                    --policy-blend)
            fs_costs ;;
    oracle) R="${R:-1024}"
            need "the profile and the true remaining forwards of LLaDA2.0-flash's requests" PROFILE ORACLETABLE
            POLICY=(--request-policy oracle --policy-profile "$PROFILE" --policy-oracle "$ORACLETABLE")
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
