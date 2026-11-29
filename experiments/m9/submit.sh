#!/usr/bin/env bash
# B200 Diffusion-Gemma: FCFS capacity reference, then paired FCFS/FS load sweeps.
#
# Required before either phase: HF_HOME, M9_PARTITION, SBATCH_ACCOUNT,
# M9_CODE (the checkout to execute), M9_SITE (native scheduler built from that
# checkout), and reconstructed experiments/data/{chat,reasoning}/ pools.
# Optional: FLUX_PY, M9_TIME, M9_SIF, M9_DATA_ROOT, M9_ARR_DIR,
# M9_OUTPUT_ROOT.
#
#   export HF_HOME=<checkpoint cache> SBATCH_ACCOUNT=<allocation>
#   M9_PARTITION=<B200 partition> M9_CODE=<checkout> M9_SITE=<native site> \
#     bash experiments/m9/submit.sh capacity chat
#   # Read the resulting *_cap.summary; generate B200 arrivals:
#   <python with numpy> experiments/m9/make_arrivals.py chat --capacity-summary <*_cap.summary>
#   # Supply B200-measured delta, prefill_cost and ctxcost files, then:
#   M9_PARTITION=<B200 partition> M9_CODE=<checkout> M9_SITE=<native site> \
#     M9_PROFILE=<file> M9_MASK_PROFILE=<file> M9_DELTA=<file> \
#     M9_PREFILL_COST=<file> M9_CTX_COST=<file> \
#     bash experiments/m9/submit.sh compare chat
# Set DRY=1 to print the lane and sbatch command without submitting.
set -euo pipefail

usage='usage: submit.sh capacity|compare chat|reasoning'
phase=${1:?usage: submit.sh capacity|compare chat|reasoning}
workload=${2:?usage: submit.sh capacity|compare chat|reasoning}
case "$phase:$workload" in
  capacity:chat|capacity:reasoning|compare:chat|compare:reasoning) ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
M9_SIF=${M9_SIF:-/blue/juwang.ucf/yo493393.ucf/flux-cu130-sm100.sif}
export FLUX_SIF=${FLUX_SIF:-$M9_SIF} FLUX_PY=${FLUX_PY:-python3}
source "$script_dir/../setup_env.sh"
: "${M9_PARTITION:?set M9_PARTITION to the B200 Slurm partition}"
: "${SBATCH_ACCOUNT:?set SBATCH_ACCOUNT}"
: "${M9_CODE:?set M9_CODE to the clean commit checkout to run}"
: "${M9_SITE:?set M9_SITE to its native scheduler site}"
M9_DATA_ROOT=${M9_DATA_ROOT:-$FLUX_EXP_ROOT/data}
M9_ARR_DIR=${M9_ARR_DIR:-$script_dir/inputs/$workload/arr_sweep}
M9_OUTPUT_ROOT=${M9_OUTPUT_ROOT:-$script_dir/runs}
export M9_SIF M9_CODE M9_SITE M9_DATA_ROOT M9_ARR_DIR M9_OUTPUT_ROOT

require_file() {
  [[ -s "$1" ]] || { echo "missing or empty: $1" >&2; exit 1; }
}

validate_checkout() {
  local tree
  M9_COMMIT=$(git -C "$M9_CODE" rev-parse HEAD)
  [[ -z "$(git -C "$M9_CODE" status --porcelain --untracked-files=no)" ]] || {
    echo "M9_CODE has tracked local changes: $M9_CODE" >&2; exit 1;
  }
  tree=$(git -C "$M9_CODE" rev-parse HEAD:flux-scheduler)
  grep -qx "flux-scheduler tree $tree" "$M9_SITE/BUILT_FROM" || {
    echo "M9_SITE was not built from M9_CODE's flux-scheduler" >&2; exit 1;
  }
}

validate_inputs() {
  local path
  for path in "$M9_SIF" "$M9_CODE/python/fluxserve/cli/app.py" \
              "$M9_CODE/tools/sched/online_client.py" "$M9_SITE/BUILT_FROM" \
              "$M9_DATA_ROOT/$workload/${workload}_eval.jsonl" \
              "$M9_DATA_ROOT/warmup.jsonl"; do
    require_file "$path"
  done
  [[ -r "$script_dir/../m8/fused/inside_ov17.sh" ]] || { echo "missing lane script" >&2; exit 1; }
  [[ -r "$script_dir/one_gpu.sbatch" ]] || { echo "missing batch script" >&2; exit 1; }
  validate_checkout
}

validate_comparison_inputs() {
  local path name
  : "${M9_PROFILE:?set M9_PROFILE to the Gemma request profile}"
  : "${M9_MASK_PROFILE:?set M9_MASK_PROFILE to the Gemma mask profile}"
  : "${M9_DELTA:?set M9_DELTA to B200-measured delta.txt}"
  : "${M9_PREFILL_COST:?set M9_PREFILL_COST to B200-measured prefill_cost.txt}"
  : "${M9_CTX_COST:?set M9_CTX_COST to B200-measured ctxcost.txt}"
  for path in "$M9_PROFILE" "$M9_MASK_PROFILE" "$M9_DELTA" "$M9_PREFILL_COST" "$M9_CTX_COST"; do
    require_file "$path"
  done
  for name in "${schedule_names[@]}"; do
    require_file "$M9_ARR_DIR/$name.npy"
  done
}

join_words() {
  local IFS=' '
  printf '%s' "$*"
}

# No sm_120-only FP8 attention table, RTX PRO 6000 MoE table, or fixed 1088-page pool.
# Both arms use BF16 weights/experts and BF16 KV on the same B200 engine.
engine_entry() {  # resident limit, forwards per plan, decode-with-prefill (0 or 1)
  local -a vars=(
    MODEL=gemma SCHED=paged "MAXSEQ=$1" FWD=32 SCHEDTOK=8192
    MAXLEN=32768 MAXTOK=2048 SEEDREQ=1 GPAGED=1 PREEMPT=1 GFUSED=1
    "PLANFW=$2" LOOKAHEAD=2 "SITE_ALT=$M9_SITE" "SRC_ALT=$M9_CODE"
    "EVAL_DATA=$M9_DATA_ROOT/$workload/${workload}_eval.jsonl" NOPOLICYLOG=1
  )
  if [[ $3 == 1 ]]; then
    vars+=(DWP=1)
  fi
  join_words "${vars[@]}"
}

schedule_entry() {
  join_words "ARRDIR=$M9_ARR_DIR" "SCENS=$schedules" SEEDS=0 NOCAP=1 SCEN_TIMEOUT=5400
}

validate_inputs
if [[ $phase == capacity ]]; then
  # FCFS on FS's execution path gives C for this GPU, model and workload.
  M9_LANES="$(engine_entry 128 2 1) CAP_N=1000 CAP_TIMEOUT=5400 TAGSUF=_m9${workload}cap"
else
  schedule_names=(
    pois_L0.9cW pois_L1.0cW pois_L1.1cW pois_L1.25cW
    pois_L1.5cW pois_L1.75cW pois_L2.0cW
  )
  schedules=$(IFS=,; echo "${schedule_names[*]}")
  validate_comparison_inputs
  # FCFS: R=B_f, one forward per plan, prefill first. FS: R=128, T=2.
  fcfs="$(engine_entry 32 1 0) $(schedule_entry) TAGSUF=_m9${workload}fc"
  fs="$(engine_entry 128 2 1) $(schedule_entry)"
  fs+=" POLICY=srpt PROFILE_NPZ=$M9_PROFILE MASK_PROFILE=$M9_MASK_PROFILE"
  fs+=" BLEND=1 BOOSTMS_FILE=$M9_DELTA PREFILLCOST_FILE=$M9_PREFILL_COST"
  fs+=" CTXCOST_FILE=$M9_CTX_COST ROWCONT=0.9,5 RETRACTPRIO=1"
  fs+=" TAGSUF=_m9${workload}fs"
  M9_LANES="$fcfs;$fs"
fi
export M9_LANES M9_PHASE=$phase M9_WORKLOAD=$workload M9_COMMIT
time_limit=${M9_TIME:-08:00:00}
log_dir=$M9_OUTPUT_ROOT/logs
cmd=(sbatch --export=ALL --partition "$M9_PARTITION" --account "$SBATCH_ACCOUNT" --gres=gpu:1
     --nodes=1 --ntasks=1 --time "$time_limit" --output "$log_dir/m9_%j.log"
     "$script_dir/one_gpu.sbatch")
printf 'commit: %s\nimage: %s\nphase/workload: %s/%s\nLANES=%s\n' \
  "$M9_COMMIT" "$M9_SIF" "$phase" "$workload" "$M9_LANES"
printf 'command:'; printf ' %q' "${cmd[@]}"; printf '\n'
if [[ -n "${DRY:-}" ]]; then exit 0; fi
mkdir -p "$log_dir"
"${cmd[@]}"
