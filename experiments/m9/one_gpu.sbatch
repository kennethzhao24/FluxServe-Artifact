#!/usr/bin/env bash
# One B200; FCFS and FS run sequentially on the same GPU and prompt order.
set -euo pipefail

: "${FLUX_EXP_ROOT:?source experiments/setup_env.sh before submission}"
: "${HF_HOME:?set HF_HOME}"
: "${M9_SIF:?set M9_SIF}"
: "${M9_LANES:?set M9_LANES}"
: "${M9_CODE:?set M9_CODE}"

if [[ -n "${FLUX_MODULES:-}" ]]; then
  module load $FLUX_MODULES
fi

out=$M9_OUTPUT_ROOT/$M9_PHASE/$M9_WORKLOAD/run_$SLURM_JOB_ID
mkdir -p "$out"
printf '%s\n' "$M9_LANES" > "$out/LANES"
printf '%s\n' "$M9_COMMIT" > "$out/COMMIT"

export APPTAINERENV_FLUX_EXP_ROOT=$FLUX_EXP_ROOT
export APPTAINERENV_HF_HOME=$HF_HOME
export APPTAINERENV_FLUX_KERNEL_CUDA_ARCH=100
runner=(apptainer exec --nv --cleanenv -B "$FLUX_BINDS" --env CUDA_VISIBLE_DEVICES=0 "$M9_SIF")

gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
[[ "$gpu_name" == *B200* ]] || { echo "expected B200, found: $gpu_name" >&2; exit 1; }
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader

run_entry() {
  local entry=$1
  local -a variables
  printf '=== %s\n' "$entry"
  # Each lane variable is one whitespace-delimited KEY=VALUE token.
  read -r -a variables <<< "$entry"
  "${runner[@]}" env PROFILE=1 "${variables[@]}" bash \
    "$FLUX_EXP_ROOT/m8/fused/inside_ov17.sh" 8000 "$out"
}

IFS=';' read -r -a entries <<< "$M9_LANES"
for entry in "${entries[@]}"; do
  [[ -n "$entry" ]] || continue
  run_entry "$entry"
done
