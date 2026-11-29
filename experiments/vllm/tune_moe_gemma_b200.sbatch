#!/usr/bin/env bash
#SBATCH --job-name=tune-moe-gemma-b200
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=03:00:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# The fused MoE Triton kernel's tile tables for Diffusion-Gemma's experts on one B200 (tools/moe/tune_moe.py):
# E = 128, N = 704, K = 2816, top-8, GELU (tanh), BF16. The server reads them with --moe-tuned-configs on the Triton
# experts (configs/flux_fcfs_gemma_b200.sh: MOE=tuned). M is a forward's token count: canvases of 256 tokens (1 to 32
# rows), then the eager prefills' sizes. The PRO 6000's table for the same shape is timed on the B200 as a reference.
#
#   cd <repository root> && sbatch experiments/vllm/tune_moe_gemma_b200.sbatch
#
# Writes $OUT/configs/triton_<version>/E=128,N=704,device_name=NVIDIA_B200[_down].json and $OUT/tune.json (every
# time measured), then copies the two tables into this tree's python/fluxserve/backend/layers/moe/fused_moe_triton/
# configs/, where --moe-tuned-configs finds them; review them and add their row to that directory's README.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$REPO/tools/moe/tune_moe.py" ]] || { echo "submit from the repository root ($REPO has no tools/moe)" >&2; exit 1; }
VENV="${FLUX_VENV:-/blue/juwang.ucf/yo493393.ucf/venv/fluxserve}"
OUT="${TUNE_OUT:-/blue/juwang.ucf/$(id -un)/moe_tune/gemma_b200_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
mkdir -p "$OUT"

export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"    # this tree's fluxserve (flux_kernel: the venv's build)
export PYTHONNOUSERSITE=1
TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton-cache-$(id -un)"   # job-local: about 1,700 kernels are compiled
export TRITON_CACHE_DIR
export TUNE_MOE_SHAPE=128,704,2816,8 TUNE_MOE_ACT=gelu_tanh
export TUNE_MOE_M="${TUNE_MOE_M:-256,8192,4096,2048,1024,512,6144,3072,1536,768,128,64,16}"
export TUNE_MOE_REF=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition

hostname; date
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$VENV/bin/python" -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, torch.cuda.get_device_name())"
"$VENV/bin/python" "$REPO/tools/moe/tune_moe.py" "$OUT" "${TUNE_BUDGET_MIN:-150}" | tee "$OUT/tune_summary.json"

DEST="$REPO/python/fluxserve/backend/layers/moe/fused_moe_triton/configs"
shopt -s nullglob
copied=0
for f in "$OUT"/configs/triton_*/"E=128,N=704,device_name="*.json; do
    rel="${f#"$OUT"/configs/}"
    mkdir -p "$DEST/$(dirname "$rel")"
    cp "$f" "$DEST/$rel"
    echo "copied $rel"
    copied=$((copied + 1))
done
(( copied == 2 )) || { echo "expected 2 tables in $OUT/configs, found $copied" >&2; exit 1; }
date
