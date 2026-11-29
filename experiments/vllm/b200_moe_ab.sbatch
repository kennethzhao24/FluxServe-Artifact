#!/usr/bin/env bash
#SBATCH --job-name=b200-gemma-moe-ab
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=160gb
#SBATCH --time=05:00:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# Diffusion-Gemma's experts on one B200, everything on the same GPU (dev_note 53):
#   1. the CUTLASS experts' GPU test (test_moe_fp4_b12x.py -k on_the_gpu): BF16 and NVFP4 W4A4 against the FP32
#      reference; the first call also JIT-compiles FlashInfer's SM100 CUTLASS MoE module (MAX_JOBS below);
#   2. FluxServe, configs/flux_fcfs_gemma_b200.sh (FCFS, R = B_f = 32, plans of 2, decode with prefill), for each
#      entry of $MOE_LIST, <MOE>[:fo] (":fo": FUSED=1, --fused-ops all; else FUSED=0): GSM8K accuracy (ACC=1) and
#      the Poisson sweep (1-6 req/s, 120 s each), one server each;
#   3. vLLM again (configs/tp1_gemma_vllm.sh), its accuracy and the same sweep, after the first MOE.
#
#   cd <repository root> && sbatch experiments/vllm/b200_moe_ab.sbatch
#
# Outputs: experiments/vllm/outputs/<timestamp>/gsm8k/<config>[_<MOE>]/ (gitignored), and this job's log.
set -uo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$REPO/experiments/vllm/evalscope_fluxserve.sh" ]] || { echo "submit from the repository root" >&2; exit 1; }
cd "$REPO" || exit 1
VENV="${FLUX_VENV:-/blue/juwang.ucf/yo493393.ucf/venv/fluxserve}"
export FLUX_VENV="$VENV"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-14}"       # FlashInfer's JIT build of the CUTLASS MoE
read -r -a MOES <<< "${MOE_LIST:-cutlass triton w4a4}"

hostname; date
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo "=== 1. GPU test of the CUTLASS experts $(date +%T)"
"$VENV/bin/python" -m pytest -q -p no:cacheprovider test/runtime/test_moe_fp4_b12x.py -k on_the_gpu -rs \
    || echo "GPU TEST FAILED (the runs go on; read them with that in mind)"

step=0
for entry in "${MOES[@]}"; do
    step=$((step + 1))
    moe="${entry%%:*}"
    fused=0
    [[ "$entry" == *:fo ]] && fused=1
    tag="$moe"
    (( fused )) && tag="${moe}_fo"
    echo "=== 2.$step FluxServe MOE=$moe FUSED=$fused $(date +%T)"
    # the attention, the graphs and the commit as this A/B ran them (the config's defaults have since become FA4,
    # MLA, mixed graphs at every row count and the fused commit)
    CONFIG=flux_fcfs_gemma_b200 MOE="$moe" FUSED="$fused" TAG="$tag" SWEEP=rate ACC=1 \
        GRAPHBS="1 2 4 8 16 32" SLIDING=flashinfer KFROMV=0 FULLMLA=0 MIXEDGRAPHS=0 FUSECOMMIT=0 \
        bash experiments/vllm/evalscope_fluxserve.sh || echo "FluxServe MOE=$moe failed"
    if (( step == 1 )) && [[ "${SKIP_VLLM:-0}" != 1 ]]; then
        echo "=== 3. vLLM $(date +%T)"
        SWEEP=rate ACC=1 bash experiments/vllm/evalscope_vllm.sh || echo "vLLM failed"
    fi
done
date
