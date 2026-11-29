#!/usr/bin/env bash
#SBATCH --job-name=capacity
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96gb
#SBATCH --time=01:00:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# The request scheduler's time inputs on this GPU (measure_capacity.py, fit_scheduler_inputs.py): the capacity C, δ,
# the prefill cost a,b and the context cost B of one model, from one server that runs the scheduler's engine under
# FCFS (the scheduler's R and B_f, no request policy): a burst of 1,000 GSM8K prompts at t = 0, then prompts of graded
# lengths one at a time. CAP:
#   gemma   Diffusion-Gemma, configs/flux_fcfs_gemma_b200.sh's defaults at R = 128, B_f = 32; the burst thinks, as
#           the sweeps do
#   gemmartx  Diffusion-Gemma on an RTX PRO 6000 with the main experiments' engine (configs/flux_gemma.sh, ARM=cap,
#           R = 128, B_f = 32); the burst does not think (experiments/gemma/README.md)
#   gemmab200  Diffusion-Gemma on a B200 with the compared algorithms' B200 engine (configs/flux_gemma_b200.sh, ARM=cap,
#           R = 128, B_f = 32); the burst does not think, each request has its own seed (experiments/gemma/README.md)
#   nemo    Nemotron, configs/flux_fcfs_nemotron.sh at R = 1,024; the checkpoint follows the GPU
#           (configs/nemotron_defaults.sh), and B_f with it: 64 for the 14B (a B200), 32 for the 8B (an RTX PRO 6000:
#           add --partition=hpg-rtx6000 --gres=gpu:1 and FLUX_KERNEL_PATH)
#   nemob200  Nemotron-14B on a B200 with the compared algorithms' B200 engine (configs/flux_nemotron_b200.sh, ARM=cap,
#           R = 1,024, B_f = 64); a seed per request (the decoding is greedy: it changes nothing)
#   llada21, llada22, llada20   LLaDA2.x-mini, configs/flux_llada.sh's capacity engine at R = 1,024, B_f = 256
#           (FA4 and the CUTLASS NVFP4 experts on a B200, where LLaDA2.0-mini's chat run is in
#           docs/guides/docker_sm100.md; experiments/llada/README.md)
# R and BF in the environment replace those; CAP_DATA=<file> takes another workload's prompts for the burst (C is a
# workload's; online_client.py's format; experiments/data/ holds the chat, reasoning and mixed pools, whose requests
# do not think), CAP_SEED=<n> the burst's permutation of them (default 0) and CAP_MAX_TOKENS=<n> the requests' output
# cap (default 2,048). Output: experiments/vllm/outputs/capacity_<CAP>_<job>/ (CAP_OUT=<dir> another directory; run
# without Slurm, give each run its own), whose inputs.json holds the values and whose last lines in the job's log are
# the flags.
#   cd <repository root> && CAP=gemma sbatch experiments/vllm/capacity.sbatch
#   CAP=gemma CAP_DATA=experiments/data/chat/chat_eval.jsonl CAP_SEED=1 sbatch experiments/vllm/capacity.sbatch
#   CAP=llada20 CAP_DATA=experiments/data/chat/chat_eval.jsonl CAP_SEED=1 CAP_OUT=runs/capacity_llada20_chat \
#       bash experiments/vllm/capacity.sbatch                   # on a GPU of this shell, without Slurm
set -uo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$REPO_ROOT/experiments/vllm/measure_capacity.py" ]] || { echo "submit from the repository root" >&2; exit 1; }
cd "$REPO_ROOT" || exit 1
CAP="${CAP:?set CAP (gemma, gemmartx, gemmab200, nemo, llada21, llada22 or llada20)}"
# shellcheck source=experiments/vllm/flux_env.sh
source "$REPO_ROOT/experiments/vllm/flux_env.sh" || exit 1
[[ -n "${FLUX_KERNEL_PATH:-}" ]] && export PYTHONPATH="$FLUX_KERNEL_PATH${PYTHONPATH:+:$PYTHONPATH}"
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
export PORT
OUT="${CAP_OUT:-$REPO_ROOT/experiments/vllm/outputs/capacity_${CAP}_${SLURM_JOB_ID:-local}}"

hostname; date
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
case "$CAP" in
    gemma)
        export R="${R:-128}" BF="${BF:-32}"
        shared="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
        export MOE_TACTICS="${TMPDIR:-/tmp}/cutlass_tactics_b200.json"
        [[ -f "$shared" ]] && cp "$shared" "$MOE_TACTICS"
        args=(--config flux_fcfs_gemma_b200 --model google/diffusiongemma-26B-A4B-it --bf "$BF" --block 256
              --thinking --ladder "2000 4000 8000 12000 16000 20000 24000 28000 30000"
              --context "1000 2000 3000 4000 6000 8000" --context-tokens 1024) ;;
    gemmartx)   # the main experiments' engine on an RTX PRO 6000 (configs/flux_gemma.sh, ARM=cap): no thinking,
                # a seed per request; add --partition=hpg-rtx6000 --gres=gpu:1 and FLUX_KERNEL_PATH
        export ARM=cap R="${R:-128}" BF="${BF:-32}" WORKLOAD="${CAP_WORKLOAD:-chat}"
        args=(--config flux_gemma --model google/diffusiongemma-26B-A4B-it --bf "$BF" --block 256 --request-seeds
              --ladder "2000 4000 8000 12000 16000 20000 24000 28000 30000"
              --context "1000 2000 3000 4000 6000" --context-tokens 1024) ;;
    gemmab200)  # the compared algorithms' engine on a B200 (configs/flux_gemma_b200.sh, ARM=cap): no thinking, a seed per
                # request
        export ARM=cap R="${R:-128}" BF="${BF:-32}"
        shared="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
        export MOE_TACTICS="${TMPDIR:-/tmp}/cutlass_tactics_b200.json"
        [[ -f "$shared" ]] && cp "$shared" "$MOE_TACTICS"
        args=(--config flux_gemma_b200 --model google/diffusiongemma-26B-A4B-it --bf "$BF" --block 256 --request-seeds
              --ladder "2000 4000 8000 12000 16000 20000 24000 28000 30000"
              --context "1000 2000 3000 4000 6000 8000" --context-tokens 1024) ;;
    nemo)
        # shellcheck source=experiments/vllm/configs/nemotron_defaults.sh
        source "$REPO_ROOT/experiments/vllm/configs/nemotron_defaults.sh"
        export NEMOHF
        [[ -n "${FI8+set}" ]] && export FI8
        bf=64
        [[ "$NEMOHF" == *-8B ]] && bf=32
        export R="${R:-1024}" BF="${BF:-$bf}"
        args=(--config flux_fcfs_nemotron --model "$NEMOHF" --bf "$BF" --block 32) ;;
    nemob200)   # Nemotron-14B on a B200 with the compared algorithms' engine (configs/flux_nemotron_b200.sh, ARM=cap:
                # R = 1,024, B_f = 64, plans of 2); ARM=<arm> in the environment measures that arm's engine instead
        export ARM="${ARM:-cap}"
        [[ -n "${R:-}" ]] && export R
        export BF="${BF:-64}"
        args=(--config flux_nemotron_b200 --model "${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-14B}" --bf "$BF" --block 32
              --request-seeds) ;;
    llada20|llada21|llada22)
        export MODEL="$CAP" ARM=cap R="${R:-1024}" BF="${BF:-256}"
        # the context phase sends B_f prompts of a length at once: lengths at which 256 rows fit in the KV pool
        args=(--config flux_llada --model "inclusionAI/LLaDA2.${CAP#llada2}-mini" --bf "$BF" --block 32
              --ladder "1000 2000 4000 8000 12000 16000 24000 30000" --context "500 1000 2000 3000") ;;
    *) echo "CAP must be gemma, gemmartx, gemmab200, nemo, nemob200, llada20, llada21 or llada22, got '$CAP'" >&2; exit 1 ;;
esac
echo "=== capacity run of $CAP: R=${R:-per arm} B_f=$BF on port $PORT $(date +%T)"
if [[ -n "${CAP_DATA:-}" ]]; then                            # another workload's prompts for the burst
    [[ -f "$CAP_DATA" ]] || { echo "CAP_DATA=$CAP_DATA: no such file (relative to the repository root)" >&2; exit 1; }
    args+=(--data "$CAP_DATA")
fi
[[ -n "${CAP_SEED:-}" ]] && args+=(--burst-seed "$CAP_SEED")
[[ -n "${CAP_MAX_TOKENS:-}" ]] && args+=(--max-tokens "$CAP_MAX_TOKENS")
"$FLUX_VENV/bin/python" experiments/vllm/measure_capacity.py "${args[@]}" --port "$PORT" --out "$OUT"
status=$?
echo "=== done $(date +%T)"
exit "$status"
