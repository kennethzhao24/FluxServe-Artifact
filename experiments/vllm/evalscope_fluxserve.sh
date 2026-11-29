#!/usr/bin/bash
# One FluxServe server (configs/$CONFIG.sh, from this checkout) under evalscope perf on GSM8K prompts: optionally the
# GSM8K accuracy (ACC=1), then the sweep. The variables are evalscope_common.sh's; here besides:
#   CONFIG      the server: flux_fcfs_gemma (default), flux_fcfs_gemma_b200, flux_fs_gemma, flux_fcfs_nemotron
#               (which serves NEMOHF; give the same checkpoint as MODEL_REPO)
#   FLUX_VENV, HF_DIR   flux_env.sh's: the environment, and the Hugging Face home

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8001}"   # jobs that share a node need different ones
export PORT
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# shellcheck source=experiments/vllm/flux_env.sh
source "${SCRIPT_DIR}/flux_env.sh"                   # FLUX_VENV, the Hugging Face home, this checkout's code first

SERVER_NAME=FluxServe
BASE_PYTHON=python                                   # the venv's, first on PATH
ACC_PYTHON="$FLUX_VENV/bin/python"
EVALSCOPE_VENV="${EVALSCOPE_VENV:-/tmp/$(id -un)-cache/evalscope-venv-host}"
VENV_COPIES=0
READY_TIMEOUT=1800                                   # a checkout's first start compiles its CUDA ops
# Diffusion-Gemma's thinking on; Nemotron's template thinks only when asked, so PERF_EXTRA='{}' runs it without
DEFAULT_EXTRA='{"chat_template_kwargs":{"enable_thinking":true}}'
# shellcheck source=experiments/vllm/evalscope_common.sh
source "${SCRIPT_DIR}/evalscope_common.sh"

run_perf gsm8k "${CONFIG:-flux_fcfs_gemma}" "$MODEL_REPO" gsm8k.jsonl

exit 0
