#!/usr/bin/bash
# One vLLM server (configs/$CONFIG.sh, default tp1_gemma_vllm) inside the vLLM image under evalscope perf on GSM8K
# prompts: optionally the GSM8K accuracy (ACC=1), then the sweep. The variables are evalscope_common.sh's; here
# besides:
#   APPTAINER_IMAGE   the vLLM image (.sif)
#   HF_BIND           <host Hugging Face home>:/mnt/huggingface
#   MAXSEQS           tp1_gemma_vllm.sh's --max-num-seqs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PORT="${PORT:-8001}"   # the server's port (configs read it too; the image inherits it): jobs that share a node need different ones
export PORT

# The outer invocation enters the image; --inside continues with the benchmark.
if [[ ${1:-} != --inside ]]; then
    IMAGE="${APPTAINER_IMAGE:-/blue/juwang.ucf/yo493393.ucf/vllm-cu129.sif}"
    HF_BIND="${HF_BIND:-/blue/juwang.ucf/yo493393.ucf/huggingface:/mnt/huggingface}"
    USER_NAME="${USER_NAME:-$(id -un)}"
    CACHE_ROOT="/tmp/${USER_NAME}-cache"
    EVALSCOPE_VENV="${EVALSCOPE_VENV:-$CACHE_ROOT/evalscope-venv}"
    mkdir -p "${CACHE_ROOT}/tmp" "${CACHE_ROOT}/triton" \
        "${CACHE_ROOT}/torchinductor" "${CACHE_ROOT}/xdg"
    [[ -f "$IMAGE" ]] || { echo "Apptainer image not found: $IMAGE" >&2; exit 1; }

    exec apptainer exec --nv --no-mount tmp \
        --bind "$HF_BIND" \
        --bind "$REPO_ROOT:$REPO_ROOT" \
        --bind "$CACHE_ROOT:$CACHE_ROOT" \
        "$IMAGE" env \
        "TMPDIR=$CACHE_ROOT/tmp" \
        "XDG_CACHE_HOME=$CACHE_ROOT/xdg" \
        "TRITON_CACHE_DIR=$CACHE_ROOT/triton" \
        "TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/torchinductor" \
        "EVALSCOPE_VENV=$EVALSCOPE_VENV" \
        HF_HOME=/mnt/huggingface \
        HF_HUB_CACHE=/mnt/huggingface/hub \
        HF_HUB_OFFLINE=1 \
        TRANSFORMERS_TRUST_REMOTE_CODE=1 \
        HF_DATASETS_TRUST_REMOTE_CODE=1 \
        TOKENIZERS_PARALLELISM=false \
        "SWEEP=${SWEEP:-concurrency}" \
        /bin/bash --noprofile --norc "$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")" --inside
fi

export PYTHONNOUSERSITE=1

SERVER_NAME=vLLM
BASE_PYTHON="${PYTHON:-python3}"                     # the image's
EVALSCOPE_VENV="${EVALSCOPE_VENV:-/tmp/evalscope-venv}"
VENV_COPIES=1
READY_TIMEOUT=1200
# Diffusion-Gemma refuses sampling fields such as a temperature, and evalscope sends temperature 0.0 by default: a
# JSON null takes its place. A PERF_EXTRA of one's own must keep it.
DEFAULT_EXTRA='{"temperature":null,"chat_template_kwargs":{"enable_thinking":true}}'
# shellcheck source=experiments/vllm/evalscope_common.sh
source "${SCRIPT_DIR}/evalscope_common.sh"

run_perf gsm8k "${CONFIG:-tp1_gemma_vllm}" "$MODEL_REPO" gsm8k.jsonl

exit 0
