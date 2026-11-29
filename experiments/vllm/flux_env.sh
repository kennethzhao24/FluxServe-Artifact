# shellcheck shell=bash
# Sourced by evalscope_fluxserve.sh and capacity.sbatch: the environment a FluxServe server of this checkout runs in.
# The caller sets REPO_ROOT (the repository root). The defaults are this cluster's paths:
#   FLUX_VENV   the environment with fluxserve, its kernels and the native scheduler
#   HF_DIR      the Hugging Face home (weights and tokenizers, offline)
FLUX_VENV="${FLUX_VENV:-/blue/juwang.ucf/yo493393.ucf/venv/fluxserve}"
# Not the shell's HF_HOME: it may be an image's mount point (/mnt/huggingface), which the host does not have.
export HF_HOME="${HF_DIR:-/blue/juwang.ucf/yo493393.ucf/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export PATH="$FLUX_VENV/bin:$PATH"   # the configs call `fluxserve`
if [[ ! -x "$FLUX_VENV/bin/python" ]]; then
    echo "FLUX_VENV=$FLUX_VENV holds no environment: set FLUX_VENV (scripts/install_sm100.sh builds one)" >&2
    return 1
fi
# The venv's fluxserve is an editable install of the checkout that built it: this checkout's code goes first, so
# that the server runs the code next to this script (flux_kernel and flux_scheduler stay the venv's builds).
export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:$PYTHONPATH}"
