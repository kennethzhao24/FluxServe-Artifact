# Source this file before any script under experiments/ (bash): it names the machine's paths once. Set the variables
# marked "required" in your shell first, or edit their lines here. Everything else has a default.
#
#   FLUX_EXP_ROOT    the experiments root: scripts and inputs (this directory), and the outputs the jobs write below it
#                    (m7/<job>/run_<id>, logs/, cache/, code/<sha>/, pyenv/). Default: this directory.
#   HF_HOME          required: the Hugging Face cache that holds the five checkpoints (the jobs run offline)
#   FLUX_SIF         required: the image, built by `apptainer pull docker://flxoss/fluxserve:v0.1-cu130-sm120`
#   FLUX_BINDS       directories bound into the image, comma-separated. Default: FLUX_EXP_ROOT, the repo and HF_HOME.
#   FLUX_PY          required: a login-node Python with the repo's dependencies (numpy, torch, transformers): it runs
#                    the readers and the submit scripts' checks, no GPU needed
#   FLUX_LOGIN_SITE  the native scheduler built for FLUX_PY (build_login_site.sh). Default: $FLUX_EXP_ROOT/pyenv/site_login
#   SBATCH_ACCOUNT   required to submit: the allocation the jobs charge
#   FLUX_SBATCH_ARGS extra sbatch arguments, e.g. "-p <partition>" where the GPU partition is not rtx-small
#   FLUX_MODULES     modules the batch script loads before it calls apptainer, e.g. "tacc-apptainer/1.4.1"
#   FLUX_REFUSE_HOST a login host the submit scripts refuse to run on (optional)
export FLUX_EXP_ROOT=${FLUX_EXP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
export HF_HOME=${HF_HOME:?HF_HOME: the Hugging Face cache with the checkpoints}
export FLUX_SIF=${FLUX_SIF:?FLUX_SIF: the image fluxserve_v0.1-cu130-sm120.sif}
export FLUX_PY=${FLUX_PY:?FLUX_PY: a login-node Python with the repo dependencies}
export FLUX_LOGIN_SITE=${FLUX_LOGIN_SITE:-$FLUX_EXP_ROOT/pyenv/site_login}
export FLUX_BINDS=${FLUX_BINDS:-$FLUX_EXP_ROOT,$(cd "$FLUX_EXP_ROOT/.." && pwd),$HF_HOME}
export FLUX_SBATCH_ARGS=${FLUX_SBATCH_ARGS:-} FLUX_MODULES=${FLUX_MODULES:-} FLUX_REFUSE_HOST=${FLUX_REFUSE_HOST:-}
