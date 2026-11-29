# The environment of everything that runs in the image (sourced by the lane script and by lanes5.sbatch's PRETEST).
# FLUX_EXP_ROOT and HF_HOME come from the submitting shell (setup_env.sh); lanes5.sbatch passes them into the image.
export FS=${FLUX_EXP_ROOT:?FLUX_EXP_ROOT}
export SRC=$FS/src/FluxServe          # the lane script replaces it by its entry's SRC_ALT (the commit's checkout)
export SITE=$FS/pyenv/site            # packages added to the image's; the native scheduler's site (SITE_ALT) goes before it
export PYTHONPATH=$SRC/python:$SRC/flux-kernel/python:$SITE
export PATH=/opt/venv/bin:$PATH
export HF_HOME=${HF_HOME:?HF_HOME}
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=$FS/cache
export TRITON_CACHE_DIR=$FS/cache/triton
export FLASHINFER_WORKSPACE_BASE=$FS/cache
export FLUX_KERNEL_CUDA_ARCH=${FLUX_KERNEL_CUDA_ARCH:-120}
export TORCHINDUCTOR_CACHE_DIR=$FS/cache/inductor
export PYTHONNOUSERSITE=1
mkdir -p $SITE $FS/cache
