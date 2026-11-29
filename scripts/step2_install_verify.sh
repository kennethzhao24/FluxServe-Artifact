pip install --no-deps --no-build-isolation -e .
TORCH_CUDA_ARCH_LIST=10.0a MAX_JOBS=$(nproc) pip install --no-deps --no-build-isolation -e flux-kernel/python/
pip install --no-deps --no-build-isolation -e flux-scheduler
fluxserve env