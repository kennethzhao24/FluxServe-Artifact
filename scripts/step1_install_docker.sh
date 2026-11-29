REPO=$PWD                         # this checkout
HF_DIR=/home/ypzhao/FluxServe-research/hf_home
docker run -d --name fluxserve --gpus all --ipc=host --network host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$REPO:$REPO" -v "$HF_DIR:$HF_DIR" -w "$REPO" -e HF_HOME="$HF_DIR" \
    meiling0131/fluxserve:v0.1.1-cu130-sm100 sleep infinity
docker exec -it fluxserve bash