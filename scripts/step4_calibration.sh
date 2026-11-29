#!/usr/bin/env bash
# Step 4: the capacity C and FS's time inputs (inputs.json: capacity_rps, delta_ms, prefill_cost, context_cost) of one
# LLaDA2.x model on this GPU, one capacity run per workload (experiments/vllm/capacity.sbatch's llada case).
# Inside the container, from the repository root:   bash scripts/step4_calibration.sh
# From the host:                                      docker exec fluxserve bash scripts/step4_calibration.sh
# MODEL=llada21 or llada22 for the other minis, WORKLOADS="chat" for fewer workloads, R and BF to override.
# FLASH=1: LLaDA2.0-flash on four GPUs with TP=4 and EP=4 (experiments/vllm/configs/flux_llada_flash.sh; TP, EP and
# BLOCK as there), into runs/capacity_llada20-flash_<workload>; the minis' runs are runs/capacity_<model>_<workload>.
# The model's tag has no underscore: experiments/llada/read_arms.py splits step 6's file names at them.
set -euo pipefail

export MODEL="${MODEL:-llada20}" ARM=cap R="${R:-1024}" BF="${BF:-256}" PORT="${PORT:-8001}"
if [[ "${FLASH:-0}" == 1 ]]; then
    [[ "$MODEL" == llada20 ]] || { echo "FLASH=1 serves LLaDA2.0-flash only, not MODEL=$MODEL" >&2; exit 1; }
    CONFIG=flux_llada_flash REPO=inclusionAI/LLaDA2.0-flash TAG=llada20-flash BLOCK_LEN="${BLOCK:-32}"
else
    CONFIG=flux_llada REPO="inclusionAI/LLaDA2.${MODEL#llada2}-mini" TAG="$MODEL" BLOCK_LEN=32
fi
# measure_capacity.py starts its own server and waits for /health: a server left on the port would be measured instead
if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    echo "a server already answers on port $PORT: stop it first" >&2; exit 1
fi

mkdir -p runs
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for w in ${WORKLOADS:-chat reasoning mixed}; do
    echo "=== capacity run of $REPO on $w: R=$R B_f=$BF on port $PORT $(date +%T)"
    python experiments/vllm/measure_capacity.py --config "$CONFIG" \
        --model "$REPO" --bf "$BF" --block "$BLOCK_LEN" \
        --ladder "1000 2000 4000 8000 12000 16000 24000 30000" --context "500 1000 2000 3000" \
        --data "experiments/data/$w/${w}_eval.jsonl" --burst-seed 1 \
        --port "$PORT" --out "runs/capacity_${TAG}_$w"
done
echo "=== done $(date +%T)"
