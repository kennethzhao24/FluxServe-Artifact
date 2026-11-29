#!/usr/bin/env bash
set -euo pipefail

# FCFS at tp1_gemma_vllm.sh's limit of 32 requests at a time: as many residents as a forward has rows (R = B_f = 32,
# the campaign's Diffusion-Gemma B_f), so nothing is preempted; one forward a plan and prefill-first batches (the
# campaign's fdfo baseline, SGLang's execution model), no request policy. BF16 KV and experts, like vLLM.
exec fluxserve launch \
    --model google/diffusiongemma-26B-A4B-it \
    --host 127.0.0.1 \
    --port "${PORT:-8001}" \
    --tp-size 1 --dp-size 1 --ep-size 1 \
    --gpu-memory-utilization 0.8 \
    --max-num-seqs 32 \
    --max-forward-batch 32 \
    --max-model-len 32768 \
    --max-scheduled-tokens 8192 \
    --block-length 256 --canvas-length 256 --page-size 256 \
    --attention-backend flashinfer \
    --kv-cache-layout paged \
    --scheduler-policy paged \
    --use-decode-cuda-graph \
    --cuda-graph-decode-mode padded \
    --cuda-graph-capture-bs 1 2 4 8 16 32 \
    --gemma-fused-sampler \
    --gemma-paged-kv \
    --preempt-recompute \
    --decode-plan-forwards 1 \
    --decode-plan-lookahead 2
