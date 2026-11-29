#!/usr/bin/env bash
set -euo pipefail

# The request scheduler (FS): 128 residents share a forward's 32 rows, chosen again at every plan of 2 forwards.
# The three costs are the RTX PRO 6000's (flux-scheduler/profiles/costs.json); a B200 needs its own.
PROFILES="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/flux-scheduler/profiles"

exec fluxserve launch \
    --model google/diffusiongemma-26B-A4B-it \
    --host 127.0.0.1 \
    --port "${PORT:-8001}" \
    --tp-size 1 --dp-size 1 --ep-size 1 \
    --gpu-memory-utilization 0.8 \
    --max-num-seqs 128 \
    --max-forward-batch 32 \
    --max-model-len 32768 \
    --max-scheduled-tokens 8192 \
    --block-length 256 --canvas-length 256 --page-size 256 \
    --attention-backend flashinfer \
    --kv-cache-layout paged \
    --scheduler-policy paged \
    --scheduler-decode-with-prefill \
    --use-decode-cuda-graph \
    --cuda-graph-decode-mode padded \
    --cuda-graph-capture-bs 1 2 4 8 16 32 \
    --gemma-fused-sampler \
    --gemma-paged-kv \
    --preempt-recompute \
    --retract-by-priority \
    --decode-plan-forwards 2 \
    --decode-plan-lookahead 2 \
    --request-policy srpt \
    --policy-profile "$PROFILES/profile_gemma_c2k_fi8.npz" \
    --policy-mask-profile "$PROFILES/profile_gemma_c2k_fi8_mask.npz" \
    --policy-blend \
    --policy-boost-step-ms 5.523 \
    --policy-prefill-cost 0.017254,0.000504 \
    --policy-context-cost 0.12901 \
    --policy-row-contention 0.9,5
