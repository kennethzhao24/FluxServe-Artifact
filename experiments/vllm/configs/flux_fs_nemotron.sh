#!/usr/bin/env bash
set -euo pipefail

# The request scheduler (FS) on Nemotron-Labs-Diffusion-8B, one RTX PRO 6000 (SM120): 1,024 residents share a
# forward's 32 rows, chosen again at every plan of 2 forwards, ranked by their estimated remaining work. The engine
# lines are the paper's Nemotron-8B engine (diffusion mode, threshold 0.9, blocks and pages of 32, FP8 KV with fi8 or
# FA4 per forward, decode graphs at every row count, --fused-ops qkv,norms, the masked head); the last lines are the
# scheduler. Its FCFS counterpart is flux_fcfs_nemotron.sh at R = B_f = 32 (VARIANT=nemo:bf32).
#   BOOSTMS=1.545          delta, --policy-boost-step-ms: the chat workload's; reasoning 1.527, mixed 1.563
#                          (flux-scheduler/profiles/costs.json)
# The profiles count forwards and blocks and belong to the model's decoding; delta and the two costs were measured
# on an RTX PRO 6000 with this engine, so another GPU or a setting that changes speed needs its own.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROFILES="$ROOT/flux-scheduler/profiles"
TABLE="$ROOT/python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json"
read -r -a GRAPH_BS <<< "$(seq -s " " 1 32)"

exec fluxserve launch \
    --model nvidia/Nemotron-Labs-Diffusion-8B \
    --host 127.0.0.1 \
    --port "${PORT:-8001}" \
    --tp-size 1 --dp-size 1 --ep-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 1024 \
    --max-forward-batch 32 \
    --max-model-len 8192 \
    --max-scheduled-tokens 4096 \
    --block-length 32 --page-size 32 \
    --parallel-decoding threshold --threshold 0.9 \
    --attention-backend fa4 \
    --kv-cache-layout paged \
    --scheduler-policy paged \
    --scheduler-decode-with-prefill \
    --use-decode-cuda-graph \
    --cuda-graph-decode-mode padded \
    --cuda-graph-capture-bs "${GRAPH_BS[@]}" \
    --trust-remote-code \
    --decode-plan-forwards 2 \
    --decode-plan-lookahead 2 \
    --kv-cache-dtype fp8_e4m3 \
    --fused-ops qkv,norms \
    --fp8-attention-kernel auto --fp8-attention-table "$TABLE" \
    --decode-head-masked \
    --request-policy srpt \
    --policy-profile "$PROFILES/profile_nemotron8.npz" \
    --policy-mask-profile "$PROFILES/profile_nemotron8_mask.npz" \
    --policy-blend \
    --policy-boost-step-ms "${BOOSTMS:-1.545}" \
    --policy-prefill-cost 0.041981,0.000805 \
    --policy-context-cost 0.02575 \
    --policy-row-contention 0.9,5
