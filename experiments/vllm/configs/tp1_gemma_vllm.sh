#!/usr/bin/env bash
set -euo pipefail

# max-num-seqs 32: ~93% of the measured peak throughput on one B200 at about half the latency of 64.
# MAXSEQS sets it (the larger-batch comparison with FluxServe's R = B_f = MAXSEQS).
# gpu-memory-utilization 0.4: the full-canvas fp32 logits (seqs x 256 x 262k x 4 B, 8 GiB at 32) are not
# covered by vLLM's memory profile, so the default 0.9 OOMs at 32 seqs; KV use stays under 10% at 0.4.
exec vllm serve \
   --model google/diffusiongemma-26B-A4B-it \
   --host 127.0.0.1 \
   --port "${PORT:-8001}" \
   --tensor-parallel-size 1 \
   --max-num-seqs "${MAXSEQS:-32}" \
   --gpu-memory-utilization 0.4 \
   --attention-backend TRITON_ATTN \
   --reasoning-parser gemma4 \
   --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
