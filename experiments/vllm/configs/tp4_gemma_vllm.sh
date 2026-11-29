#!/usr/bin/env bash
set -euo pipefail
# vLLM on four GPUs with expert parallelism: the attention and dense layers by tensor parallelism, the experts by
# expert. MAXSEQS (--max-num-seqs, default 128) and GMU (--gpu-memory-utilization, default 0.5: vLLM's memory profile
# leaves out the full-canvas fp32 logits, 32 GiB a GPU at 128 sequences)

exec vllm serve \
    --model google/diffusiongemma-26B-A4B-it \
    --host 127.0.0.1 \
    --port "${PORT:-8000}" \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --max-num-seqs "${MAXSEQS:-128}" \
    --attention-backend TRITON_ATTN \
    --gpu-memory-utilization "${GMU:-0.5}" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
