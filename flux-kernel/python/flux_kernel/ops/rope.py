# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
    Rotary positional embedding with an SGL-compatible interface.
"""

from __future__ import annotations

import torch

from flux_kernel.cuda.rope import load_rope


def apply_rope_with_cos_sin_cache_inplace(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
    fused_set_kv_buffer_arg=None,
    output_q_rope: torch.Tensor | None = None,
    output_k_rope: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> None:
    """Apply cached RoPE to Q and K, in-place unless output tensors are given."""
    del enable_pdl
    if fused_set_kv_buffer_arg is not None:
        raise NotImplementedError("fused KV-cache scatter is not supported")
    if head_size not in (64, 128, 256, 512):
        raise ValueError("head_size must be one of 64, 128, 256, or 512")
    if cos_sin_cache.dtype != torch.float32:
        raise ValueError("cos_sin_cache must have dtype float32")
    if positions.ndim != 1 or positions.shape[0] != query.shape[0]:
        raise ValueError("positions must be 1-D with one entry per token")
    if key.shape[0] != query.shape[0]:
        raise ValueError("query and key must have the same token dimension")
    if query.shape[-1] % head_size or key.shape[-1] % head_size:
        raise ValueError("query and key widths must be divisible by head_size")
    if query.device != key.device or cos_sin_cache.device != query.device:
        raise ValueError("query, key, and cos_sin_cache must be on the same device")

    rotary_dim = cos_sin_cache.shape[-1]
    if rotary_dim <= 0 or rotary_dim > head_size or rotary_dim % 2:
        raise ValueError("cache width must be an even rotary dimension <= head_size")
    # The kernel reads row p of the cache at p * rotary_dim and each head at head_size within its token's row
    if cos_sin_cache.dim() != 2 or not cos_sin_cache.is_contiguous():
        raise ValueError("cos_sin_cache must be a contiguous [positions, rotary_dim] table")
    for t in (query, key, output_q_rope, output_k_rope):
        if t is not None and (t.stride(-1) != 1 or (t.dim() > 2 and t.stride(-2) != head_size)):
            raise ValueError("query and key need contiguous heads of head_size within each token's row")

    query_out = query if output_q_rope is None else output_q_rope
    key_out = key if output_k_rope is None else output_k_rope
    for source, target in ((query, query_out), (key, key_out)):
        if target.shape != source.shape or target.dtype != source.dtype or target.device != source.device:
            raise ValueError("RoPE output must match its input's shape, dtype, and device")
    if positions.numel() == 0:                  # the kernel divides by the token count
        return
    load_rope()
    torch.ops.flux_kernel.apply_rope(
        positions.to(torch.int64),
        query,
        key,
        query_out,
        key_out,
        head_size,
        cos_sin_cache,
        is_neox,
    )


__all__ = ["apply_rope_with_cos_sin_cache_inplace"]
