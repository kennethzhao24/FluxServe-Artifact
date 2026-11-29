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
    Activation kernels.
"""

from __future__ import annotations

import torch

from flux_kernel.cuda.activation import load_activation


def _check_width(input: torch.Tensor) -> None:
    # A block has one thread per 16 bytes of the half width: a narrower row would launch an empty block, a failure
    # that surfaces only at a later, unrelated call
    if input.shape[-1] // 2 < 16 // input.element_size():
        raise ValueError(f"silu_and_mul needs a half width of at least {16 // input.element_size()} elements")


def silu_and_mul(input: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(input[..., :d]) * input[..., d:]`` into ``out``."""
    if input.shape[-1] % 2:
        raise ValueError("input's last dimension must be even")
    expected_shape = input.shape[:-1] + (input.shape[-1] // 2,)
    if out.shape != expected_shape:
        raise ValueError(f"out shape must be {expected_shape}, got {tuple(out.shape)}")
    if out.device != input.device or out.dtype != input.dtype:
        raise ValueError("out must have the same device and dtype as input")
    _check_width(input)

    load_activation()
    return torch.ops.flux_kernel.silu_and_mul(out, input)


def silu_and_mul_sorted(
    input: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid: int,
) -> torch.Tensor:
    """``silu_and_mul`` into the order of a ``moe_align_block_size`` sort: row ``p`` of ``out`` is the activation
    of ``input`` row ``sorted_token_ids[p]``, for the positions below ``num_tokens_post_padded[0]`` whose id is
    below ``num_valid``; the other rows of ``out`` keep what they held. A row's bits are those ``silu_and_mul``
    gives the same input row. For the fused MoE's down GEMM read through TMA."""
    if input.dim() != 2 or out.dim() != 2 or input.shape[1] != 2 * out.shape[1]:
        raise ValueError(f"input must be (rows, 2d) and out (positions, d), got {tuple(input.shape)}, {tuple(out.shape)}")
    if out.device != input.device or out.dtype != input.dtype:
        raise ValueError("out must have the same device and dtype as input")
    if not 0 <= num_valid <= input.shape[0]:
        raise ValueError(f"num_valid must be within input's {input.shape[0]} rows, got {num_valid}")
    _check_width(input)

    load_activation()
    return torch.ops.flux_kernel.silu_and_mul_sorted(out, input, sorted_token_ids, num_tokens_post_padded, num_valid)


__all__ = ["silu_and_mul", "silu_and_mul_sorted"]
