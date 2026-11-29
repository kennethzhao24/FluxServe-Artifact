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

"""E4M3 casts with scale 1: the FP8 KV cache stores K and V in E4M3 saturated at +-448, and
the E4M3 attention paths (FA4 PR #2980, the adapted SM120 FP8 FMHA) take the query the same way. Moved from
fluxserve/backend/layers/attention/fa4.py (2026-11-02), which re-exports them."""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                 # the fused E4M3 cast falls back to to_e4m3
    triton = None

FP8_MAX = 448.0                     # the largest finite E4M3 value; the cache's scale is 1


def to_e4m3(t: torch.Tensor) -> torch.Tensor:
    """BF16 / FP16 -> float8_e4m3fn with scale 1, values beyond the format's range saturated (+-448)."""
    return t.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


if triton is not None:
    @triton.jit
    def e4m3_saturate(x):
        """``x`` saturated to E4M3's finite range (+-448) before a cast of scale 1, NaN kept NaN as ``to_e4m3``'s
        clamp keeps it (Triton's min / max would turn a NaN into +-448): every Triton E4M3 cast site uses it."""
        return tl.clamp(x, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _to_e4m3_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(x_ptr + offs, mask=keep, other=0.0).to(tl.float32)
        x = e4m3_saturate(x)
        tl.store(y_ptr + offs, x.to(tl.float8e4nv, fp_downcast_rounding="rtne"), mask=keep)


def to_e4m3_fused(t: torch.Tensor) -> torch.Tensor:
    """``to_e4m3`` as one kernel (load, saturate to +-448, round to nearest even, store E4M3) for a contiguous CUDA
    tensor: the two-kernel form reads the BF16 tensor twice and writes a BF16 copy, 13-41% of the FA4 path of
    Diffusion-Gemma's sliding layers at 32-48 canvases in a kernel benchmark. The same
    bits as ``to_e4m3``. Anything else (CPU, strided, Triton's interpreter, whose E4M3 conversion is wrong) takes
    ``to_e4m3``."""
    if (triton is None or not t.is_cuda or not t.is_contiguous() or t.dtype not in (torch.bfloat16, torch.float16)
            or os.environ.get("TRITON_INTERPRET") == "1"):
        return to_e4m3(t)
    out = torch.empty(t.shape, dtype=torch.float8_e4m3fn, device=t.device)
    n = t.numel()
    if n:
        _to_e4m3_kernel[(triton.cdiv(n, 4096),)](t, out, n, BLOCK=4096, num_warps=8)
    return out


__all__ = ["FP8_MAX", "to_e4m3", "to_e4m3_fused"]
