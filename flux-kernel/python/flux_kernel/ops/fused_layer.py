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

"""Fused memory-bound steps of a decoder layer.

A profile found 1.9 ms of every 9.1 ms canvas step of Diffusion-Gemma's W4A4 engine in
small kernels that each read and write the [tokens, hidden] stream: the packing around the paged attention, about
eleven RMSNorms a layer with their residual adds, RoPE, the GELU and its multiply. vLLM's torch.compile fuses the same
chain into a few kernels (0.7 ms). The kernels here do the same by hand, each in one pass over a row:

``qkv_norm_rope_append``  Q/K RMSNorm with their weights, V's weightless RMSNorm, neox RoPE from the cos/sin cache,
                          the packing of the forward's valid tokens, and the paged KV append (E4M3 with the clamp of
                          ``to_e4m3`` for an FP8 cache), from the QKV projection's output. Replaces the q/k norm, the
                          PyTorch V norm, RoPE, the transposes, ``index_select``, ``to_e4m3`` and FlashInfer's append.
``attn_residual_norms``   Gemma 4's sandwich after attention: ``h = norm_B(attn) + residual``, then from ``h`` the
                          dense MLP's and the MoE's input norms and the router's input (weightless norm, root size,
                          scale), in one pass.
``ffn_residual_norms``    after the MLP and the MoE: ``norm_G(norm_D(dense) + norm_F(moe)) + residual``, the layer
                          scalar, and the next layer's input norm (or the model's final norm), in one pass.
``gelu_tanh_mul``         ``gelu_tanh(gate) * up`` from the gate/up projection's output.

Every intermediate that the unfused code stores as bfloat16 is rounded to bfloat16 here too, and the weighted norms
reduce as ``rmsnorm.py``'s ``_rmsnorm_kernel`` / ``_qk_rmsnorm_kernel`` do (one row per program, the same block and
warps), so the outputs match those kernels' bit for bit; the weightless norms (torch's ``F.rms_norm`` before),
RoPE's fused multiply-add and GELU's ``tanh`` may differ in the last bit. On the GPU: the
sandwich norms equal ``rmsnorm``'s bit for bit, GELU·up and LLaDA2's E4M3 path equal exactly; Diffusion-Gemma's rotated
queries differ in about 2e-5 of the elements by up to two bfloat16 steps (a norm's last bit, then RoPE's sum of two
products), the weightless norms in about 1e-5 by one step (tests: ``test_fused_layer.py``)."""

from __future__ import annotations

import os

import torch

# Triton's cache in node-local /tmp, one directory a user, unless the user chose one (as ops/rmsnorm.py)
if not os.environ.get("TRITON_CACHE_DIR"):
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/fluxserve-triton-cache-{os.getuid()}"

import triton
import triton.language as tl

from flux_kernel.attention.e4m3 import e4m3_saturate

try:
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover - older Triton
    libdevice = None

_NUM_WARPS = 4          # rmsnorm.py launches with Triton's default (4 warps): the same reduction tree


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


# ------------------------------------------------------------------------------------------------------------------
# Q/K/V: norms, RoPE, packing, paged append
# ------------------------------------------------------------------------------------------------------------------


@triton.jit
def _qkv_prep_kernel(
    qkv_ptr, qkv_stride,
    q_col, k_col, v_col,
    qw_ptr, kw_ptr,
    pos_ptr, cs_ptr, cs_stride,
    gather_ptr,
    ab_ptr, ap_ptr, kv_indptr_ptr, kv_indices_ptr,
    kc_ptr, vc_ptr,
    out_q_ptr,
    eps: tl.constexpr,
    page_size: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    CACHE_FP8: tl.constexpr,
    KFROMV: tl.constexpr = False,
    KD: tl.constexpr = 0,
):
    # KFROMV (Gemma 4's full-attention layers, k_norm's weight one scalar c): a K head is
    # normalised without the weight (V's v-hat), rotated, and only its rotated pairs (dims 0..63 and HALF..HALF+63)
    # go to the K cache, KD (128) wide; the attention restores K = c * RoPE(v-hat) from them and V
    p = tl.program_id(0)
    h = tl.program_id(1)
    if HAS_GATHER:
        src = tl.load(gather_ptr + p).to(tl.int64)
    else:
        src = p.to(tl.int64)
    row = qkv_ptr + src * qkv_stride
    HALF: tl.constexpr = D // 2
    full = tl.arange(0, D)
    lo = tl.arange(0, HALF)
    if h < HQ + HKV:
        is_k = h >= HQ
        if is_k:
            col = k_col + (h - HQ) * D
            w_ptr = kw_ptr
        else:
            col = q_col + h * D
            w_ptr = qw_ptr
        x = tl.load(row + col + full).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / D
        r = tl.rsqrt(variance + eps)
        x_lo = tl.load(row + col + lo).to(tl.float32)
        x_hi = tl.load(row + col + HALF + lo).to(tl.float32)
        if KFROMV and is_k:                             # V's normalisation: the weight (c) is in the attention's scale
            y_lo = _round_bf16(x_lo * r)
            y_hi = _round_bf16(x_hi * r)
        else:
            y_lo = _round_bf16((x_lo * r) * tl.load(w_ptr + lo).to(tl.float32))
            y_hi = _round_bf16((x_hi * r) * tl.load(w_ptr + HALF + lo).to(tl.float32))
        pos = tl.load(pos_ptr + src).to(tl.int64)
        cos = tl.load(cs_ptr + pos * cs_stride + lo)
        sin = tl.load(cs_ptr + pos * cs_stride + HALF + lo)
        # FlashInfer's vec_apply_llama_rope_cos_sin: x * cos + (-x_hi | x_lo) * sin, the second product fused
        o_lo = tl.fma(-y_hi, sin, y_lo * cos)
        o_hi = tl.fma(y_lo, sin, y_hi * cos)
        # one pointer name per branch: Triton types a name assigned in both branches once (an E4M3 cache is not BF16)
        if is_k:
            b = tl.load(ab_ptr + p)
            a_pos = tl.load(ap_ptr + p)
            page = tl.load(kv_indices_ptr + tl.load(kv_indptr_ptr + b) + a_pos // page_size).to(tl.int64)
            o_lo = _round_bf16(o_lo)
            o_hi = _round_bf16(o_hi)
            if KFROMV:                                  # the rotated pairs only: [lo 0..63 | hi 0..63]
                kr_dst = kc_ptr + ((page * page_size + a_pos % page_size) * HKV + (h - HQ)) * KD
                rot = lo < (KD // 2)
                if CACHE_FP8:
                    tl.store(kr_dst + lo, e4m3_saturate(o_lo).to(tl.float8e4nv), mask=rot)
                    tl.store(kr_dst + KD // 2 + lo, e4m3_saturate(o_hi).to(tl.float8e4nv), mask=rot)
                else:
                    tl.store(kr_dst + lo, o_lo.to(tl.bfloat16), mask=rot)
                    tl.store(kr_dst + KD // 2 + lo, o_hi.to(tl.bfloat16), mask=rot)
            elif CACHE_FP8:
                k_dst = kc_ptr + ((page * page_size + a_pos % page_size) * HKV + (h - HQ)) * D
                tl.store(k_dst + lo, e4m3_saturate(o_lo).to(tl.float8e4nv))
                tl.store(k_dst + HALF + lo, e4m3_saturate(o_hi).to(tl.float8e4nv))
            else:
                k_dst = kc_ptr + ((page * page_size + a_pos % page_size) * HKV + (h - HQ)) * D
                tl.store(k_dst + lo, o_lo.to(tl.bfloat16))
                tl.store(k_dst + HALF + lo, o_hi.to(tl.bfloat16))
        else:
            q_dst = out_q_ptr + (p.to(tl.int64) * HQ + h) * D
            tl.store(q_dst + lo, o_lo.to(tl.bfloat16))
            tl.store(q_dst + HALF + lo, o_hi.to(tl.bfloat16))
    else:
        hv = h - HQ - HKV
        x = tl.load(row + v_col + hv * D + full).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / D
        y = _round_bf16(x * tl.rsqrt(variance + eps))
        b = tl.load(ab_ptr + p)
        a_pos = tl.load(ap_ptr + p)
        page = tl.load(kv_indices_ptr + tl.load(kv_indptr_ptr + b) + a_pos // page_size).to(tl.int64)
        v_dst = vc_ptr + ((page * page_size + a_pos % page_size) * HKV + hv) * D
        if CACHE_FP8:
            tl.store(v_dst + full, e4m3_saturate(y).to(tl.float8e4nv))
        else:
            tl.store(v_dst + full, y.to(tl.bfloat16))


def qkv_norm_rope_append(
    qkv: torch.Tensor,
    *,
    q_col: int,
    k_col: int,
    v_col: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    gather: torch.Tensor | None,
    append_batch: torch.Tensor,
    append_positions: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    page_size: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_q: torch.Tensor | None = None,
    k_from_v: bool = False,
) -> torch.Tensor:
    """The packed, normalised and rotated queries [tokens, num_q_heads, head_dim] of one attention layer; the keys
    and values go straight into the paged cache.

    ``k_from_v`` (head_dim 512, V the raw key projection, k_norm's weight one scalar):
    ``k_cache`` is [pages, page_size, num_kv_heads, 128] and receives RoPE(v-hat) on the rotated pairs (dims 0..63 and
    256..319), without the weight; ``k_weight`` is then unused.

    ``qkv`` [rows, width] (bfloat16, unit column stride) holds Q at columns ``q_col``, K at ``k_col`` and V at
    ``v_col`` (``v_col == k_col``: V is the raw key projection, Gemma 4's full-attention layers). ``gather`` [tokens]
    picks the forward's valid rows (None: every row, in order). ``append_*``, ``kv_indptr``, ``kv_indices`` and
    ``page_size`` are FlashInfer's ``append_paged_kv_cache`` arguments; the caches are [pages, page_size,
    num_kv_heads, head_dim] (NHD) in bfloat16 or float8_e4m3fn. RoPE is neox style over the whole head
    (``cos_sin_cache`` [positions, head_dim]: cos then sin, float32)."""
    if qkv.dim() != 2 or qkv.stride(1) != 1:
        raise ValueError("qkv must be 2-D with a unit column stride")
    if qkv.dtype != torch.bfloat16:
        raise ValueError("qkv must be bfloat16")
    if head_dim & (head_dim - 1) or head_dim < 32:
        raise ValueError("head_dim must be a power of two")
    if cos_sin_cache.dtype != torch.float32 or cos_sin_cache.shape[-1] != head_dim or cos_sin_cache.stride(1) != 1:
        raise ValueError("cos_sin_cache must be float32 [positions, head_dim] (RoPE over the whole head)")
    key_dim = 128 if k_from_v else head_dim
    if (k_cache.dim() != 4 or v_cache.shape[2:] != (num_kv_heads, head_dim) or k_cache.shape[:2] != v_cache.shape[:2]
            or k_cache.shape[2:] != (num_kv_heads, key_dim) or k_cache.dtype != v_cache.dtype):
        raise ValueError("caches must be [pages, page_size, num_kv_heads, head_dim] (K 128 wide with k_from_v)")
    if k_from_v and (head_dim != 512 or v_col != k_col):
        raise ValueError("k_from_v is for head_dim 512 with V the raw key projection")
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        raise ValueError("caches must be contiguous")
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    if not fp8 and k_cache.dtype != torch.bfloat16:
        raise ValueError("caches must be bfloat16 or float8_e4m3fn")
    tokens = int(gather.numel()) if gather is not None else int(qkv.shape[0])
    if append_batch.numel() != tokens or append_positions.numel() != tokens:
        raise ValueError("append_batch and append_positions need one entry per packed token")
    if out_q is None:
        out_q = torch.empty((tokens, num_q_heads, head_dim), dtype=torch.bfloat16, device=qkv.device)
    if tokens == 0:
        return out_q
    _qkv_prep_kernel[(tokens, num_q_heads + 2 * num_kv_heads)](
        qkv, qkv.stride(0),
        q_col, k_col, v_col,
        q_weight, k_weight,
        positions, cos_sin_cache, cos_sin_cache.stride(0),
        gather if gather is not None else append_batch,
        append_batch, append_positions, kv_indptr, kv_indices,
        k_cache, v_cache,
        out_q,
        eps=float(eps),
        page_size=int(page_size),
        HQ=int(num_q_heads),
        HKV=int(num_kv_heads),
        D=int(head_dim),
        HAS_GATHER=gather is not None,
        CACHE_FP8=fp8,
        KFROMV=bool(k_from_v),
        KD=int(key_dim),
        num_warps=_NUM_WARPS,
    )
    return out_q


@triton.jit
def _store_rotated(dst, o_lo, o_hi, x_r, HALF: tl.constexpr, ROT: tl.constexpr, REST: tl.constexpr,
                   FP8: tl.constexpr):
    lo = tl.arange(0, HALF)
    if FP8:
        tl.store(dst + lo, e4m3_saturate(o_lo).to(tl.float8e4nv))
        tl.store(dst + HALF + lo, e4m3_saturate(o_hi).to(tl.float8e4nv))
    else:
        tl.store(dst + lo, o_lo.to(tl.bfloat16))
        tl.store(dst + HALF + lo, o_hi.to(tl.bfloat16))
    if REST > 0:
        rest = tl.arange(0, REST)
        if FP8:
            tl.store(dst + ROT + rest, e4m3_saturate(x_r).to(tl.float8e4nv))
        else:
            tl.store(dst + ROT + rest, x_r.to(tl.bfloat16))


@triton.jit
def _qkv_slots_kernel(
    qkv_ptr, qkv_stride,
    q_col, k_col, v_col,
    qw_ptr, kw_ptr,
    pos_ptr, cs_ptr, cs_stride,
    gather_ptr, slots_ptr,
    kc_ptr, vc_ptr,
    out_q_ptr,
    eps: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    Q_FP8: tl.constexpr,
    CACHE_FP8: tl.constexpr,
):
    p = tl.program_id(0)
    h = tl.program_id(1)
    if HAS_GATHER:
        src = tl.load(gather_ptr + p).to(tl.int64)
    else:
        src = p.to(tl.int64)
    row = qkv_ptr + src * qkv_stride
    HALF: tl.constexpr = ROT // 2
    REST: tl.constexpr = D - ROT
    full = tl.arange(0, D)
    lo = tl.arange(0, HALF)
    if h < HQ + HKV:
        is_k = h >= HQ
        if is_k:
            col = k_col + (h - HQ) * D
            w_ptr = kw_ptr
        else:
            col = q_col + h * D
            w_ptr = qw_ptr
        x_lo = tl.load(row + col + lo).to(tl.float32)
        x_hi = tl.load(row + col + HALF + lo).to(tl.float32)
        if HAS_NORM:
            x = tl.load(row + col + full).to(tl.float32)
            variance = tl.sum(x * x, axis=0) / D
            r = tl.rsqrt(variance + eps)
            x_lo = _round_bf16((x_lo * r) * tl.load(w_ptr + lo).to(tl.float32))
            x_hi = _round_bf16((x_hi * r) * tl.load(w_ptr + HALF + lo).to(tl.float32))
        pos = tl.load(pos_ptr + src).to(tl.int64)
        cos = tl.load(cs_ptr + pos * cs_stride + lo)
        sin = tl.load(cs_ptr + pos * cs_stride + HALF + lo)
        o_lo = _round_bf16(tl.fma(-x_hi, sin, x_lo * cos))
        o_hi = _round_bf16(tl.fma(x_lo, sin, x_hi * cos))
        if REST > 0:
            rest = tl.arange(0, REST)
            x_r = tl.load(row + col + ROT + rest).to(tl.float32)
            if HAS_NORM:
                x_r = _round_bf16((x_r * r) * tl.load(w_ptr + ROT + rest).to(tl.float32))
        if REST == 0:
            x_r = o_lo      # unused
        if is_k:
            slot = tl.load(slots_ptr + p).to(tl.int64)
            _store_rotated(kc_ptr + (slot * HKV + (h - HQ)) * D, o_lo, o_hi, x_r, HALF, ROT, REST, CACHE_FP8)
        else:
            _store_rotated(out_q_ptr + (p.to(tl.int64) * HQ + h) * D, o_lo, o_hi, x_r, HALF, ROT, REST, Q_FP8)
    else:
        hv = h - HQ - HKV
        v = tl.load(row + v_col + hv * D + full).to(tl.float32)
        slot = tl.load(slots_ptr + p).to(tl.int64)
        v_dst = vc_ptr + (slot * HKV + hv) * D
        if CACHE_FP8:
            tl.store(v_dst + full, e4m3_saturate(v).to(tl.float8e4nv))
        else:
            tl.store(v_dst + full, v.to(tl.bfloat16))


def qkv_norm_rope_slots(
    qkv: torch.Tensor,
    *,
    q_col: int,
    k_col: int,
    v_col: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    gather: torch.Tensor | None,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_fp8: bool,
    out_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """LLaDA2's FA4 path (``FA4PagedAttention.forward``): the packed queries [tokens, num_q_heads, head_dim] (E4M3 when
    ``q_fp8``, as ``to_e4m3`` casts them for an FP8 cache), with Q/K RMSNorm when both weights are given, neox RoPE
    over the first ``rotary_dim`` dimensions, and the keys and values written to the flat cache slots ``slots``
    [tokens] (the caches viewed as [slots, num_kv_heads, head_dim], bfloat16 or float8_e4m3fn) in the same kernel."""
    if qkv.dim() != 2 or qkv.stride(1) != 1 or qkv.dtype != torch.bfloat16:
        raise ValueError("qkv must be 2-D bfloat16 with a unit column stride")
    half, rest = rotary_dim // 2, head_dim - rotary_dim
    for n in (head_dim, half) + ((rest,) if rest else ()):
        if n & (n - 1) or n < 16:
            raise ValueError("head_dim, rotary_dim / 2 and head_dim - rotary_dim must be powers of two (>= 16)")
    if cos_sin_cache.dtype != torch.float32 or cos_sin_cache.shape[-1] != rotary_dim or cos_sin_cache.stride(1) != 1:
        raise ValueError("cos_sin_cache must be float32 [positions, rotary_dim]")
    if (q_weight is None) != (k_weight is None):
        raise ValueError("Q and K norms come together")
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    if not fp8 and k_cache.dtype != torch.bfloat16:
        raise ValueError("caches must be bfloat16 or float8_e4m3fn")
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        raise ValueError("caches must be contiguous")
    # The kernel writes slot s at s * num_kv_heads * head_dim and the queries as contiguous [tokens, heads, dim]
    for cache in (k_cache, v_cache):
        if tuple(cache.shape[-2:]) != (num_kv_heads, head_dim) or cache.dtype != k_cache.dtype:
            raise ValueError(f"the caches must end in [{num_kv_heads}, {head_dim}] (kv heads, head_dim), one dtype")
    tokens = int(gather.numel()) if gather is not None else int(qkv.shape[0])
    if slots.numel() != tokens:
        raise ValueError("slots needs one entry per packed token")
    if out_q is None:
        out_q = torch.empty((tokens, num_q_heads, head_dim), device=qkv.device,
                            dtype=torch.float8_e4m3fn if q_fp8 else torch.bfloat16)
    elif tuple(out_q.shape) != (tokens, num_q_heads, head_dim) or not out_q.is_contiguous():
        raise ValueError(f"out_q must be a contiguous [{tokens}, {num_q_heads}, {head_dim}] tensor")
    if tokens == 0:
        return out_q
    norm = q_weight is not None
    _qkv_slots_kernel[(tokens, num_q_heads + 2 * num_kv_heads)](
        qkv, qkv.stride(0),
        q_col, k_col, v_col,
        q_weight if norm else cos_sin_cache, k_weight if norm else cos_sin_cache,
        positions, cos_sin_cache, cos_sin_cache.stride(0),
        gather if gather is not None else slots, slots,
        k_cache, v_cache,
        out_q,
        eps=float(eps),
        HQ=int(num_q_heads),
        HKV=int(num_kv_heads),
        D=int(head_dim),
        ROT=int(rotary_dim),
        HAS_NORM=norm,
        HAS_GATHER=gather is not None,
        Q_FP8=bool(q_fp8),
        CACHE_FP8=fp8,
        num_warps=_NUM_WARPS,
    )
    return out_q


# ------------------------------------------------------------------------------------------------------------------
# Gemma 4's sandwich norms around the feed-forward block
# ------------------------------------------------------------------------------------------------------------------


@triton.jit
def _attn_residual_norms_kernel(
    attn_ptr, res_ptr,
    wb_ptr, wc_ptr, we_ptr, scale_ptr,
    h_ptr, c_ptr, e_ptr, r_ptr,
    root_size,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_MOE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_cols
    base = row * n_cols + offsets
    a = tl.load(attn_ptr + base, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(a * a, axis=0) / n_cols
    a *= tl.rsqrt(variance + eps)
    nb = _round_bf16(a * tl.load(wb_ptr + offsets, mask=mask, other=0.0).to(tl.float32))
    h = _round_bf16(nb + tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32))
    tl.store(h_ptr + base, h.to(tl.bfloat16), mask=mask)
    variance = tl.sum(h * h, axis=0) / n_cols
    hn = h * tl.rsqrt(variance + eps)
    tl.store(c_ptr + base, (hn * tl.load(wc_ptr + offsets, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16),
             mask=mask)
    if HAS_MOE:
        tl.store(e_ptr + base, (hn * tl.load(we_ptr + offsets, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16),
                 mask=mask)
        rn = _round_bf16(_round_bf16(hn) * root_size)
        tl.store(r_ptr + base, (rn * tl.load(scale_ptr + offsets, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16),
                 mask=mask)


def attn_residual_norms(
    attn: torch.Tensor,
    residual: torch.Tensor,
    *,
    w_post_attn: torch.Tensor,
    w_pre_ff: torch.Tensor,
    eps: float,
    w_pre_ff_moe: torch.Tensor | None = None,
    router_scale: torch.Tensor | None = None,
    router_root_size: float = 1.0,
):
    """``h = round(norm(attn) * w_post_attn) + residual`` and from ``h``: the dense MLP's input ``norm(h) *
    w_pre_ff``, and with the MoE weights the experts' input ``norm(h) * w_pre_ff_moe`` and the router's input
    ``round(round(norm(h)) * root_size) * router_scale`` (its weightless norm). Returns ``(h, dense_in,
    moe_in, router_in)`` (the last two None without the MoE weights), each [rows, hidden] bfloat16."""
    if attn.shape != residual.shape or attn.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        raise ValueError("attn and residual must be bfloat16 tensors of one shape")
    hidden = attn.shape[-1]
    a2, r2 = attn.reshape(-1, hidden), residual.reshape(-1, hidden)
    if not a2.is_contiguous():
        a2 = a2.contiguous()
    if not r2.is_contiguous():
        r2 = r2.contiguous()
    has_moe = w_pre_ff_moe is not None
    h = torch.empty_like(a2)
    c = torch.empty_like(a2)
    e = torch.empty_like(a2) if has_moe else None
    r = torch.empty_like(a2) if has_moe else None
    if a2.shape[0]:
        _attn_residual_norms_kernel[(a2.shape[0],)](
            a2, r2,
            w_post_attn, w_pre_ff, w_pre_ff_moe if has_moe else w_pre_ff, router_scale if has_moe else w_pre_ff,
            h, c, e if has_moe else c, r if has_moe else c,
            float(router_root_size),
            n_cols=hidden, eps=float(eps), BLOCK=triton.next_power_of_2(hidden), HAS_MOE=has_moe,
            num_warps=_NUM_WARPS,
        )
    shape = attn.shape
    return (h.view(shape), c.view(shape), None if e is None else e.view(shape), None if r is None else r.view(shape))


@triton.jit
def _ffn_residual_norms_kernel(
    dense_ptr, moe_ptr, res_ptr,
    wd_ptr, wf_ptr, wg_ptr, scalar_ptr, wn_ptr,
    out_ptr, next_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    next_eps: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_MOE: tl.constexpr,
    HAS_SCALAR: tl.constexpr,
    HAS_NEXT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_cols
    base = row * n_cols + offsets
    d = tl.load(dense_ptr + base, mask=mask, other=0.0).to(tl.float32)
    if HAS_MOE:
        variance = tl.sum(d * d, axis=0) / n_cols
        d *= tl.rsqrt(variance + eps)
        d = _round_bf16(d * tl.load(wd_ptr + offsets, mask=mask, other=0.0).to(tl.float32))
        m = tl.load(moe_ptr + base, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(m * m, axis=0) / n_cols
        m *= tl.rsqrt(variance + eps)
        m = _round_bf16(m * tl.load(wf_ptr + offsets, mask=mask, other=0.0).to(tl.float32))
        d = _round_bf16(d + m)
    variance = tl.sum(d * d, axis=0) / n_cols
    d *= tl.rsqrt(variance + eps)
    g = _round_bf16(d * tl.load(wg_ptr + offsets, mask=mask, other=0.0).to(tl.float32))
    out = _round_bf16(g + tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32))
    if HAS_SCALAR:
        out = _round_bf16(out * tl.load(scalar_ptr).to(tl.float32))
    tl.store(out_ptr + base, out.to(tl.bfloat16), mask=mask)
    if HAS_NEXT:
        variance = tl.sum(out * out, axis=0) / n_cols
        o = out * tl.rsqrt(variance + next_eps)
        tl.store(next_ptr + base, (o * tl.load(wn_ptr + offsets, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16),
                 mask=mask)


def ffn_residual_norms(
    dense: torch.Tensor,
    residual: torch.Tensor,
    *,
    w_post_ff: torch.Tensor,
    eps: float,
    moe: torch.Tensor | None = None,
    w_post_ff_dense: torch.Tensor | None = None,
    w_post_ff_moe: torch.Tensor | None = None,
    layer_scalar: torch.Tensor | None = None,
    w_next: torch.Tensor | None = None,
    next_eps: float | None = None,
):
    """The end of a Gemma 4 decoder layer: with the MoE, ``x = round(norm(dense) * w_post_ff_dense) +
    round(norm(moe) * w_post_ff_moe)``, else ``x = dense``; ``out = round(round(norm(x) * w_post_ff) + residual)
    * layer_scalar``; with ``w_next`` also the next layer's input norm ``norm(out) * w_next``. Returns ``(out,
    next_in)`` ([rows, hidden] bfloat16; ``next_in`` None without ``w_next``)."""
    if dense.shape != residual.shape or dense.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        raise ValueError("dense and residual must be bfloat16 tensors of one shape")
    has_moe = moe is not None
    if has_moe and (moe.shape != dense.shape or w_post_ff_dense is None or w_post_ff_moe is None):
        raise ValueError("the MoE branch needs its output and both post-feed-forward weights")
    hidden = dense.shape[-1]
    d2, r2 = dense.reshape(-1, hidden), residual.reshape(-1, hidden)
    m2 = moe.reshape(-1, hidden) if has_moe else d2
    d2, r2, m2 = (t if t.is_contiguous() else t.contiguous() for t in (d2, r2, m2))
    out = torch.empty_like(d2)
    nxt = torch.empty_like(d2) if w_next is not None else None
    if d2.shape[0]:
        _ffn_residual_norms_kernel[(d2.shape[0],)](
            d2, m2, r2,
            w_post_ff_dense if has_moe else w_post_ff, w_post_ff_moe if has_moe else w_post_ff, w_post_ff,
            layer_scalar if layer_scalar is not None else w_post_ff, w_next if w_next is not None else w_post_ff,
            out, nxt if nxt is not None else out,
            n_cols=hidden, eps=float(eps), next_eps=float(next_eps if next_eps is not None else eps),
            BLOCK=triton.next_power_of_2(hidden), HAS_MOE=has_moe, HAS_SCALAR=layer_scalar is not None,
            HAS_NEXT=w_next is not None, num_warps=_NUM_WARPS,
        )
    shape = dense.shape
    return out.view(shape), (None if nxt is None else nxt.view(shape))


# ------------------------------------------------------------------------------------------------------------------
# GELU (tanh) and multiply
# ------------------------------------------------------------------------------------------------------------------


@triton.jit
def _gelu_tanh_mul_kernel(x_ptr, out_ptr, n_cols: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < n_cols
    gate = tl.load(x_ptr + row * (2 * n_cols) + col, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + row * (2 * n_cols) + n_cols + col, mask=mask, other=0.0).to(tl.float32)
    # torch's GeluCUDAKernelImpl, approximate="tanh": 0.5 * x * (1 + tanh(kBeta * (x + kKappa * x^3)))
    k_beta = 0.7978845608028654
    k_kappa = 0.044715
    inner = k_beta * (gate + k_kappa * (gate * gate * gate))
    g = _round_bf16(0.5 * gate * (1.0 + libdevice.tanh(inner)))
    tl.store(out_ptr + row * n_cols + col, (g * up).to(tl.bfloat16), mask=mask)


def gelu_tanh_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``gelu_tanh(x[..., :d]) * x[..., d:]`` (the GELU rounded to bfloat16 before the multiply, as two torch ops)."""
    if x.dtype != torch.bfloat16 or x.shape[-1] % 2:
        raise ValueError("x must be bfloat16 with an even last dimension")
    d = x.shape[-1] // 2
    x2 = x.reshape(-1, 2 * d)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if out is None:
        out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
    o2 = out.view(-1, d)
    if x2.shape[0]:
        block = min(1024, triton.next_power_of_2(d))
        _gelu_tanh_mul_kernel[(x2.shape[0], triton.cdiv(d, block))](x2, o2, n_cols=d, BLOCK=block)
    return out


# ------------------------------------------------------------------------------------------------------------------
# Diffusion-Gemma's router: softmax, top-k, renormalisation and the per-expert scale in one kernel
# ------------------------------------------------------------------------------------------------------------------


@triton.jit
def _router_topk_kernel(logits_ptr, scale_ptr, w_ptr, id_ptr, E: tl.constexpr, K: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E)
    x = tl.load(logits_ptr + t * E + offs).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    p = e / tl.sum(e, axis=0)
    kr = tl.arange(0, K)
    wv = tl.zeros([K], tl.float32)
    iv = tl.zeros([K], tl.int32)
    for k in tl.static_range(K):           # the K largest in descending order (ties: the smaller expert first)
        best = tl.max(p, axis=0)
        idx = tl.min(tl.where(p == best, offs, E), axis=0)
        wv = tl.where(kr == k, best, wv)
        iv = tl.where(kr == k, idx, iv)
        p = tl.where(offs == idx, -float("inf"), p)
    wv = wv / tl.maximum(tl.sum(wv, axis=0), 1e-20)
    wv = wv * tl.load(scale_ptr + iv).to(tl.float32)
    tl.store(w_ptr + t * K + kr, wv)
    tl.store(id_ptr + t * K + kr, iv)


def router_topk(router_logits: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
    """Diffusion-Gemma's routing (``DiffusionGemmaMoE.forward``): ``probs = softmax(logits)``, the ``top_k`` largest,
    renormalised to sum 1 (at least 1e-20), times ``per_expert_scale`` of their experts. Returns ``(weights [tokens,
    top_k] float32, ids [tokens, top_k] int32)``, in descending order of probability."""
    if router_logits.dim() != 2 or router_logits.shape[1] & (router_logits.shape[1] - 1):
        raise ValueError("router_logits must be [tokens, experts] with a power-of-two expert count")
    if top_k & (top_k - 1):
        raise ValueError("top_k must be a power of two")
    x = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
    tokens, experts = x.shape
    w = torch.empty((tokens, top_k), dtype=torch.float32, device=x.device)
    ids = torch.empty((tokens, top_k), dtype=torch.int32, device=x.device)
    if tokens:
        _router_topk_kernel[(tokens,)](x, per_expert_scale, w, ids, E=experts, K=top_k, num_warps=1)
    return w, ids


__all__ = ["qkv_norm_rope_append", "qkv_norm_rope_slots", "attn_residual_norms", "ffn_residual_norms",
           "gelu_tanh_mul", "router_topk"]
