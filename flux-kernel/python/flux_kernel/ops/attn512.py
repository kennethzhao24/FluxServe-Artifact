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

"""Paged attention for Diffusion-Gemma's full-attention layers (head_dim 512, GQA).

FlashAttention-2 stops at head_dim 256; FlashInfer runs head_dim 512 with smaller tiles, and its full layers cost 2.9x a
sliding layer a call for 2x the work (a profile of the served engine). vLLM runs these layers on its Triton backend on SM120 (FlashInfer's
trtllm-gen kernels take 512 on SM100 only); the DualKV paper (arXiv 2605.15422) extends FA2 to 512 with 64 x 64 tiles.

One Triton program per (query tile, KV head): a tile is BLOCK_Q queries of one row times the GROUP query heads of the KV
head, so each key and value tile loaded serves the whole group. The 512 dimensions are taken as two halves of 256 in
both products, and the softmax is the online one (base 2). Rows are non-causal (Diffusion-Gemma's denoising canvases)
or causal with their queries at the end of their keys (prefill, commit), by a per-row flag: one launch for a mixed
forward, as vLLM's per-sequence causal flags. The cache is the engine's paged one ([pages, page, KV heads, 512], BF16 or
E4M3 at scale 1); a key tile never crosses a page (BLOCK_N divides the page)."""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

# The tiles by the cache's dtype: E4M3 the tile benchmark's best (0.783x FlashInfer's own modes); BF16 keeps 4 x 32,
# as 8 x 64 asks 136 KiB of shared memory there (the limit is 99 KiB)
CONFIG_FP8 = dict(BLOCK_Q=8, BLOCK_N=64, num_warps=8, num_stages=1)
CONFIG_BF16 = dict(BLOCK_Q=4, BLOCK_N=32, num_warps=8, num_stages=1)
# K from V: the K tile is 128 wide and both V tiles live through the score and the PV product; 8 x 32
# until the GPU bench sets it (a key tile of 64 asks the V halves and k_R at once)
CONFIG_FP8_KFROMV = dict(BLOCK_Q=8, BLOCK_N=32, num_warps=8, num_stages=1)
CONFIG = CONFIG_FP8
# E4M3 products, measured unsplit at 1-32
# canvases over 1K-16K keys: 4 x 32 with 4 warps and 2 stages the least total, 0.93x the E4M3-cache tiles (8 x 64, 8
# warps, 1 stage; 0.71-0.94x from 8 canvases over 16K down to 1 canvas, 1.11x at 8 canvases over 1K)
CONFIG_FP8_PRODUCTS = dict(BLOCK_Q=4, BLOCK_N=32, num_warps=4, num_stages=2)
FP8_PV = True                           # with E4M3 products: PV in E4M3 too (False: the score's product only)


def config(kv_dtype, k_from_v: bool = False) -> dict:
    """The tiles for a cache of ``kv_dtype`` (and the K-from-V layout)."""
    if kv_dtype == torch.float8_e4m3fn:
        return CONFIG_FP8_KFROMV if k_from_v else CONFIG_FP8
    return CONFIG_BF16

if triton is not None:
    from flux_kernel.attention.e4m3 import e4m3_saturate

    @triton.jit
    def _attn512_kernel(q_ptr, k_ptr, v_ptr, o_ptr, tile_row_ptr, tile_q0_ptr, qo_indptr_ptr, kv_indptr_ptr,
                        kv_indices_ptr, kv_len_ptr, causal_ptr, qk_scale, po_ptr, pml_ptr,
                        stride_qt, stride_qh, stride_kp, stride_ks, stride_kh, stride_vp, stride_vs, stride_vh,
                        stride_ot, stride_oh, stride_pos, stride_pot, stride_poh, stride_pms, stride_pmt,
                        GROUP: tl.constexpr, PAGE: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr,
                        CT: tl.constexpr, K_FROM_V: tl.constexpr, SPLITS: tl.constexpr, FP8: tl.constexpr = False,
                        FP8_PV: tl.constexpr = True):
        # CT: the products' input type, bfloat16 (float32 only under Triton's interpreter, whose dot cannot take bf16)
        # K_FROM_V: the K cache holds RoPE(v) on the rotated pairs only (dims 0..63 and
        # 256..319 as 0..127); a key tile is assembled from them and the V tile (V elsewhere: K / c = RoPE(v) is v
        # there), so the score costs what full K's does while K's reads are a quarter; the factor c is in qk_scale.
        # SPLITS > 1: this program takes one of SPLITS key ranges and writes its unnormalised output, max and sum to
        # the partials (po, pml) for _attn512_combine_kernel.
        # FP8: both products in E4M3, as the sliding layers' FA4 and LLaDA's / Nemotron's
        # attention: the query cast in the kernel (saturated to +-448), K and V as the cache holds them, P scaled by 256
        # before its E4M3 cast (FA4's and FlashInfer's SM120 FP8 kernels do the same) and the output divided back.
        # FP8_PV False: the score's product only, P and V in BF16 (an E4M3 B operand in row-major [keys, dims] may cost
        # Triton a transposition through shared memory; the GPU check times both).
        tile = tl.program_id(0)
        kvh = tl.program_id(1)
        split = tl.program_id(2)
        row = tl.load(tile_row_ptr + tile)
        q0 = tl.load(tile_q0_ptr + tile)
        q_start = tl.load(qo_indptr_ptr + row)
        q_len = tl.load(qo_indptr_ptr + row + 1) - q_start
        kv_len = tl.load(kv_len_ptr + row)
        causal = tl.load(causal_ptr + row)
        page_base = tl.load(kv_indptr_ptr + row)
        M: tl.constexpr = BLOCK_Q * GROUP
        mi = tl.arange(0, M)
        qi = q0 + mi // GROUP
        head = kvh * GROUP + mi % GROUP
        qmask = qi < q_len
        qpos = kv_len - q_len + qi                         # the queries end at the row's last key
        d = tl.arange(0, 256)
        q_off = (q_start + qi).to(tl.int64)[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :]
        if FP8:
            q_lo = tl.load(q_ptr + q_off, mask=qmask[:, None], other=0.0).to(tl.float32)
            q_hi = tl.load(q_ptr + q_off + 256, mask=qmask[:, None], other=0.0).to(tl.float32)
            q_lo = e4m3_saturate(q_lo).to(tl.float8e4nv, fp_downcast_rounding="rtne")
            q_hi = e4m3_saturate(q_hi).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        else:
            q_lo = tl.load(q_ptr + q_off, mask=qmask[:, None], other=0.0).to(CT)
            q_hi = tl.load(q_ptr + q_off + 256, mask=qmask[:, None], other=0.0).to(CT)
        rot = (d < 64)[None, :]                            # K_FROM_V: the rotated dims of each half
        m_i = tl.full((M,), float("-inf"), tl.float32)
        l_i = tl.zeros((M,), tl.float32)
        acc_lo = tl.zeros((M, 256), tl.float32)
        acc_hi = tl.zeros((M, 256), tl.float32)
        end = kv_len
        if causal != 0:                                    # the tile's last query sees keys up to its position
            end = tl.minimum(kv_len, kv_len - q_len + q0 + BLOCK_Q)
        lo_key = 0
        if SPLITS > 1:                                     # this split's keys, in whole key tiles
            chunk = tl.cdiv(tl.cdiv(end, BLOCK_N), SPLITS) * BLOCK_N
            lo_key = split * chunk
            end = tl.minimum(end, lo_key + chunk)
        n_off = tl.arange(0, BLOCK_N)
        for start in range(lo_key, end, BLOCK_N):
            n = start + n_off
            nmask = n < kv_len
            page = tl.load(kv_indices_ptr + page_base + start // PAGE).to(tl.int64)
            slot = (start % PAGE + n_off).to(tl.int64)
            v_off = page * stride_vp + slot[:, None] * stride_vs + kvh * stride_vh + d[None, :]
            if K_FROM_V:                                   # the V tiles first: they give the key tile too
                v_lo = tl.load(v_ptr + v_off, mask=nmask[:, None], other=0.0).to(CT)
                v_hi = tl.load(v_ptr + v_off + 256, mask=nmask[:, None], other=0.0).to(CT)
                kr_off = page * stride_kp + slot[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                kr_lo = tl.load(k_ptr + kr_off, mask=nmask[:, None] & rot, other=0.0).to(CT)        # k_R 0..63
                kr_hi = tl.load(k_ptr + kr_off + 64, mask=nmask[:, None] & rot, other=0.0).to(CT)   # k_R 64..127
                s = (tl.dot(q_lo, tl.trans(tl.where(rot, kr_lo, v_lo)))
                     + tl.dot(q_hi, tl.trans(tl.where(rot, kr_hi, v_hi))))
            elif FP8:                                      # E4M3 tiles straight into the product
                k_off = page * stride_kp + slot[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                k_lo = tl.load(k_ptr + k_off, mask=nmask[:, None], other=0.0)
                k_hi = tl.load(k_ptr + k_off + 256, mask=nmask[:, None], other=0.0)
                s = tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))
            else:                                          # as before: K, the score, then V
                k_off = page * stride_kp + slot[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                k_lo = tl.load(k_ptr + k_off, mask=nmask[:, None], other=0.0).to(CT)
                k_hi = tl.load(k_ptr + k_off + 256, mask=nmask[:, None], other=0.0).to(CT)
                s = tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))
            s = s * qk_scale
            ok = nmask[None, :] & ((causal == 0) | (n[None, :] <= qpos[:, None]))
            s = tl.where(ok, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if FP8 and FP8_PV:
                v_lo = tl.load(v_ptr + v_off, mask=nmask[:, None], other=0.0)
                v_hi = tl.load(v_ptr + v_off + 256, mask=nmask[:, None], other=0.0)
                pb = (p * 256.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")   # P in (0, 1] -> (0, 256]
            elif FP8:
                v_lo = tl.load(v_ptr + v_off, mask=nmask[:, None], other=0.0).to(tl.bfloat16)
                v_hi = tl.load(v_ptr + v_off + 256, mask=nmask[:, None], other=0.0).to(tl.bfloat16)
                pb = p.to(tl.bfloat16)
            else:
                if not K_FROM_V:
                    v_lo = tl.load(v_ptr + v_off, mask=nmask[:, None], other=0.0).to(CT)
                    v_hi = tl.load(v_ptr + v_off + 256, mask=nmask[:, None], other=0.0).to(CT)
                pb = p.to(CT)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(pb, v_lo)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(pb, v_hi)
            m_i = m_new
        if FP8 and FP8_PV:                                 # P was scaled by 256
            acc_lo = acc_lo * (1.0 / 256.0)
            acc_hi = acc_hi * (1.0 / 256.0)
        if SPLITS > 1:                                     # the partials, normalised in the combine
            t64 = (q_start + qi).to(tl.int64)
            po_off = split * stride_pos + t64[:, None] * stride_pot + head[:, None] * stride_poh + d[None, :]
            tl.store(po_ptr + po_off, acc_lo, mask=qmask[:, None])
            tl.store(po_ptr + po_off + 256, acc_hi, mask=qmask[:, None])
            pm_off = split * stride_pms + t64 * stride_pmt + head * 2
            tl.store(pml_ptr + pm_off, m_i, mask=qmask)
            tl.store(pml_ptr + pm_off + 1, l_i, mask=qmask)
        else:
            inv = 1.0 / tl.where(l_i > 0, l_i, 1.0)
            o_off = (q_start + qi).to(tl.int64)[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :]
            tl.store(o_ptr + o_off, (acc_lo * inv[:, None]).to(o_ptr.dtype.element_ty), mask=qmask[:, None])
            tl.store(o_ptr + o_off + 256, (acc_hi * inv[:, None]).to(o_ptr.dtype.element_ty), mask=qmask[:, None])

    @triton.jit
    def _attn512_combine_kernel(o_ptr, po_ptr, pml_ptr, stride_ot, stride_oh, stride_pos, stride_pot, stride_poh,
                                stride_pms, stride_pmt, SPLITS: tl.constexpr):
        # one program per (token, query head): the splits' outputs weighted by exp2(m_s - max) and summed, over their
        # weighted sums (base 2, as the attention kernel's online softmax)
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        d = tl.arange(0, 512)
        m_max = float("-inf")
        for s in range(SPLITS):
            m_max = tl.maximum(m_max, tl.load(pml_ptr + s * stride_pms + t * stride_pmt + h * 2))
        m_safe = tl.where(m_max > float("-inf"), m_max, 0.0)
        acc = tl.zeros((512,), tl.float32)
        l_sum = 0.0
        for s in range(SPLITS):
            m_s = tl.load(pml_ptr + s * stride_pms + t * stride_pmt + h * 2)
            w = tl.where(m_s > float("-inf"), tl.exp2(m_s - m_safe), 0.0)
            l_sum += w * tl.load(pml_ptr + s * stride_pms + t * stride_pmt + h * 2 + 1)
            acc += w * tl.load(po_ptr + s * stride_pos + t * stride_pot + h * stride_poh + d)
        inv = 1.0 / tl.where(l_sum > 0, l_sum, 1.0)
        tl.store(o_ptr + t * stride_ot + h * stride_oh + d, (acc * inv).to(o_ptr.dtype.element_ty))


def tiles(q_lens, block_q: int, device):
    """The query tiles of a forward: (row of each tile, its first query in the row), int32 on ``device``."""
    rows, firsts = [], []
    for r, n in enumerate(q_lens):
        for q0 in range(0, int(n), block_q):
            rows.append(r)
            firsts.append(q0)
    return (torch.tensor(rows, dtype=torch.int32, device=device), torch.tensor(firsts, dtype=torch.int32, device=device))


def splits_for(programs: int, sms: int | None = None, cap: int = 8) -> int:
    """The key-range splits that let ``programs`` (query tiles x KV heads) fill the GPU twice over (flash-decoding):
    1 when they do already."""
    if sms is None:
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count \
            if torch.cuda.is_available() else 1
    if programs <= 0 or programs >= 2 * sms:
        return 1
    return max(1, min(int(cap), -(-2 * sms // programs)))


def partials(tokens: int, heads: int, splits: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The split partials' storage: outputs [splits, tokens, heads, 512] and (max, sum) [splits, tokens, heads, 2],
    float32 (a decode graph keeps one pair per bucket)."""
    return (torch.empty((splits, tokens, heads, 512), dtype=torch.float32, device=device),
            torch.empty((splits, tokens, heads, 2), dtype=torch.float32, device=device))


def attn512(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, *, qo_indptr: torch.Tensor,
            kv_indptr: torch.Tensor, kv_indices: torch.Tensor, kv_lens: torch.Tensor, causal: torch.Tensor,
            tile_rows: torch.Tensor, tile_q0: torch.Tensor, sm_scale: float, out: torch.Tensor | None = None,
            block_q: int | None = None, block_n: int | None = None, num_warps: int | None = None,
            num_stages: int | None = None, k_from_v: bool = False, splits: int = 1,
            workspace: tuple[torch.Tensor, torch.Tensor] | None = None, fp8: bool = False,
            fp8_pv: bool | None = None) -> torch.Tensor:
    """Attention of the packed queries ``q`` [tokens, Hq, 512] (BF16) over the paged ``k_cache`` / ``v_cache``
    [pages, page, Hkv, 512] (BF16 or E4M3): rows by ``qo_indptr`` [rows + 1] (int32), their pages by ``kv_indptr`` /
    ``kv_indices``, key counts ``kv_lens`` [rows], causal flags ``causal`` [rows] (int32: 0 sees every key, 1 the keys
    up to its position, the queries ending at the last key), and the query tiles of ``tiles()`` for the same
    ``block_q``. ``k_from_v``: ``k_cache`` is [pages, page, Hkv, 128], RoPE(v) on the
    rotated pairs, and the score's other dims come from V; ``sm_scale`` then carries k_norm's factor c. ``splits`` > 1:
    each tile's keys in that many ranges, combined after (``workspace``: ``partials()`` storage, else allocated).
    ``fp8``: both products in E4M3 (an E4M3 cache, no K from V; on the GPU: Triton's
    interpreter has no E4M3 product, so it runs BF16); ``fp8_pv`` False keeps the PV product in BF16 (None:
    ``FP8_PV``). Returns [tokens, Hq, 512] in ``q``'s dtype."""
    if triton is None:
        raise RuntimeError("attn512 needs Triton")
    tokens, hq, dim = q.shape
    pages, page, hkv, kdim = k_cache.shape
    if dim != 512 or kdim != (128 if k_from_v else 512) or v_cache.shape[-1] != 512 or v_cache.shape[1] != page:
        raise ValueError("attn512 is for head_dim 512 (a K cache of 128 with k_from_v)")
    if hq % hkv:
        raise ValueError("query heads must be a multiple of the KV heads")
    group = hq // hkv
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if fp8 and (k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn or k_from_v):
        raise ValueError("attn512's E4M3 products need an E4M3 cache and full K")
    fp8 = bool(fp8) and not interpret
    cfg = CONFIG_FP8_PRODUCTS if fp8 else config(k_cache.dtype, k_from_v)
    block_q = int(block_q or cfg["BLOCK_Q"])
    block_n = int(block_n or cfg["BLOCK_N"])
    if page % block_n:
        raise ValueError("BLOCK_N must divide the page size")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("attn512 needs the head dimension contiguous")
    out = torch.empty_like(q) if out is None else out
    ntiles = int(tile_rows.numel())
    splits = max(1, int(splits))
    if ntiles:
        if splits > 1:
            po, pml = workspace if workspace is not None else partials(tokens, hq, splits, q.device)
            if (po.shape[0] < splits or po.shape[1] < tokens or pml.shape[0] < splits or pml.shape[1] < tokens
                    or po.shape[2] < hq or po.shape[3] != 512 or pml.shape[2] < hq or pml.shape[3] != 2):
                raise ValueError("the split workspace is smaller than the forward or not partials()' layout "
                                 "([splits, tokens, heads, 512] and [splits, tokens, heads, 2])")
        else:
            po = pml = out                              # unused: the kernel writes the output itself
        _attn512_kernel[(ntiles, hkv, splits)](
            q, k_cache, v_cache, out, tile_rows, tile_q0, qo_indptr, kv_indptr, kv_indices, kv_lens, causal,
            float(sm_scale) * 1.4426950408889634, po, pml,
            q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), out.stride(0), out.stride(1),
            po.stride(0) if splits > 1 else 0, po.stride(1) if splits > 1 else 0, po.stride(2) if splits > 1 else 0,
            pml.stride(0) if splits > 1 else 0, pml.stride(1) if splits > 1 else 0,
            GROUP=group, PAGE=page, BLOCK_Q=block_q, BLOCK_N=block_n,
            CT=tl.float32 if interpret else tl.bfloat16,
            K_FROM_V=bool(k_from_v), SPLITS=splits, FP8=fp8, FP8_PV=FP8_PV if fp8_pv is None else bool(fp8_pv),
            num_warps=int(num_warps or cfg["num_warps"]), num_stages=int(num_stages or cfg["num_stages"]),
        )
        if splits > 1:
            _attn512_combine_kernel[(tokens, hq)](
                out, po, pml, out.stride(0), out.stride(1), po.stride(0), po.stride(1), po.stride(2),
                pml.stride(0), pml.stride(1), SPLITS=splits, num_warps=4)
    return out


__all__ = ["attn512", "tiles", "config", "splits_for", "partials", "CONFIG", "CONFIG_FP8", "CONFIG_BF16",
           "CONFIG_FP8_KFROMV", "CONFIG_FP8_PRODUCTS"]
