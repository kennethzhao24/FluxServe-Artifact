"""The paged E4M3 prefill of FlashInfer's SM120 FMHA (flashinfer/attention/cute_dsl/sm120_fmha.py,
sm120_fmha_fp8_paged_prefill, at the commit in ../SOURCE.txt) without FlashInfer's imports: the same checks, the same
compile options and the same TVM-FFI call. HND pools [num_pages, Hkv, page_size, D] in E4M3, packed Q [total_q, Hq, D]
in E4M3, output BF16 or FP16. Each row's queries are its last q_len positions (causal rows: up to their own position)."""
import math
import os

import torch
from cutlass.cute.typing import Float32, Int32

from .compile import compile_sm120_fmha_fp8_paged_kernel
from .fmha_prefill_fp8_tma import SM120FusedMultiHeadAttentionFP8ForwardTMA as _FMHA


def gqa_pack_size(num_qo_heads: int, num_kv_heads: int, q_tile: int = 128) -> int:
    """Largest power of two dividing both the GQA group and ``q_tile`` (FlashInfer's _gqa_pack_size)."""
    group = num_qo_heads // num_kv_heads
    return min(group & -group, q_tile)


def check_hnd_pool(name: str, pool: torch.Tensor) -> None:
    if pool.ndim != 4:
        raise ValueError(f"{name} must have HND shape (num_pages, Hkv, page_size, D), got {tuple(pool.shape)}")
    _, heads, page, dim = pool.shape
    if tuple(pool.stride()[1:]) != (page * dim, dim, 1) or pool.stride(0) < heads * page * dim:
        raise ValueError(f"{name} must use HND storage with compact [Hkv, page_size, D] planes, got {pool.stride()}")


def check_nhd_pool(name: str, pool: torch.Tensor) -> None:
    """NHD storage [num_pages, page_size, Hkv, D] with compact [page_size, Hkv, D] pages (the engines' caches)."""
    if pool.ndim != 4:
        raise ValueError(f"{name} must have NHD shape (num_pages, page_size, Hkv, D), got {tuple(pool.shape)}")
    _, page, heads, dim = pool.shape
    if tuple(pool.stride()[1:]) != (heads * dim, dim, 1) or pool.stride(0) < page * heads * dim:
        raise ValueError(f"{name} must use NHD storage with compact [page_size, Hkv, D] pages, got {pool.stride()}")


def _kernel(in_dtype, out_dtype, num_qo_heads, num_kv_heads, head_dim, page_size, device, *, is_causal, kv_tile,
            q_tile, with_lse, with_ranges, gqa, kv_layout, window_left, per_row):
    """The compiled kernel for a call (``compile_sm120_fmha_fp8_paged_kernel`` caches by its arguments, keywords in
    order, so ``paged_prefill`` and ``precompile`` both come through here)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return compile_sm120_fmha_fp8_paged_kernel(
        in_dtype=in_dtype, out_dtype=out_dtype, num_qo_heads=int(num_qo_heads), num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim), is_causal=bool(is_causal), kv_tile=int(kv_tile), q_tile=int(q_tile),
        num_tokens_per_page=int(page_size), device=device, with_lse=bool(with_lse),
        balanced_scheduler=bool(is_causal) and not per_row and os.environ.get("PRIMS_FMHA_DISABLE_BALANCED_SCHEDULING") != "1",
        enable_skip_softmax=False, with_kv_tile_ranges=bool(with_ranges), gqa_pack_size=int(gqa), kv_layout=kv_layout,
        window_left=None if window_left is None else int(window_left), per_row_causal=bool(per_row))


def precompile(*, num_qo_heads, num_kv_heads, head_dim, page_size, device, kv_layout="NHD", window_left=None,
               causal=(False, True), per_row=True, split=True, kv_tile=128, q_tile=128,
               in_dtype=torch.float8_e4m3fn, out_dtype=torch.bfloat16):
    """Compile the variants a server calls before its first forward (a CuTe DSL compile takes seconds): each causality
    in ``causal``, per-row flags, and each with the split's ranges and LSE (none with a window). Returns their count."""
    gqa = gqa_pack_size(num_qo_heads, num_kv_heads, q_tile)
    variants = [(bool(c), False) for c in causal] + ([(True, True)] if per_row else [])
    count = 0
    for is_causal, row in variants:
        for ranges in ((False, True) if split and window_left is None else (False,)):
            _kernel(in_dtype, out_dtype, num_qo_heads, num_kv_heads, head_dim, page_size, device, is_causal=is_causal,
                    kv_tile=kv_tile, q_tile=q_tile, with_lse=ranges, with_ranges=ranges, gqa=gqa, kv_layout=kv_layout,
                    window_left=window_left, per_row=row)
            count += 1
    return count


def paged_prefill(q, k_pool, v_pool, o, block_tables, seqlens_kv, cu_seqlens_q, *, is_causal=False, sm_scale=None,
                  max_seqlen_q=None, kv_tile=128, q_tile=128, lse=None, gqa=None, kv_tile_ranges=None,
                  enable_pdl=False, kv_layout="HND", window_left=None, row_causal=None):
    """One call of the paged kernel; ``o`` is written in place. ``gqa`` None: FlashInfer's default packing.
    ``kv_layout`` "NHD": the pools are the engines' [num_pages, page_size, Hkv, D] caches, read in place.
    ``window_left``: a sliding window, a query at position p sees keys k >= p - window_left (Diffusion-Gemma's sliding
    layers: window_left = W - 1). The window bounds the left side only, where FA4 and a mask |q - k| < W also bound a
    bidirectional row's right side: the two agree while a bidirectional row holds at most W queries, so a launch of
    bidirectional rows longer than that is refused (with ``row_causal`` the caller keeps them within it).
    ``row_causal``: one flag a request (a dLLM forward's committing rows causal, its denoising rows not) in one
    launch; ``is_causal`` is then ignored."""
    batch = block_tables.shape[0]
    # The kernel strides block_tables' rows by its width and maps ranges[c * batch + b] to request b's chunk c
    # (a one-request table cut from a wider one is contiguous whatever its row stride: there is no second row)
    if block_tables.dim() != 2 or not block_tables.is_contiguous():
        raise ValueError("block_tables must be a contiguous [requests, pages] table")
    if cu_seqlens_q.numel() != batch + 1 or seqlens_kv.numel() != batch:
        raise ValueError("cu_seqlens_q and seqlens_kv need one entry a request (block_tables' rows)")
    if kv_tile_ranges is not None and (lse is None or kv_tile_ranges.shape[0] % batch):
        raise ValueError("kv_tile_ranges need an LSE to merge their chunks and a whole number of chunks a request")
    if torch.cuda.get_device_capability(q.device) != (12, 0):
        raise RuntimeError("the SM120 FP8 FMHA needs an SM120 GPU")
    if q.ndim != 3:
        raise ValueError(f"q must be packed (total_q, Hq, D), got {tuple(q.shape)}")
    if kv_layout == "NHD":
        check_nhd_pool("k_pool", k_pool)
        check_nhd_pool("v_pool", v_pool)
        k_pool, v_pool = k_pool.permute(0, 2, 1, 3), v_pool.permute(0, 2, 1, 3)
    else:
        check_hnd_pool("k_pool", k_pool)
        check_hnd_pool("v_pool", v_pool)
    _, num_qo_heads, head_dim = q.shape
    _, num_kv_heads, page_size, head_dim_k = k_pool.shape
    if head_dim_k != head_dim or tuple(v_pool.shape) != tuple(k_pool.shape):
        raise ValueError("q, k_pool and v_pool disagree on head_dim or shape")
    batch = block_tables.shape[0]
    gqa = gqa_pack_size(num_qo_heads, num_kv_heads, q_tile) if gqa is None else int(gqa)
    if not _FMHA.can_implement_paged(_FMHA_DTYPES[q.dtype], _FMHA_DTYPES[o.dtype], q_shape=(batch, 1, num_qo_heads, head_dim),
                                     k_shape=(batch, 1, num_kv_heads, head_dim), num_tokens_per_page=page_size,
                                     kv_tile=kv_tile, q_tile=q_tile) \
            or (num_qo_heads // num_kv_heads) % gqa or q_tile % gqa:
        raise RuntimeError(f"the SM120 FP8 FMHA cannot run q {tuple(q.shape)}, pools {tuple(k_pool.shape)}, page "
                           f"{page_size}, kv_tile {kv_tile}, q_tile {q_tile}, gqa {gqa}")
    per_row = row_causal is not None
    if per_row:
        is_causal = True                    # the causal paths compiled; each row's flag decides its bound
    kernel = _kernel(q.dtype, o.dtype, num_qo_heads, num_kv_heads, head_dim, page_size, q.device, is_causal=is_causal,
                     kv_tile=kv_tile, q_tile=q_tile, with_lse=lse is not None, with_ranges=kv_tile_ranges is not None,
                     gqa=gqa, kv_layout=kv_layout, window_left=window_left, per_row=per_row)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if max_seqlen_q is None:
        max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    if window_left is not None and not is_causal and int(max_seqlen_q) > int(window_left) + 1:
        raise ValueError(f"a bidirectional row of {int(max_seqlen_q)} queries is longer than the window "
                         f"({int(window_left) + 1}), whose right side this kernel does not bound")
    kernel(q, k_pool, v_pool, o, lse, Float32(sm_scale * math.log2(math.e)), Float32(1.0), None,
           seqlens_kv.to(torch.int32), cu_seqlens_q.to(torch.int32), block_tables, None, Int32(int(max_seqlen_q)),
           bool(enable_pdl), kv_tile_ranges, row_causal.to(torch.int32) if per_row else None)
    return o


def _dtypes():
    import cutlass

    return {torch.float8_e4m3fn: cutlass.Float8E4M3FN, torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}


_FMHA_DTYPES = _dtypes()
