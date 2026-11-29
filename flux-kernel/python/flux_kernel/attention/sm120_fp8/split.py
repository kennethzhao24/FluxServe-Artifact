"""Split KV for the paged kernel (a dLLM forward of few rows over long prefixes leaves most of
the GPU idle; each row is one block of 32-256 queries, so its Q tiles are few). The bounds are FlashInfer's
``_paged_kv_split_bounds`` (flashinfer/attention/cute_dsl/sm120_fmha.py at the commit in ../SOURCE.txt), which estimates
the time in K/V tiles from the CTAs a request launches (its query tiles x head groups, with the GQA packing) against the
SM count; the merge is a Triton kernel of our own (FlashInfer's merge_states is not in the engine's FlashInfer).
Partial outputs follow the kernel's split layout: row ``p * num_chunks + c`` holds chunk ``c`` of token ``p``, with its
log2 LSE."""
import torch
import triton
import triton.language as tl



@triton.jit
def _ranges_kernel(kv_lens, qo_indptr, row_causal, out, rows, CHUNKS: tl.constexpr, TILE: tl.constexpr,
                   BLOCK: tl.constexpr, CAUSAL: tl.constexpr, PER_ROW: tl.constexpr):
    i = tl.arange(0, BLOCK)                             # entry c * rows + r
    keep = i < rows * CHUNKS
    c, r = i // rows, i % rows
    kv = tl.load(kv_lens + r, mask=keep, other=0)
    t = (kv + (TILE - 1)) // TILE
    lo = c * t // CHUNKS
    hi = (c + 1) * t // CHUNKS
    if CAUSAL or PER_ROW:
        # a causal row's inner bounds stop at the tile of its first query, kv - q (_paged_kv_split_bounds' guard)
        q = tl.load(qo_indptr + r + 1, mask=keep, other=0) - tl.load(qo_indptr + r, mask=keep, other=0)
        first = tl.maximum(kv - q, 0) // TILE
        lo_capped = tl.where(c > 0, tl.minimum(lo, first), lo)
        hi_capped = tl.where(c + 1 < CHUNKS, tl.minimum(hi, first), hi)
        if PER_ROW:
            causal = tl.load(row_causal + r, mask=keep, other=0) != 0
            lo = tl.where(causal, lo_capped, lo)
            hi = tl.where(causal, hi_capped, hi)
        else:
            lo = lo_capped
            hi = hi_capped
    tl.store(out + 2 * i, lo, mask=keep)
    tl.store(out + 2 * i + 1, hi, mask=keep)


def device_tile_ranges(kv_lens, num_chunks, kv_tile=128, *, qo_indptr=None, causal=False, row_causal=None):
    """kv_tile_ranges computed on the device from the rows' key counts for a fixed chunk count (a decode graph's
    bucket, as FA4's num_splits; graph-safe: no host work), in one launch: chunk c of row r covers tiles
    [c * t // n, (c + 1) * t // n) of its t = ceil(keys / kv_tile). A causal row (``causal``: every row; ``row_causal``:
    one flag a row, as the kernel's, then ``causal`` is ignored) has its inner bounds capped at the tile of its first
    query, (keys - queries) // kv_tile, its query count from ``qo_indptr``: FlashInfer's _paged_kv_split_bounds keeps
    that guard, and without it a chunk that starts inside the row's diagonal leaves the row's first queries no key,
    which the kernel turns into O = 0 * (1 / 0) = NaN with LSE -inf (2026-11-04: Nemotron's commits whose block
    straddles key 128 in split launches, which then decoded hidden tokens up to their cap). A row of fewer tiles than chunks leaves some
    empty, which write O = 0 and LSE = -inf and add nothing in the merge; a causal row's tiles past its queries are
    clamped in the kernel as unsplit. (The earlier torch version took about 8 launches, 6-10 us at one
    row.)"""
    rows = kv_lens.numel()
    per_row = row_causal is not None
    causal = bool(causal) and not per_row
    if (causal or per_row) and qo_indptr is None:
        raise ValueError("device_tile_ranges: causal rows need qo_indptr (their query counts)")
    if per_row and row_causal.dtype == torch.bool:
        row_causal = row_causal.view(torch.uint8)
    out = torch.empty((num_chunks * rows, 2), dtype=torch.int32, device=kv_lens.device)
    _ranges_kernel[(1,)](kv_lens, qo_indptr if (causal or per_row) else None, row_causal if per_row else None, out,
                         rows, CHUNKS=int(num_chunks), TILE=int(kv_tile),
                         BLOCK=max(16, triton.next_power_of_2(num_chunks * rows)), CAUSAL=causal, PER_ROW=per_row,
                         num_warps=4)
    return out


@triton.jit
def _merge_kernel(o_part, lse_part, out, H: tl.constexpr, D: tl.constexpr, C: tl.constexpr, BLOCK_D: tl.constexpr):
    p = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    lse_max = -float("inf")
    for c in range(C):
        lse_max = tl.maximum(lse_max, tl.load(lse_part + (p * C + c) * H + h))
    total = 0.0
    d = tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for c in range(C):
        lse = tl.load(lse_part + (p * C + c) * H + h)
        # a chunk without keys (LSE -inf; all chunks so: NaN here) weighs 0 and adds nothing, also when its O is NaN
        # (the kernel's 0 * (1 / 0) for a row that saw no key in it): 0 * NaN would be NaN
        w = tl.exp2(lse - lse_max)
        w = tl.where(w > 0.0, w, 0.0)
        total += w
        row = tl.load(o_part + ((p * C + c) * H + h) * D + d, mask=d < D, other=0.0).to(tl.float32)
        acc += tl.where(w > 0.0, w * row, 0.0)
    total = tl.where(total > 0.0, total, 1.0)        # a row with no keys at all (padding): O = 0
    tl.store(out + (p * H + h) * D + d, (acc / total).to(out.dtype.element_ty), mask=d < D)


def merge_chunks(o_part, lse_part, out, num_chunks):
    """out[p, h] = sum_c 2^(lse_c - max) o_c / sum_c 2^(lse_c - max) over the chunks of token p (an empty chunk has LSE
    -inf and adds nothing, whatever its O holds)."""
    total_q, heads, dim = out.shape
    _merge_kernel[(total_q, heads)](o_part, lse_part, out, H=heads, D=dim, C=num_chunks,
                                    BLOCK_D=triton.next_power_of_2(dim), num_warps=4)
    return out
