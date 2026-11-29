"""fi8's split-KV helpers (flux-kernel's flux_kernel.attention.sm120_fp8.split) under Triton's interpreter on the CPU. The
device ranges keep a causal row's chunks from starting inside its diagonal: FlashInfer's _paged_kv_split_bounds keeps
that guard, and without it (2026-11-04) Nemotron's commit blocks that straddle key 128 got a last chunk in which their
first queries saw no key, which the kernel writes as O = 0 * (1 / 0) = NaN with LSE -inf. Checked: non-causal rows keep
the even split of before; causal rows (every row, or by per-row flags) have every chunk start at or below the tile of
their first query and the chunks still cover their tiles in order; the merge gives a chunk without keys no weight even
when its O is NaN. split.py is loaded with a stand-in for its paged module (which imports CUTLASS's DSL); the kernel
itself is checked on the GPU."""

import importlib.util
import os
import sys
import types

os.environ["TRITON_INTERPRET"] = "1"                    # before Triton is imported: the kernels run on the CPU

import pytest
import torch

TILE = 128


def _load_split():
    """split.py as the module ``_fi8_split.split``, its ``from .paged import ...`` served by a stand-in."""
    root = importlib.util.find_spec("flux_kernel").submodule_search_locations[0]
    package = types.ModuleType("_fi8_split")
    package.__path__ = []
    paged = types.ModuleType("_fi8_split.paged")
    paged.gqa_pack_size = lambda hq, hkv, q_tile=128: min((hq // hkv) & -(hq // hkv), q_tile)
    paged.paged_prefill = None
    sys.modules.update({"_fi8_split": package, "_fi8_split.paged": paged})
    spec = importlib.util.spec_from_file_location("_fi8_split.split", os.path.join(root, "attention", "sm120_fp8",
                                                                                   "split.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


split = _load_split()


def _indptr(q_lens):
    return torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32)


def _ranges(kv_lens, n, q_lens=None, causal=False, row_causal=None):
    out = split.device_tile_ranges(torch.tensor(kv_lens, dtype=torch.int32), n,
                                   qo_indptr=None if q_lens is None else _indptr(q_lens), causal=causal,
                                   row_causal=row_causal)
    rows = len(kv_lens)
    return [[out[c * rows + r].tolist() for c in range(n)] for r in range(rows)]      # per row, its chunks in order


def _even(kv, n):
    t = -(-kv // TILE)
    return [[c * t // n, (c + 1) * t // n] for c in range(n)]


def _guarded(kv, q, n):
    """The rule for a causal row: the even split with its inner bounds capped at the tile of its first query."""
    first = max(kv - q, 0) // TILE
    t = -(-kv // TILE)
    bounds = [0] + [min(c * t // n, first) for c in range(1, n)] + [t]
    return [[bounds[c], bounds[c + 1]] for c in range(n)]


KV = [129, 159, 4129, 4096 + 100, 160, 128, 1000, 32, 1]     # commits that straddle key 128, long rows, aligned ones
Q = [32, 32, 32, 32, 32, 32, 300, 32, 1]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16])
def test_non_causal_rows_keep_the_even_split(n):
    assert _ranges(KV, n) == [_even(kv, n) for kv in KV]


@pytest.mark.parametrize("n", [2, 3, 4, 8, 16])
def test_a_causal_rows_chunks_start_at_or_below_its_first_query(n):
    got = _ranges(KV, n, Q, causal=True)
    assert got == [_guarded(kv, q, n) for kv, q in zip(KV, Q)]
    for chunks, kv, q in zip(got, KV, Q):
        t = -(-kv // TILE)
        assert chunks[0][0] == 0 and chunks[-1][1] == t
        assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:])) and all(lo <= hi for lo, hi in chunks)
        # every chunk with keys holds a key the row's first query (position kv - q) sees
        assert all(lo * TILE <= kv - q for lo, hi in chunks if hi > lo)


def test_the_straddling_commit_is_one_chunk():
    # keys 129: its 32 queries sit at positions 97..128; the even split's last chunk [1, 2) holds key 128 only, which
    # queries 97..127 do not see; the guard keeps the row in one chunk [0, 2)
    assert _even(129, 2) == [[0, 1], [1, 2]]
    assert _ranges([129], 2, [32], causal=True) == [[[0, 0], [0, 2]]]
    assert _ranges([129], 16, [32], causal=True)[0][-1] == [0, 2]


@pytest.mark.parametrize("flags_dtype", [torch.bool, torch.int32])
def test_per_row_flags_guard_only_the_causal_rows(flags_dtype):
    flags = [True, False, True, False, True, False, True, False, True]
    got = _ranges(KV, 4, Q, causal=False, row_causal=torch.tensor(flags).to(flags_dtype))
    assert got == [_guarded(kv, q, 4) if f else _even(kv, 4) for kv, q, f in zip(KV, Q, flags)]
    # with per-row flags, ``causal`` is ignored (the kernel's convention)
    assert _ranges(KV, 4, Q, causal=True, row_causal=torch.tensor(flags).to(flags_dtype)) == got


def test_causal_rows_need_their_query_counts():
    with pytest.raises(ValueError, match="qo_indptr"):
        split.device_tile_ranges(torch.tensor([129], dtype=torch.int32), 2, causal=True)
    with pytest.raises(ValueError, match="qo_indptr"):
        split.device_tile_ranges(torch.tensor([129], dtype=torch.int32), 2, row_causal=torch.tensor([True]))


def test_the_merge_gives_a_chunk_without_keys_no_weight_even_when_its_o_is_nan():
    heads, dim, chunks = 2, 8, 3
    gen = torch.Generator().manual_seed(0)
    o_part = torch.randn(3 * chunks, heads, dim, generator=gen).to(torch.bfloat16)
    lse = torch.randn(3 * chunks, heads, generator=gen)
    o_part[0 * chunks + 2] = float("nan")              # token 0, chunk 2: the kernel's O for a row without keys
    lse[0 * chunks + 2] = float("-inf")
    lse[2 * chunks:3 * chunks] = float("-inf")          # token 2: no keys in any chunk (padding)
    o_part[2 * chunks + 1] = float("nan")
    out = torch.empty(3, heads, dim, dtype=torch.bfloat16)
    split.merge_chunks(o_part, lse, out, chunks)
    assert torch.isfinite(out.float()).all()

    def expect(token, use):
        w = torch.exp2(lse[token * chunks:(token + 1) * chunks] - lse[token * chunks:(token + 1) * chunks].max(0).values)
        w = torch.where(torch.tensor(use)[:, None], w, torch.zeros_like(w))
        o = o_part[token * chunks:(token + 1) * chunks].float()
        return (torch.nan_to_num(o) * w[..., None]).sum(0) / w.sum(0)[:, None]

    assert torch.allclose(out[0].float(), expect(0, [True, True, False]), atol=1e-2, rtol=0)
    assert torch.allclose(out[1].float(), expect(1, [True, True, True]), atol=1e-2, rtol=0)
    assert torch.equal(out[2].float(), torch.zeros(heads, dim))
