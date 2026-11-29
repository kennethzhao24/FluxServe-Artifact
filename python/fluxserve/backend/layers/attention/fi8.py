"""FlashInfer's SM120 FP8 FMHA, adapted (``flux_kernel.attention.sm120_fp8`` in flux-kernel,
vendored from FlashInfer with our changes, flux-kernel/third_party/sm120_fp8.SOURCE.txt): NHD pages read in place, pages of 16-256 tokens, a sliding window, per-row causality in one launch
and split KV with its ranges computed on the device. One kernel for LLaDA2.x's and Nemotron's attention (in place of
FA4's E4M3 kernel) and for Diffusion-Gemma's sliding layers (in place of FlashInfer's FA2 and FA4), on the E4M3 cache;
the numerics are FA4's E4M3 path (E4M3 Q, K, V and P scaled by 256 before its cast, FP32 accumulation;
1e-5 relative L2 between the two kernels)."""

from __future__ import annotations

import inspect
import json
import os
from functools import lru_cache
from typing import Optional

import torch

# Set by the runners (--fp8-attention-kernel): "fa4" (FA4's E4M3 kernel), "fi8" (this kernel) or "auto" (per forward, the
# faster of the two by a table measured on the GPU). split_min: SplitKV's
# threshold (--fa4-split-kv-min-len), the keys from which a decode graph's split variant runs.
_FI8 = {"on": False, "mode": "fa4", "table": None, "split_min": 0}
_VARIANTS = ("fa4", "fi8", "fa4_split", "fi8_split")
_FAR = 1 << 30

# The per-forward tables measured on a GPU and shipped in tables/, by a name its CUDA device name contains
SHIPPED_TABLES = {"RTX PRO 6000": "fp8_attention_rtx_pro_6000.json"}
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")


def shipped_fp8_attention_table(device_name: str) -> Optional[str]:
    """The table shipped for the GPU of this CUDA device name (tables/), None for a GPU without one."""
    for name, file in SHIPPED_TABLES.items():
        if name in str(device_name):
            return os.path.join(TABLE_DIR, file)
    return None


def resolve_fp8_attention(kernel: str, table: str, *, capability: tuple, device_name: str) -> tuple[str, str, str]:
    """(kernel, table, why) the runner runs for --fp8-attention-kernel and --fp8-attention-table on this GPU. auto picks
    per forward among the kernels the GPU runs: where this kernel does not run (it is SM120's; SM100 has FA4 alone) or
    no table was measured, that is FA4 in every call; without --fp8-attention-table it reads the table shipped for the
    GPU. fa4 and fi8 are kept, and an explicit table too. ``why`` says what auto chose, for the log ("" otherwise)."""
    if kernel != "auto":
        return kernel, table, ""
    if tuple(int(x) for x in capability) != (12, 0):
        return "fa4", "", (f"FA4 in every call: FlashInfer's SM120 FP8 kernel does not run on SM{capability[0]}"
                           f"{capability[1]} ({device_name})")
    if table:
        return "auto", table, f"per forward by {table}"
    shipped = shipped_fp8_attention_table(device_name)
    if shipped is None:
        return "fa4", "", (f"FA4 in every call: no table measured for {device_name} (give --fp8-attention-table, "
                           "measured on this GPU, for the per-forward choice)")
    return "auto", shipped, f"per forward by the table shipped for this GPU, {shipped}"


def load_fp8_attention_table(source) -> dict:
    """A per-forward kernel table (a path or a dict): {family: {"heads": [hq, hkv, d], "page": p, "rows": [...],
    "kv": [...], "us": {"fa4" | "fi8" | "fa4_split" | "fi8_split": [[us a call, per kv] per rows]}}}, rows and keys
    ascending; written by a kernel benchmark on the GPU."""
    if not isinstance(source, dict):
        with open(source, encoding="utf-8") as f:
            source = json.load(f)
    for family, t in source.items():
        rows, kv = [int(r) for r in t.get("rows", ())], [int(k) for k in t.get("kv", ())]
        if not rows or not kv or rows != sorted(set(rows)) or kv != sorted(set(kv)):
            raise ValueError(f"the fp8 attention table's {family!r} needs distinct, ascending rows and kv")
        for name in _VARIANTS:
            grid = t.get("us", {}).get(name)
            if grid is None or len(grid) != len(rows) or any(len(line) != len(kv) for line in grid):
                raise ValueError(f"the fp8 attention table's {family!r} needs us[{name!r}] of {len(rows)} x {len(kv)}")
    return source


def fp8_table_entry(tables: dict, family: str, page_size: int):
    """(key, entry) of a model family's kernel table for pages of ``page_size``: an entry measured at that page
    ("<family>@<page>", e.g. LLaDA2.2 in blocks of 32) before the family's own entry; (None, None) without either."""
    for key in (f"{family}@{int(page_size)}", family):
        if key in tables:
            return key, tables[key]
    return None, None


def configure_fi8(on: bool, *, mode: Optional[str] = None, table: Optional[dict] = None, split_min: int = 0) -> None:
    """Process-wide, as --fused-ops: whether LLaDA's and Nemotron's attention calls may take this kernel, and how it is
    chosen (``mode`` "fi8": every call; "auto": per forward by ``table``, one family's entry)."""
    mode = ("fi8" if on else "fa4") if mode is None else str(mode)
    if mode not in ("fa4", "fi8", "auto") or (mode == "fa4") == bool(on):
        raise ValueError(f"configure_fi8: mode {mode!r} with on={on}")
    if mode == "auto" and table is None:
        raise ValueError("--fp8-attention-kernel auto needs a table (--fp8-attention-table)")
    _FI8.update(on=bool(on), mode=mode, table=table if mode == "auto" else None, split_min=int(split_min or 0))


def fi8_enabled() -> bool:
    return _FI8["on"]


def fp8_kernel_mode() -> str:
    return _FI8["mode"]


def fp8_kernel_for(rows: int, kv_lo: int, kv_hi: Optional[int] = None, *, split: bool = False) -> str:
    """The kernel ("fa4" or "fi8") for a forward of ``rows`` rows whose keys run from ``kv_lo`` to ``kv_hi`` (one
    forward: its longest row, kv_hi None): the mode unless it is auto; with auto, the one with the least time summed
    over the table's key points in that range (the first point at or above kv_lo when none is inside), at the first
    row count at or above ``rows`` (the last beyond it); ``split``: each kernel with its own SplitKV count."""
    mode = _FI8["mode"]
    if mode != "auto":
        return mode
    t = _FI8["table"]
    rows_at = next((i for i, r in enumerate(t["rows"]) if r >= rows), len(t["rows"]) - 1)
    hi = kv_lo if kv_hi is None else kv_hi
    points = [i for i, kv in enumerate(t["kv"]) if kv_lo <= kv <= hi]
    if not points:
        points = [next((i for i, kv in enumerate(t["kv"]) if kv >= kv_lo), len(t["kv"]) - 1)]
    suffix = "_split" if split else ""
    fa4 = sum(t["us"]["fa4" + suffix][rows_at][i] for i in points)
    fi8 = sum(t["us"]["fi8" + suffix][rows_at][i] for i in points)
    return "fi8" if fi8 <= fa4 else "fa4"


def long_kv_kernel(rows: int) -> str:
    """The kernel of a forward over long keys (SplitKV's, from --fa4-split-kv-min-len on), with its own split count."""
    return fp8_kernel_for(rows, _FI8["split_min"], _FAR, split=True)


def fp8_graph_kernel(rows: int, *, block: int, split: bool, has_split_graph: bool, mixed: bool = False) -> str:
    """A decode graph's kernel, fixed when it is captured: a mixed-causality graph's is fi8 (one launch, 2-3x faster than FA4's
    two calls); a split graph's serves the keys from SplitKV's threshold on; a plain graph's the keys
    below it when the bucket has a split graph, else every length."""
    if not _FI8["on"]:
        return "fa4"
    if mixed:
        return "fi8"
    if split:
        return long_kv_kernel(rows)
    return fp8_kernel_for(rows, block, _FI8["split_min"] - 1 if has_split_graph and _FI8["split_min"] else _FAR)


@lru_cache(maxsize=1)
def load_fi8():
    try:
        from flux_kernel.attention import sm120_fp8
    except ImportError as exc:
        raise RuntimeError(
            "--fp8-attention-kernel fi8 needs flux_kernel.attention.sm120_fp8 (flux-kernel/python on PYTHONPATH) and "
            "nvidia-cutlass-dsl >= 4.7 with cutlass.experimental"
        ) from exc
    return sm120_fp8


def fi8_supported() -> bool:
    """True if the loaded package has what the engines call: NHD pages, a window, per-row causality, the split's
    device ranges (with the causal rows' guard) and merge, and precompile."""
    fi = load_fi8()
    params = inspect.signature(fi.paged_prefill).parameters
    if not (all(p in params for p in ("kv_layout", "window_left", "row_causal")) and all(
            hasattr(fi, name) for name in ("device_tile_ranges", "merge_chunks", "precompile"))):
        return False
    ranges = inspect.signature(fi.device_tile_ranges).parameters
    return all(p in ranges for p in ("qo_indptr", "causal", "row_causal"))


def fi8_attend(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, *, qo_indptr: torch.Tensor,
               kv_lens: torch.Tensor, page_table: torch.Tensor, max_q_len: int, scale: float, causal: bool = False,
               row_causal: Optional[torch.Tensor] = None, window_left: Optional[int] = None,
               num_splits: int = 1) -> torch.Tensor:
    """The attention of the packed E4M3 queries ``q`` [tokens, Hq, D] over the E4M3 NHD caches [pages, page, Hkv, D]:
    rows by ``qo_indptr``, their pages by ``page_table`` [rows, width] (int32, valid up to each row's keys), key counts
    ``kv_lens``; each row's queries at the end of its keys. ``row_causal`` [rows]: one flag a row in one launch (then
    ``causal`` is ignored). ``num_splits`` > 1: each row's keys in that many chunks (ranges on the device, a causal
    row's chunks starting no later than the tile of its first query, merged after; graph-safe; not with a window).
    Returns BF16 [tokens, Hq, D]."""
    fi = load_fi8()
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    kw = dict(is_causal=bool(causal), sm_scale=float(scale), max_seqlen_q=int(max_q_len), kv_layout="NHD",
              window_left=window_left, row_causal=row_causal)
    splits = int(num_splits or 1)
    if splits > 1 and window_left is None:
        o_part = torch.empty((q.shape[0] * splits, *q.shape[1:]), dtype=torch.bfloat16, device=q.device)
        lse = torch.empty((q.shape[0] * splits, q.shape[1]), dtype=torch.float32, device=q.device)
        ranges = fi.device_tile_ranges(kv_lens, splits, qo_indptr=qo_indptr, causal=bool(causal), row_causal=row_causal)
        fi.paged_prefill(q, k_cache, v_cache, o_part, page_table, kv_lens, qo_indptr, lse=lse, kv_tile_ranges=ranges, **kw)
        return fi.merge_chunks(o_part, lse, out, splits)
    fi.paged_prefill(q, k_cache, v_cache, out, page_table, kv_lens, qo_indptr, **kw)
    return out


def fi8_precompile(*, num_qo_heads: int, num_kv_heads: int, head_dim: int, page_size: int, device,
                   window_left: Optional[int] = None) -> int:
    """Compile the variants a server calls (non-causal, causal, per-row; each with the split's ranges, none with a
    window) before its first forward and any graph capture: a CuTe DSL compile takes seconds. Returns their count."""
    return int(load_fi8().precompile(num_qo_heads=int(num_qo_heads), num_kv_heads=int(num_kv_heads),
                                     head_dim=int(head_dim), page_size=int(page_size), device=device,
                                     window_left=window_left))


__all__ = ["configure_fi8", "fi8_enabled", "fi8_supported", "fi8_attend", "fi8_precompile", "load_fi8", "fp8_kernel_for",
           "fp8_kernel_mode", "fp8_graph_kernel", "long_kv_kernel", "load_fp8_attention_table", "fp8_table_entry"]
