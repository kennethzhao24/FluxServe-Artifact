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
    FlashInfer paged attention for Diffusion-Gemma.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
import logging
import math
from typing import Any

import torch

from fluxserve.backend.layers.attention.fa4 import to_e4m3, to_e4m3_fused
from fluxserve.backend.layers.attention.fa4_sm100 import TMA_PAGE, fa4_sm100_rows

logger = logging.getLogger(__name__)


def gemma_sliding_window(q_pos: torch.Tensor, k_pos: torch.Tensor, window: int) -> torch.Tensor:
    """Whether a sliding layer's query at ``q_pos`` sees the key at ``k_pos`` ([..., queries, keys] from [..., queries]
    and [..., keys]): |q - k| < window, on both sides of a bidirectional canvas. This is vLLM's Gemma4 window and that
    of Hugging Face's FlashAttention-2 path (window_size (W - 1, W - 1)); Hugging Face's reference decoder instead lets
    the whole canvas see the whole sliding cache (the context's last W - 1 tokens). The two differ once the context
    is longer than the window less the canvas (768 tokens at W 1,024 and canvas 256): canvas position j then sees the
    context from P + j - (W - 1), not from P - (W - 1). FluxServe keeps vLLM's choice, so that both engines compute
    the same attention; the kernels take it as window_left = W - 1 (``sliding_window_left``)."""
    return (q_pos.unsqueeze(-1) - k_pos.unsqueeze(-2)).abs() < int(window)


def sliding_window_left(window: int | None) -> int:
    """The kernels' left window for ``gemma_sliding_window``'s bound (FlashInfer, fi8, FA4): W - 1; -1 for none."""
    return -1 if window is None else int(window) - 1


@lru_cache(maxsize=1)
def require_diffusion_gemma_flashinfer():
    try:
        import flashinfer

        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper
        packbits = flashinfer.segment_packbits
        append = flashinfer.append_paged_kv_cache
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Diffusion-Gemma FlashInfer paged attention requires upstream "
            "BatchPrefillWithPagedKVCacheWrapper, segment_packbits, and "
            "append_paged_kv_cache."
        ) from exc
    return flashinfer, wrapper, packbits, append


@dataclass(frozen=True)
class DiffusionGemmaLayerGeometry:
    num_kv_heads: int
    head_dim: int
    key_head_dim: int | None = None     # K narrower than V: the full layers' K from V keeps 128
    sliding_window: int | None = None   # a sliding-window layer: in the window pool with window pages

    @property
    def key_dim(self) -> int:
        return int(self.key_head_dim or self.head_dim)


@dataclass
class DiffusionGemmaAttentionMetadata:
    phase: str
    seq_ids: tuple[int, ...]
    q_offsets: tuple[int, ...]
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    kv_indices_signature: tuple[int, ...]
    max_q_len: int
    page_size: int
    gather_indices: torch.Tensor
    append_batch_indices: torch.Tensor
    append_positions: torch.Tensor
    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    last_page_len: torch.Tensor
    # One phase per row (denoise, commit, prefill) in a forward that mixes them (``phase`` "mixed"): plans of a
    # fixed number of forwards commit some canvases next to the others' denoising steps (as
    # vLLM's per-sequence causal flag). Each row's mask is the one its phase alone gives.
    phases: tuple[str, ...] | None = None
    # A cache with window pages (--gemma-window-kv): the sliding layers' metadata, the same
    # rows, lengths and tensors over their own pool's pages (a page left of a row's window reads the pool's dummy page).
    # None: every layer reads these pages.
    sliding: DiffusionGemmaAttentionMetadata | None = None
    _masks: dict[int | None, torch.Tensor] = field(default_factory=dict)
    _extras: dict[str, Any] = field(default_factory=dict)   # per-forward device tensors of other kernels

    def for_layer(self, sliding_window) -> DiffusionGemmaAttentionMetadata:
        """The metadata a layer reads: a sliding-window layer's own with window pages, else this."""
        return self.sliding if sliding_window is not None and self.sliding is not None else self

    @property
    def batch_size(self) -> int:
        return len(self.q_lens)

    def q_token_offset(self, row: int) -> int:
        """The packed-token offset of row ``row`` (host arithmetic: the sum of the earlier rows' q lengths)."""
        return int(sum(self.q_lens[:row]))

    def kv_indptr_host(self, row: int) -> int:
        """kv_indptr[row] without reading the device: the pages of the earlier rows."""
        return int(sum(-(-kv // self.page_size) for kv in self.kv_lens[:row]))

    @property
    def gather_is_identity(self) -> bool:
        """Every row holds max_q_len query tokens: the packed tokens are the padded batch's rows in order."""
        return all(q_len == self.max_q_len for q_len in self.q_lens)

    def row_phase(self, row: int) -> str:
        return self.phases[row] if self.phases is not None else self.phase

    @property
    def plan_signature(self) -> tuple[Any, ...]:
        return (
            self.phase,
            self.phases,
            self.seq_ids,
            self.q_offsets,
            self.q_lens,
            self.kv_lens,
            self.kv_indices_signature,
            self.page_size,
        )

    def mask(self, sliding_window: int | None) -> torch.Tensor:
        cached = self._masks.get(sliding_window)
        if cached is not None:
            return cached
        parts = []
        device = self.qo_indptr.device
        for row, (q_offset, q_len, kv_len) in enumerate(zip(
            self.q_offsets, self.q_lens, self.kv_lens, strict=True
        )):
            q_pos = torch.arange(q_len, device=device, dtype=torch.long) + q_offset
            k_pos = torch.arange(kv_len, device=device, dtype=torch.long)
            phase = self.row_phase(row)
            if phase == "denoise":
                mask = torch.ones(q_len, kv_len, dtype=torch.bool, device=device)
            elif phase in {"prefill", "commit"}:
                mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            else:
                raise ValueError(f"unknown Diffusion-Gemma phase {phase!r}")
            if sliding_window is not None:
                mask &= gemma_sliding_window(q_pos, k_pos, sliding_window)
            parts.append(mask.reshape(-1))
        result = (
            torch.cat(parts)
            if parts
            else torch.empty(0, dtype=torch.bool, device=device)
        )
        self._masks[sliding_window] = result
        return result


class _HostArea:
    """Host pages of some of a cache's layers (its host tier, ``DiffusionGemmaPagedKVCache``): one pinned byte buffer cut
    into one ``[pages, page, kv heads, head dim]`` block per layer and K / V, in the layers' dtypes (bytes for E4M3,
    which moves as bytes), and on a GPU a staging buffer of ``chunk`` pages cut the same way."""

    def __init__(self, layers, device_pages: int):
        self.layers = list(layers)                  # [(k, v)]
        self.device_pages = int(device_pages)       # the device pages a copy may address
        self.pages = 0
        self.chunk = 8
        self.bytes = None
        self.blocks = None
        self.stage_pages = 0
        self.stage_blocks = None

    @property
    def page_bytes(self) -> int:
        return sum(t[0].numel() * t.element_size() for k, v in self.layers for t in (k, v))

    def cut(self, buf: torch.Tensor, pages: int) -> list[torch.Tensor]:
        blocks, at = [], 0
        for k, v in self.layers:
            for t in (k, v):
                dtype = torch.uint8 if t.dtype == torch.float8_e4m3fn else t.dtype
                shape = (int(pages), *t.shape[1:])
                nbytes = math.prod(shape) * t.element_size()
                blocks.append(buf[at : at + nbytes].view(dtype).view(shape))
                at += nbytes
        return blocks

    def device_blocks(self) -> list[torch.Tensor]:
        return [t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t for k, v in self.layers for t in (k, v)]

    def ensure(self, pages: int, chunk: int, *, pinned: bool) -> None:
        self.chunk = max(1, min(int(chunk), int(pages)))
        if self.bytes is not None and self.pages >= pages:
            return
        self.bytes = torch.empty(int(pages) * self.page_bytes, dtype=torch.uint8, pin_memory=pinned)
        self.pages = int(pages)
        self.blocks = self.cut(self.bytes, self.pages)

    def ensure_staging(self, device) -> None:
        if self.stage_pages < self.chunk:
            self.stage_blocks = self.cut(torch.empty(self.chunk * self.page_bytes, dtype=torch.uint8, device=device),
                                         self.chunk)
            self.stage_pages = self.chunk


class _WindowPool:
    """The window pool's pages by request (--gemma-window-kv, ``DiffusionGemmaPagedKVCache._window_rows``)."""

    def __init__(self, pages: int):
        self.free = list(range(int(pages) - 1, -1, -1))     # pop() hands out the lowest first
        self.device: dict[str, dict[int, int]] = {}         # request -> {logical page: device page}
        self.host: dict[str, dict[int, int]] = {}           # request -> {logical page: host page}
        self.host_free: list[int] = []
        self.slot_rid: dict[int, str] = {}                  # slot -> request, as the latest plans placed them
        self.used: dict[str, int] = {}                      # request -> the forward it was last in
        self.clock = 0
        self.pages_out = self.pages_in = 0
        # a row's page ids while its window is unchanged (the denoising steps of a canvas): request -> (start, KV length,
        # version, ids); a request's version moves whenever its device pages do
        self.version: dict[str, int] = {}
        self.rows: dict[str, tuple] = {}

    def moved(self, rid: str) -> None:
        self.version[rid] = self.version.get(rid, 0) + 1


class DiffusionGemmaPagedKVCache:
    """Batched paged KV storage with heterogeneous per-layer geometry.

    By default sequence id ``i`` owns the fixed pages ``[i * P, (i + 1) * P)`` (``P = pages_per_sequence``), so
    every resident reserves ``max_length`` positions. With ``num_pages`` (``--gemma-paged-kv``)
    the cache is a pool of that many pages that the native scheduler hands out by length: a plan sets
    each row's pages (``set_page_tables``, the plan's ``occupied_pages``), every layer reads and writes through
    the same page ids, and one more page (``dummy_page_id``) backs the rows no request holds (the decode graphs'
    padding rows)."""

    is_diffusion_gemma_paged_cache = True

    def __init__(
        self,
        *,
        layer_geometries: list[DiffusionGemmaLayerGeometry],
        max_length: int,
        page_size: int,
        dtype: torch.dtype,
        device: str | torch.device,
        batch_size: int = 1,
        num_pages: int | None = None,
        window_pages: int | None = None,
    ):
        if max_length <= 0 or page_size <= 0 or batch_size <= 0:
            raise ValueError("max_length, page_size, and batch_size must be positive")
        if num_pages is not None and int(num_pages) <= 0:
            raise ValueError("num_pages must be positive")
        self.layer_geometries = tuple(layer_geometries)
        self.max_length = int(max_length)
        self.page_size = int(page_size)
        self.batch_size = int(batch_size)
        self.pages_per_sequence = math.ceil(self.max_length / self.page_size)
        self.device = torch.device(device)
        self.paged_by_scheduler = num_pages is not None
        if self.paged_by_scheduler:
            self.pool_pages = int(num_pages)
            self.num_pages = self.pool_pages + 1
            self.dummy_page_id = self.pool_pages
            self._page_rows: list[list[int]] = [[] for _ in range(self.batch_size)]
            self.page_table = torch.full((self.batch_size, self.pages_per_sequence), self.dummy_page_id,
                                         dtype=torch.int32, device=self.device)
        else:
            self.pool_pages = self.num_pages = self.batch_size * self.pages_per_sequence
            self.dummy_page_id = 0
            self.page_table = torch.arange(
                self.num_pages, dtype=torch.int32, device=self.device
            ).reshape(self.batch_size, self.pages_per_sequence)
        # Window pages (--gemma-window-kv): the sliding-window layers keep a pool of their
        # own, ``window_pages`` pages and a dummy page, held by request (``_window_rows``); the scheduler's pages then
        # hold the other layers only.
        self.window = None
        self.window_pages = 0
        sliding = [i for i, g in enumerate(self.layer_geometries) if g.sliding_window is not None]
        if window_pages is not None:
            windows = {int(self.layer_geometries[i].sliding_window) for i in sliding}
            if not self.paged_by_scheduler or int(window_pages) <= 0 or len(windows) != 1:
                raise ValueError("window pages need the page pool (num_pages), a positive count and one sliding window")
            self.window = windows.pop()
            self.window_pages = int(window_pages)
            self.window_dummy_page = self.window_pages
            self._win = _WindowPool(self.window_pages)
        self.window_layers = tuple(sliding) if self.window is not None else ()
        self.layers = []
        # an E4M3 cache (--kv-cache-dtype fp8_e4m3) is allocated and zeroed as bytes, then viewed as
        # float8_e4m3fn: zero bytes are E4M3's +0
        alloc_dtype = torch.uint8 if dtype == torch.float8_e4m3fn else dtype
        for index, geometry in enumerate(self.layer_geometries):
            shape = (
                self.window_pages + 1 if index in self.window_layers else self.num_pages,
                self.page_size,
                int(geometry.num_kv_heads),
                int(geometry.head_dim),
            )
            key_shape = shape[:3] + (geometry.key_dim,)
            self.layers.append(
                (
                    torch.zeros(key_shape, dtype=alloc_dtype, device=self.device).view(dtype),
                    torch.zeros(shape, dtype=alloc_dtype, device=self.device).view(dtype),
                )
            )
        # the host tier's areas: the scheduler's pages (every layer but the window pool's) and the window pages'
        self._tier = _HostArea([kv for i, kv in enumerate(self.layers) if i not in self.window_layers], self.pool_pages)
        self._win_area = (_HostArea([self.layers[i] for i in self.window_layers], self.window_pages)
                          if self.window is not None else None)

    def layer_paged_kv(self, layer_id: int):
        return self.layers[int(layer_id)]

    def set_page_tables(self, seq_ids, page_rows) -> None:
        """The pages the native scheduler gave each row of a plan, in position order (``PagedKVCache``'s
        contract: an empty list leaves the row as it is). Kept on the host too, so that building a forward's
        metadata reads no device memory."""
        if not self.paged_by_scheduler:
            raise RuntimeError("set_page_tables needs a cache built with num_pages (--gemma-paged-kv)")
        changed_ids, changed_rows = [], []
        for seq_id, row in zip(seq_ids, page_rows, strict=True):
            seq_id, row = int(seq_id), [int(p) for p in row]
            if not row or row == self._page_rows[seq_id]:
                continue
            if not 0 <= seq_id < self.batch_size:
                raise ValueError(f"Diffusion-Gemma sequence id {seq_id} exceeds cache batch capacity")
            if len(row) > self.pages_per_sequence:
                raise ValueError(f"{len(row)} pages for one request, at most {self.pages_per_sequence}")
            if min(row) < 0 or max(row) >= self.pool_pages:
                raise ValueError(f"scheduler page id outside the pool of {self.pool_pages} pages: {row}")
            self._page_rows[seq_id] = row
            changed_ids.append(seq_id)
            changed_rows.append(row + [self.dummy_page_id] * (self.pages_per_sequence - len(row)))
        if changed_ids:
            index = torch.tensor(changed_ids, dtype=torch.long, device=self.device)
            self.page_table.index_copy_(0, index, torch.tensor(changed_rows, dtype=torch.int32, device=self.device))

    def clear_page_table(self, seq_id: int) -> None:
        """Forget a row's pages (its request left the slot); a later forward of the slot without new pages
        reads the dummy page instead of another request's. A window stays with its request."""
        if self.window is not None:
            self._win.slot_rid.pop(int(seq_id), None)
        if self.paged_by_scheduler and self._page_rows[int(seq_id)]:
            self._page_rows[int(seq_id)] = []
            self.page_table[int(seq_id)].fill_(self.dummy_page_id)

    # -- the host tier (--kv-host-pages) --------------------------------------------------------------------------------
    #
    # PagedKVCache's tier (managers/kvcache/paged.py) for a cache whose layers each have a tensor of their own, in two
    # geometries (26B-A4B: 25 sliding layers of 8 x 256, 5 full layers of 2 x 512; 28.8 MB a page at FP8). A host page
    # holds one page of every layer's keys and values; the host pages are one pinned byte buffer (pinned allocations
    # round up to a power of two, so one buffer rather than 60) cut into one block per layer and K / V, each
    # [host pages + 1, page, kv heads, head dim]. On a GPU a copy gathers the device pages of every layer into a
    # staging buffer cut the same way (a few pages: 8 by default, 230 MB at FP8), moves each run of consecutive host
    # pages with one DMA per block, and scatters on the device; all of it on a stream of its own, after the forwards
    # issued so far and before the ones issued later, as PagedKVCache orders its copies. With window pages the
    # scheduler's host pages hold the layers of its pages only, and the window pages have a host area of their own
    # (``_HostArea``), on the same stream.

    @property
    def page_bytes(self) -> int:
        """Bytes of one of the scheduler's pages over its layers, keys and values."""
        return self._tier.page_bytes

    @property
    def host_bytes(self):
        return self._tier.bytes

    def ensure_host_pages(self, num_host_pages: int, staging_pages: int | None = None) -> None:
        """Host pages 0 .. ``num_host_pages`` (pinned on a GPU) and the copies' chunk in pages: ``staging_pages``,
        else ``host_staging_pages``, else 8."""
        if not self.paged_by_scheduler:
            raise RuntimeError("the host tier needs the page pool (--gemma-paged-kv)")
        if staging_pages is None:
            staging_pages = int(getattr(self, "host_staging_pages", 8) or 8)
        self._tier.ensure(int(num_host_pages) + 1, int(staging_pages), pinned=self.device.type == "cuda")

    def ensure_host_staging(self) -> None:
        """The staging buffer and the copies' stream, as the first copy would make them."""
        if self._tier.bytes is None:
            raise RuntimeError("the KV cache has no host pages; call ensure_host_pages first")
        self._ensure_staging(self._tier)

    def _ensure_staging(self, area) -> None:
        if self.device.type != "cuda":
            return
        area.ensure_staging(self.device)
        if getattr(self, "_host_stream", None) is None:
            self._host_stream = torch.cuda.Stream(device=self.device)
            self._host_copy_events = []

    def copy_pages_to_host(self, device_pages, host_pages) -> None:
        self._copy_pages(device_pages, host_pages, to_host=True)

    def copy_pages_to_device(self, host_pages, device_pages) -> None:
        self._copy_pages(host_pages, device_pages, to_host=False)

    def host_copy_ms(self) -> tuple[float, int]:
        """Device milliseconds of the copies that finished since the last call, and the copies still running."""
        self._reap_host_copies()
        ms, self._host_copy_done_ms = getattr(self, "_host_copy_done_ms", 0.0), 0.0
        return ms, len(getattr(self, "_host_copy_events", ()))

    def _reap_host_copies(self) -> None:
        pending = getattr(self, "_host_copy_events", None)
        while pending and pending[0][1].query():
            start, end = pending.pop(0)
            self._host_copy_done_ms = getattr(self, "_host_copy_done_ms", 0.0) + start.elapsed_time(end)

    def _copy_pages(self, src, dst, *, to_host: bool, area: _HostArea | None = None) -> None:
        from fluxserve.backend.managers.kvcache.paged import _runs

        area = self._tier if area is None else area
        if area.bytes is None:
            raise RuntimeError("the KV cache has no host pages; call ensure_host_pages first")
        src, dst = [int(p) for p in src], [int(p) for p in dst]
        if len(src) != len(dst):
            raise ValueError(f"page lists differ in length: {len(src)} and {len(dst)}")
        device_ids, host_ids = (src, dst) if to_host else (dst, src)
        for name, ids, limit in (("device", device_ids, area.device_pages), ("host", host_ids, area.pages)):
            if ids and (min(ids) < 0 or max(ids) >= limit):
                raise ValueError(f"{name} page id out of range [0, {limit}): {min(ids)}..{max(ids)}")
        if not src:
            return
        step = int(area.chunk)
        device_blocks, host_blocks = area.device_blocks(), area.blocks
        if self.device.type != "cuda":
            for i in range(0, len(src), step):
                dev = torch.tensor(device_ids[i : i + step], dtype=torch.long)
                hst = torch.tensor(host_ids[i : i + step], dtype=torch.long)
                for d, h in zip(device_blocks, host_blocks, strict=True):
                    if to_host:
                        h[hst] = d.index_select(0, dev)
                    else:
                        d.index_copy_(0, dev, h[hst])
            return
        self._ensure_staging(area)
        stream, compute = self._host_stream, torch.cuda.current_stream(self.device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        stream.wait_stream(compute)                 # the pages the forwards issued so far write, or still read
        with torch.cuda.stream(stream):
            start.record(stream)
            for i in range(0, len(src), step):
                part = host_ids[i : i + step]
                n = len(part)
                dev = torch.tensor(device_ids[i : i + step], dtype=torch.long, pin_memory=True)
                dev = dev.to(self.device, non_blocking=True)
                for d, s, h in zip(device_blocks, area.stage_blocks, host_blocks, strict=True):
                    if to_host:
                        torch.index_select(d, 0, dev, out=s[:n])
                        for at, first, count in _runs(part):
                            h[first : first + count].copy_(s[at : at + count], non_blocking=True)
                    else:
                        for at, first, count in _runs(part):
                            s[at : at + count].copy_(h[first : first + count], non_blocking=True)
                        d.index_copy_(0, dev, s[:n])
            end.record(stream)
        compute.wait_event(end)                     # forwards issued from now on see the copied pages
        self._reap_host_copies()
        self._host_copy_events.append((start, end))

    # -- window pages (--gemma-window-kv) ---------------------------------------------------------------
    #
    # A sliding-window layer reads, for a forward whose queries start at q0, the keys from q0 - (W - 1) on. Its pages are
    # held by request ({logical page: page of the window pool}): a forward takes the pages it writes, gives back those
    # wholly left of its rows' windows (their entries read the dummy page), and a row's positions only grow, so a page
    # given back is never read again. A request keeps its window when its slot goes to another (the host tier's
    # retraction); with host pages for the window pool, the window of the request used longest ago that is not in the
    # forward goes to the host when the pool is short, and comes back before that request's next forward.

    def bind_windows(self, request_ids, slots) -> None:
        """A plan's rows: request ``request_ids[i]`` is in slot ``slots[i]`` (its window is the request's)."""
        if self.window is None:
            return
        win = self._win
        for rid, slot in zip(request_ids, slots, strict=True):
            rid, slot = str(rid), int(slot)
            for other in [s for s, r in win.slot_rid.items() if r == rid and s != slot]:
                del win.slot_rid[other]
            win.slot_rid[slot] = rid

    def release_window(self, rid) -> None:
        """A request that finished, failed or is recomputed: its window pages, device and host, go back."""
        if self.window is None:
            return
        win, rid = self._win, str(rid)
        win.free.extend(win.device.pop(rid, {}).values())
        win.host_free.extend(win.host.pop(rid, {}).values())
        win.used.pop(rid, None)
        win.version.pop(rid, None)
        win.rows.pop(rid, None)
        for slot in [s for s, r in win.slot_rid.items() if r == rid]:
            del win.slot_rid[slot]

    def trim_windows(self, seq_ids, next_starts) -> None:
        """After a forward: the rows' pages wholly left of their next forward's window (queries from ``next_starts``)
        go back: a prefill chunk's, which no later forward reads."""
        if self.window is None:
            return
        for slot, start in zip(seq_ids, next_starts, strict=True):
            rid = self._win.slot_rid.get(int(slot))
            if rid is not None:
                self._evict_left(rid, int(start))

    def window_held(self) -> tuple[int, int, int, int]:
        """Window pages on the device and on the host, and the pages moved out and back since the start."""
        win = self._win
        return (self.window_pages - len(win.free), sum(len(p) for p in win.host.values()), win.pages_out, win.pages_in)

    def ensure_window_host_pages(self, num_host_pages: int, staging_pages: int | None = None) -> None:
        """Host pages for the window pool (pinned on a GPU), its copies on the cache's stream."""
        if self.window is None:
            raise RuntimeError("the cache has no window pages")
        if staging_pages is None:
            staging_pages = int(getattr(self, "host_staging_pages", 8) or 8)
        first = self._win_area.bytes is None
        self._win_area.ensure(int(num_host_pages), int(staging_pages), pinned=self.device.type == "cuda")
        if first:
            self._win.host_free = list(range(self._win_area.pages - 1, -1, -1))
        self._ensure_staging(self._win_area)

    def _window_floor(self, start: int) -> int:
        """The first logical page a forward whose queries start at ``start`` reads: its window starts W - 1 earlier."""
        return max(0, int(start) - (self.window - 1)) // self.page_size

    def _evict_left(self, rid: str, start: int) -> None:
        floor = self._window_floor(start)
        for held, free in ((self._win.device.get(rid), self._win.free), (self._win.host.get(rid), self._win.host_free)):
            if held:
                gone = [j for j in held if j < floor]
                for j in gone:
                    free.append(held.pop(j))
                if gone and free is self._win.free:
                    self._win.moved(rid)

    def _take_window_pages(self, n: int, keep) -> list[int]:
        win = self._win
        while len(win.free) < n:
            victims = [r for r, pages in win.device.items() if pages and r not in keep]
            if not victims or self._win_area.bytes is None:
                raise RuntimeError(
                    f"the window pool ({self.window_pages} pages) is short of {n - len(win.free)} pages"
                    + ("" if victims else " for this forward's rows") + "; raise --gemma-window-pages"
                    + ("" if self._win_area.bytes is not None else ", or give it host pages (--kv-host-pages)"))
            bound = set(win.slot_rid.values())          # requests without a slot first, then by their last forward
            self._window_to_host(min(victims, key=lambda r: (r in bound, win.used.get(r, 0))))
        return [win.free.pop() for _ in range(n)]

    def _window_to_host(self, rid: str) -> None:
        win = self._win
        pages = win.device.pop(rid)
        if len(win.host_free) < len(pages):
            raise RuntimeError(f"the window pool's host pages ({self._win_area.pages}) are full; raise "
                               "--gemma-window-host-pages")
        logical = sorted(pages)
        device = [pages[j] for j in logical]
        host = [win.host_free.pop() for _ in logical]
        self._copy_pages(device, host, to_host=True, area=self._win_area)
        win.host[rid] = dict(zip(logical, host))
        win.free.extend(device)
        win.pages_out += len(device)
        win.moved(rid)

    def _window_from_host(self, rid: str, keep) -> None:
        win = self._win
        held = win.host.pop(rid)
        logical = sorted(held)
        device = self._take_window_pages(len(logical), keep)
        self._copy_pages([held[j] for j in logical], device, to_host=False, area=self._win_area)
        win.device.setdefault(rid, {}).update(zip(logical, device))
        win.host_free.extend(held[j] for j in logical)
        win.pages_in += len(device)
        win.moved(rid)

    def _window_rows(self, seq_ids, q_offsets, kv_lens) -> list[int]:
        """The forward's window pages, row after row, as many as its scheduler pages (``build_metadata``): the rows'
        pages wholly left of their windows go back, a window on the host comes back, and the pages the forward writes
        are taken; an entry left of a row's window, and every entry of a row no request holds, is the dummy page. A row
        whose start, length and pages are those of its last forward (a canvas's denoising steps) reuses its ids."""
        win = self._win
        win.clock += 1
        rows = [(win.slot_rid.get(int(s)), int(o), int(kv)) for s, o, kv in zip(seq_ids, q_offsets, kv_lens)]
        keep = {rid for rid, _, _ in rows if rid is not None}
        out: list[list[int] | None] = []
        todo = []
        for i, (rid, start, kv_len) in enumerate(rows):
            if rid is None:
                out.append([self.window_dummy_page] * -(-kv_len // self.page_size))
                continue
            hit = win.rows.get(rid)
            if hit is not None and hit[0] == start and hit[1] == kv_len and hit[2] == win.version.get(rid, 0):
                win.used[rid] = win.clock
                out.append(hit[3])
                continue
            out.append(None)
            todo.append(i)
        if todo:
            for i in todo:
                self._evict_left(rows[i][0], rows[i][1])
            for rid in dict.fromkeys(rows[i][0] for i in todo if rows[i][0] in win.host):
                self._window_from_host(rid, keep)
            for i in todo:
                rid, start, kv_len = rows[i]
                count = -(-kv_len // self.page_size)
                pages = win.device.setdefault(rid, {})
                missing = [j for j in range(self._window_floor(start), count) if j not in pages]
                lost = [j for j in missing if j * self.page_size < start]
                if lost:
                    raise RuntimeError(f"request {rid}: window pages {lost} hold positions before {start} that it no "
                                       "longer has (a forward must follow its earlier ones)")
                if missing:
                    for j, page in zip(missing, self._take_window_pages(len(missing), keep)):
                        pages[j] = page
                    win.moved(rid)
                win.used[rid] = win.clock
                ids = [pages.get(j, self.window_dummy_page) for j in range(count)]
                win.rows[rid] = (start, kv_len, win.version.get(rid, 0), ids)
                out[i] = ids
        return [page for ids in out for page in ids]

    def _row_pages(self, seq_id: int, page_count: int) -> list[int]:
        if not self.paged_by_scheduler:
            base_page = seq_id * self.pages_per_sequence
            return list(range(base_page, base_page + page_count))
        row = self._page_rows[seq_id]
        if not row:                                 # a row no request holds: the graphs' padding
            return [self.dummy_page_id] * page_count
        if page_count > len(row):
            raise RuntimeError(f"KV pages cover {len(row) * self.page_size} positions of sequence {seq_id}, "
                               f"its forward reaches {page_count * self.page_size}")
        return row[:page_count]

    def metadata(self, kv_len: int):
        metadata = self.build_metadata(
            phase="prefill",
            seq_ids=(0,),
            q_offsets=(0,),
            q_lens=(int(kv_len),),
            kv_lens=(int(kv_len),),
            max_q_len=int(kv_len),
        )
        return metadata.kv_indptr, metadata.kv_indices, metadata.last_page_len

    def build_metadata(
        self,
        *,
        phase: str,
        seq_ids: tuple[int, ...] | list[int],
        q_offsets: tuple[int, ...] | list[int],
        q_lens: tuple[int, ...] | list[int],
        kv_lens: tuple[int, ...] | list[int],
        max_q_len: int,
        phases: tuple[str, ...] | list[str] | None = None,
    ) -> DiffusionGemmaAttentionMetadata:
        """``phases``: one per row, for ``phase`` "mixed" (``DiffusionGemmaAttentionMetadata.phases``)."""
        if (phase == "mixed") != (phases is not None):
            raise ValueError("Diffusion-Gemma phase 'mixed' needs one phase per row, and only it")
        phases = None if phases is None else tuple(str(x) for x in phases)
        seq_ids = tuple(int(x) for x in seq_ids)
        q_offsets = tuple(int(x) for x in q_offsets)
        q_lens = tuple(int(x) for x in q_lens)
        kv_lens = tuple(int(x) for x in kv_lens)
        size = len(seq_ids)
        if not (size == len(q_offsets) == len(q_lens) == len(kv_lens)):
            raise ValueError("Diffusion-Gemma metadata fields must have matching sizes")
        if phases is not None and len(phases) != size:
            raise ValueError("Diffusion-Gemma needs one phase per row")
        if size <= 0 or max_q_len <= 0:
            raise ValueError("Diffusion-Gemma metadata requires a non-empty batch")
        if any(seq_id < 0 or seq_id >= self.batch_size for seq_id in seq_ids):
            raise ValueError("Diffusion-Gemma sequence id exceeds cache batch capacity")
        if any(q_len <= 0 or q_len > max_q_len for q_len in q_lens):
            raise ValueError("invalid Diffusion-Gemma query length")
        if any(
            offset < 0
            or kv_len <= 0
            or offset + q_len > kv_len
            or kv_len > self.max_length
            for offset, q_len, kv_len in zip(q_offsets, q_lens, kv_lens, strict=True)
        ):
            raise ValueError("Diffusion-Gemma positions exceed cache capacity")

        qo_values = [0]
        kv_values = [0]
        page_ids: list[int] = []
        last_page_lens: list[int] = []
        gather: list[int] = []
        batch_indices: list[int] = []
        append_positions: list[int] = []
        for local_idx, (seq_id, offset, q_len, kv_len) in enumerate(
            zip(seq_ids, q_offsets, q_lens, kv_lens, strict=True)
        ):
            qo_values.append(qo_values[-1] + q_len)
            page_count = math.ceil(kv_len / self.page_size)
            kv_values.append(kv_values[-1] + page_count)
            page_ids.extend(self._row_pages(seq_id, page_count))
            last_page_lens.append((kv_len - 1) % self.page_size + 1)
            gather.extend(local_idx * max_q_len + pos for pos in range(q_len))
            batch_indices.extend([local_idx] * q_len)
            append_positions.extend(range(offset, offset + q_len))

        window_ids = self._window_rows(seq_ids, q_offsets, kv_lens) if self.window is not None else None
        device = self.device
        metadata = DiffusionGemmaAttentionMetadata(
            phase=phase,
            phases=phases,
            seq_ids=seq_ids,
            q_offsets=q_offsets,
            q_lens=q_lens,
            kv_lens=kv_lens,
            kv_indices_signature=tuple(page_ids),
            max_q_len=int(max_q_len),
            page_size=self.page_size,
            gather_indices=torch.tensor(gather, dtype=torch.long, device=device),
            append_batch_indices=torch.tensor(
                batch_indices, dtype=torch.int32, device=device
            ),
            append_positions=torch.tensor(
                append_positions, dtype=torch.int32, device=device
            ),
            qo_indptr=torch.tensor(qo_values, dtype=torch.int32, device=device),
            kv_indptr=torch.tensor(kv_values, dtype=torch.int32, device=device),
            kv_indices=torch.tensor(page_ids, dtype=torch.int32, device=device),
            last_page_len=torch.tensor(
                last_page_lens, dtype=torch.int32, device=device
            ),
        )
        if window_ids is not None:                  # the sliding layers' pages (window pages)
            metadata.sliding = replace(
                metadata, kv_indices=torch.tensor(window_ids, dtype=torch.int32, device=device),
                kv_indices_signature=tuple(window_ids), _masks=metadata._masks, _extras={})
        return metadata

    def reset(self) -> None:
        for k, v in self.layers:
            for t in (k, v):
                (t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t).zero_()


# --gemma-sliding-attention: the kernel of the sliding-window layers (head_dim 256): fi8 (FlashInfer's SM120 FP8
# FMHA, adapted; what --fp8-attention-kernel auto gives a server) in every forward; FlashInfer; FA4; or auto: per
# forward the faster of FA4 and FlashInfer by the forward's size, with FA4's KV splits, from a table measured on the
# GPU (``load_gemma_sliding_table``; fa4 and auto only, fi8 takes no table). FA4 is one of two kernels, by the GPU:
#   SM120: our FA4 on the E4M3 cache (flux-kernel's vendored flash_attn.cute), the query cast to E4M3, the pages read
#          as they are (``kv_dtype`` E4M3, ``tma_page`` None);
#   SM100: the SM100 head_dim-256 2CTA kernel of FLX-OSS's flash-attn-dllm fork on the BF16 cache. It loads pages by
#          TMA, a page per 128-key tile, so it reads each cache page of P tokens as P / 128 pages of 128
#          (``kv_dtype`` BF16, ``tma_page`` ``fa4_sm100.TMA_PAGE``; ``_page_split``, ``_tma_pages``); a cache whose
#          pages are not whole tiles (the start-up probes' small pages) stays on FlashInfer.
# The full-attention layers keep attn512 and FlashInfer (or FA4 MLA with --gemma-full-mla, ``_FULL``). Process-wide,
# set by the runner before its first forward (configure_gemma_sliding_attention), as --fused-ops. ``force`` (kernel,
# splits) overrides the table (the FA4 probe).
_SLIDING = {"backend": "flashinfer", "window": None, "table": None, "force": None,
            "kv_dtype": torch.float8_e4m3fn, "tma_page": None}


def load_gemma_sliding_table(source) -> dict:
    """A sliding-layer kernel table (a path or a dict): {"canvas": tokens, "decode": [[units, kernel, splits], ...],
    "prefill": [...], ...}, entries by ascending units, kernel "fa4" or "flashinfer", splits >= 1 (FA4's KV splits).
    A forward of u units (its query tokens over ``canvas``, rounded up) takes the last entry whose units are at most u
    (the first entry below it). Written by a dispatch benchmark on the GPU."""
    if not isinstance(source, dict):
        with open(source, encoding="utf-8") as f:
            source = json.load(f)
    table = dict(source)
    canvas = int(table.get("canvas", 0))
    if canvas <= 0:
        raise ValueError("a sliding-layer table needs a positive 'canvas'")
    for kind in ("decode", "prefill"):
        entries = [(int(u), str(k), int(s)) for u, k, s in table.get(kind, ())]
        if not entries:
            raise ValueError(f"a sliding-layer table needs '{kind}' entries")
        if any(k not in ("fa4", "flashinfer") or s < 1 or u < 1 for u, k, s in entries):
            raise ValueError(f"a sliding-layer table's '{kind}' entries are [units >= 1, fa4 | flashinfer, splits >= 1]")
        if [u for u, _, _ in entries] != sorted({u for u, _, _ in entries}):
            raise ValueError(f"a sliding-layer table's '{kind}' entries need distinct, ascending units")
        table[kind] = entries
    table["canvas"] = canvas
    return table


def configure_gemma_sliding_attention(backend: str, *, window: int | None = None, table=None,
                                      kv_dtype: torch.dtype = torch.float8_e4m3fn, tma_page: int | None = None) -> None:
    """``kv_dtype`` and ``tma_page``: the FA4 kernel's cache, E4M3 read as it is (SM120) or BF16 read in pages of
    ``tma_page`` tokens (SM100, 128)."""
    if backend not in ("flashinfer", "fa4", "auto", "fi8"):
        raise ValueError(f"--gemma-sliding-attention: unknown {backend!r} (flashinfer, fa4, auto, fi8)")
    if backend == "fi8" and table is not None:
        raise ValueError("--gemma-sliding-attention fi8 takes no kernel table: it runs every forward")
    if backend != "flashinfer" and (window is None or int(window) <= 0):
        raise ValueError(f"--gemma-sliding-attention {backend} needs the model's sliding window")
    if backend == "auto" and table is None:
        raise ValueError("--gemma-sliding-attention auto needs a kernel table (--gemma-sliding-table)")
    if kv_dtype not in (torch.float8_e4m3fn, torch.bfloat16) or (tma_page is not None and int(tma_page) <= 0):
        raise ValueError(f"a sliding-layer FA4 cache is E4M3 or BF16 with a positive TMA page, got {kv_dtype} "
                         f"and {tma_page}")
    if backend == "fi8" and (kv_dtype != torch.float8_e4m3fn or tma_page is not None):
        raise ValueError("--gemma-sliding-attention fi8 reads the E4M3 cache's pages as they are")
    _SLIDING.update(backend=backend, window=None if window is None else int(window),
                    table=None if table is None else load_gemma_sliding_table(table), force=None,
                    kv_dtype=kv_dtype, tma_page=None if tma_page is None else int(tma_page))


def gemma_sliding_fa4_sm100() -> bool:
    """Whether the sliding layers run the SM100 FA4 kernel (--gemma-sliding-attention fa4 on SM100: the BF16 cache
    read as TMA pages), the one that takes each row's causality inside a decode graph."""
    return _SLIDING["backend"] == "fa4" and _SLIDING["tma_page"] is not None


def gemma_sliding_attention() -> str:
    return _SLIDING["backend"]


def gemma_sliding_choice(query_tokens: int, prefill: bool) -> tuple[str, int]:
    """(kernel, FA4's KV splits) of a sliding layer for a forward of ``query_tokens`` packed queries: FlashInfer when
    the backend is flashinfer; FA4 when it is fa4 (splits from the table, if one is given, else 1); by the table when
    auto (prefill: a forward with a prefill row)."""
    if _SLIDING["force"] is not None:
        return _SLIDING["force"]
    backend, table = _SLIDING["backend"], _SLIDING["table"]
    if backend == "flashinfer":
        return "flashinfer", 1
    if backend == "fi8":                                # FlashInfer's SM120 FP8 FMHA, adapted
        return "fi8", 1
    if table is None:
        return "fa4", 1
    units = max(1, -(-int(query_tokens) // table["canvas"]))
    entries = table["prefill" if prefill else "decode"]
    kernel, splits = entries[0][1], entries[0][2]
    for u, k, s in entries:
        if u > units:
            break
        kernel, splits = k, s
    if backend == "fa4":
        return "fa4", splits if kernel == "fa4" else 1
    return kernel, splits


@dataclass
class GemmaFA4View:
    """A forward's metadata as FA4's paged varlen call reads it, shared by the forward's layers of one kind: the
    sliding layers' view (``gemma_fa4_view``), or the full layers' on FA4 MLA (``gemma_fa4_mla_view``)."""

    page_table: torch.Tensor            # [rows, pages] int32: each row's pages in position order, padded with page 0
    kv_lens: torch.Tensor               # [rows] int32 (seqused_k)
    row_causal: torch.Tensor | None     # [rows] bool when the rows' causality differs; None: every row is ``causal``
    causal: bool
    max_kv_len: int
    num_splits: int = 1                 # FA4's KV splits (the sliding-layer table)
    kernel: str = "fa4"                 # "fi8": FlashInfer's SM120 FP8 FMHA, adapted
    # SM100, rows that differ in causality: the two calls' (seqused_q, seqused_k), non-causal then causal, a row's
    # lengths in its own call and 0 in the other's, made once a forward (``_split_lens``)
    split_lens: tuple | None = None
    # SM100: the forward's compiled FA4 calls, recorded at its first layer and replayed by the others
    # (``fa4_sm100.fa4_sm100_forward``'s ``replay``)
    calls: dict = field(default_factory=dict)
    # a decode graph's view for rows of either causality (--gemma-mixed-graphs, SM100): ``row_causal`` and
    # ``split_lens`` (views of ``split_packed``, [4, rows]) are static and refreshed at every replay, so its forwards
    # may mix denoising and committing rows
    mixed: bool = False
    split_packed: torch.Tensor | None = None


def _split_values(metadata, causal) -> list[int]:
    """The two calls' lengths as one host list [4 * rows]: the non-causal call's query and key lengths, then the
    causal call's; a row's lengths in its own call and 0 in the other's."""
    values = []
    for kind in (False, True):
        values += [ql if c == kind else 0 for c, ql in zip(causal, metadata.q_lens, strict=True)]
        values += [kl if c == kind else 0 for c, kl in zip(causal, metadata.kv_lens, strict=True)]
    return values


def _split_views(packed: torch.Tensor) -> tuple:
    """((seqused_q, seqused_k) non-causal, (seqused_q, seqused_k) causal): views of a [4, rows] tensor."""
    return (packed[0], packed[1]), (packed[2], packed[3])


def _split_lens(metadata, causal, device) -> tuple:
    """A mixed forward's two SM100 FA4 calls' lengths from the host's metadata, in one copy: per call (non-causal,
    causal) the rows' query and key lengths, 0 for the other call's rows, so that each call computes its own rows only
    and both write one output (``fa4_sm100.fa4_sm100_rows``)."""
    return _split_views(_device_values(_split_values(metadata, causal), torch.int32, (4, metadata.batch_size),
                                       device))


def _static_view(n: int, width: int, max_kv_len: int, causal: bool, mixed: bool, device, **kw) -> GemmaFA4View:
    """A decode graph's static FA4 view; ``mixed``: with static per-row causality and the two calls' lengths."""
    packed = torch.zeros((4, n), dtype=torch.int32, device=device) if mixed else None
    return GemmaFA4View(
        page_table=torch.zeros((n, width), dtype=torch.int32, device=device),
        kv_lens=torch.zeros((n,), dtype=torch.int32, device=device),
        row_causal=torch.zeros((n,), dtype=torch.bool, device=device) if mixed else None,
        causal=causal and not mixed,
        max_kv_len=max_kv_len,
        split_lens=_split_views(packed) if mixed else None,
        mixed=mixed,
        split_packed=packed,
        **kw,
    )


def _copy_view(view: GemmaFA4View, source, rows, what: str) -> None:
    """Refresh a decode graph's static view from the replay's metadata (``rows``: ``_fa4_rows``'s); a view that is not
    ``mixed`` keeps the causality it was captured with."""
    if rows is None or (not view.mixed and any(c != view.causal for c in rows[0])):
        raise RuntimeError(f"a Diffusion-Gemma decode graph's forward no longer fits its {what} view")
    causal, table, width = rows
    n = source.batch_size
    _refresh(view.page_table, table, torch.int32, n, width)
    _refresh(view.kv_lens, list(source.kv_lens), torch.int32)
    if view.mixed:
        _refresh(view.row_causal, causal, torch.bool)
        _refresh(view.split_packed, _split_values(source, causal), torch.int32, 4, n)


def _refresh(target: torch.Tensor, values, dtype, *shape) -> None:
    """A decode graph's static tensor from host values (viewed as ``shape`` when given) without a host wait: from
    pinned memory, the copy queued behind the stream's work."""
    host = torch.tensor(values, dtype=dtype, pin_memory=target.is_cuda)
    target.copy_(host.view(*shape) if shape else host, non_blocking=True)


def _rows_causal(metadata) -> list[bool]:
    """Per row of the forward, whether it is causal: a prefill or a committing row."""
    return [metadata.row_phase(r) in ("prefill", "commit") for r in range(metadata.batch_size)]


def _device_values(values, dtype, shape, device) -> torch.Tensor:
    """Host values on ``device`` without a host wait: from pinned memory, queued behind the forward's earlier work
    (``plan_loop.device_tensor``)."""
    pinned = torch.device(device).type == "cuda"
    return torch.tensor(values, dtype=dtype, pin_memory=pinned).view(shape).to(device, non_blocking=True)


def _tma_pages(cache: torch.Tensor, tma: int) -> torch.Tensor:
    """A K or V cache [pages, P, heads, dim] as the SM100 kernels read it: [pages * P / tma, tma, heads, dim], cache
    page p as pages s*p .. s*p + s - 1 (``_fa4_rows`` counts a view's page table in them)."""
    return cache.view(-1, tma, *cache.shape[2:])


def _page_split(page_size: int, tma: int | None) -> int | None:
    """The FA4 pages of one cache page: 1 when FA4 reads the cache's pages as they are (``tma`` None: SM120),
    page_size / tma for the SM100 kernels' TMA pages (128 tokens), None when a cache page is not a whole number of them."""
    if tma is None:
        return 1
    return None if int(page_size) % int(tma) else int(page_size) // int(tma)


def _fa4_rows(metadata, width: int | None = None, *, full: bool = False):
    """The rows' causality and page table (flat, ``width`` FA4 pages a row) from the host's copy of the metadata, or
    None when FA4 cannot give the layer's mask: every row's queries must end at its keys (FA4 aligns a row's queries
    to the end of its keys), and for a sliding layer (the custom mask |q - k| < W) a non-causal row may hold at most W
    queries (so that the window's right side never binds; the native masks' condition, ``_native_groups``). With TMA
    pages (``_page_split`` s > 1) cache page p is FA4's pages s*p .. s*p + s - 1, the cache viewed as
    [pages * s, P / s, H, D] (``_attend_fa4``, ``_attend_fa4_mla``); None too when a cache page is not whole TMA pages.
    ``full``: a full-attention layer's (FA4 MLA, ``_FULL``): no window, the MLA kernel's TMA pages."""
    window = None if full else _SLIDING["window"]
    split = _page_split(metadata.page_size, _FULL["tma_page"] if full else _SLIDING["tma_page"])
    if split is None:
        return None
    causal = _rows_causal(metadata)
    for c, o, q, kv in zip(causal, metadata.q_offsets, metadata.q_lens, metadata.kv_lens, strict=True):
        if o + q != kv or (not c and window is not None and q > window):
            return None
    counts = [-(-kv // metadata.page_size) for kv in metadata.kv_lens]
    pages = metadata.kv_indices_signature
    width = max(counts) * split if width is None else int(width)
    if len(pages) != sum(counts) or max(counts) * split > width:
        return None
    table, at = [], 0
    for count in counts:
        row = pages[at:at + count]
        if split > 1:
            row = [page * split + part for page in row for part in range(split)]
        table.extend(row)
        table.extend([0] * (width - count * split))
        at += count
    return causal, table, width


def _eager_view(metadata, rows, *, split: bool, **kw) -> GemmaFA4View:
    """An eager forward's view from its rows (``_fa4_rows``'s), on the metadata's device. ``split``: rows that differ
    in causality take SM100's two calls, whose lengths the view then carries (``_split_lens``)."""
    causal, table, width = rows
    device = metadata.qo_indptr.device
    n = metadata.batch_size
    mixed = len(set(causal)) > 1
    return GemmaFA4View(
        page_table=_device_values(table, torch.int32, (n, width), device),
        kv_lens=_device_values(list(metadata.kv_lens), torch.int32, (n,), device),
        row_causal=_device_values(causal, torch.bool, (n,), device) if mixed else None,
        causal=bool(causal[0]) and not mixed,
        max_kv_len=int(max(metadata.kv_lens)),
        split_lens=_split_lens(metadata, causal, device) if mixed and split else None,
        **kw,
    )


def gemma_fa4_view(metadata) -> GemmaFA4View | None:
    """The forward's FA4 view (built once, at its first sliding layer), or None when the forward is FlashInfer's.
    A decode graph's metadata carries a static view that the graph runner refreshes at each replay
    (``gemma_fa4_static_view``, ``copy_gemma_fa4_view``)."""
    view = metadata._extras.get("fa4")
    if view is None:
        rows = _fa4_rows(metadata)
        kernel, splits = _forward_choice(metadata)
        if rows is None or kernel not in ("fa4", "fi8"):
            view = False
        else:
            view = _eager_view(metadata, rows, split=_SLIDING["tma_page"] is not None and kernel == "fa4",
                               num_splits=splits, kernel=kernel)
        metadata._extras["fa4"] = view
    return view or None


def _forward_choice(metadata) -> tuple[str, int]:
    """The sliding layers' (kernel, FA4 splits) for this forward (``gemma_sliding_choice``): its packed query tokens,
    and whether a row prefills. A decode graph's choice is made at capture, by its bucket's rows."""
    prefill = any(metadata.row_phase(r) == "prefill" for r in range(metadata.batch_size))
    return gemma_sliding_choice(int(sum(metadata.q_lens)), prefill)


def gemma_fa4_static_view(metadata, cache):
    """A decode graph's FA4 view: static tensors as wide as a sequence's pages, filled at capture and at every replay
    from the forward's metadata (``copy_gemma_fa4_view``); False when the forward is not FA4's (its sliding layers then
    run FlashInfer's graph path). The rows' causality is captured with the graph, so a replay must have the same, except
    in a mixed forward's graph on SM100 (``metadata.phase`` "mixed", --gemma-mixed-graphs), whose view takes each
    replay's causality (two calls into one output)."""
    if gemma_sliding_attention() == "flashinfer" or cache.layer_paged_kv(0)[0].dtype != _SLIDING["kv_dtype"]:
        return False
    rows = _fa4_rows(metadata)
    mixed = metadata.phase == "mixed" and gemma_sliding_fa4_sm100()
    if rows is None or (len(set(rows[0])) > 1 and not mixed):
        return False
    kernel, splits = _forward_choice(metadata)       # auto: the bucket's kernel, fixed in its graph
    if kernel not in ("fa4", "fi8") or (mixed and kernel != "fa4"):
        return False
    width = int(cache.pages_per_sequence) * _page_split(cache.page_size, _SLIDING["tma_page"])   # FA4 pages
    return _static_view(metadata.batch_size, width, int(cache.pages_per_sequence) * int(cache.page_size),
                        bool(rows[0][0]), mixed, cache.device, num_splits=splits, kernel=kernel)


def copy_gemma_fa4_view(target, source) -> None:
    view = target._extras.get("fa4")
    if not view:
        return
    _copy_view(view, source, _fa4_rows(source, width=view.page_table.shape[1]), "FA4")


# --- attn512 for the full layers: K from V, split-KV ------------------------------------------------
SPLIT_KV_MIN_KEYS = 2048                # eager forwards split a full layer's keys from this row length on
_KFROMV = {"on": False, "num_heads": 0, "num_kv_heads": 0}   # set by the runner (configure_gemma_k_from_v)
_FULLFP8 = {"on": False, "num_heads": 0, "num_kv_heads": 0}  # set by the runner (configure_gemma_full_fp8)
_SPLIT_WORKSPACES: dict[tuple, tuple] = {}


def configure_gemma_k_from_v(on: bool, *, num_heads: int = 0, num_kv_heads: int = 0) -> None:
    """Process-wide, as --fused-ops: whether full layers keep their K from V, which the decode graphs' metadata must
    then carry a static attn512 plan for."""
    _KFROMV.update(on=bool(on), num_heads=int(num_heads), num_kv_heads=int(num_kv_heads))


def configure_gemma_full_fp8(on: bool, *, num_heads: int = 0, num_kv_heads: int = 0) -> None:
    """Process-wide, as --fused-ops: whether full layers attend with attn512's E4M3 products in every
    forward, which the decode graphs' metadata must then carry a static attn512 plan for."""
    _FULLFP8.update(on=bool(on), num_heads=int(num_heads), num_kv_heads=int(num_kv_heads))


# --gemma-full-mla (SM100, the BF16 cache): the full layers whose K comes from V attend as FA4 MLA on the
# flash-attn-dllm fork's 2CTA kernel instead of attn512. Their score c * (q_R . RoPE(v)_R + q_rest . v_rest) (R: the
# rotated pairs 0..63 and 256..319, the 128-wide K cache) is MLA's scale * (q_pe . k_pe + qv . v) with q_pe = q_R,
# k_pe the K cache, qv the query with R zeroed and v the V cache (512 wide), and softmax scale times c. The kernel
# loads 128-token TMA pages (its tile_n), so the cache's pages are read as such, as the sliding layers' on SM100.
# Process-wide, set by the runner before its first forward (configure_gemma_full_mla).
_FULL = {"mla": False, "tma_page": TMA_PAGE}
_ROPE_PAIRS: dict[Any, torch.Tensor] = {}


def configure_gemma_full_mla(on: bool) -> None:
    _FULL["mla"] = bool(on)


def gemma_full_mla() -> bool:
    return bool(_FULL["mla"])


def gemma_full_k_from_v() -> bool:
    """Whether full layers keep K as RoPE(V) (--gemma-full-k-from-v, a layer it takes)."""
    return bool(_KFROMV["on"])


def _rope_pairs(device) -> torch.Tensor:
    """The rotated dims of a full layer's head (0..63 and 256..319, the K cache's 128 in order), one tensor per
    device, made at the first (eager) forward so that a decode graph's capture makes none."""
    key = torch.device(device)
    pairs = _ROPE_PAIRS.get(key)
    if pairs is None:
        pairs = _ROPE_PAIRS[key] = torch.cat((torch.arange(64), torch.arange(256, 320))).to(key)
    return pairs


def gemma_fa4_mla_view(metadata) -> GemmaFA4View | None:
    """The forward's FA4 MLA view of the full layers (built once, at its first full layer), or None when FA4 cannot
    take the forward (queries not ending at their keys, pages that are not whole TMA pages): its full layers then run
    attn512. A decode graph's metadata carries a static view (``gemma_fa4_mla_static_view``)."""
    view = metadata._extras.get("fa4_mla")
    if view is None:
        rows = _fa4_rows(metadata, full=True)
        view = False if rows is None else _eager_view(metadata, rows, split=True)
        metadata._extras["fa4_mla"] = view
    return view or None


def gemma_fa4_mla_static_view(metadata, cache):
    """A decode graph's FA4 MLA view: static tensors as wide as a sequence's TMA pages, filled at capture and at every
    replay (``copy_gemma_fa4_mla_view``); False when the full layers do not run MLA or the forward cannot (its full
    layers then run attn512's graph path). The rows' causality is captured with the graph, except in a mixed forward's
    graph (``metadata.phase`` "mixed"), whose view takes each replay's."""
    if not _FULL["mla"] or not _KFROMV["on"] or cache.layer_paged_kv(0)[1].dtype != torch.bfloat16:
        return False
    rows = _fa4_rows(metadata, full=True)
    mixed = metadata.phase == "mixed"
    if rows is None or (len(set(rows[0])) > 1 and not mixed):
        return False
    width = int(cache.pages_per_sequence) * _page_split(cache.page_size, _FULL["tma_page"])
    return _static_view(metadata.batch_size, width, int(cache.pages_per_sequence) * int(cache.page_size),
                        bool(rows[0][0]), mixed, cache.device)


def gemma_mixed_graph_ok(metadata) -> bool:
    """Whether a forward whose rows mix denoising and committing (``metadata.phase`` "mixed") can replay a decode graph
    (--gemma-mixed-graphs): every layer must take each row's causality inside the graph, the sliding layers on SM100's
    FA4 (a mixed static view, two calls into one output) and the full layers on FA4 MLA or attn512 (K from V), never
    on FlashInfer's graph attention, which is planned for denoising rows only."""
    if not gemma_sliding_fa4_sm100() or _fa4_rows(metadata.for_layer(True)) is None:
        return False
    if _FULL["mla"]:
        return _fa4_rows(metadata, full=True) is not None
    return gemma_full_k_from_v()


def copy_gemma_fa4_mla_view(target, source) -> None:
    view = target._extras.get("fa4_mla")
    if not view:
        return
    _copy_view(view, source, _fa4_rows(source, width=view.page_table.shape[1], full=True), "FA4 MLA")


def _attn512_key(cfg: dict, k_from_v: bool, fp8: bool = False) -> tuple:
    return ("attn512", cfg["BLOCK_Q"], cfg["BLOCK_N"], bool(fp8), bool(k_from_v))


def _split_workspace(device, tokens: int, heads: int, splits: int):
    """Eager split partials, grown as needed and reused (a decode graph's plan has its own, static)."""
    from flux_kernel.ops.attn512 import partials

    key = (str(device), heads)
    have = _SPLIT_WORKSPACES.get(key)
    if have is None or have[0].shape[0] < splits or have[0].shape[1] < tokens:
        grow = (max(splits, have[0].shape[0] if have else 0), max(tokens, have[0].shape[1] if have else 0))
        have = _SPLIT_WORKSPACES[key] = partials(grow[1], heads, grow[0], device)
    return have


def _scatter_kv(k, v, k_cache, v_cache, metadata) -> None:
    """The forward's keys and values into their pages by the append metadata (FlashInfer's append takes one width for
    K and V; K from V keeps a narrower K). E4M3 caches take E4M3 values, moved as bytes."""
    page = int(metadata.page_size)
    positions = metadata.append_positions.long()
    pages = metadata.kv_indices.long()[metadata.kv_indptr.long()[metadata.append_batch_indices.long()] + positions // page]
    slots = pages * page + positions % page
    for values, target in ((k, k_cache), (v, v_cache)):
        if target.dtype == torch.float8_e4m3fn:
            target.view(torch.uint8).view(-1, *target.shape[2:]).index_copy_(0, slots, to_e4m3(values).view(torch.uint8))
        else:
            target.view(-1, *target.shape[2:]).index_copy_(0, slots, values.to(target.dtype))


def gemma_attn512_static_plan(metadata, cache):
    """A decode graph's attn512 plan for full layers whose K comes from V or which take E4M3 products: the
    bucket's tiles, static KV lengths refreshed at each replay (``copy_gemma_attn512_plan``), causal flags, its splits
    and their workspace. None when no full layer attends with attn512 in every forward, or the forward is not one
    attn512 can take."""
    k_from_v = _KFROMV["on"]
    if not (k_from_v or _FULLFP8["on"]):
        return None
    from flux_kernel.ops.attn512 import CONFIG_FP8_PRODUCTS, config, partials, splits_for, tiles

    heads = _KFROMV if k_from_v else _FULLFP8
    full = next((k for (k, v), g in zip(cache.layers, cache.layer_geometries)
                 if (g.key_dim == 128 if k_from_v else g.head_dim == 512)), None)
    if full is None:
        return None
    fp8 = not k_from_v and full.dtype == torch.float8_e4m3fn
    cfg = CONFIG_FP8_PRODUCTS if fp8 else config(full.dtype, k_from_v)
    n = metadata.batch_size
    causal = _rows_causal(metadata)
    if metadata.page_size % cfg["BLOCK_N"] or any(
            c and o + q != kv for c, o, q, kv in zip(causal, metadata.q_offsets, metadata.q_lens, metadata.kv_lens)):
        return None
    device = metadata.qo_indptr.device
    rows, q0 = tiles(metadata.q_lens, cfg["BLOCK_Q"], device)
    splits = splits_for(int(rows.numel()) * heads["num_kv_heads"]) if device.type == "cuda" else 1
    tokens = int(sum(metadata.q_lens))
    plan = dict(cfg=cfg, rows=rows, q0=q0, splits=splits, fp8=fp8,
                workspace=partials(tokens, heads["num_heads"], splits, device) if splits > 1 else None,
                kv_lens=torch.zeros(n, dtype=torch.int32, device=device),
                causal=torch.tensor([int(c) for c in causal], dtype=torch.int32, device=device))
    return _attn512_key(cfg, k_from_v, fp8), plan


def copy_gemma_attn512_plan(target, source) -> None:
    """Refresh a decode graph's static attn512 plans: the rows' key lengths, and their causality (one flag a row, so a
    mixed forward's graph, --gemma-mixed-graphs, takes each replay's rows)."""
    for key, plan in target._extras.items():            # a decode graph's attn512 plans are its static ones
        if isinstance(key, tuple) and key[:1] == ("attn512",):
            if len(source.kv_lens) != plan["kv_lens"].numel():
                raise RuntimeError("a Diffusion-Gemma decode graph's forward no longer fits its attn512 plan")
            _refresh(plan["kv_lens"], list(source.kv_lens), torch.int32)
            _refresh(plan["causal"], [int(c) for c in _rows_causal(source)], torch.int32)


class _WrapperState:
    def __init__(self, device: torch.device, backend: str, workspace: torch.Tensor | None = None):
        _, wrapper_cls, _, _ = require_diffusion_gemma_flashinfer()
        self.workspace = workspace if workspace is not None else torch.empty(
            256 * 1024 * 1024, dtype=torch.uint8, device=device
        )
        self.wrapper = wrapper_cls(self.workspace, "NHD", backend=backend)
        self.plan_key: tuple[Any, ...] | None = None


_STATES: dict[tuple[Any, ...], _WrapperState] = {}
_WARNED: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)
# --fused-ops mask: one float workspace per device for the wrappers of FlashInfer's own modes (four: two kinds x the
# sliding and the full layers). Their runs follow one another on the stream, and a plan keeps its own buffers.
_NATIVE_WORKSPACES: dict[tuple[Any, ...], torch.Tensor] = {}


class DiffusionGemmaPagedAttention:
    def __init__(
        self,
        *,
        layer_id: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        scale: float,
        sliding_window: int | None,
        backend: str = "auto",
    ):
        self.layer_id = int(layer_id)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.scale = float(scale)
        self.sliding_window = sliding_window
        self.backend = backend
        # A full layer whose K comes from V: k_norm's factor c; its K cache keeps RoPE(v-hat) on the
        # rotated pairs (128 wide) and attn512 attends it in every forward, decode graphs included. None: full K.
        self.k_from_v: float | None = None
        # A full layer with E4M3 products (set by the runner): attn512 in every forward on an E4M3 cache,
        # the query and P cast to E4M3 in the kernel, as the sliding layers' FA4 and LLaDA's / Nemotron's attention.
        self.full_fp8 = False

    def _state(self, device: torch.device, kind: str = "custom") -> _WrapperState:
        index = device.index if device.index is not None else torch.cuda.current_device()
        key = (
            device.type,
            index,
            self.backend,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.sliding_window,
            kind,
        )
        state = _STATES.get(key)
        if state is None:
            where = torch.device(device.type, index)
            workspace = None
            if kind != "custom":
                workspace = _NATIVE_WORKSPACES.get((device.type, index))
                if workspace is None:
                    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=where)
                    _NATIVE_WORKSPACES[(device.type, index)] = workspace
            state = _WrapperState(where, self.backend, workspace)
            _STATES[key] = state
        return state

    def _native_groups(self, metadata: DiffusionGemmaAttentionMetadata):
        """``--fused-ops mask``: the forward's rows as runs of one mask kind, each run
        attended by FlashInfer's own modes (non-causal or causal, the sliding window as window_left: the decode graph's
        way, ``_GemmaAttentionGraphState``) instead of a custom mask. A denoising row sees every position up to its
        canvas's end; a prefill or commit row is causal; the custom mask's symmetric window |q - k| < W is
        window_left = W - 1 for both, the right side never binding while a row's queries are at most W (the graph's
        condition). The runs are [(first row, end row, causal)]: every row causal, every row not, or the not-causal
        rows first and then the causal ones over full rows (the packed queries are then the rows in order, so each run
        is one slice of them; the runner orders a plan's rows so). None: the custom mask."""
        from fluxserve.backend.layers.fused_ops import fused

        if not fused("mask"):
            return None
        n = metadata.batch_size
        causal = _rows_causal(metadata)
        window = self.sliding_window
        # FlashInfer's own modes put a row's queries at the end of its keys (the causal diagonal, the window's edge):
        # the custom mask's q positions then
        if any((c or window is not None) and o + q != kv
               for c, o, q, kv in zip(causal, metadata.q_offsets, metadata.q_lens, metadata.kv_lens)):
            return None
        if window is not None and any(not c and q > int(window) for c, q in zip(causal, metadata.q_lens)):
            return None
        if all(causal):
            return [(0, n, True)]
        if not any(causal):
            return [(0, n, False)]
        first = causal.index(True)
        if any(causal[:first]) or not all(causal[first:]) or not metadata.gather_is_identity:
            return None
        return [(0, first, False), (first, n, True)]

    def _attn512_plan(self, metadata: DiffusionGemmaAttentionMetadata, kv_dtype=torch.float8_e4m3fn):
        """attn512 for a full-attention layer (head_dim 512; flux_kernel/ops/attn512.py): with ``--fused-ops attn512``,
        and always for a layer whose K comes from V, which no other
        kernel reads. One launch for any mix of rows (a per-row causal flag: denoising rows see every key, prefill and
        committing rows the keys up to their positions, their queries ending at their keys). Returns the forward's tile
        and row tensors and its key-range splits (built once a forward, shared by its full layers; a decode graph's
        metadata carries a static one, ``gemma_attn512_static_plan``), or None."""
        from fluxserve.backend.layers.fused_ops import fused

        k_from_v = self.k_from_v is not None
        fp8 = self.full_fp8 and not k_from_v and kv_dtype == torch.float8_e4m3fn
        if self.head_dim != 512 or self.sliding_window is not None or not (k_from_v or fp8 or fused("attn512")):
            return None
        from flux_kernel.ops.attn512 import CONFIG_FP8_PRODUCTS, config

        cfg = CONFIG_FP8_PRODUCTS if fp8 else config(kv_dtype, k_from_v)   # the tiles by the products and the cache
        key = _attn512_key(cfg, k_from_v, fp8)
        plan = metadata._extras.get(key)
        if plan is not None:
            return plan
        problem = None
        if metadata.page_size % cfg["BLOCK_N"]:         # a key tile within a page (the start-up probe's small pages)
            problem = f"pages of {metadata.page_size} positions, key tiles of {cfg['BLOCK_N']}"
        causal = _rows_causal(metadata)
        if any(c and o + q != kv for c, o, q, kv in zip(causal, metadata.q_offsets, metadata.q_lens, metadata.kv_lens)):
            problem = "a causal row whose queries do not end at its keys"
        if problem is not None:
            if k_from_v:
                raise RuntimeError(f"a full layer's K from V needs attn512, which cannot take {problem}")
            if fp8:
                raise RuntimeError(f"a full layer's E4M3 products need attn512, which cannot take {problem}")
            return None
        from flux_kernel.ops.attn512 import splits_for, tiles

        device = metadata.qo_indptr.device
        rows, q0 = tiles(metadata.q_lens, cfg["BLOCK_Q"], device)
        splits = 1                                      # split-KV: few tiles over long keys
        if max(metadata.kv_lens) >= SPLIT_KV_MIN_KEYS and device.type == "cuda":
            splits = splits_for(int(rows.numel()) * self.num_kv_heads)
        plan = dict(cfg=cfg, rows=rows, q0=q0, splits=splits, workspace=None, fp8=fp8,
                    kv_lens=torch.tensor(metadata.kv_lens, dtype=torch.int32, device=device),
                    causal=torch.tensor([int(c) for c in causal], dtype=torch.int32, device=device))
        metadata._extras[key] = plan
        return plan

    def _attend_attn512(self, packed_q, k_cache, v_cache, metadata, plan) -> torch.Tensor:
        from flux_kernel.ops.attn512 import attn512

        cfg, splits = plan["cfg"], int(plan["splits"])
        workspace = plan["workspace"]
        if splits > 1 and workspace is None:
            workspace = _split_workspace(packed_q.device, packed_q.shape[0], self.num_heads, splits)
        scale = self.scale * (self.k_from_v if self.k_from_v is not None else 1.0)
        return attn512(
            packed_q, k_cache, v_cache, qo_indptr=metadata.qo_indptr, kv_indptr=metadata.kv_indptr,
            kv_indices=metadata.kv_indices, kv_lens=plan["kv_lens"], causal=plan["causal"], tile_rows=plan["rows"],
            tile_q0=plan["q0"], sm_scale=scale, block_q=cfg["BLOCK_Q"], block_n=cfg["BLOCK_N"],
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], k_from_v=self.k_from_v is not None,
            splits=splits, workspace=workspace, fp8=bool(plan.get("fp8", False)))

    def _attend_native(self, packed_q, k_cache, v_cache, cache, metadata, groups):
        out = packed_q.new_empty(packed_q.shape)
        qo_indptr = metadata.qo_indptr
        window_left = sliding_window_left(self.sliding_window)
        for r0, r1, causal in groups:
            whole = r0 == 0 and r1 == metadata.batch_size
            state = self._state(packed_q.device, "causal" if causal else "full")
            plan_key = (metadata.plan_signature, r0, r1, causal, self.num_heads, self.num_kv_heads, self.head_dim,
                        self.sliding_window, packed_q.dtype, k_cache.dtype)
            if state.plan_key != plan_key:
                kv_indptr = metadata.kv_indptr[r0:r1 + 1]
                qo = qo_indptr[r0:r1 + 1]
                state.wrapper.plan(
                    qo if whole else qo - qo[:1],
                    kv_indptr if whole else kv_indptr - kv_indptr[:1],
                    metadata.kv_indices if whole else metadata.kv_indices[int(metadata.kv_indptr_host(r0)):
                                                                          int(metadata.kv_indptr_host(r1))],
                    metadata.last_page_len[r0:r1],
                    num_qo_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim_qk=self.head_dim,
                    page_size=cache.page_size,
                    causal=causal,
                    window_left=window_left,
                    q_data_type=packed_q.dtype,
                    kv_data_type=k_cache.dtype,
                    sm_scale=self.scale,
                )
                state.plan_key = plan_key
            t0, t1 = metadata.q_token_offset(r0), metadata.q_token_offset(r1)
            state.wrapper.run(packed_q[t0:t1], (k_cache, v_cache), out=out[t0:t1])
        return out

    def _attend_fa4(self, packed_q, k_cache, v_cache, metadata, view: GemmaFA4View) -> torch.Tensor:
        """A sliding layer on FA4. SM120: the query cast to E4M3 at scale 1, the cache's format, and the pages as
        they are (FA4 looks a page up per row, any page size); a forward that mixes causal and denoising rows as two
        calls (``fa4_mixed_causal``). SM100: the BF16 query over the BF16 cache read as TMA pages (``_tma_pages``),
        through ``_fa4_sm100``. A non-causal row's window (W-1, W-1), a causal row's (W-1, None): its right side is
        the causal diagonal (``fa4_window``). Returns BF16."""
        from fluxserve.backend.layers.attention.fa4 import fa4_mixed_causal, fa4_window, load_fa4_varlen_func

        left = sliding_window_left(self.sliding_window)
        tma = _SLIDING["tma_page"]
        if tma is not None:
            return self._fa4_sm100(packed_q, _tma_pages(k_cache, tma), _tma_pages(v_cache, tma), metadata, view,
                                   "sliding", scale=self.scale, window_left=left)
        q = to_e4m3_fused(packed_q)                     # one kernel, the same bits as to_e4m3
        if view.kernel == "fi8":                        # --gemma-sliding-attention fi8: one launch,
            from fluxserve.backend.layers.attention.fi8 import fi8_attend   # mixed rows included

            return fi8_attend(q, k_cache, v_cache, qo_indptr=metadata.qo_indptr, kv_lens=view.kv_lens,
                              page_table=view.page_table, max_q_len=metadata.max_q_len, scale=self.scale,
                              causal=view.causal, row_causal=view.row_causal, window_left=left)
        kernel = load_fa4_varlen_func()
        splits = {"num_splits": int(view.num_splits)} if int(view.num_splits) > 1 else {}
        if view.row_causal is not None:
            return fa4_mixed_causal(
                kernel, q, k_cache, v_cache, qo_indptr=metadata.qo_indptr, kv_lens=view.kv_lens,
                row_causal=view.row_causal, max_q_len=metadata.max_q_len, max_kv_len=view.max_kv_len,
                page_table=view.page_table, softmax_scale=self.scale, window_left=left, extra=splits)
        result = kernel(
            q, k_cache, v_cache, cu_seqlens_q=metadata.qo_indptr, cu_seqlens_k=None, seqused_k=view.kv_lens,
            max_seqlen_q=metadata.max_q_len, max_seqlen_k=view.max_kv_len, page_table=view.page_table,
            softmax_scale=self.scale, causal=view.causal, return_lse=False, **fa4_window(left, view.causal), **splits)
        return result[0] if isinstance(result, tuple) else result

    def _attend_fa4_mla(self, packed_q, k_cache, v_cache, metadata, view: GemmaFA4View) -> torch.Tensor:
        """A full layer whose K comes from V as FA4 MLA (``_FULL``): q_pe the query's rotated dims (128) over the K
        cache, qv the query with them zeroed (512) over V, softmax scale times k_norm's factor c, the cache read as
        TMA pages (``_tma_pages``), through ``_fa4_sm100``. Returns BF16, [tokens, heads, 512]."""
        tma = _FULL["tma_page"]
        pairs = _rope_pairs(packed_q.device)
        return self._fa4_sm100(packed_q.index_select(-1, pairs), _tma_pages(k_cache, tma), _tma_pages(v_cache, tma),
                               metadata, view, "mla", scale=self.scale * self.k_from_v,
                               qv=packed_q.index_fill(-1, pairs, 0.0))

    @staticmethod
    def _fa4_sm100(q, k, v, metadata, view: GemmaFA4View, kind: str, *, scale: float, window_left=None, qv=None):
        """The fork's SM100 kernels for a forward's view (``fa4_sm100.fa4_sm100_rows``): one call, or for rows that
        differ in causality two calls into one output (the view's ``split_lens``). The forward's layers of one
        ``kind`` share its calls' compiled kernels (the view's ``calls``): the first layer goes through the
        interface, the others replay."""
        return fa4_sm100_rows(
            q, k, v, causal=view.causal, seqused_k=view.kv_lens,
            split_lens=None if view.row_causal is None else view.split_lens, kind=kind, window_left=window_left,
            replay=view.calls, cu_seqlens_q=metadata.qo_indptr, max_seqlen_q=metadata.max_q_len,
            max_seqlen_k=view.max_kv_len, page_table=view.page_table, softmax_scale=scale, qv=qv,
            num_splits=int(view.num_splits))

    def attend(self, packed_q: torch.Tensor, *, cache, metadata: DiffusionGemmaAttentionMetadata,
               graph_runner=None) -> torch.Tensor:
        """The paged attention of the packed queries [tokens, num_heads, head_dim] over the layer's cache, whose
        pages already hold the forward's keys and values. Returns the packed output."""
        metadata = metadata.for_layer(self.sliding_window)    # a sliding layer's window pages
        k_cache, v_cache = cache.layer_paged_kv(self.layer_id)
        if (self.sliding_window is not None and _SLIDING["backend"] != "flashinfer" and self.sliding_window == _SLIDING["window"]
                and k_cache.dtype == _SLIDING["kv_dtype"]):
            view = gemma_fa4_view(metadata)
            if view is not None:
                return self._attend_fa4(packed_q, k_cache, v_cache, metadata, view)
            if _page_split(metadata.page_size, _SLIDING["tma_page"]) is None:
                # pages that are not whole TMA pages (SM100): the start-up probes' small pages; nothing serves them
                _warn_once("sliding_pages", "a sliding layer's forward on %d-token pages runs FlashInfer: %s's SM100 "
                           "kernel reads %d-token pages", metadata.page_size, _SLIDING["backend"], _SLIDING["tma_page"])
            else:
                # over the E4M3 cache FlashInfer reads a bf16 query: other numerics than the configured kernel's
                _warn_once("sliding_flashinfer", "a sliding layer's forward has rows %s cannot take (queries not "
                           "ending at their keys, or a bidirectional row longer than the window): it runs FlashInfer "
                           "%sinstead; later forwards are not logged", _SLIDING["backend"],
                           "with a bf16 query " if k_cache.dtype == torch.float8_e4m3fn else "")
        if self.k_from_v is not None and _FULL["mla"] and k_cache.dtype == torch.bfloat16:
            view = gemma_fa4_mla_view(metadata)                # --gemma-full-mla: FA4 MLA, decode graphs included
            if view is not None:
                return self._attend_fa4_mla(packed_q, k_cache, v_cache, metadata, view)
            _warn_once("full_mla", "a full layer's forward has rows FA4 MLA cannot take (queries not ending at their "
                       "keys, or %d-token pages, not whole TMA pages): it runs attn512 instead; later forwards are not "
                       "logged", metadata.page_size)
        if self.k_from_v is not None or (self.full_fp8 and k_cache.dtype == torch.float8_e4m3fn):
            # a full layer's K from V or E4M3 products: attn512 in every forward, decode graphs included
            return self._attend_attn512(packed_q, k_cache, v_cache, metadata, self._attn512_plan(metadata, k_cache.dtype))
        if graph_runner is not None:
            packed_output = graph_runner.run_gemma_attention(
                q=packed_q,
                paged_kv_cache=(k_cache, v_cache),
                cache=cache,
                metadata=metadata,
                layer_id=self.layer_id,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                sliding_window=self.sliding_window,
                sm_scale=self.scale,
            )
        elif (plan512 := self._attn512_plan(metadata, k_cache.dtype)) is not None:
            packed_output = self._attend_attn512(packed_q, k_cache, v_cache, metadata, plan512)
        elif (groups := self._native_groups(metadata)) is not None:
            packed_output = self._attend_native(packed_q, k_cache, v_cache, cache, metadata, groups)
        else:
            mask = metadata.mask(self.sliding_window)
            plan_key = (
                metadata.plan_signature,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.sliding_window,
                packed_q.dtype,
                k_cache.dtype,
            )
            state = self._state(packed_q.device)
            if state.plan_key != plan_key:
                state.wrapper.plan(
                    metadata.qo_indptr,
                    metadata.kv_indptr,
                    metadata.kv_indices,
                    metadata.last_page_len,
                    num_qo_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim_qk=self.head_dim,
                    page_size=cache.page_size,
                    custom_mask=mask,
                    causal=False,
                    q_data_type=packed_q.dtype,
                    kv_data_type=k_cache.dtype,
                    sm_scale=self.scale,
                )
                state.plan_key = plan_key
            packed_output = state.wrapper.run(packed_q, (k_cache, v_cache))
        return packed_output

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cache: DiffusionGemmaPagedKVCache,
        metadata: DiffusionGemmaAttentionMetadata,
        graph_runner=None,
    ) -> torch.Tensor:
        bsz, _, q_len, _ = q.shape
        metadata = metadata.for_layer(self.sliding_window)    # a sliding layer's window pages
        if bsz != metadata.batch_size or q_len != metadata.max_q_len:
            raise RuntimeError("Diffusion-Gemma attention metadata does not match Q shape")
        gather = metadata.gather_indices
        packed_q = q.transpose(1, 2).contiguous().view(
            bsz * q_len, self.num_heads, self.head_dim
        ).index_select(0, gather)
        packed_k = k.transpose(1, 2).contiguous().view(
            bsz * q_len, self.num_kv_heads, self.head_dim
        ).index_select(0, gather)
        packed_v = v.transpose(1, 2).contiguous().view(
            bsz * q_len, self.num_kv_heads, self.head_dim
        ).index_select(0, gather)

        k_cache, v_cache = cache.layer_paged_kv(self.layer_id)
        if self.k_from_v is not None:
            # K = c * RoPE(v-hat): its rotated pairs over c into the 128-wide K cache, V as it is; the
            # fused path (--fused-ops qkv) writes RoPE(v-hat) from v-hat itself
            pairs = _rope_pairs(packed_k.device)
            k_r = (packed_k.index_select(-1, pairs).float() / self.k_from_v).to(packed_k.dtype)
            _scatter_kv(k_r, packed_v, k_cache, v_cache, metadata)
        else:
            _, _, _, append_paged_kv_cache = require_diffusion_gemma_flashinfer()
            if k_cache.dtype == torch.float8_e4m3fn:
                # FlashInfer's append reads its inputs in the cache's dtype: K and V go in as E4M3 (scale 1,
                # saturated); the query stays BF16 and the prefill dequantizes the pages; one kernel each
                packed_k, packed_v = to_e4m3_fused(packed_k), to_e4m3_fused(packed_v)
            append_paged_kv_cache(
                packed_k,
                packed_v,
                metadata.append_batch_indices,
                metadata.append_positions,
                (k_cache, v_cache),
                metadata.kv_indices,
                metadata.kv_indptr,
                metadata.last_page_len,
                kv_layout="NHD",
            )

        packed_output = self.attend(packed_q, cache=cache, metadata=metadata, graph_runner=graph_runner)
        flat_output = q.new_zeros(bsz * q_len, self.num_heads, self.head_dim)
        flat_output.index_copy_(0, gather, packed_output)
        return (
            flat_output.view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )


def probe_diffusion_gemma_flashinfer(
    geometries: list[tuple[int, int, int]], device: str | torch.device
) -> None:
    """One BF16 forward per layer geometry through FlashInfer's own modes before serving. The wrappers and the
    256 MiB float workspace these forwards create are dropped afterwards: serving builds the wrappers it uses, and
    an FP8 server, whose layers take fi8 and attn512, uses none of them."""
    device = torch.device(device)
    states, workspaces = set(_STATES), set(_NATIVE_WORKSPACES)
    try:
        _probe_geometries(geometries, device)
    finally:
        for key in set(_STATES) - states:
            del _STATES[key]
        for key in set(_NATIVE_WORKSPACES) - workspaces:
            del _NATIVE_WORKSPACES[key]
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _probe_geometries(geometries: list[tuple[int, int, int]], device: torch.device) -> None:
    for num_heads, num_kv_heads, head_dim in sorted(set(geometries)):
        cache = DiffusionGemmaPagedKVCache(
            layer_geometries=[DiffusionGemmaLayerGeometry(num_kv_heads, head_dim)],
            max_length=8,
            page_size=8,
            dtype=torch.bfloat16,
            device=device,
        )
        attention = DiffusionGemmaPagedAttention(
            layer_id=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            scale=1.0,
            sliding_window=None,
        )
        q = torch.zeros(1, num_heads, 1, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.zeros(1, num_kv_heads, 1, head_dim, dtype=torch.bfloat16, device=device)
        metadata = cache.build_metadata(
            phase="prefill",
            seq_ids=(0,),
            q_offsets=(0,),
            q_lens=(1,),
            kv_lens=(1,),
            max_q_len=1,
        )
        attention.forward(q, k, k, cache=cache, metadata=metadata)


def _probe_forwards(attention, cache, kv_len: int, device, q_len: int = 4):
    """The FA4 probes' forwards through ``attention.forward`` on a two-row cache whose rows hold ``kv_len`` keys: a
    non-causal row, a causal row and a forward with both, ``q_len`` BF16 queries a row that end at its keys. Yields
    each forward's ``(phases, metadata)`` once it has run."""
    for phases in (("denoise",), ("commit",), ("denoise", "commit")):
        n = len(phases)
        metadata = cache.build_metadata(
            phase=phases[0] if n == 1 else "mixed",
            phases=None if n == 1 else phases,
            seq_ids=tuple(range(n)),
            q_offsets=(kv_len - q_len,) * n,
            q_lens=(q_len,) * n,
            kv_lens=(kv_len,) * n,
            max_q_len=q_len,
        )
        q = torch.zeros(n, attention.num_heads, q_len, attention.head_dim, dtype=torch.bfloat16, device=device)
        kv = torch.zeros(n, attention.num_kv_heads, q_len, attention.head_dim, dtype=torch.bfloat16, device=device)
        attention.forward(q, kv, kv, cache=cache, metadata=metadata)
        yield phases, metadata


def probe_diffusion_gemma_fa4(num_heads: int, num_kv_heads: int, head_dim: int, *, page_size: int,
                              device: str | torch.device) -> None:
    """--gemma-sliding-attention fa4 / auto: compile FA4's sliding-layer kernels before serving and before any decode
    graph is captured (a compile inside a capture would break it): a non-causal row, a causal row and a forward with
    both, through ``forward`` on a two-row cache of the configured kernel's dtype (E4M3 on SM120, BF16 on SM100) with
    the serving page size, once without KV splits and once with each split count the table can choose (a split call is
    another kernel and a combine). Four pages a row, so that a split has keys."""
    device = torch.device(device)
    pages = 4
    cache = DiffusionGemmaPagedKVCache(
        layer_geometries=[DiffusionGemmaLayerGeometry(num_kv_heads, head_dim)],
        max_length=pages * int(page_size),
        page_size=int(page_size),
        dtype=_SLIDING["kv_dtype"],
        device=device,
        batch_size=2,
    )
    attention = DiffusionGemmaPagedAttention(
        layer_id=0,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=1.0,
        sliding_window=_SLIDING["window"],
    )
    table = _SLIDING["table"]
    splits = sorted({1} | ({s for kind in ("decode", "prefill") for _, k, s in table[kind] if k == "fa4"}
                           if table is not None else set()))
    try:
        for split in splits:
            _SLIDING["force"] = ("fa4", split)
            for phases, metadata in _probe_forwards(attention, cache, pages * int(page_size), device):
                view = gemma_fa4_view(metadata)
                if view is None or int(view.num_splits) != split:
                    raise RuntimeError(f"the FA4 probe's forward {phases} with {split} split(s) did not take FA4")
    finally:
        _SLIDING["force"] = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def probe_diffusion_gemma_fa4_mla(num_heads: int, num_kv_heads: int, *, page_size: int,
                                  device: str | torch.device) -> None:
    """--gemma-full-mla: compile the full layers' FA4 MLA kernels before serving and before any decode graph is
    captured (a compile inside a capture would break it): a non-causal row, a causal row and a forward with both,
    through ``forward`` with K from V on a two-row BF16 cache with the serving page size (K 128 wide, V 512).
    Four pages a row."""
    device = torch.device(device)
    pages = 4
    cache = DiffusionGemmaPagedKVCache(
        layer_geometries=[DiffusionGemmaLayerGeometry(num_kv_heads, 512, key_head_dim=128)],
        max_length=pages * int(page_size),
        page_size=int(page_size),
        dtype=torch.bfloat16,
        device=device,
        batch_size=2,
    )
    attention = DiffusionGemmaPagedAttention(layer_id=0, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=512,
                                             scale=1.0, sliding_window=None)
    attention.k_from_v = 1.0
    for phases, metadata in _probe_forwards(attention, cache, pages * int(page_size), device):
        if gemma_fa4_mla_view(metadata) is None:
            raise RuntimeError(f"the FA4 MLA probe's forward {phases} did not take FA4 MLA")
    if device.type == "cuda":
        torch.cuda.synchronize(device)

__all__ = [
    "DiffusionGemmaAttentionMetadata",
    "DiffusionGemmaLayerGeometry",
    "DiffusionGemmaPagedAttention",
    "DiffusionGemmaPagedKVCache",
    "GemmaFA4View",
    "configure_gemma_k_from_v",
    "configure_gemma_full_fp8",
    "configure_gemma_full_mla",
    "copy_gemma_fa4_mla_view",
    "gemma_fa4_mla_static_view",
    "gemma_fa4_mla_view",
    "gemma_full_k_from_v",
    "gemma_full_mla",
    "gemma_sliding_fa4_sm100",
    "gemma_mixed_graph_ok",
    "probe_diffusion_gemma_fa4_mla",
    "configure_gemma_sliding_attention",
    "copy_gemma_attn512_plan",
    "gemma_attn512_static_plan",
    "copy_gemma_fa4_view",
    "gemma_fa4_static_view",
    "gemma_fa4_view",
    "gemma_sliding_attention",
    "gemma_sliding_choice",
    "load_gemma_sliding_table",
    "probe_diffusion_gemma_fa4",
    "probe_diffusion_gemma_flashinfer",
    "require_diffusion_gemma_flashinfer",
]
