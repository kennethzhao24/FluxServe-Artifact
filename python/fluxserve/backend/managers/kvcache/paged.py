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
    Paged KV cache implementation.
"""


from __future__ import annotations

import math

import torch


def _runs(ids: list[int]) -> list[tuple[int, int, int]]:
    """``(position, first id, length)`` of each run of consecutive ids, in order."""
    runs, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[i - 1] + 1:
            runs.append((start, ids[start], i - start))
            start = i
    return runs


KV_CACHE_DTYPES = {"auto": torch.bfloat16, "fp8_e4m3": torch.float8_e4m3fn}


def kv_cache_torch_dtype(server_args) -> torch.dtype:
    """--kv-cache-dtype: "auto" is the model's BF16, "fp8_e4m3" E4M3 with scale 1."""
    name = str(getattr(server_args, "kv_cache_dtype", "auto") or "auto")
    if name not in KV_CACHE_DTYPES:
        raise ValueError(f"--kv-cache-dtype takes one of {tuple(KV_CACHE_DTYPES)}, got {name!r}")
    return KV_CACHE_DTYPES[name]


class PagedKVCache:
    def __init__(
        self,
        *,
        num_layers: int,
        batch_size: int,
        local_kv_heads: int,
        max_length: int,
        head_dim: int,
        page_size: int,
        num_pages: int | None = None,
        reserve_dummy_page: bool | int = False,
        dtype: torch.dtype,
        device: str | torch.device,
    ):
        if page_size <= 0:
            raise ValueError(f"page_size must be positive, got {page_size!r}")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length!r}")

        self.num_layers = int(num_layers)
        self.batch_size = int(batch_size)
        self.local_kv_heads = int(local_kv_heads)
        self.max_length = int(max_length)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.pages_per_sequence = math.ceil(self.max_length / self.page_size)
        default_num_pages = self.batch_size * self.pages_per_sequence
        self.num_dummy_pages = int(reserve_dummy_page)
        self.dummy_page_id = (
            (int(num_pages) if num_pages is not None else default_num_pages)
            if self.num_dummy_pages
            else -1
        )
        self.uses_external_page_table = num_pages is not None
        base_num_pages = int(num_pages) if num_pages is not None else default_num_pages
        self.num_pages = base_num_pages + self.num_dummy_pages
        if self.num_pages <= 0:
            raise ValueError(f"num_pages must be positive, got {self.num_pages!r}")
        self.device = torch.device(device)

        # an E4M3 cache (--kv-cache-dtype fp8_e4m3) is allocated and zeroed as bytes: zero bytes are E4M3's +0
        alloc_dtype = torch.uint8 if dtype == torch.float8_e4m3fn else dtype
        self.data = torch.zeros(
            (
                2,
                self.num_layers,
                self.num_pages,
                self.page_size,
                self.local_kv_heads,
                self.head_dim,
            ),
            dtype=alloc_dtype,
            device=self.device,
        )
        if alloc_dtype != dtype:
            self.data = self.data.view(dtype)
        if num_pages is None:
            self.page_table = torch.arange(
                default_num_pages,
                dtype=torch.long,
                device=self.device,
            ).reshape(self.batch_size, self.pages_per_sequence)
        else:
            self.page_table = torch.zeros(
                (self.batch_size, self.pages_per_sequence),
                dtype=torch.long,
                device=self.device,
            )
        # Host copy of the page lists written by set_page_tables, per sequence.
        self._page_rows: dict[int, tuple[int, ...]] = {}
        if self.num_dummy_pages:
            dummy = self.data[:, :, self.dummy_page_id :]
            (dummy.view(torch.uint8) if dummy.dtype == torch.float8_e4m3fn else dummy).zero_()

    def set_page_table(self, seq_id: int, pages: list[int] | tuple[int, ...]) -> None:
        self.set_page_tables([seq_id], [pages])

    def set_page_tables(
        self,
        seq_ids: torch.Tensor | list[int] | tuple[int, ...],
        page_rows: list[list[int]] | tuple[tuple[int, ...], ...],
    ) -> None:
        """Set the page lists of ``seq_ids``. An empty list leaves its row as it is.

        A serving plan calls this for every row it holds, and with short plans most rows come with the
        pages they already have. The rows are therefore checked on the host and compared with what the
        table holds (``_page_rows``); the ones that changed go to the device in one indexed write."""
        if isinstance(seq_ids, torch.Tensor):
            seq_ids = seq_ids.detach().cpu().tolist()
        seq_ids_list = [int(x) for x in seq_ids]
        if len(seq_ids_list) != len(page_rows):
            raise ValueError(
                "seq_ids and page_rows must have matching lengths, "
                f"got {len(seq_ids_list)} and {len(page_rows)}"
            )
        changed: dict[int, tuple[int, ...]] = {}
        for seq_id, pages in zip(seq_ids_list, page_rows, strict=True):
            if seq_id < 0 or seq_id >= self.batch_size:
                raise ValueError(
                    f"seq_id must be in [0, {self.batch_size}), got {seq_id}"
                )
            if len(pages) > self.pages_per_sequence:
                raise ValueError(
                    "page table row exceeds sequence capacity: "
                    f"got {len(pages)} pages, capacity={self.pages_per_sequence}"
                )
            if not pages:
                continue
            pages = tuple(int(page) for page in pages)
            if min(pages) <= 0:
                raise ValueError(
                    f"scheduler page ids must be positive; got {list(pages)}"
                )
            if max(pages) >= self.num_pages:
                raise ValueError(
                    f"scheduler page ids must be < num_pages={self.num_pages}; "
                    f"got {list(pages)}"
                )
            if self._page_rows.get(seq_id) != pages:
                changed[seq_id] = pages
            else:
                changed.pop(seq_id, None)
        if not changed:
            return
        rows = torch.zeros((len(changed), self.pages_per_sequence), dtype=torch.long)
        for row, pages in enumerate(changed.values()):
            rows[row, : len(pages)] = torch.tensor(pages, dtype=torch.long)
        index = torch.tensor(list(changed), dtype=torch.long, device=self.device)
        self.page_table[index] = rows.to(self.device)
        self._page_rows.update(changed)

    @property
    def shape(self):
        return self.data.shape

    # The host tier: the native scheduler writes pages back to host memory when it
    # retracts a request or spills its prefix cache, and loads them back later. A host page holds every layer of its
    # device page in one block (SGLang's ``page_first`` host layout), so that a copy moves whole pages. On a GPU the
    # pages are gathered on the device into a staging buffer (SGLang's staged write-back), moved by one DMA per run of
    # consecutive host pages to or from pinned memory, and scattered on the device, all on a stream of the copies'
    # own; the copies first wait for the forwards already issued, and the forwards issued later wait for the copies,
    # both on the device (vLLM's CPU offloading orders its transfers the same way), so the host never waits. One
    # stream for both directions keeps a load-back behind the write-back of the same host page.
    def ensure_host_pages(self, num_host_pages: int, staging_pages: int | None = None) -> None:
        """A host buffer for page ids 0 .. ``num_host_pages`` (pinned when the pages are on a GPU), and the size
        of a copy's chunk in pages (the staging buffer's on a GPU): ``staging_pages``, else the cache's
        ``host_staging_pages`` (a runner sizes it by bytes), else 128."""
        n = int(num_host_pages) + 1
        if staging_pages is None:
            staging_pages = int(getattr(self, "host_staging_pages", 128) or 128)
        self._host_chunk = max(1, min(int(staging_pages), n))
        host = getattr(self, "host_data", None)
        if host is not None and host.shape[0] >= n:
            return
        shape = (n, *self.data.shape[:2], *self.data.shape[3:])
        # an E4M3 cache's host pages are allocated as bytes too (half a BF16 host page)
        alloc_dtype = torch.uint8 if self.data.dtype == torch.float8_e4m3fn else self.data.dtype
        self.host_data = torch.empty(shape, dtype=alloc_dtype, pin_memory=self.data.is_cuda)
        if alloc_dtype != self.data.dtype:
            self.host_data = self.host_data.view(self.data.dtype)

    def ensure_host_staging(self) -> None:
        """Allocate the staging buffer and the copies' stream now, as ``_copy_pages`` would at the first copy:
        a runner calls it at its first plan, so the buffer is not first asked for under load."""
        host = getattr(self, "host_data", None)
        if host is None:
            raise RuntimeError("the KV cache has no host pages; call ensure_host_pages first")
        if not self.data.is_cuda:
            return
        if self.data.dtype == torch.float8_e4m3fn:
            host = host.view(torch.uint8)
        step = max(int(getattr(self, "_host_chunk", 128)), 1)
        staging = getattr(self, "_host_staging", None)
        if staging is None or staging.shape[0] < step or staging.dtype != host.dtype:
            self._host_staging = torch.empty((step, *host.shape[1:]), dtype=host.dtype, device=self.device)
        if getattr(self, "_host_stream", None) is None:
            self._host_stream = torch.cuda.Stream(device=self.device)
            self._host_copy_events = []

    def host_page(self, host_page: int) -> torch.Tensor:
        """One host page in the device layout of one page: ``(2, num_layers, page_size, kv_heads, head_dim)``."""
        return self.host_data[int(host_page)]

    def copy_pages_to_host(self, device_pages, host_pages, chunk: int | None = None) -> None:
        self._copy_pages(device_pages, host_pages, to_host=True, chunk=chunk)

    def copy_pages_to_device(self, host_pages, device_pages, chunk: int | None = None) -> None:
        self._copy_pages(host_pages, device_pages, to_host=False, chunk=chunk)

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

    def _copy_pages(self, src, dst, *, to_host: bool, chunk: int | None) -> None:
        host = getattr(self, "host_data", None)
        if host is None:
            raise RuntimeError("the KV cache has no host pages; call ensure_host_pages first")
        src, dst = [int(p) for p in src], [int(p) for p in dst]
        if len(src) != len(dst):
            raise ValueError(f"page lists differ in length: {len(src)} and {len(dst)}")
        device_ids, host_ids = (src, dst) if to_host else (dst, src)
        for name, ids, limit in (("device", device_ids, self.num_pages), ("host", host_ids, host.shape[0])):
            if ids and (min(ids) < 0 or max(ids) >= limit):
                raise ValueError(f"{name} page id out of range [0, {limit}): {min(ids)}..{max(ids)}")
        if not src:
            return
        step = max(int(chunk or getattr(self, "_host_chunk", 128)), 1)
        data = self.data
        if data.dtype == torch.float8_e4m3fn:
            # an E4M3 cache (--kv-cache-dtype fp8_e4m3) moves as bytes: the copies are exact either way,
            # and the gathers and scatters below have no float8 kernels to rely on
            data, host = data.view(torch.uint8), host.view(torch.uint8)
        if not data.is_cuda:
            for i in range(0, len(src), step):
                dev = torch.tensor(device_ids[i : i + step], dtype=torch.long)
                hst = torch.tensor(host_ids[i : i + step], dtype=torch.long)
                if to_host:
                    host[hst] = data.index_select(2, dev).permute(2, 0, 1, 3, 4, 5)
                else:
                    data.index_copy_(2, dev, host[hst].permute(1, 2, 0, 3, 4, 5))
            return
        staging = getattr(self, "_host_staging", None)
        if staging is None or staging.shape[0] < step or staging.dtype != host.dtype:
            staging = self._host_staging = torch.empty((step, *host.shape[1:]), dtype=host.dtype, device=self.device)
        if getattr(self, "_host_stream", None) is None:
            self._host_stream = torch.cuda.Stream(device=self.device)
            self._host_copy_events = []
        stream, compute = self._host_stream, torch.cuda.current_stream(self.device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        stream.wait_stream(compute)                 # the pages the forwards issued so far write, or still read
        with torch.cuda.stream(stream):
            start.record(stream)
            for i in range(0, len(src), step):
                part = host_ids[i : i + step]
                dev = torch.tensor(device_ids[i : i + step], dtype=torch.long, pin_memory=True)
                dev = dev.to(self.device, non_blocking=True)
                stage = staging[: len(part)]
                if to_host:
                    stage.copy_(data.index_select(2, dev).permute(2, 0, 1, 3, 4, 5))
                    for at, first, n in _runs(part):
                        host[first : first + n].copy_(stage[at : at + n], non_blocking=True)
                else:
                    for at, first, n in _runs(part):
                        stage[at : at + n].copy_(host[first : first + n], non_blocking=True)
                    data.index_copy_(2, dev, stage.permute(1, 2, 0, 3, 4, 5))
            end.record(stream)
        compute.wait_event(end)                     # forwards issued from now on see the copied pages
        self._reap_host_copies()
        self._host_copy_events.append((start, end))

    def layer_paged_kv(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one layer's paged K/V tensors in FlashInfer NHD layout."""
        layer = int(layer_id)
        if layer < 0 or layer >= self.num_layers:
            raise ValueError(
                f"layer_id must be in [0, {self.num_layers}), got {layer_id}"
            )
        return self.data[0, layer], self.data[1, layer]

    def flashinfer_paged_metadata(
        self,
        *,
        seq_ids: torch.Tensor,
        lengths: torch.Tensor | list[int] | tuple[int, ...],
        index_dtype: torch.dtype = torch.int32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build FlashInfer paged KV metadata for selected sequences."""
        seq_ids = seq_ids.to(device=self.device, dtype=torch.long)
        lengths_tensor = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        if lengths_tensor.numel() != seq_ids.numel():
            raise ValueError(
                "lengths must have one entry per seq_id, "
                f"got {lengths_tensor.numel()} lengths for {seq_ids.numel()} seq_ids"
            )
        if torch.any(lengths_tensor <= 0):
            raise ValueError("FlashInfer paged metadata requires positive KV lengths.")
        if torch.any(lengths_tensor > self.max_length):
            raise ValueError(
                f"KV lengths must be <= max_length={self.max_length}, "
                f"got {lengths_tensor.detach().cpu().tolist()}"
            )

        page_counts = torch.div(
            lengths_tensor + self.page_size - 1,
            self.page_size,
            rounding_mode="floor",
        )
        indptr = torch.empty(
            int(seq_ids.numel()) + 1,
            dtype=index_dtype,
            device=self.device,
        )
        indptr[0] = 0
        indptr[1:] = torch.cumsum(page_counts.to(index_dtype), dim=0)

        indices = torch.empty(
            int(indptr[-1].item()),
            dtype=index_dtype,
            device=self.device,
        )
        cursor = 0
        for seq_id, page_count in zip(seq_ids.tolist(), page_counts.tolist(), strict=True):
            page_count = int(page_count)
            selected_pages = self.page_table[int(seq_id), :page_count]
            if self.uses_external_page_table and torch.any(selected_pages <= 0):
                raise ValueError(
                    "external page table has unset page ids for "
                    f"seq_id={int(seq_id)}, page_count={page_count}"
                )
            indices[cursor : cursor + page_count] = selected_pages.to(index_dtype)
            cursor += page_count

        last_page_len = ((lengths_tensor - 1) % self.page_size + 1).to(index_dtype)
        return indptr, indices, last_page_len

    def _check_length(self, length: int):
        if length < 0 or length > self.max_length:
            raise ValueError(
                f"length must be in [0, {self.max_length}], got {length}"
            )

    def _check_range(self, start: int, length: int):
        if start < 0 or length < 0 or start + length > self.max_length:
            raise ValueError(
                "range must be inside cache capacity, "
                f"got start={start}, length={length}, max_length={self.max_length}"
            )

    def slot_mapping(
        self,
        seq_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        seq_ids = seq_ids.to(device=self.device, dtype=torch.long)
        positions = positions.to(device=self.device, dtype=torch.long)
        logical_pages = positions // self.page_size
        offsets = positions % self.page_size
        physical_pages = self.page_table[seq_ids.unsqueeze(-1), logical_pages]
        if self.uses_external_page_table and torch.any(physical_pages <= 0):
            raise ValueError("external page table has unset page ids for slot mapping")
        return physical_pages * self.page_size + offsets

    def write_range(
        self,
        *,
        seq_id: int | torch.Tensor,
        start: int,
        kv: torch.Tensor,
    ) -> None:
        length = int(kv.shape[-2])
        self._check_range(int(start), length)
        if length == 0:
            return
        seq_idx = (
            int(seq_id.item()) if isinstance(seq_id, torch.Tensor) else int(seq_id)
        )
        positions = torch.arange(
            int(start),
            int(start) + length,
            dtype=torch.long,
            device=self.device,
        )
        pages = self.page_table[seq_idx, positions // self.page_size]
        if self.uses_external_page_table and torch.any(pages <= 0):
            raise ValueError("external page table has unset page ids for write")
        offsets = positions % self.page_size
        src = kv.to(device=self.device, dtype=self.data.dtype).permute(1, 0, 3, 2, 4)
        self.data[:, :, pages, offsets] = src

    def materialize(
        self,
        *,
        seq_ids: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        length = int(length)
        self._check_length(length)
        seq_ids = seq_ids.to(device=self.device, dtype=torch.long)
        out = torch.zeros(
            (
                self.num_layers,
                2,
                int(seq_ids.numel()),
                self.local_kv_heads,
                length,
                self.head_dim,
            ),
            dtype=self.data.dtype,
            device=self.device,
        )
        if length == 0 or seq_ids.numel() == 0:
            return out

        positions = torch.arange(length, dtype=torch.long, device=self.device)
        logical_pages = positions // self.page_size
        offsets = positions % self.page_size
        for batch_idx, seq_id in enumerate(seq_ids.tolist()):
            pages = self.page_table[int(seq_id), logical_pages]
            chunk = self.data[:, :, pages, offsets]
            out[:, :, batch_idx] = chunk.permute(1, 0, 3, 2, 4)
        return out
