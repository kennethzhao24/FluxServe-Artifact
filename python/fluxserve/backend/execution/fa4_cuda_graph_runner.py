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
    FA4 CUDA graph runner.
"""

from __future__ import annotations

import bisect
import inspect
import time
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from fluxserve.backend.execution.cuda_graph_runner import model_capture_mode
from fluxserve.backend.execution.forward_batch_info import ForwardBatch, ForwardMode
from fluxserve.backend.execution.runners.llada.utils import mask_vectors
from fluxserve.backend.layers.attention.fi8 import fp8_graph_kernel, fp8_kernel_mode, long_kv_kernel
from fluxserve.backend.layers.attention.metadata import PagedAttentionMetadata


# --fp8-attention-kernel fi8: the adapted SM120 FP8 FMHA's best counts by rows, the least
# total time over 4K, 16K and 32K keys (a sweep with the ranges built on the device as
# the engine calls it). LLaDA2.x: FA4's counts but 8 at 2 rows; Nemotron fewer from 4 rows (one Q tile a row and KV head,
# twice LLaDA's KV a row: the kernel is bound by its reads sooner). (rows up to, splits); 1 beyond the last.
FI8_SPLITS = {
    "llada": ((1, 16), (2, 8), (4, 16), (8, 8), (16, 4), (32, 2)),
    "nemotron": ((1, 16), (2, 8), (4, 4), (8, 2)),
}


def _dummy_inputs(cache, mask_id, batch_size: int, length: int, page: int, **fields):
    """The inputs a bucket's graph is captured with: ``batch_size`` rows of ``length`` mask tokens at positions 0 to
    ``length`` - 1, each row's KV on a reserved dummy page of its own (every entry of its page table; pages of ``page``
    tokens). Returns (ids, positions, dummy_pages, metadata); ``fields`` are the attention metadata's fields that a
    family sets itself (the split count, the FP8 kernel, the rows' causality)."""
    device = cache.device
    ids = torch.full((batch_size, length), mask_id, dtype=torch.long, device=device)
    positions = torch.arange(length, device=device).repeat(batch_size, 1)
    dummy_pages = torch.arange(cache.dummy_page_id, cache.dummy_page_id + batch_size,
                               device=device, dtype=torch.int32)
    table = dummy_pages[:, None].expand(-1, cache.pages_per_sequence).contiguous()
    slots = (dummy_pages.long()[:, None] * page + torch.arange(length, device=device)).flatten()
    metadata = PagedAttentionMetadata(
        phase="decode", batch_size=batch_size, max_input_len=length,
        block_length=length, page_size=page, q_lens_cpu=(length,) * batch_size,
        q_offsets_cpu=(0,) * batch_size,
        q_token_indices=torch.arange(batch_size * length, device=device),
        qo_indptr=torch.arange(batch_size + 1, device=device, dtype=torch.int32) * length,
        kv_lens=torch.full((batch_size,), length, device=device, dtype=torch.int32),
        page_table=table, slot_mapping=slots, max_q_len=length,
        max_kv_len=cache.max_length, **fields,
    )
    return ids, positions, dummy_pages, metadata


def split_kv_splits(rows: int, family: str = "llada") -> int:
    """FA4 SplitKV's split count for a decode bucket of ``rows`` LLaDA rows (64 query tokens each) whose KV is long
    (--fa4-split-kv-min-len): the best fixed counts for LLaDA2.x's attention on the
    RTX PRO 6000 at 16k-32k positions (timed in per-layer graph replays:
    1 row 1,397 -> 100 us with 16 splits, 4 rows 4.6x, 8 rows 2.4x with 8, 16 rows 1.27x with 4, 32 rows 1.2-1.4x with 2;
    one split above 32 rows). Explicit counts only: the split heuristic's scheduler metadata disagrees with the SM120
    kernel. With --fp8-attention-kernel fi8 the counts are FI8_SPLITS[family]; with auto, those of the kernel the
    table gives the rows' long keys (fi8.long_kv_kernel)."""
    mode = fp8_kernel_mode()
    if (long_kv_kernel(rows) if mode == "auto" else mode) == "fi8":
        for limit, splits in FI8_SPLITS[family]:
            if rows <= limit:
                return splits
        return 1
    if rows <= 4:
        return 16
    if rows <= 8:
        return 8
    if rows <= 16:
        return 4
    if rows <= 32:
        return 2
    return 1


def fill_replay_rows(entry, cache, input_ids, position_ids, seq_ids, size: int, page: int, mask_id: int) -> None:
    """A forward's rows into a captured decode graph's inputs, and the bucket's padding rows reset.

    Real rows get their tokens, positions, page-table rows, key lengths and KV slots (an absolute position over the
    page size gives the page even when a block straddles two pages). Padding rows read and write only their own dummy
    pages: rows that were real requests in an earlier replay must not alias a live request's pages."""
    actual, length = int(input_ids.shape[0]), int(input_ids.shape[1])
    metadata = entry.metadata
    entry.input_ids[:actual].copy_(input_ids)
    entry.position_ids[:actual].copy_(position_ids)
    metadata.page_table[:actual].copy_(cache.page_table.index_select(0, seq_ids))
    metadata.kv_lens[:actual].copy_(position_ids[:, -1] + 1)
    pages = metadata.page_table[:actual].gather(1, position_ids // page)
    metadata.slot_mapping.view(size, length)[:actual].copy_(pages.long() * page + position_ids % page)
    if actual < size:
        device = cache.device
        entry.input_ids[actual:].fill_(mask_id)
        entry.position_ids[actual:].copy_(torch.arange(length, device=device))
        metadata.page_table[actual:].copy_(entry.dummy_pages[actual:, None])
        metadata.kv_lens[actual:].fill_(length)
        metadata.slot_mapping.view(size, length)[actual:].copy_(
            entry.dummy_pages[actual:, None].long() * page + torch.arange(length, device=device))


def graph_stats(runner) -> dict:
    """The statistics every decode-graph runner reports (``decode_fallback_count``: forwards that ran eagerly
    because no graph could replay them)."""
    return {"decode_capture_count": len(runner.entries),
            "decode_split_capture_count": len(runner.split_entries),
            "decode_split_replay_count": runner.split_replay_count,
            "decode_replay_count": runner.replay_count,
            "decode_fallback_count": runner.fallback_count,
            "decode_padded_rows": runner.padded_rows,
            "capture_time_s": runner.capture_time_s,
            "capture_memory_bytes": getattr(runner, "capture_memory_bytes", 0)}


class FA4CudaGraphRunner:
    """Capture once per batch bucket and KV allocation; KV lengths stay dynamic.

    Outputs alias graph-owned buffers and must be consumed before another replay.
    Each padding row owns a distinct reserved page, outside the scheduler pool.
    Attention TP and standard MoE EP share the same ranks. Their collectives
    are captured with the model, including the sum of local routed experts.
    """

    def __init__(self, batch_sizes, split_kv_min_len: int = 0):
        self.batch_sizes = tuple(sorted(set(map(int, batch_sizes))))
        if not self.batch_sizes or self.batch_sizes[0] < 1:
            raise ValueError("FA4 decode graph needs positive batch buckets")
        self.entries = {}
        # --fa4-split-kv-min-len: a second graph per bucket of up to 32 rows whose attention splits the KV
        # (split_kv_splits), replayed when the caller says the plan's KV is long (replay(long_kv=True))
        self.split_kv_min_len = int(split_kv_min_len or 0)
        self.split_entries = {}
        self.split_replay_count = 0
        self.cache = None
        self.pool = torch.cuda.graph_pool_handle()
        self.shared_logits = None               # the fp32 logits of every bucket (_logits_view)
        self.capture_stream = None              # one side stream for every bucket's warm-up and capture
        self.capture_time_s = 0.0
        self.replay_count = 0
        self.padded_rows = 0

    def invalidate(self):
        if self.entries or self.split_entries:
            torch.cuda.synchronize(self.cache.device)
        self.entries.clear()
        self.split_entries.clear()
        self.cache = None
        self.shared_logits = None
        self.capture_stream = None
        self.pool = torch.cuda.graph_pool_handle()

    def _logits_view(self, batch_size, raw):
        """The first ``batch_size`` rows of one fp32 logits buffer that every bucket writes. A decoder whose step runs
        inside the graph (joint_threshold, levenshtein_joint) leaves the logits as a graph output for the block
        statistics; one tensor per bucket held rows x block x vocabulary floats for every bucket at once (1 and every
        even size to 128: 4,161 rows of 40 MB at LLaDA2.1/2.2's 157,184 entries: captures above
        32 rows ran out of memory). The buckets are captured largest first, so the buffer is made in the largest
        one's warm-up, outside any capture; the copy into it is the conversion to fp32 that _get_logits made."""
        buf = self.shared_logits
        if buf is None or buf.shape[0] < batch_size or buf.shape[1:] != raw.shape[1:] or buf.device != raw.device:
            if raw.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the shared logits buffer must be made before a graph is captured")
            buf = self.shared_logits = torch.empty((batch_size, *raw.shape[1:]), dtype=torch.float32,
                                                   device=raw.device)
        return buf[:batch_size]

    @torch.inference_mode()
    def capture(self, runner):
        cache = runner.past_key_values
        if self.cache is not cache:
            self.invalidate()
            self.cache = cache
        started = time.perf_counter()
        before = torch.cuda.memory_allocated(cache.device)
        for batch_size in reversed(self.batch_sizes):
            if batch_size not in self.entries:
                self.entries[batch_size] = self._capture_bucket(runner, batch_size)
        if self.split_kv_min_len > 0:
            for batch_size in reversed(self.batch_sizes):
                splits = split_kv_splits(batch_size)
                if splits > 1 and batch_size not in self.split_entries:
                    self.split_entries[batch_size] = self._capture_bucket(runner, batch_size, num_splits=splits)
        torch.cuda.synchronize(cache.device)
        self.capture_time_s += time.perf_counter() - started
        self.capture_memory_bytes = torch.cuda.memory_allocated(cache.device) - before

    def _capture_bucket(self, runner, batch_size, num_splits: int = 1):
        cache, length = self.cache, int(runner.block_length)
        if cache.num_dummy_pages < batch_size or cache.page_size != length:
            raise ValueError("FA4 graph requires one reserved block-sized page per bucket row")
        device = cache.device
        ids, positions, dummy_pages, metadata = _dummy_inputs(
            cache, runner.decoder.mask_id, batch_size, length, length, num_splits=int(num_splits),
            fp8_kernel=fp8_graph_kernel(batch_size, block=length, split=int(num_splits) > 1,
                                        has_split_graph=self.split_kv_min_len > 0 and split_kv_splits(batch_size) > 1),
        )
        batch = ForwardBatch(forward_mode=ForwardMode.DECODE,
                             paged_attention_metadata=metadata)
        kv = [cache.layer_paged_kv(i) for i in range(cache.num_layers)]
        prompt = torch.ones_like(ids, dtype=torch.bool)
        allow_edit = torch.zeros(batch_size, device=device, dtype=torch.bool)
        fused = bool(getattr(runner.decoder, "graph_fused_step", False))
        extra_inputs = (
            runner.decoder.graph_extra_buffers(batch_size, length, device)
            if fused and getattr(runner.decoder, "graph_extra_state", False)
            else {}
        )

        keep_dtype = bool(getattr(runner, "fused_decode_logits", False))
        tap = bool(getattr(runner, "mask_vector_layer", 0))    # the model keeps that layer's residual stream
        # --decode-head-masked: the graph ends at the hidden states; the vocabulary head runs after the replay,
        # for the masked positions only (a number of rows the graph cannot fix)
        no_head = bool(getattr(runner, "head_masked", False))
        if no_head and fused:
            raise ValueError("--decode-head-masked: this decoder's step runs on the logits inside the decode graph")

        # --decode-fused-vocab: the editing decoders' step reads the head's logits once inside the graph and returns the
        # block statistics itself, so the graph returns no logits (no live [rows x 64, V] output per bucket)
        fused_vocab = fused and bool(getattr(runner, "fused_vocab_step", False))
        # the fp32 logits that a step inside the graph leaves for the block statistics: one buffer for all buckets
        shared = (fused and not no_head and not keep_dtype and not fused_vocab
                  and "keep_dtype" in inspect.signature(runner.model._get_logits).parameters)

        def forward():
            hidden, _ = runner.model.model(ids, positions, kv, use_cache=False,
                                           attention_mask=None, forward_batch=batch)
            vector = mask_vectors(runner.model.model.tap, ids, runner.decoder.mask_id) if tap else None
            if no_head:
                return hidden, None, vector
            if fused_vocab:
                logits = runner.model._get_logits(hidden, keep_dtype=True)
                step = runner.decoder.graph_step(logits, ids, prompt, allow_edit, **extra_inputs)
                return None, step, vector
            if shared:
                raw = runner.model._get_logits(hidden, keep_dtype=True)
                logits = self._logits_view(batch_size, raw)
                logits.copy_(raw)
            else:
                logits = runner.model._get_logits(hidden, keep_dtype=True) if keep_dtype else runner.model._get_logits(hidden)
            step = runner.decoder.graph_step(
                logits, ids, prompt, allow_edit, **extra_inputs
            ) if fused else None
            return logits, step, vector

        # One stream for every bucket: the caching allocator reuses a freed block only on the stream that freed it, so
        # a new stream per bucket kept every bucket's temporaries in the shared pool (the head's logits and the joint
        # decoders' fp32 softmax: about 7.7 GB at 128 rows on LLaDA2.1/2.2; the pool grew until the GPU was full at
        # every KV budget tried). SGLang and vLLM capture every batch size on one stream.
        if self.capture_stream is None:                 # reset by invalidate()
            self.capture_stream = torch.cuda.Stream(device=device)
        stream = self.capture_stream
        stream.wait_stream(torch.cuda.current_stream(device))
        with model_capture_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        # All ranks must finish eager collective warmup before any rank starts
        # recording NCCL operations into its graph.
        runner.tp_group.barrier()
        graph = torch.cuda.CUDAGraph()
        with model_capture_mode(), torch.cuda.graph(graph, pool=self.pool, stream=stream):
            logits, step, vector = forward()
        torch.cuda.synchronize(device)
        return SimpleNamespace(graph=graph, input_ids=ids, position_ids=positions,
                               metadata=metadata, dummy_pages=dummy_pages,
                               prompt_positions=prompt, allow_edit=allow_edit,
                               logits=None if no_head else logits, hidden=logits if no_head else None,
                               step=step, extra_inputs=extra_inputs, mask_vector=vector)

    @torch.inference_mode()
    def replay(self, runner, input_ids, position_ids, seq_ids, prompt_positions=None,
               allow_edit=None, extra_inputs=None, long_kv=False):
        if self.cache is not runner.past_key_values:
            raise RuntimeError("FA4 graph KV allocation changed; recapture before replay")
        actual = input_ids.shape[0]
        index = bisect.bisect_left(self.batch_sizes, actual)
        if actual < 1 or index == len(self.batch_sizes):
            raise ValueError(f"No FA4 decode graph bucket for batch {actual}")
        size = self.batch_sizes[index]
        entry = self.split_entries.get(size) if long_kv else None
        if entry is not None:
            self.split_replay_count += 1
        else:
            entry = self.entries[size]
        length = runner.block_length
        if input_ids.shape != (actual, length) or position_ids.shape != input_ids.shape:
            raise ValueError("FA4 graph expects one full decode block per row")
        if entry.step is not None and (prompt_positions is None or allow_edit is None):
            raise ValueError("Joint decode graph requires prompt protection and editing budget")
        buffers = entry.extra_inputs
        if buffers:
            if extra_inputs is None or buffers.keys() != extra_inputs.keys():
                raise ValueError("FA4 decode graph requires complete decoder row state")
            padding = runner.decoder.graph_extra_padding()
            for name, buffer in buffers.items():
                buffer[:actual].copy_(extra_inputs[name])
                buffer[actual:].fill_(padding.get(name, 0))
        # pages of a block's length (the graphs require page == block); the full-width table is stable even as live
        # rows grow or recycle pages
        fill_replay_rows(entry, self.cache, input_ids, position_ids, seq_ids, size, length, runner.decoder.mask_id)
        if entry.step is not None:
            entry.prompt_positions[:actual].copy_(prompt_positions)
            entry.allow_edit[:actual].copy_(allow_edit)
        if actual < size:
            entry.prompt_positions[actual:].fill_(True)
            entry.allow_edit[actual:].fill_(False)
        entry.graph.replay()
        self.replay_count += 1
        self.padded_rows += size - actual
        step = None
        if entry.step is not None:
            step = tuple(t[:actual] for t in entry.step[:4])
            if len(entry.step) == 5:
                step += ({name: value[:actual] for name, value in entry.step[4].items()},)
        vector = getattr(entry, "mask_vector", None)        # captured only with runner.mask_vector_layer
        hidden = getattr(entry, "hidden", None)             # in the place of the logits with runner.head_masked
        return SimpleNamespace(logits=None if entry.logits is None else entry.logits[:actual], step=step,
                               hidden=None if hidden is None else hidden[:actual],
                               mask_vector=None if vector is None else vector[:actual])

    # a forward with no bucket raises (replay) instead of running eagerly
    fallback_count = 0

    def stats(self):
        return graph_stats(self)


# Decode CUDA graphs for Nemotron-Labs-Diffusion's two block phases.
#
# A Nemotron block alternates between a bidirectional denoising forward and a
# causal commit forward. The CuTe kernel specialises on ``causal``, so the flag is
# baked into whatever graph records it: one capture cannot serve both. This runner
# therefore captures **two variants per batch bucket** over the same token shape,
# ``batch x block_length``, which adds graph variants without adding a shape
# class.
#
# The two differ in more than the flag:
#
# * the denoise graph returns logits, which the threshold decoder consumes
#   outside the graph;
# * the commit graph additionally returns the argmax of its final-position
#   logits, which is the next block's seed, and never runs the decoder tail.
#
# Padding rows reuse the existing reserved-dummy-page convention, so a bucket may
# be replayed with fewer live rows than it was captured for -- which happens
# constantly here, because rows finish denoising at different steps and only some
# are ready to commit on any given iteration.
#
# Both paged backends are supported. FA4 reads the page table out of the metadata
# tensors at run time, so a replay only has to refresh those tensors. FlashInfer
# splits planning from running, and its plan is host work: a
# ``FlashInferTokenPagedGraphState`` is therefore planned once, with split-KV
# disabled so the schedule does not depend on the KV lengths, and each replay only
# rewrites that state's CSR buffers with device ops before replaying.
#
# Self-speculation reuses these two forward shapes for draft and verify. Its
# capture context selects draft-adapter versus base weights; variable acceptance
# and rollback remain outside the graph and refresh positions on the next replay.
#
# I-DLM's ISD step is one causal forward of ``2N - 1`` tokens, narrower than a
# page. A runner whose forward width is not its block length says so with
# ``graph_input_length``, and captures only the variants it replays; slots are
# always addressed by the cache's page size.

NEMOTRON_DENOISE = False
NEMOTRON_COMMIT = True
# Rows that commit and rows that denoise in one forward, each with its own causality (``row_causal``): Nemotron's
# plans of a fixed number of forwards. FA4 only.
NEMOTRON_MIXED = "mixed"


class NemotronCudaGraphRunner:
    """Capture denoise and commit graphs per batch bucket, on FA4 or FlashInfer."""

    def __init__(self, batch_sizes, backend: str = "fa4",
                 variants=(NEMOTRON_DENOISE, NEMOTRON_COMMIT), split_kv_min_len: int = 0):
        self.batch_sizes = tuple(sorted(set(map(int, batch_sizes))))
        if not self.batch_sizes or self.batch_sizes[0] < 1:
            raise ValueError("Nemotron decode graphs need positive batch buckets")
        if backend not in {"fa4", "flashinfer"}:
            raise ValueError(
                f"Nemotron decode graphs support 'fa4' or 'flashinfer', got {backend!r}"
            )
        self.backend = backend
        self.variants = tuple(
            causal if causal == NEMOTRON_MIXED else bool(causal) for causal in variants
        )
        if not self.variants:
            raise ValueError("Nemotron decode graphs need at least one variant")
        if NEMOTRON_MIXED in self.variants and backend != "fa4":
            raise ValueError("mixed causal / bidirectional Nemotron graphs need FA4")
        # Keyed by (batch_size, causal).
        self.entries: dict[tuple[int, bool], SimpleNamespace] = {}
        # --fa4-split-kv-min-len (as FA4CudaGraphRunner for LLaDA): a second graph per variant and bucket of up
        # to 32 rows whose attention splits each row's KV, replayed when the caller says the rows' KV is long
        # (replay(long_kv=True)). FA4 only. The counts are split_kv_splits(rows): a benchmark
        # timed Nemotron-14B's shape (32 / 8 heads, 32 queries a row, FP8,
        # page 64; servers run pages of 32, which it did not time) at 1, 4, 16 and 32 rows and 1K-32K positions, and
        # the table's count was within 8% of the best at 4K-32K (1.00-1.08).
        if split_kv_min_len and backend != "fa4":
            raise ValueError("Nemotron's SplitKV graphs need FA4")
        self.split_kv_min_len = int(split_kv_min_len or 0)
        self.split_entries: dict[tuple[int, bool], SimpleNamespace] = {}
        self.split_replay_count = 0
        self.cache = None
        # Created on first capture: allocating a graph pool needs a CUDA
        # context, and this object is constructed during argument validation,
        # which also happens where there is no GPU.
        self.pool = None
        self.capture_time_s = 0.0
        self.capture_memory_bytes = 0
        self.replay_count = 0
        self.padded_rows = 0
        self.fallback_count = 0
        # One logits buffer per variant, as many rows as the largest bucket, that every bucket's graph writes into
        # (``_shared_logits``), and the variants whose first capture has warmed the kernels and the allocator
        self.logits_out: dict = {}
        self.warmed: set = set()
        # --decode-head-masked: the graphs end at the hidden states, one shared buffer per variant (``_shared_hidden``)
        self.hidden_out: dict = {}

    def invalidate(self) -> None:
        if self.entries or self.split_entries:
            torch.cuda.synchronize(self.cache.device)
        self.entries.clear()
        self.split_entries.clear()
        self.logits_out.clear()
        self.warmed.clear()
        self.hidden_out.clear()
        self.cache = None
        self.pool = torch.cuda.graph_pool_handle() if self.pool is not None else None

    @torch.inference_mode()
    def capture(self, runner) -> None:
        cache = runner.past_key_values
        if self.cache is not cache:
            self.invalidate()
            self.cache = cache
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        started = time.perf_counter()
        before = torch.cuda.memory_allocated(cache.device)
        for batch_size in reversed(self.batch_sizes):
            for causal in self.variants:
                key = (batch_size, causal)
                if key not in self.entries:
                    with self._capture_context(runner, causal):
                        self.entries[key] = self._capture(runner, batch_size, causal)
        if self.split_kv_min_len > 0:
            for batch_size in reversed(self.batch_sizes):
                splits = split_kv_splits(batch_size, "nemotron")
                for causal in self.variants:
                    key = (batch_size, causal)
                    if splits > 1 and key not in self.split_entries:
                        with self._capture_context(runner, causal):
                            self.split_entries[key] = self._capture(runner, batch_size, causal, num_splits=splits)
        torch.cuda.synchronize(cache.device)
        self.capture_time_s += time.perf_counter() - started
        self.capture_memory_bytes = torch.cuda.memory_allocated(cache.device) - before

    @staticmethod
    def _capture_context(runner, causal):
        """The runner's ``graph_capture_context`` for a variant's captures (none for a mixed graph, or when the runner
        has none). Self-speculation drafts with fused LoRA weights and verifies with base weights; a CUDA graph
        retains addresses, so the weights are selected during capture, not just replay."""
        context = getattr(runner, "graph_capture_context", None)
        if causal == NEMOTRON_MIXED:
            context = None
        return context(causal=causal) if context else nullcontext()

    @staticmethod
    def input_length(runner) -> int:
        """Tokens per row in one captured forward."""
        return int(getattr(runner, "graph_input_length", None) or runner.block_length)

    def _shared_hidden(self, causal, hidden):
        """The variant's final hidden states [largest bucket, block, hidden size] (--decode-head-masked), allocated at
        the first warm-up forward; every bucket's graph writes its rows there, as with ``_shared_logits``."""
        buffer = self.hidden_out.get(causal)
        if buffer is None:
            buffer = self.hidden_out[causal] = hidden.new_empty((self.batch_sizes[-1], *hidden.shape[1:]))
        return buffer

    def _shared_logits(self, runner, causal, length: int):
        """The variant's logits buffer [largest bucket, block, lm_head rows], which every bucket's graph writes its rows
        into, or None for a graph that keeps its own. A graph's logits used to be its own (rows x block x vocab: 8.4 MB
        a row for Nemotron's 131k vocabulary, 7.7 GB over the 33 graphs of buckets every 8 rows), which kept the buckets
        coarse and padded a forward to the next bucket (3.5% of Nemotron's decode time on the short workload). A forward's logits are read before
        the next forward replays, so the buckets of one variant can share; the variants keep their own (self-speculation
        reads a draft's logits after its verify, and keeps its own buffers: its graphs have a capture context)."""
        model = runner.model
        if getattr(runner, "graph_capture_context", None) is not None:
            return None
        if "out" not in inspect.signature(model._get_logits).parameters:
            return None
        from fluxserve.backend.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() > 1:
            return None
        buffer = self.logits_out.get(causal)
        if buffer is None:
            weight = model.lm_head.weight
            buffer = self.logits_out[causal] = torch.empty(
                (self.batch_sizes[-1], length, weight.shape[0]), dtype=weight.dtype, device=weight.device)
        return buffer

    def _capture(self, runner, batch_size: int, causal: bool, num_splits: int = 1):
        cache = self.cache
        length = self.input_length(runner)
        page = int(cache.page_size)
        if cache.num_dummy_pages < batch_size or length > page:
            raise ValueError(
                "Nemotron decode graphs need one reserved page per bucket row "
                f"and a forward no wider than a page; got width {length}, "
                f"page_size {page}"
            )
        device = cache.device
        ids, positions, dummy_pages, metadata = _dummy_inputs(
            cache, runner.decoder.mask_id, batch_size, length, page,
            causal=causal is NEMOTRON_COMMIT,
            backend=self.backend,
            num_splits=int(num_splits),
            row_causal=(
                torch.zeros(batch_size, dtype=torch.bool, device=device)
                if causal == NEMOTRON_MIXED else None
            ),
            fp8_kernel=fp8_graph_kernel(
                batch_size, block=length, split=int(num_splits) > 1, mixed=causal == NEMOTRON_MIXED,
                has_split_graph=self.split_kv_min_len > 0 and split_kv_splits(batch_size, "nemotron") > 1),
        )
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE, paged_attention_metadata=metadata
        )
        kv = [cache.layer_paged_kv(i) for i in range(cache.num_layers)]
        # The request policy's mask vector: with the runner's
        # mask_vector_layer the model keeps that layer's residual stream, and a denoising (or mixed) graph also
        # returns its mean over each row's masked positions, as FA4CudaGraphRunner does for LLaDA.
        tap = bool(getattr(runner, "mask_vector_layer", 0)) and causal is not NEMOTRON_COMMIT
        # --decode-head-masked: no head in the graph; the plan's step applies it where it reads it (self-speculation's
        # graphs keep theirs)
        no_head = bool(getattr(runner, "head_masked", False)) and getattr(runner, "graph_capture_context", None) is None
        shared = None if no_head else self._shared_logits(runner, causal, length)

        def forward():
            # The paged kernel writes keys and values through `slot_mapping`,
            # so nothing is needed from a returned cache.
            hidden, _ = runner.model.model(
                ids, positions, kv, use_cache=False,
                attention_mask=None, forward_batch=batch,
            )
            vector = mask_vectors(runner.model.model.tap, ids, runner.decoder.mask_id) if tap else None
            if no_head:
                states = self._shared_hidden(causal, hidden)[:batch_size]
                states.copy_(hidden)
                return None, None, vector, states
            if shared is not None:
                logits = runner.model._get_logits(hidden, out=shared[:batch_size])
            else:
                logits = runner.model._get_logits(hidden)
            seed = logits[:, -1].argmax(dim=-1) if causal else None
            return logits, seed, vector, None

        state = None
        if self.backend == "flashinfer":
            from fluxserve.backend.layers.attention.nemotron_flashinfer import (
                FlashInferTokenPagedGraphState,
            )

            state = FlashInferTokenPagedGraphState(
                device,
                batch_size=batch_size,
                pages_per_sequence=cache.pages_per_sequence,
            )
            # Plan the warmup at the widest KV this bucket can ever see, so the
            # recorded schedule is the largest one a replay can ask for.
            metadata.kv_lens.fill_(int(cache.max_length))

        # Three warm-up forwards before a variant's first capture (the largest bucket); one before each later bucket,
        # whose kernels and allocator are warm then (buckets of every row count: 64 captures a variant)
        warmups = 1 if (causal, num_splits) in self.warmed else 3
        self.warmed.add((causal, num_splits))
        with self._attention_state(device, state):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with model_capture_mode(), torch.cuda.stream(stream):
                for _ in range(warmups):
                    forward()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            if state is not None:
                # The single plan is now in place; from here a replay only
                # rewrites the buffers it reads.
                state.freeze()
            # Every rank finishes eager collective warmup before any rank records
            # NCCL operations into a graph.
            runner.tp_group.barrier()
            graph = torch.cuda.CUDAGraph()
            with model_capture_mode(), torch.cuda.graph(
                graph, pool=self.pool, stream=stream
            ):
                logits, seed, vector, states = forward()
            torch.cuda.synchronize(device)

        if state is not None:
            metadata.kv_lens.fill_(length)
        return SimpleNamespace(
            graph=graph, input_ids=ids, position_ids=positions, metadata=metadata,
            dummy_pages=dummy_pages, logits=logits, seed=seed, causal=causal,
            state=state, mask_vector=vector, hidden=states,
        )

    @staticmethod
    def _attention_state(device, state):
        """Serve one forward from ``state``, or leave the eager path alone."""
        if state is None:
            from contextlib import nullcontext

            return nullcontext()
        from fluxserve.backend.layers.attention.nemotron_flashinfer import (
            override_token_paged_state,
        )

        return override_token_paged_state(device, state)

    def bucket_for(self, batch_size: int) -> int:
        index = bisect.bisect_left(self.batch_sizes, batch_size)
        if batch_size < 1 or index == len(self.batch_sizes):
            raise ValueError(
                f"no Nemotron decode graph bucket for batch {batch_size}; "
                f"buckets are {self.batch_sizes}"
            )
        return self.batch_sizes[index]

    def can_replay(self, runner, *, batch_size: int, length: int,
                   causal: bool) -> bool:
        return self.miss(runner, batch_size=batch_size, length=length, causal=causal) is None

    def miss(self, runner, *, batch_size: int, length: int, causal) -> str | None:
        """Why a forward of ``batch_size`` rows cannot replay a graph (it then runs eagerly), or None."""
        if not self.entries:
            return "no graph captured"
        if self.cache is not runner.past_key_values:
            return "the KV cache was allocated again after the capture"
        if length != self.input_length(runner) or batch_size < 1:
            return f"{batch_size} rows of {length} positions"
        if batch_size > self.batch_sizes[-1]:
            return f"{batch_size} rows, above the largest bucket {self.batch_sizes[-1]}"
        if (self.bucket_for(batch_size), causal) not in self.entries:
            return f"no {causal!r} graph for {self.bucket_for(batch_size)} rows"
        return None

    @torch.inference_mode()
    def replay(self, runner, *, input_ids, position_ids, seq_ids, causal, row_causal=None, long_kv=False):
        if self.cache is not runner.past_key_values:
            raise RuntimeError(
                "Nemotron graph KV allocation changed; recapture before replay"
            )
        actual = int(input_ids.shape[0])
        size = self.bucket_for(actual)
        entry = self.split_entries.get((size, causal)) if long_kv else None
        if entry is None:
            entry = self.entries[(size, causal)]
        else:
            self.split_replay_count += 1
        length = self.input_length(runner)
        page = int(self.cache.page_size)
        if input_ids.shape != (actual, length) or position_ids.shape != input_ids.shape:
            raise ValueError("Nemotron graphs expect one full block per row")

        metadata = entry.metadata
        if metadata.row_causal is not None:
            if row_causal is None:
                raise ValueError("a mixed Nemotron graph needs the rows' causal flags")
            metadata.row_causal[:actual].copy_(torch.as_tensor(row_causal, dtype=torch.bool))
            metadata.row_causal[actual:].fill_(False)
        # a Nemotron block straddles two pages whenever the prompt length is not a multiple of the block length
        fill_replay_rows(entry, self.cache, input_ids, position_ids, seq_ids, size, page, runner.decoder.mask_id)
        if entry.state is not None:
            # The plan stands; only the page lists this step attends change.
            entry.state.refresh(metadata)
        entry.graph.replay()
        self.replay_count += 1
        self.padded_rows += size - actual
        vector = getattr(entry, "mask_vector", None)
        states = getattr(entry, "hidden", None)
        return SimpleNamespace(
            logits=None if entry.logits is None else entry.logits[:actual],
            hidden=None if states is None else states[:actual],
            seed=None if entry.seed is None else entry.seed[:actual],
            mask_vector=None if vector is None else vector[:actual],
        )

    def stats(self) -> dict:
        stats = graph_stats(self)
        stats.update(denoise_capture_count=sum(1 for _, causal in self.entries if causal is NEMOTRON_DENOISE),
                     commit_capture_count=sum(1 for _, causal in self.entries if causal is NEMOTRON_COMMIT),
                     mixed_capture_count=sum(1 for _, causal in self.entries if causal == NEMOTRON_MIXED))
        return stats


__all__ = ["FA4CudaGraphRunner", "NemotronCudaGraphRunner", "NEMOTRON_MIXED"]
