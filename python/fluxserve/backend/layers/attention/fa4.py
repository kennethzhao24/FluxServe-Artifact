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
    FA4 attention.
"""

from __future__ import annotations

import inspect
import logging
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Optional

import torch

from fluxserve.backend.execution.forward_batch_info import ForwardBatch
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4_sm100 import fa4_sm100_rows, sm100_forward_on
from fluxserve.backend.layers.attention.fi8 import fi8_attend, fi8_enabled, fp8_kernel_for, long_kv_kernel
from fluxserve.backend.layers.attention.metadata import PagedAttentionMetadata

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_fa4_varlen_func() -> Callable:
    """Load the standalone upstream FA4 kernel, never a serving framework shim."""

    try:
        from flash_attn.cute import flash_attn_varlen_func
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "attention_backend='fa4' requires the standalone flash-attn-4 "
            "package. Install the pinned FluxServe environment."
        ) from exc
    # The engines run flux-kernel's vendored FA4 (flux-kernel/python/flash_attn/cute, next to flux_kernel); an
    # image's flash-attn-4 earlier on the path would take its place without an error
    import flux_kernel

    vendored = Path(flux_kernel.__file__).resolve().parent.parent / "flash_attn" / "cute"
    loaded = Path(inspect.getfile(flash_attn_varlen_func)).resolve().parent
    if loaded != vendored:
        logger.warning("flash_attn.cute comes from %s, not flux-kernel's vendored copy %s", loaded, vendored)
    return flash_attn_varlen_func


def fa4_package_version() -> str | None:
    try:
        return version("flash-attn-4")
    except PackageNotFoundError:
        return None


def fa4_supports_sm120_paged_kv() -> bool:
    """True if the loaded FA4 takes a page table on sm_120: its SM80/SM120 forward has the paged K/V
    loads of flash-attention PR #2348 (docker/patches/fa4-sm120-paged-kv.patch)."""
    load_fa4_varlen_func()
    from flash_attn.cute.flash_fwd import FlashAttentionForwardBase

    return hasattr(FlashAttentionForwardBase, "paged_load_K")


def _split_kwargs(metadata) -> dict:
    """``num_splits`` for FA4 when the metadata asks for SplitKV (--fa4-split-kv-min-len); otherwise nothing, so a call
    without splits is the call it was. Only explicit counts are passed: the split heuristic's scheduler metadata
    disagreed with the SM120 kernel in our BF16 build; PR #2980's FP8 tree skips it for explicit counts."""
    splits = int(getattr(metadata, "num_splits", 1) or 1)
    return {"num_splits": splits} if splits > 1 else {}


def fa4_supports_fp8() -> bool:
    """True if the loaded FA4 runs E4M3 attention with FP8 paged KV on sm_120 (flash-attention PR #2980, vendored in
    flux-kernel/python/flash_attn)."""
    load_fa4_varlen_func()
    from flash_attn.cute.flash_fwd_sm120 import FlashAttentionForwardSm120

    return bool(getattr(FlashAttentionForwardSm120, "supports_fp8", False))


from flux_kernel.attention.e4m3 import FP8_MAX, to_e4m3, to_e4m3_fused  # noqa: E402,F401  (moved to flux-kernel)


def fa4_supports_fp8_paged_kv() -> bool:
    """True if the loaded FA4 reads E4M3 paged KV on sm_120: flash-attention PR #2980's tree (vendored in
    flux-kernel/python/flash_attn), whose SM120 class sets ``supports_fp8`` and ``supports_paged_kv`` and loads
    pages with ``paged_load_KV``. ``fa4_supports_sm120_paged_kv`` looks for PR #2348's ``paged_load_K`` (the BF16 paged
    overlay) and is False on PR #2980's tree, which kept ``--gemma-sliding-attention fa4`` servers from starting."""
    load_fa4_varlen_func()
    from flash_attn.cute.flash_fwd_sm120 import FlashAttentionForwardSm120

    return bool(getattr(FlashAttentionForwardSm120, "supports_fp8", False)
                and getattr(FlashAttentionForwardSm120, "supports_paged_kv", False))


def fa4_window(window_left: Optional[int], causal: bool) -> dict:
    """FA4's window arguments for a sliding window of ``window_left`` keys before each query (None: no window):
    (left, left) for a non-causal row, |q - k| <= left; (left, None) for a causal one, the right side being the
    causal diagonal. An unbounded side is None, not -1 (flash-attention #3084 reads (-1, 0) as local). Nothing
    without a window, so such a call stays the call it was."""
    if window_left is None:
        return {}
    return {"window_size": (int(window_left), None if causal else int(window_left))}


def fa4_mixed_causal(kernel, packed_q, kernel_k, kernel_v, *, qo_indptr, kv_lens, row_causal, max_q_len, max_kv_len,
                     page_table, softmax_scale, window_left: Optional[int] = None, extra: Optional[dict] = None):
    """Tasks with their own causality (``row_causal``) in one forward: one FA4 call per flag over the same packed
    tasks, each with the other tasks' query and key lengths set to 0 (``seqused_q``, ``seqused_k``), so that a task
    is computed by exactly one call, with the arithmetic of a call of its own, and the skipped ones cost no key loop;
    then each token takes the output of its task's call. Shapes stay those of one call, so decode graphs can capture
    it. ``window_left``: a sliding window (Diffusion-Gemma), the same for
    both calls."""
    causal_rows = row_causal.to(device=packed_q.device, dtype=torch.bool)
    q_lens = (qo_indptr[1:] - qo_indptr[:-1]).to(torch.int32)
    kv_lens = kv_lens.to(torch.int32)
    zero = torch.zeros_like(q_lens)
    outputs = []
    for causal, take in ((False, ~causal_rows), (True, causal_rows)):
        result = kernel(
            packed_q,
            kernel_k,
            kernel_v,
            cu_seqlens_q=qo_indptr,
            cu_seqlens_k=None,
            seqused_q=torch.where(take, q_lens, zero),
            seqused_k=torch.where(take, kv_lens, zero),
            max_seqlen_q=max_q_len,
            max_seqlen_k=max_kv_len,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            return_lse=False,
            **fa4_window(window_left, causal),
            **(extra or {}),
        )
        outputs.append(result[0] if isinstance(result, tuple) else result)
    token_causal = torch.repeat_interleave(
        causal_rows, q_lens.long(), output_size=packed_q.shape[0]
    )
    return torch.where(token_causal[:, None, None], outputs[1], outputs[0])


def _is_sm120(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 12


def _capturing(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


def _forward_record(metadata) -> dict:
    """A forward's record shared by its layers (the replayed calls, the two calls' lengths), kept on its metadata
    (a frozen dataclass: set through object's own __setattr__). A decode graph's metadata is static and serves its
    warm-up forwards before the capture: the capture takes a record of its own, so that its first layer's call, and
    the lengths that call makes from the rows, go into the graph (every replay makes them from its rows) instead of
    the warm-up's. The warm-up's record stays, as does the capture's: the graph reads the tensors it holds."""
    records = metadata.__dict__.get("_fa4_sm100")
    if records is None:
        records = {}
        object.__setattr__(metadata, "_fa4_sm100", records)
    capturing = _capturing(metadata.qo_indptr)
    record = records.get(capturing)
    if record is None:
        record = records[capturing] = {"calls": {}}
    return record


def _mixed_lens(metadata):
    """Rows of both causalities in one forward: each call's (seqused_q, seqused_k), a row's lengths in its own call and
    0 in the other's, made on the device from the metadata (inside a decode graph's capture too, so that every replay
    makes them from its rows)."""
    q_lens = (metadata.qo_indptr[1:] - metadata.qo_indptr[:-1]).to(torch.int32)
    kv_lens = metadata.kv_lens.to(torch.int32)
    causal = metadata.row_causal.to(device=q_lens.device, dtype=torch.bool)
    zero = torch.zeros_like(q_lens)
    return ((torch.where(causal, zero, q_lens), torch.where(causal, zero, kv_lens)),
            (torch.where(causal, q_lens, zero), torch.where(causal, kv_lens, zero)))


def validate_fa4_runtime(device: str | torch.device) -> None:
    load_fa4_varlen_func()
    device_text = str(device)
    resolved = torch.device(
        f"cuda:{device_text}" if device_text.isdigit() else device_text
    )
    if resolved.type != "cuda":
        raise RuntimeError("FA4 requires an NVIDIA CUDA device")
    device_index = resolved.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device_index)
    if major not in (9, 10, 11, 12):
        raise RuntimeError(
            "FA4 paged KV requires a supported Hopper or Blackwell GPU; got "
            f"compute capability {major}.{minor}"
        )


def fused_qkv_metadata(forward_batch, past_key_values, rotary_emb, rotary_dim: int):
    """The FA4 paged metadata of a forward whose attention ``--fused-ops qkv`` can serve, or None: FA4 paged
    metadata, a (K, V) cache pair, and neox RoPE with a float32 cos / sin table of ``rotary_dim`` columns. A model
    adds what its kernel needs beyond this (LLaDA2: no per-row causality, power-of-two head parts, Q/K norms;
    Nemotron: a head of 64, 128 or 256 and a query scale of 1)."""
    metadata = getattr(forward_batch, "paged_attention_metadata", None) if forward_batch is not None else None
    cache = getattr(rotary_emb, "cos_sin_cache", None)
    ok = (isinstance(metadata, PagedAttentionMetadata) and metadata.backend == "fa4"
          and isinstance(past_key_values, (tuple, list)) and len(past_key_values) == 2
          and getattr(rotary_emb, "is_neox_style", False) and cache is not None
          and cache.dtype == torch.float32 and cache.shape[-1] == rotary_dim)
    return metadata if ok else None


class FA4PagedAttention:
    """Standalone FlashAttention-4 adapter for LLaDA block attention."""

    # --fa4-sm120-paged-kv: on sm_120 the kernel reads the KV pages itself (the runner sets this).
    sm120_page_table = False

    def __init__(
        self,
        config: AttentionForwardConfig,
        kernel: Optional[Callable] = None,
    ):
        self.config = config
        self._kernel = kernel

    def can_run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        past_key_values,
        attention_mask: Optional[torch.Tensor],
        forward_batch: Optional[ForwardBatch],
    ) -> bool:
        metadata = (
            getattr(forward_batch, "paged_attention_metadata", None)
            if forward_batch is not None
            else None
        )
        return bool(
            isinstance(metadata, PagedAttentionMetadata)
            and metadata.backend == "fa4"
            and attention_mask is None
            and isinstance(past_key_values, (tuple, list))
            and len(past_key_values) == 2
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.dtype == k.dtype == v.dtype
            and q.shape[-1] == k.shape[-1] == v.shape[-1]
            and q.shape[-1] % 8 == 0
            and (self._kernel is not None or q.is_cuda)
        )

    @torch.compiler.disable(recursive=False)
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        past_key_values,
        metadata: PagedAttentionMetadata,
    ) -> torch.Tensor:
        self._validate_shapes(q, k, v, past_key_values, metadata)
        k_cache, v_cache = past_key_values
        q_tokens = (
            q.transpose(1, 2)
            .contiguous()
            .view(
                metadata.batch_size * metadata.max_input_len,
                self.config.num_heads,
                self.config.head_dim,
            )
        )
        k_tokens = (
            k.transpose(1, 2)
            .contiguous()
            .view(
                metadata.batch_size * metadata.max_input_len,
                self.config.num_kv_heads,
                self.config.head_dim,
            )
        )
        v_tokens = v.transpose(1, 2).contiguous().view_as(k_tokens)

        if metadata.is_identity_mapping:
            packed_q, packed_k, packed_v = q_tokens, k_tokens, v_tokens
        else:
            packed_q = q_tokens.index_select(0, metadata.q_token_indices)
            packed_k = k_tokens.index_select(0, metadata.q_token_indices)
            packed_v = v_tokens.index_select(0, metadata.q_token_indices)
        # Contiguous NHD pages can be addressed directly with flat token slots.
        # Avoid two per-layer division/remainder kernels and 2-D scatter indices.
        if k_cache.dtype == torch.float8_e4m3fn:
            # --kv-cache-dtype fp8_e4m3: K and V stored in E4M3 with scale 1, the query cast
            # the same way, and FA4's E4M3 kernel (PR #2980) returns BF16. The cache is written through byte views.
            # (to_e4m3_fused: to_e4m3's bits in one kernel a tensor, where its clamp and cast are two)
            heads = (-1, self.config.num_kv_heads, self.config.head_dim)
            k_cache.view(torch.uint8).view(heads).index_copy_(
                0, metadata.slot_mapping, to_e4m3_fused(packed_k).view(torch.uint8)
            )
            v_cache.view(torch.uint8).view(heads).index_copy_(
                0, metadata.slot_mapping, to_e4m3_fused(packed_v).view(torch.uint8)
            )
            packed_q = to_e4m3_fused(packed_q)
        else:
            k_cache.view(-1, self.config.num_kv_heads, self.config.head_dim).index_copy_(
                0, metadata.slot_mapping, packed_k
            )
            v_cache.view(-1, self.config.num_kv_heads, self.config.head_dim).index_copy_(
                0, metadata.slot_mapping, packed_v
            )

        return self.forward_packed(packed_q, past_key_values, metadata)

    def forward_packed(self, packed_q: torch.Tensor, past_key_values, metadata: PagedAttentionMetadata) -> torch.Tensor:
        """The attention of the packed queries over the cache, whose slots already hold the forward's keys and values
        (``forward`` after its cache write; ``--fused-ops qkv`` writes them with the queries). Returns the
        padded output as ``forward`` does: [batch, heads, max_input_len, head_dim]."""
        k_cache, v_cache = past_key_values
        kernel = self._kernel or load_fa4_varlen_func()
        # FA4's SM120 kernel supports dense variable-length KV, but rejects
        # page_table. Gather the visible pages on device and pass their actual
        # lengths through seqused_k. This also works during CUDA graph replay:
        # the page table and lengths change in place while tensor shapes stay
        # fixed for the captured bucket. The gather copies the page table's full
        # width, max_model_len tokens per row; with sm120_page_table, FA4 with
        # PR #2348's paged KV reads the pages itself.
        gather_pages = _is_sm120(packed_q.device) and not self.sm120_page_table
        if gather_pages and k_cache.dtype == torch.float8_e4m3fn:
            raise RuntimeError("an FP8 KV cache needs FA4 to read the pages itself (the vendored FA4 of flash-attention PR #2980 "
                               "reads E4M3 pages)")
        if gather_pages:
            page_slots = (
                metadata.page_table.clamp_min(0).to(torch.long)[:, :, None]
                * metadata.page_size
                + torch.arange(metadata.page_size, device=packed_q.device)[None, None, :]
            ).reshape(metadata.num_tasks, -1)
            flat_slots = page_slots.reshape(-1)
            dense_shape = (
                metadata.num_tasks,
                page_slots.shape[1],
                self.config.num_kv_heads,
                self.config.head_dim,
            )
            flat_shape = (-1, self.config.num_kv_heads, self.config.head_dim)
            kernel_k = (
                k_cache.view(flat_shape).index_select(0, flat_slots).view(dense_shape)
            )
            kernel_v = (
                v_cache.view(flat_shape).index_select(0, flat_slots).view(dense_shape)
            )
        else:
            kernel_k, kernel_v = k_cache, v_cache

        row_causal = getattr(metadata, "row_causal", None)
        splits = int(getattr(metadata, "num_splits", 1) or 1)
        if self._kernel is None and not gather_pages and sm100_forward_on(packed_q.device) and (
                row_causal is None or splits == 1):
            output = self._forward_sm100(packed_q, k_cache, v_cache, metadata, row_causal, splits)
            return self._unpack(output, packed_q, metadata)
        choice = getattr(metadata, "fp8_kernel", None)       # a decode graph's, fixed at capture
        if choice is None and fi8_enabled():                 # --fp8-attention-kernel fi8 | auto
            if row_causal is not None:
                choice = "fi8"                               # mixed rows: one launch, 2-3x FA4's two calls
            elif splits > 1:
                choice = long_kv_kernel(metadata.num_tasks)
            else:
                # The table was measured on decode graphs: tasks of one block of queries, all at one key length.
                # An eager forward is looked up at its task count and longest keys, an approximation where its
                # tasks hold more queries (a Nemotron prefill task holds its whole chunk) or their keys grow
                # along a prompt (LLaDA's prefill); the kernels agree to about 1e-5 (relative L2), so only speed
                # differs.
                choice = fp8_kernel_for(metadata.num_tasks, int(metadata.max_kv_len))
        if choice == "fi8" and fi8_enabled() and k_cache.dtype == torch.float8_e4m3fn and not gather_pages:
            # FlashInfer's SM120 FP8 FMHA, adapted: mixed rows in one launch, SplitKV's chunks with
            # their ranges on the device
            output = fi8_attend(
                packed_q, k_cache, v_cache, qo_indptr=metadata.qo_indptr, kv_lens=metadata.kv_lens,
                page_table=metadata.page_table, max_q_len=metadata.max_q_len, scale=self.config.scale,
                causal=bool(getattr(metadata, "causal", False)), row_causal=row_causal, num_splits=splits,
            )
        elif row_causal is not None:
            output = self._mixed_causal(
                kernel, packed_q, kernel_k, kernel_v, metadata,
                None if gather_pages else metadata.page_table,
            )
        else:
            result = kernel(
                packed_q,
                kernel_k,
                kernel_v,
                cu_seqlens_q=metadata.qo_indptr,
                cu_seqlens_k=None,
                seqused_k=metadata.kv_lens,
                max_seqlen_q=metadata.max_q_len,
                max_seqlen_k=metadata.max_kv_len,
                page_table=None if gather_pages else metadata.page_table,
                softmax_scale=self.config.scale,
                causal=bool(getattr(metadata, "causal", False)),
                return_lse=False,
                **_split_kwargs(metadata),
            )
            output = result[0] if isinstance(result, tuple) else result
        return self._unpack(output, packed_q, metadata)

    def _forward_sm100(self, packed_q, k_cache, v_cache, metadata, row_causal, splits):
        """SM100: the fork's forward (``fa4_sm100.fa4_sm100_rows``), the forward's later layers replaying its first
        layer's compiled call; rows that differ in causality as two calls into one output, each over its own rows."""
        record = _forward_record(metadata)
        lens = None
        if row_causal is not None:
            lens = record.get("lens")
            if lens is None:
                lens = record["lens"] = _mixed_lens(metadata)
        return fa4_sm100_rows(
            packed_q, k_cache, v_cache, causal=bool(getattr(metadata, "causal", False)), seqused_k=metadata.kv_lens,
            split_lens=lens, replay=record["calls"], cu_seqlens_q=metadata.qo_indptr, max_seqlen_q=metadata.max_q_len,
            max_seqlen_k=metadata.max_kv_len, page_table=metadata.page_table, softmax_scale=self.config.scale,
            num_splits=splits)

    def _unpack(self, output, packed_q, metadata):
        if output.shape != packed_q.shape:
            raise RuntimeError(
                "FA4 returned an unexpected output shape: "
                f"got {tuple(output.shape)}, expected {tuple(packed_q.shape)}"
            )

        if metadata.is_identity_mapping:
            padded = output
        else:
            padded = output.new_zeros(
                metadata.batch_size * metadata.max_input_len,
                self.config.num_heads,
                self.config.head_dim,
            )
            padded.index_copy_(0, metadata.q_token_indices, output)
        return (
            padded.view(
                metadata.batch_size,
                metadata.max_input_len,
                self.config.num_heads,
                self.config.head_dim,
            )
            .transpose(1, 2)
        )


    def _mixed_causal(self, kernel, packed_q, kernel_k, kernel_v, metadata, page_table):
        return fa4_mixed_causal(
            kernel, packed_q, kernel_k, kernel_v, qo_indptr=metadata.qo_indptr, kv_lens=metadata.kv_lens,
            row_causal=metadata.row_causal, max_q_len=metadata.max_q_len, max_kv_len=metadata.max_kv_len,
            page_table=page_table, softmax_scale=self.config.scale,
            extra=_split_kwargs(metadata),              # SplitKV; none at one split, the call it was
        )

    def _validate_shapes(self, q, k, v, past_key_values, metadata) -> None:
        expected_q = (
            metadata.batch_size,
            self.config.num_heads,
            metadata.max_input_len,
            self.config.head_dim,
        )
        expected_kv = (
            metadata.batch_size,
            self.config.num_kv_heads,
            metadata.max_input_len,
            self.config.head_dim,
        )
        if tuple(q.shape) != expected_q:
            raise RuntimeError(f"FA4 Q shape {tuple(q.shape)} != {expected_q}")
        if tuple(k.shape) != expected_kv or tuple(v.shape) != expected_kv:
            raise RuntimeError(
                f"FA4 K/V shapes must both be {expected_kv}, got "
                f"{tuple(k.shape)} and {tuple(v.shape)}"
            )
        k_cache, v_cache = past_key_values
        expected_cache_tail = (
            metadata.page_size,
            self.config.num_kv_heads,
            self.config.head_dim,
        )
        if tuple(k_cache.shape[1:]) != expected_cache_tail:
            raise RuntimeError(
                f"FA4 K cache tail {tuple(k_cache.shape[1:])} != {expected_cache_tail}"
            )
        if v_cache.shape != k_cache.shape:
            raise RuntimeError("FA4 K and V caches must have identical shapes")
        if any(t.device != q.device for t in (k, v, k_cache, v_cache)):
            raise RuntimeError("FA4 Q/K/V and paged cache must be on the same device")
        if any(t.dtype != q.dtype for t in (k, v)):
            raise RuntimeError("FA4 Q/K/V must use the same dtype")
        cache_dtypes = (q.dtype, torch.float8_e4m3fn)          # an E4M3 cache: --kv-cache-dtype fp8_e4m3
        if k_cache.dtype != v_cache.dtype or k_cache.dtype not in cache_dtypes:
            raise RuntimeError("FA4's paged cache must use Q's dtype or float8_e4m3fn, the same for K and V")
        if self.config.num_heads % self.config.num_kv_heads != 0:
            raise RuntimeError("FA4 requires num_heads to be divisible by num_kv_heads")
        if q.is_cuda:
            major, _ = torch.cuda.get_device_capability(q.device)
            # SM120 at 256 only with an E4M3 cache: the FP8 FA4's one-stage 64x64 tiles fit 99 KB, the BF16
            # kernel's two-stage paged tiles do not
            fp8_sm120 = major == 12 and k_cache.dtype == torch.float8_e4m3fn
            max_head_dim = 256 if major == 9 or fp8_sm120 else 128
            if not 8 <= self.config.head_dim <= max_head_dim:
                raise RuntimeError(
                    f"FA4 paged varlen head_dim must be in [8, {max_head_dim}] "
                    f"on compute capability {major}.x, got {self.config.head_dim}"
                )
        if not all(tensor.is_contiguous() for tensor in (k_cache, v_cache)):
            raise RuntimeError("FA4 paged K/V caches must be contiguous")
