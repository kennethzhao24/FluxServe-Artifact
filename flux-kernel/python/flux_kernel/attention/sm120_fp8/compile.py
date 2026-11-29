# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""JIT compilers for packed-contiguous SM120 FP8 FMHA kernels.

The paged compiler uses symbolic token, batch, page-pool, and
block-table dimensions. Sequence lengths are runtime metadata and never part
of the compiler cache key.

Requires a compatible CuTe DSL package providing ``cutlass.experimental``.
"""

import functools
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cute.typing import Int32

_CUTLASS_DTYPE = {
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    torch.float16: cutlass.Float16,
    torch.bfloat16: cutlass.BFloat16,
}


def _validate_balanced_scheduler(is_causal: bool, balanced_scheduler: bool) -> None:
    if balanced_scheduler and not is_causal:
        raise ValueError("balanced_scheduler=True requires is_causal=True")


def _compile_sm120_fmha_fp8_paged_kernel(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_causal: bool,
    kv_tile: int,
    q_tile: int,
    num_tokens_per_page: int,
    device: torch.device,
    with_lse: bool = False,
    balanced_scheduler: bool = False,
    enable_skip_softmax: bool = False,
    with_kv_tile_ranges: bool = False,
    gqa_pack_size: int = 1,
    kv_layout: str = "HND",
    window_left: int | None = None,
    per_row_causal: bool = False,
):
    """Compile one sequence-length-independent packed-Q paged kernel. ``kv_layout`` "NHD":
    the pools are NHD storage ``[num_pages, num_tokens_per_page, Hkv, D]`` passed as their ``(num_pages, Hkv,
    num_tokens_per_page, D)`` view; the TMA descriptors take the view's strides, so the kernel is unchanged."""
    if kv_layout not in ("HND", "NHD"):
        raise ValueError(f"kv_layout must be HND or NHD, got {kv_layout!r}")
    if window_left is not None and with_kv_tile_ranges:
        raise ValueError("a sliding window with split KV is not supported")
    _validate_balanced_scheduler(is_causal, balanced_scheduler)

    from .fmha_prefill_fp8_tma import SM120FusedMultiHeadAttentionFP8ForwardTMA

    in_ct = _CUTLASS_DTYPE[in_dtype]
    out_ct = _CUTLASS_DTYPE[out_dtype]

    fmha = SM120FusedMultiHeadAttentionFP8ForwardTMA(
        in_dtype=in_ct,
        out_dtype=out_ct,
        is_causal=is_causal,
        head_tile=head_dim,
        kv_tile=kv_tile,
        q_tile=q_tile,
        use_paged_kv=True,
        num_tokens_per_page=num_tokens_per_page,
        balanced_scheduler=balanced_scheduler,
        gqa_pack_size=gqa_pack_size,
        window_left=window_left,
        per_row_causal=per_row_causal,
    )

    sym_b = cute.sym_int()
    sym_m = cute.sym_int()
    sym_num_pages = cute.sym_int()
    sym_total_q = cute.sym_int()
    sym_seqlens = cute.sym_int()
    sym_cu_q = cute.sym_int()
    # Split KV writes num_chunks partial O/LSE rows per Q token.
    sym_total_o = cute.sym_int() if with_kv_tile_ranges else sym_total_q
    fake_q = make_fake_compact_tensor(
        in_ct,
        (sym_total_q, num_qo_heads, head_dim),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    fake_o = make_fake_compact_tensor(
        out_ct,
        (sym_total_o, num_qo_heads, head_dim),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    fake_lse = (
        make_fake_compact_tensor(
            cutlass.Float32,
            (sym_total_o, num_qo_heads),
            stride_order=(1, 0),
            assumed_align=16,
        )
        if with_lse
        else None
    )

    # HND paged KV pool: (num_pages, Hkv, num_tokens_per_page, D). Keep the
    # outer page stride symbolic so a plane view from a combined
    # [num_pages, 2, Hkv, page_size, D] allocation has the same compiled ABI
    # as a standalone compact HND pool.
    if kv_layout == "NHD":                  # (num_pages, Hkv, page, D) view of [num_pages, page, Hkv, D] storage
        inner = (head_dim, num_kv_heads * head_dim, 1)
    else:
        inner = (num_tokens_per_page * head_dim, head_dim, 1)
    fake_k = cute.runtime.make_fake_tensor(
        in_ct,
        (sym_num_pages, num_kv_heads, num_tokens_per_page, head_dim),
        stride=(cute.sym_int(), *inner),
        assumed_align=16,
    )
    fake_v = cute.runtime.make_fake_tensor(
        in_ct,
        (sym_num_pages, num_kv_heads, num_tokens_per_page, head_dim),
        stride=(cute.sym_int(), *inner),
        assumed_align=16,
    )

    fake_seqlens_kv = make_fake_compact_tensor(Int32, (sym_seqlens,), assumed_align=4)
    fake_cu_seqlens_q = make_fake_compact_tensor(Int32, (sym_cu_q,), assumed_align=4)
    fake_skip_softmax_threshold = (
        make_fake_compact_tensor(cutlass.Float32, (sym_b,), assumed_align=4)
        if enable_skip_softmax
        else None
    )
    # Both dimensions are dynamic: M is a runtime row stride, not a
    # sequence-capacity specialization.
    fake_block_tables = make_fake_compact_tensor(
        Int32,
        (sym_b, sym_m),
        stride_order=(1, 0),
        assumed_align=4,
    )

    fake_kv_tile_ranges = (
        make_fake_compact_tensor(
            Int32, (cute.sym_int(), 2), stride_order=(1, 0), assumed_align=4
        )
        if with_kv_tile_ranges
        else None
    )

    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    fake_row_causal = (                     # one Int32 a request, nonzero: causal
        make_fake_compact_tensor(Int32, (sym_seqlens,), assumed_align=4) if per_row_causal else None
    )

    return cute.compile(
        fmha,
        fake_q,
        fake_k,
        fake_v,
        fake_o,
        fake_lse,
        cutlass.Float32(1.0),  # softmax_scale_log2 placeholder
        cutlass.Float32(1.0),  # output_scale placeholder
        fake_skip_softmax_threshold,
        stream_fake,
        fake_seqlens_kv,
        fake_cu_seqlens_q,
        fake_block_tables,
        None,  # cu_seqlens_k
        cutlass.Int32(1),  # runtime max_seqlen_q placeholder
        True,  # use_pdl placeholder (runtime-dynamic)
        fake_kv_tile_ranges,
        fake_row_causal,
        options="--enable-tvm-ffi",
    )


@functools.cache
def compile_sm120_fmha_fp8_paged_kernel(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_causal: bool,
    kv_tile: int,
    q_tile: int,
    num_tokens_per_page: int,
    device: torch.device,
    with_lse: bool = False,
    balanced_scheduler: bool = False,
    enable_skip_softmax: bool = False,
    with_kv_tile_ranges: bool = False,
    gqa_pack_size: int = 1,
    kv_layout: str = "HND",
    window_left: int | None = None,
    per_row_causal: bool = False,
):
    _validate_balanced_scheduler(is_causal, balanced_scheduler)

    device = torch.device(device)
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("SM120 PRIMS FMHA compilation requires SM120")
    return _compile_sm120_fmha_fp8_paged_kernel(
            in_dtype,
            out_dtype,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            is_causal,
            kv_tile,
            q_tile,
            num_tokens_per_page,
            device,
            with_lse,
            balanced_scheduler,
            enable_skip_softmax,
            with_kv_tile_ranges,
            gqa_pack_size,
            kv_layout,
            window_left,
            per_row_causal,
    )
