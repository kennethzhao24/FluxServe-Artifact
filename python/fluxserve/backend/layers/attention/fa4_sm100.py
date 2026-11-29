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

"""FA4 on SM100 (B200): the flash-attn-dllm fork's forward, as Nemotron's and LLaDA's paged attention
(``fa4.FA4PagedAttention``) and Diffusion-Gemma's sliding and MLA layers call it.

The fork (FLX-OSS's flash-attn-dllm, installed as the venv's ``flash_attn.cute``) has what flux-kernel's vendored
SM120 tree lacks: the SM100 head_dim-256 2CTA kernel with the sliding window over TMA pages, the MLA kernel with a
128-wide rope part, and E4M3 query, keys and values. This module loads it and checks that it is the fork
(``load_fa4_sm100_fwd``), calls it (``fa4_sm100_forward``: one paged varlen call, with the compiled kernel of a
forward's first layer replayed by its other layers), and runs a forward's rows (``fa4_sm100_rows``: one call, or two
calls into one output when the rows differ in causality)."""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)

# The SM100 kernels load keys by TMA, a page per 128-key tile: a cache whose pages hold a multiple of 128 tokens is
# read as pages of 128 (Diffusion-Gemma's 256-token pages as two each).
TMA_PAGE = 128


@lru_cache(maxsize=1)
def load_fa4_sm100_varlen_func() -> Callable:
    """The fork's ``flash_attn_varlen_func`` (branch gemma-hd256-local), checked by the two arguments only it has:
    ``window_left_anchor`` (the sliding window over TMA pages) and ``qv`` (the MLA kernel's 128-wide rope part)."""
    try:
        from flash_attn.cute import flash_attn_varlen_func
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError("FA4 on SM100 needs FLX-OSS's flash-attn-dllm fork (flash_attn.cute, branch "
                           "gemma-hd256-local)") from exc
    params = inspect.signature(flash_attn_varlen_func).parameters
    if "window_left_anchor" not in params or "qv" not in params:
        raise RuntimeError(f"flash_attn.cute at {inspect.getfile(flash_attn_varlen_func)} has no window_left_anchor "
                           "or qv: FA4 on SM100 needs FLX-OSS's flash-attn-dllm fork")
    return flash_attn_varlen_func


@lru_cache(maxsize=1)
def load_fa4_sm100_fwd() -> Callable:
    """The fork's forward without its autograd wrapper (``flash_attn.cute.interface._flash_attn_fwd``): a third less
    host time a call (76 against 50 us on a B200), and it writes into a given output buffer, so that a forward whose
    rows differ in causality takes its two calls into one buffer (``fa4_sm100_forward``)."""
    load_fa4_sm100_varlen_func()
    from flash_attn.cute.interface import _flash_attn_fwd

    params = inspect.signature(_flash_attn_fwd).parameters
    missing = [p for p in ("out", "qv", "seqused_q", "window_size_left", "window_size_right") if p not in params]
    if missing:
        raise RuntimeError(f"flash_attn.cute.interface._flash_attn_fwd has no {', '.join(missing)}: FA4 on SM100 "
                           "needs FLX-OSS's flash-attn-dllm fork")
    return _flash_attn_fwd


def fa4_sm100_forward(q, k, v, *, cu_seqlens_q, seqused_k, max_seqlen_q: int, max_seqlen_k: int, page_table,
                      softmax_scale: float, causal: bool, window_size=(None, None), seqused_q=None, qv=None,
                      num_splits: int = 1, out=None, replay: dict | None = None, replay_key=None) -> torch.Tensor:
    """One paged varlen FA4 call of the fork on SM100 (``load_fa4_sm100_fwd``), into ``out`` (allocated when None; a
    row whose ``seqused_q`` is 0 is left as it is). ``window_size`` (left, right), an unbounded side None. Returns the
    output.

    ``replay`` (a dict that lives as long as the lengths, page table and flags do: a forward's view) and ``replay_key``:
    the interface spends about 60 us of host time a call to reach a compiled kernel whose own call takes 5 us, and every
    layer of a forward calls it with the same lengths, page table and flags, only q, k, v (and qv), the output and the
    scale differing. The first call of a key goes through the interface and records the compiled kernel and its
    arguments (``_record_fa4_call``); the next ones call the kernel with theirs in place. Without splits only (a split
    call is two kernels), and only when the recorded call is understood: otherwise every call takes the interface."""
    left, right = window_size
    if out is None:
        out = _new_output(q, v)
    tensors = {"q": q, "k": k, "v": v, "qv": qv, "out": out}
    entry = replay.get(replay_key) if replay is not None else None
    if entry:                                       # the kernel with this call's tensors and scale in place
        fn, template, slots = entry
        args = list(template)
        for name, (at, dtype) in slots.items():
            if name == "scale":
                args[at] = softmax_scale
            else:                                   # the interface passes E4M3 tensors as their bytes
                t = tensors[name]
                args[at] = t if dtype is None or t.dtype == dtype else t.view(dtype)
        fn(*args)
        return out
    kwargs = {"qv": qv, "cu_seqlens_q": cu_seqlens_q, "seqused_q": seqused_q, "seqused_k": seqused_k,
              "max_seqlen_q": max_seqlen_q, "max_seqlen_k": max_seqlen_k, "page_table": page_table,
              "softmax_scale": softmax_scale, "causal": causal, "window_size_left": left,
              "window_size_right": right, "num_splits": num_splits, "out": out}
    fwd = load_fa4_sm100_fwd()
    if replay is None or int(num_splits) != 1 or entry is False:
        return fwd(q, k, v, **kwargs)[0]
    result, recorded = _record_fa4_call(fwd, (q, k, v), kwargs)
    replay[replay_key] = _replay_entry(recorded, tensors, softmax_scale) or False
    return result


def _record_fa4_call(fwd, args, kwargs):
    """``fwd(*args, **kwargs)`` with the compile cache of the fork's forward wrapped, so that the compiled kernel it
    calls and that call's arguments are recorded: (the forward's output, [(kernel, arguments), ...])."""
    inner = getattr(fwd, "compile_cache", None)
    seen: list = []
    if inner is None:
        return fwd(*args, **kwargs)[0], seen

    class _Recorder:
        def __contains__(self, key):
            return key in inner

        def __setitem__(self, key, value):
            inner[key] = value

        def __getitem__(self, key):
            kernel = inner[key]

            def call(*call_args):
                seen.append((kernel, call_args))
                return kernel(*call_args)
            return call

    fwd.compile_cache = _Recorder()
    try:
        return fwd(*args, **kwargs)[0], seen
    finally:
        fwd.compile_cache = inner


def _replay_entry(recorded, tensors: dict, softmax_scale: float):
    """(kernel, argument template, slots) from one recorded kernel call, or None when the call is not one this
    module understands: exactly one kernel call, each of the tensors found once in its arguments (by address and
    shape), and the scale its only float. The template keeps the call's other arguments (the forward's lengths, page
    table, window, flags) and None in the slots, which every replay fills."""
    if len(recorded) != 1:
        return None
    kernel, args = recorded[0]
    slots = {}
    for name, tensor in tensors.items():
        if tensor is None:
            continue
        hits = [i for i, a in enumerate(args)
                if torch.is_tensor(a) and a.data_ptr() == tensor.data_ptr() and a.shape == tensor.shape]
        if len(hits) != 1:
            return None
        slots[name] = (hits[0], args[hits[0]].dtype)
    floats = [i for i, a in enumerate(args) if isinstance(a, float)]
    if len(floats) != 1 or args[floats[0]] != float(softmax_scale):
        return None
    slots["scale"] = (floats[0], None)
    taken = {at for at, _ in slots.values()}
    template = [None if i in taken else a for i, a in enumerate(args)]
    return kernel, template, slots


def _new_output(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A call's output buffer, [tokens, heads, v's width]: BF16 for an E4M3 call, else the query's dtype."""
    dtype = torch.bfloat16 if q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else q.dtype
    return q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=dtype)


def fa4_sm100_rows(q, k, v, *, causal: bool, seqused_k, split_lens=None, kind: str = "rows", window_left=None,
                   replay: dict | None = None, **call) -> torch.Tensor:
    """A forward's rows through the fork (``fa4_sm100_forward``; ``call``: its other arguments). Rows of one causality
    (``split_lens`` None) are one call with ``causal`` and ``seqused_k``. Rows that differ are two calls into one
    output, the non-causal rows then the causal ones: ``split_lens`` is each call's (seqused_q, seqused_k), a row's
    lengths in its own call and 0 in the other's, so that each call computes its own rows and leaves the others as
    they are, and no merge follows. ``window_left``: a sliding layer's window, (left, left) for a non-causal row and
    (left, unbounded) for a causal one. ``kind`` names the layers that share ``replay``'s compiled calls."""
    def window(row_causal: bool) -> tuple:
        return (None, None) if window_left is None else (window_left, None if row_causal else window_left)

    if split_lens is None:
        return fa4_sm100_forward(q, k, v, seqused_k=seqused_k, causal=causal, window_size=window(causal),
                                 replay=replay, replay_key=(kind, causal), **call)
    out = _new_output(q, v)
    for row_causal, (used_q, used_k) in zip((False, True), split_lens, strict=True):
        fa4_sm100_forward(q, k, v, seqused_q=used_q, seqused_k=used_k, causal=row_causal,
                          window_size=window(row_causal), out=out, replay=replay,
                          replay_key=(kind, row_causal, "split"), **call)
    return out


# Whether ``fa4.FA4PagedAttention`` takes this module's forward: on SM100 when the fork loads; SM120 and the other
# GPUs keep their path. ``force`` (tests) overrides the device check. FLUX_FA4_SM100_FORWARD=0 keeps SM100 on
# flash_attn_varlen_func (two calls and a merge for mixed rows, the interface at every layer), for comparisons.
_SM100 = {"force": False if os.environ.get("FLUX_FA4_SM100_FORWARD") == "0" else None}


def sm100_forward_on(device: torch.device) -> bool:
    if _SM100["force"] is not None:
        return bool(_SM100["force"])
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10 and _sm100_fork()


@lru_cache(maxsize=1)
def _sm100_fork() -> bool:
    """Whether the fork's forward loads; without it (an upstream flash-attn-4) SM100 keeps the varlen path."""
    try:
        load_fa4_sm100_fwd()
    except RuntimeError as exc:
        logger.warning("FA4 on SM100 keeps flash_attn_varlen_func: %s", exc)
        return False
    return True


def fa4_supports_sm100_fp8() -> bool:
    """True if the loaded FA4 runs E4M3 attention over FP8 paged KV on SM100: the flash-attn-dllm fork's forward, whose
    interface takes E4M3 query, keys and values (with scale 1: no descales) and returns BF16. Its SM100 kernel reads
    pages of any size, as TMA pages when they are 128 tokens."""
    if not _sm100_fork():
        return False
    from flash_attn.cute import interface

    return torch.float8_e4m3fn in getattr(interface, "torch2cute_dtype_map", {})


__all__ = ["TMA_PAGE", "fa4_sm100_forward", "fa4_sm100_rows", "fa4_supports_sm100_fp8", "load_fa4_sm100_fwd",
           "load_fa4_sm100_varlen_func", "sm100_forward_on"]
