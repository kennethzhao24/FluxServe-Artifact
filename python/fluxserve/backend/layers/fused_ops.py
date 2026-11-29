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

"""Which fused layer kernels a server runs (``--fused-ops``; flux_kernel/ops/fused_layer.py).

``qkv``    Q/K/V norms, RoPE, the packing of the forward's tokens and the paged KV append in one kernel; the attention
           output unpacked by a view when every row holds max_q_len tokens (Diffusion-Gemma; LLaDA2's and Nemotron's
           FA4 paths, Nemotron's while every key is below its checkpoint's original window, where its query scale is 1).
``norms``  Gemma 4's sandwich norms, residual adds and layer scalar in two kernels a layer, the next layer's input norm
           with them; Nemotron's residual stream carried apart, each residual add inside the next norm's kernel.
``gelu``   GELU (tanh) and its multiply in one kernel (Diffusion-Gemma's dense and self-conditioning MLPs).
``rows``   the fused sampler reads the denoising rows' logits through a row index instead of a copy of them.
``sampler`` Diffusion-Gemma's fused sampler at 8 warps a program (in a benchmark: -10% on the kernel, the same argmax,
           sample and noise; the normaliser within 2e-7).
``onepass`` Diffusion-Gemma's fused sampler in one read of the head's output: the entropy accumulated online and the
           probabilities written against cap / temperature, self-conditioning rescaling its product.
``attn512`` Diffusion-Gemma's full-attention layers (head_dim 512) in a Triton kernel with per-row causal flags
           (flux_kernel/ops/attn512.py); in "all" (no capacity cost, the full layers -32%).
``router`` Diffusion-Gemma's routing (softmax, top-k, renormalisation, per-expert scale) in one kernel.
``mask``   Diffusion-Gemma's eager attention in FlashInfer's own modes (non-causal / causal with window_left) instead
           of a custom mask; a plan's rows ordered denoising first so that a mixed forward is two runs.

Process-wide, set before the model runs its first forward (runners/base.py); off by default."""

from __future__ import annotations

KNOWN = ("qkv", "norms", "gelu", "rows", "mask", "router", "sampler", "onepass", "attn512")
OPT_IN: tuple[str, ...] = ()   # named only, not in "all" (attn512 was, before it joined "all")
_ENABLED: frozenset[str] = frozenset()


def parse_fused_ops(spec: str | None) -> frozenset[str]:
    if not spec:
        return frozenset()
    names = frozenset(part.strip() for part in str(spec).split(",") if part.strip())
    if "all" in names:
        names = (names - {"all"}) | (frozenset(KNOWN) - frozenset(OPT_IN))
    unknown = sorted(names - frozenset(KNOWN))
    if unknown:
        raise ValueError(f"--fused-ops: unknown {', '.join(unknown)} (known: {', '.join(KNOWN)}, all)")
    return names


def set_fused_ops(spec: str | None) -> frozenset[str]:
    global _ENABLED
    _ENABLED = parse_fused_ops(spec)
    return _ENABLED


def fused(name: str) -> bool:
    return name in _ENABLED


def enabled() -> frozenset[str]:
    return _ENABLED


# --gemma-sc-topk / --gemma-sc-tail: Diffusion-Gemma's self-conditioning from the k most
# likely tokens of each position instead of the whole vocabulary. Approximate (the rest of the vocabulary's mass is
# dropped, or with "mean" stood in by the embedding's mean row); 0 = off. A served model takes 64 (the CLI's default,
# 14.6% more throughput at the same GSM8K); ServerArgs() and this module keep 0 for library use and tests.
_SC_TOPK = 0
_SC_TAIL = "none"


def set_sc_topk(k: int | None, tail: str | None = None) -> int:
    global _SC_TOPK, _SC_TAIL
    k = int(k or 0)
    if k < 0 or (k and (k & (k - 1) or k > 2048)):
        raise ValueError("--gemma-sc-topk must be 0 or a power of two up to 2048")
    tail = str(tail or "none")
    if tail not in ("none", "mean"):
        raise ValueError("--gemma-sc-tail must be none or mean")
    _SC_TOPK, _SC_TAIL = k, tail
    return _SC_TOPK


def sc_topk() -> int:
    return _SC_TOPK


def sc_tail() -> str:
    return _SC_TAIL
