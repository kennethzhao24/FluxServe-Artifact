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

"""NVFP4 experts on SM120 through FlashInfer's b12x fused MoE.
``--moe-fp4 {w4a16,w4a4}`` quantizes every FusedMoE layer's experts right after the model
is loaded, frees the BF16 experts, and runs the layers through ``flashinfer.B12xMoEWrapper``. W4A16 keeps the activations
in BF16; W4A4 quantizes them to NVFP4 too (global scale 1 for the input and for FC2's input). Every output changes, so
accuracy is checked end to end (GSM8K, forwards per block), not here.

Quantization: ModelOpt's NVFP4 encoding, as FlashInfer's b12x tests build it (tests/moe/test_b12x_fused_moe.py): per
expert scale_2 = amax / (448 * 6); ``fp4_quantize`` with global scale 1 / scale_2 (E2M1 payload, an
E4M3 scale per 16 elements, swizzled, then ``convert_sf_to_mma_layout``); scale_2 is the kernel's alpha. Round to nearest,
no calibration, train-free.

Layout: FluxServe's w13 is [gate; up]; b12x reads FC1 as [up; gate] (FlashInfer's reference takes the first half as the
linear part), so the halves are swapped. An intermediate size that is not a multiple of 128 (Diffusion-Gemma's 704) is
padded with zero rows and columns before quantization, so that b12x does not pad on every call; zero gate and up rows give
a zero activation and zero down columns add nothing, so the padding is exact.

Workspace: one FlashInfer workspace per expert geometry (sized for ``max_num_tokens``, CUDA-graph safe) is shared by the
layers, which run one after the other; each layer keeps its own wrapper object for its weight views and folded scales.
The wrapper writes into the shared workspace's output buffer, so each layer's output is copied before the next layer runs.
A forward with more tokens than the workspace (a large eager prefill) takes FlashInfer's functional API instead.

Activations: b12x's API lists ``silu`` and ``gelu_tanh``, but FlashInfer 0.6.18's W4A16 path takes ``silu`` only
(``moe_w4a16_activations.GATED_MOE_ACTIVATIONS``); its W4A4 path takes both. W4A16 refuses
Diffusion-Gemma's ``gelu_tanh`` on the GPU, so the conversion refuses that pair before any expert is quantized.

Memory: models/llada2.py's load_weights keeps ``.data`` views of every MoE layer's experts (SGLang's expert-location dict
``routed_experts_weights_of_layer``, read by nothing in FluxServe). Those views would keep the BF16 experts alive after
the conversion (LLaDA2.0-mini's KV cache then profiles at 2649 pages under --moe-fp4 against 6504 in BF16, and the
engine drops requests when the pool runs out), so the conversion drops the model's views of the experts
(``release_expert_views``) and checks that the device memory the BF16 experts held is actually freed.

Warm-up: FlashInfer compiles b12x's micro and static kernels for each exact token count (up to its static cutover, 640
routed pairs, 80 tokens at top-8), on first use. Diffusion-Gemma's forwards take many counts, so a run compiled
69 kernels while serving and measured W4A4 at 0.81x BF16's capacity although its steps were faster. The conversion runs
one layer of each expert geometry once per such count, and once per dynamic tile (``warm_counts``), before the server
starts; kernels FlashInfer has persisted on disk load instead of compiling.

SM100 and BF16: FlashInfer's CUTLASS grouped-GEMM MoE (``cutlass_fused_moe``, the TRT-LLM kernels) runs on SM100 (B200)
as on SM120, so ``--moe-fp4 w4a4 --moe-fp4-backend cutlass`` (``CutlassFp4Experts``) serves there too; b12x and W4A16
stay SM120 / SM121 only. ``--moe-bf16-backend cutlass`` (``CutlassBf16Experts``) runs the BF16 experts themselves
through the same kernel, unquantized, as vLLM's FLASHINFER_CUTLASS unquantized backend does: vLLM 0.26 picks that
backend for Diffusion-Gemma on a B200 (its TRT-LLM BF16 MoE takes SiLU only), while FluxServe ran the Triton kernel with
its default tiles there. The weights are the same BF16 values with FC1 as [up; gate]; the sums run in another order
than the Triton kernel's, so outputs are not bitwise those of ``--moe-bf16-backend triton``. FlashInfer's autotuner
chooses the CUTLASS kernel's tactics at warm-up; ``--moe-autotune-cache`` keeps them in a JSON file (FlashInfer's
``autotune(cache=...)``), so that the next server on the same GPU, FlashInfer and expert shapes starts without tuning
and picks the same tactics.

Expert parallelism (``--ep-size`` = ``--tp-size`` > 1): on the CUTLASS backends each rank keeps its contiguous slice of
the experts (rank r: experts r*E/n to (r+1)*E/n - 1, the slice the model's loader narrows to) and every rank sees every
token; the kernel takes the global expert ids with ``ep_size`` / ``ep_rank`` and sums only the routed pairs of its
experts, a token without one getting zeros, and the layer's all-reduce adds the ranks' partial sums. This is TRT-LLM's
expert parallelism without all-to-all (``enable_alltoall=False``), as vLLM's FlashInferExperts runs it when the tokens
are replicated (``vllm/model_executor/layers/fused_moe/flashinfer_cutlass_moe.py``: ``ep_size``, ``ep_rank`` from the
layer's parallel config, global ``topk_ids``). b12x keeps one rank.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

MODES = ("w4a16", "w4a4")
_TILE_N = 128                       # b12x's level tile for the intermediate size (moe_dispatch._LEVEL_TILE_N)
_SF_VEC = 16
_FLASHINFER_VERSION = "0.6.18"      # the shared workspace uses the wrapper's attributes as in this version

_MODE: Optional[str] = None
_MAX_NUM_TOKENS = 4096
_WORKSPACES: dict = {}
BACKENDS = ("b12x", "cutlass")
_BACKEND = "b12x"
BF16_BACKENDS = ("triton", "cutlass")
_BF16_BACKEND = "triton"
_AUTOTUNE_CACHE: Optional[str] = None
# GPU major versions per kernel family: b12x is SM120 / SM121 only; FlashInfer's CUTLASS MoE takes NVFP4 from SM100 on
# and BF16 from SM90 on (SM110 left out, as vLLM leaves it out: flashinfer-ai/flashinfer#3134)
_B12X_MAJORS = (12,)
_CUTLASS_FP4_MAJORS = (10, 12)
_CUTLASS_BF16_MAJORS = (9, 10, 12)


def resolve_moe_fp4_backend(backend: str, mode: Optional[str], capability: tuple) -> str:
    """The NVFP4 experts' kernel for --moe-fp4-backend on a GPU of compute ``capability`` (major, minor): auto is b12x on
    the GPUs it runs on (SM120 / SM121) and FlashInfer's CUTLASS MoE on any other (SM100: B200), which runs W4A4 only, so
    W4A16 and BF16 experts keep b12x's name (the BF16 experts do not use it; W4A16 then fails on b12x's own GPU check).
    An explicit backend is kept."""
    if backend != "auto":
        return backend
    if mode != "w4a4" or int(capability[0]) in _B12X_MAJORS:
        return "b12x"
    return "cutlass"


def workspace_tokens(runner_config, max_scheduled_tokens: int = 0) -> int:
    """Tokens the shared b12x workspace must hold. A forward inside a CUDA graph cannot take the functional API (the
    layer refuses it while capturing), so the workspace covers the largest decode graph (its rows times the block: LLaDA
    blocks of 64, Gemma canvases of 256) and, when prefill graphs are on, the largest prefill graph; a step's token budget
    is covered too, so that an eager step of that size uses the workspace. At least 4096, the size before the forward batches grew (128 LLaDA rows
    and 32 Gemma canvases take 8192 tokens a forward)."""
    rows = max(getattr(runner_config, "cuda_graph_capture_batch_sizes", None) or [0])
    block = int(getattr(runner_config, "block_length", 0) or 0)
    prefill = 0
    if getattr(runner_config, "enable_prefill_cuda_graph", False):
        prefill = max(getattr(runner_config, "cuda_graph_capture_sizes", None) or [0])
    return max(4096, int(max_scheduled_tokens or 0), int(rows) * block, int(prefill))


def set_moe_fp4(mode: Optional[str], max_num_tokens: int = 4096, backend: str = "b12x", bf16_backend: str = "triton",
                autotune_cache: Optional[str] = None) -> None:
    """Process-wide, set by the runner before the model is loaded (as --moe-tuned-configs). ``backend``
    (--moe-fp4-backend): b12x, or FlashInfer's CUTLASS grouped-GEMM MoE (w4a4 only). ``bf16_backend``
    (--moe-bf16-backend): the BF16 experts' kernel without --moe-fp4, the Triton fused MoE or that CUTLASS MoE.
    ``autotune_cache`` (--moe-autotune-cache): the JSON file of the CUTLASS tactics."""
    global _MODE, _MAX_NUM_TOKENS, _BACKEND, _BF16_BACKEND, _AUTOTUNE_CACHE
    if mode is not None and mode not in MODES:
        raise ValueError(f"--moe-fp4 takes one of {MODES}, got {mode!r}")
    if backend not in BACKENDS:
        raise ValueError(f"--moe-fp4-backend takes one of {BACKENDS}, got {backend!r}")
    if backend == "cutlass" and mode not in (None, "w4a4"):
        raise ValueError("--moe-fp4-backend cutlass runs --moe-fp4 w4a4 only")
    if bf16_backend not in BF16_BACKENDS:
        raise ValueError(f"--moe-bf16-backend takes one of {BF16_BACKENDS}, got {bf16_backend!r}")
    if bf16_backend != "triton" and mode is not None:
        raise ValueError(f"--moe-bf16-backend {bf16_backend} runs BF16 experts; --moe-fp4 {mode} makes them NVFP4")
    _MODE = mode
    _MAX_NUM_TOKENS = int(max_num_tokens)
    _BACKEND = backend
    _BF16_BACKEND = bf16_backend
    _AUTOTUNE_CACHE = str(autotune_cache) if autotune_cache else None


def moe_fp4_backend() -> str:
    return _BACKEND


def moe_bf16_backend() -> str:
    return _BF16_BACKEND


def converts_experts() -> bool:
    """Whether the model's FusedMoE experts leave the Triton kernel when it is loaded: NVFP4 (--moe-fp4) or the BF16
    experts on the CUTLASS MoE (--moe-bf16-backend cutlass)."""
    return _MODE is not None or _BF16_BACKEND == "cutlass"


def w4a16_activations() -> tuple:
    """The gated activations FlashInfer's b12x W4A16 path takes (0.6.18: silu only)."""
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_activations import GATED_MOE_ACTIVATIONS
    except ImportError:
        return ("silu",)
    return tuple(sorted(GATED_MOE_ACTIVATIONS))


def _flashinfer_quant_mode(mode: str) -> str:
    return "w4a16" if mode == "w4a16" else "nvfp4"


# a model's own views of its experts: SGLang's expert-location dict, filled by models/llada2.py's load_weights
_EXPERT_VIEW_ATTRS = ("routed_experts_weights_of_layer",)
_DYNAMIC_TILE_ROWS = (15, 48, 96)    # moe_dispatch._select_dynamic_tile_m: routed rows per expert where the M-tile grows
_STATIC_CUTOVER_PAIRS = 640          # moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_DEFAULT


def release_expert_views(model: torch.nn.Module) -> int:
    """Empties every ``_EXPERT_VIEW_ATTRS`` dict of the model, whose tensors would keep the BF16 experts alive; returns
    how many were emptied."""
    emptied = 0
    for module in model.modules():
        for attr in _EXPERT_VIEW_ATTRS:
            if getattr(module, attr, None):
                setattr(module, attr, {})
                emptied += 1
    return emptied


def check_experts_freed(allocated_before: int, allocated_after: int, bf16_bytes: int, nvfp4_bytes: int) -> None:
    """Raises if the device memory allocated after the conversion still holds more than half of the BF16 experts beyond
    what was there besides them, their NVFP4 copies and the workspaces (a few hundred MiB against tens of GiB)."""
    kept = allocated_after - (allocated_before - bf16_bytes) - nvfp4_bytes
    if kept > bf16_bytes // 2:
        raise RuntimeError(f"--moe-fp4: {kept / 2**30:.2f} GiB of the {bf16_bytes / 2**30:.2f} GiB of BF16 experts are "
                           "still allocated after the conversion; something still references them (see "
                           "fp4_b12x._EXPERT_VIEW_ATTRS)")


def _static_cutover_pairs(mode: str) -> int:
    """FlashInfer's static cutover in routed pairs (its environment can move it)."""
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import _get_static_compact_cutover_pairs
    except ImportError:
        return _STATIC_CUTOVER_PAIRS
    return int(_get_static_compact_cutover_pairs("bf16" if mode == "w4a16" else "fp4"))


def warm_counts(num_experts: int, top_k: int, max_num_tokens: int, cutover_pairs: int) -> list:
    """The token counts that cover every b12x kernel a workspace of ``max_num_tokens`` can launch: each count up to the
    static cutover (micro and static kernels are compiled per count), then the first count of each dynamic M-tile and
    the powers of two (the dynamic kernel's cluster count changes at 1024 routed rows)."""
    static = min(max_num_tokens, cutover_pairs // top_k)
    counts = set(range(1, static + 1))
    dynamic = {static + 1} | {-(-rows * num_experts // top_k) for rows in _DYNAMIC_TILE_ROWS}
    dynamic |= {1 << p for p in range(max_num_tokens.bit_length())}
    counts |= {m for m in dynamic if static < m <= max_num_tokens}
    return sorted(counts)


def padded_intermediate(intermediate: int) -> int:
    return -(-int(intermediate) // _TILE_N) * _TILE_N


def prepare_b12x_layout(w13: torch.Tensor, w2: torch.Tensor, intermediate: int):
    """FluxServe's [E, 2I, H] ([gate; up]) and [E, H, I] -> b12x's [E, 2I', H] ([up; gate]) and [E, H, I'], I' padded."""
    E, two_i, H = w13.shape
    assert two_i == 2 * intermediate and w2.shape == (E, H, intermediate), (w13.shape, w2.shape, intermediate)
    pad = padded_intermediate(intermediate) - intermediate
    gate, up = w13[:, :intermediate], w13[:, intermediate:]
    if pad:
        zeros = w13.new_zeros(E, pad, H)
        up, gate = torch.cat([up, zeros], dim=1), torch.cat([gate, zeros], dim=1)
        w2 = torch.cat([w2, w2.new_zeros(E, H, pad)], dim=2)
    return torch.cat([up, gate], dim=1).contiguous(), w2.contiguous()


def _quantize_each(w: torch.Tensor):
    """The experts of ``w`` [E, m, k] BF16, each quantized by itself: scale_2 [E] fp32 = amax / (448 * 6), then per
    expert ``fp4_quantize`` with the global scale 1 / scale_2 in the swizzled layout. Returns (the experts' E2M1
    payloads, their scale factors as ``fp4_quantize`` shapes them, scale_2)."""
    from flashinfer.fp4_quantization import fp4_quantize

    scale_2 = (w.float().abs().amax(dim=(1, 2)) / (448.0 * 6.0)).clamp_min(1e-12)
    payloads, scales = [], []
    for e in range(w.shape[0]):
        q, sf = fp4_quantize(w[e], global_scale=(1.0 / scale_2[e]).reshape(1).float(), sf_vec_size=_SF_VEC,
                             is_sf_swizzled_layout=True)
        payloads.append(q)
        scales.append(sf)
    return payloads, scales, scale_2


def quantize_experts(w: torch.Tensor):
    """[E, m, k] BF16 -> (E2M1 payload [E, m, k/2] uint8, scale factors in the MMA layout, scale_2 [E] fp32)."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    E, m, k = w.shape
    if m % 128 or k % 64:
        raise ValueError(f"NVFP4 experts need rows % 128 == 0 and columns % 64 == 0, got {m} x {k}")
    payloads, scales, scale_2 = _quantize_each(w)
    q = torch.stack(payloads).view(E, m, k // 2)
    sf_mma = convert_sf_to_mma_layout(torch.cat([sf.reshape(-1) for sf in scales]), m=m, k=k, num_groups=E,
                                      sf_vec_size=_SF_VEC)
    return q, sf_mma, scale_2.contiguous()


def _shared_workspace(num_experts, top_k, hidden, intermediate, activation, mode, device):
    """One CUDA-graph-safe FlashInfer workspace per expert geometry, shared by the layers."""
    from flashinfer import B12xMoEWrapper

    key = (num_experts, top_k, hidden, intermediate, activation, mode, str(device))
    wrapper = _WORKSPACES.get(key)
    if wrapper is None:
        wrapper = B12xMoEWrapper(num_experts=num_experts, top_k=top_k, hidden_size=hidden, intermediate_size=intermediate,
                                 use_cuda_graph=True, max_num_tokens=_MAX_NUM_TOKENS, device=str(device),
                                 activation=activation, quant_mode=_flashinfer_quant_mode(mode))
        _WORKSPACES[key] = wrapper
    return wrapper


class _Fp4Weights:
    """The NVFP4 experts a layer keeps on either backend: FC1's and FC2's payloads, scale factors and scale_2."""

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w1, self.w1_sf, self.w1_alpha, self.w2, self.w2_sf,
                                                          self.w2_alpha))


class B12xExperts(_Fp4Weights):
    """One FusedMoE layer's NVFP4 experts and its b12x wrapper (a view on the shared workspace)."""

    def __init__(self, *, w13: torch.Tensor, w2: torch.Tensor, intermediate: int, top_k: int, activation: str,
                 mode: str):
        from flashinfer import B12xMoEWrapper

        if activation not in ("silu", "gelu_tanh"):
            raise ValueError(f"--moe-fp4: activation {activation!r} is not one of b12x's gated ones here")
        if mode == "w4a16" and activation not in w4a16_activations():
            raise ValueError(f"--moe-fp4 w4a16: FlashInfer's b12x W4A16 path takes {w4a16_activations()} only, not "
                             f"{activation!r}; --moe-fp4 w4a4 takes it")
        self.mode, self.activation, self.top_k = mode, activation, int(top_k)
        self.num_experts, _, self.hidden = w13.shape
        self.intermediate = padded_intermediate(intermediate)
        w13_b, w2_b = prepare_b12x_layout(w13, w2, intermediate)
        self.w1, self.w1_sf, self.w1_alpha = quantize_experts(w13_b)
        self.w2, self.w2_sf, self.w2_alpha = quantize_experts(w2_b)
        del w13_b, w2_b
        device = self.w1.device
        self.ones_e = torch.ones(self.num_experts, device=device, dtype=torch.float32)
        self.fc2_scale = torch.ones(1, device=device, dtype=torch.float32)
        shared = _shared_workspace(self.num_experts, self.top_k, self.hidden, self.intermediate, activation, mode,
                                   device)
        self.wrapper = B12xMoEWrapper(num_experts=self.num_experts, top_k=self.top_k, hidden_size=self.hidden,
                                      intermediate_size=self.intermediate, use_cuda_graph=False, device=str(device),
                                      activation=activation, quant_mode=_flashinfer_quant_mode(mode))
        # the shared workspace (FlashInfer 0.6.18's attributes; checked at conversion)
        self.wrapper._static_workspace = shared._static_workspace
        self.wrapper._dynamic_workspace = shared._dynamic_workspace
        self.wrapper._moe_output = shared._moe_output
        self.wrapper.max_num_tokens = shared.max_num_tokens
        self.wrapper.use_cuda_graph = True

    def _kwargs(self):
        kw = dict(w1_weight=self.w1, w1_weight_sf=self.w1_sf, w1_alpha=self.w1_alpha, w2_weight=self.w2,
                  w2_weight_sf=self.w2_sf, w2_alpha=self.w2_alpha)
        if self.mode == "w4a4":
            kw.update(fc2_input_scale=self.fc2_scale, input_global_scale=self.ones_e)
        return kw

    def run(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
            routed_scaling_factor: Optional[float] = None) -> torch.Tensor:
        x = x.contiguous()
        weights = topk_weights.float()
        if routed_scaling_factor is not None and routed_scaling_factor != 1.0:
            weights = weights * float(routed_scaling_factor)     # linear in the weights: the Triton runner's combine
        weights = weights.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        if x.shape[0] == 0:
            return x.new_zeros(x.shape)
        if x.shape[0] <= self.wrapper.max_num_tokens:
            out = self.wrapper.run(x=x, token_selected_experts=ids, token_final_scales=weights, **self._kwargs())
            return out.clone()                                    # the workspace's buffer is the next layer's
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"--moe-fp4: {x.shape[0]} tokens exceed the workspace ({self.wrapper.max_num_tokens}) "
                               "inside a CUDA graph")
        from flashinfer import b12x_fused_moe

        return b12x_fused_moe(x=x, token_selected_experts=ids, token_final_scales=weights,
                              num_experts=self.num_experts, top_k=self.top_k, activation=self.activation,
                              quant_mode=_flashinfer_quant_mode(self.mode), **self._kwargs())

    def warm(self) -> int:
        """Runs once per ``warm_counts`` token count (random inputs, distinct experts per token), so that every kernel
        the workspace can launch is compiled or loaded before serving; returns the counts that ran. A count whose kernel
        fails is logged and skipped: serving meets the same failure only if a forward has that many tokens."""
        counts = warm_counts(self.num_experts, self.top_k, self.wrapper.max_num_tokens, _static_cutover_pairs(self.mode))
        device = self.w1.device
        gen = torch.Generator(device=device).manual_seed(0)
        ran = 0
        with torch.no_grad():
            for m in counts:
                x = torch.randn(m, self.hidden, generator=gen, device=device).to(torch.bfloat16)
                ids = torch.rand(m, self.num_experts, generator=gen, device=device).argsort(dim=1)[:, : self.top_k]
                try:
                    self.run(x, torch.full((m, self.top_k), 1.0 / self.top_k, device=device), ids)
                    ran += 1
                except Exception as exc:  # noqa: BLE001 - one count's compile failure must not stop the server
                    logger.warning("--moe-fp4: warming b12x for %d tokens failed: %s", m, exc)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return ran


def quantize_experts_swizzled(w: torch.Tensor):
    """[E, m, k] BF16 -> (E2M1 payload [E, m, k/2] uint8, scale factors [E, m', k/16'] uint8 in the 128x4 swizzled
    layout of CUTLASS / TRT-LLM (m' = m up to 128, k/16' up to 4), scale_2 [E] fp32): ``quantize_experts``'s encoding,
    its scale factors before b12x's MMA layout."""
    E, m, k = w.shape
    if k % 64:
        raise ValueError(f"NVFP4 experts need columns % 64 == 0, got {m} x {k}")
    payloads, scales, scale_2 = _quantize_each(w)
    m_pad, k_sf = -(-m // 128) * 128, -(-(k // _SF_VEC) // 4) * 4
    swizzled = torch.stack([sf.reshape(m_pad, k_sf) for sf in scales]).contiguous()
    return torch.stack(payloads).view(E, m, k // 2), swizzled, scale_2.contiguous()


# A forward's CUTLASS MoE calls share their tactics: FlashInfer's wrapper looks them up in its autotuner at every call
# (two lookups, about 100 us of host time each call in an eager forward), while every MoE layer of a forward has the
# same shapes. The first call of a token count (and kernel kind) records the two tactics the autotuner returns
# (``_recorded_tactics``); the forward's other calls pass them as ``profile_ids`` and skip the lookups. The autotuner's
# lookup depends on the shapes and the runner's configuration only, which the key holds.
_TACTICS: dict = {}


def _recorded_tactics(call):
    """``call()`` (one cutlass_fused_moe without profile_ids) with the autotuner's ``choose_one`` wrapped: the two
    tactics it returned, or None when nothing may be reused (the tuner tuning, an autotuner this module does not know,
    or not two lookups)."""
    try:
        from flashinfer.autotuner import AutoTuner
    except ImportError:
        call()
        return None
    tuner = AutoTuner.get()
    if getattr(tuner, "is_tuning_mode", True):
        call()
        return None
    cls = type(tuner)
    original = cls.choose_one
    seen = []

    def choose_one(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        seen.append(result[1])
        return result

    cls.choose_one = choose_one
    try:
        call()
    finally:
        cls.choose_one = original
    return list(seen) if len(seen) == 2 else None


class _CutlassExperts:
    """One FusedMoE layer's experts through FlashInfer's CUTLASS grouped-GEMM MoE (``cutlass_fused_moe``, the TRT-LLM
    kernels): the call and the warm-up that ``CutlassFp4Experts`` (NVFP4) and ``CutlassBf16Experts`` (BF16) share. FC1
    is [up; gate], the kernel's order (vLLM's swap_w13_to_w31 / reorder_w1w3_to_w3w1); a subclass sets the kernel's
    ``fc1`` and ``fc2`` weights and its ``quant_scales``."""

    flag = "--moe-fp4-backend cutlass"
    mode = "w4a4"

    def _setup(self, w13: torch.Tensor, w2: torch.Tensor, intermediate: int, top_k: int,
               activation: str) -> torch.Tensor:
        """Checks and records the geometry; returns w13 as [up; gate], contiguous (a new tensor)."""
        from flashinfer import ActivationType

        acts = {"silu": ActivationType.Swiglu, "gelu_tanh": ActivationType.GegluTanh}
        if activation not in acts:
            raise ValueError(f"{self.flag}: activation {activation!r} is not one of {sorted(acts)}")
        self.activation, self.top_k = activation, int(top_k)
        self.activation_type = acts[activation]
        self.num_experts, two_i, self.hidden = w13.shape
        self.intermediate = int(intermediate)
        if two_i != 2 * self.intermediate or w2.shape != (self.num_experts, self.hidden, self.intermediate):
            raise ValueError(f"{self.flag}: shapes {tuple(w13.shape)}, {tuple(w2.shape)}")
        self.max_num_tokens = _MAX_NUM_TOKENS
        self.ep_size, self.ep_rank = 1, 0
        return torch.cat([w13[:, self.intermediate:], w13[:, :self.intermediate]], dim=1).contiguous()

    # the layer passes the router's global expert ids (FusedMoE.forward skips its expert map)
    takes_global_ids = True

    def set_expert_parallel(self, ep_size: int, ep_rank: int) -> None:
        """This rank holds experts ep_rank * E_local to (ep_rank + 1) * E_local - 1 of ep_size * E_local."""
        self.ep_size, self.ep_rank = int(ep_size), int(ep_rank)

    @property
    def num_global_experts(self) -> int:
        return self.num_experts * self.ep_size

    def run(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
            routed_scaling_factor: Optional[float] = None) -> torch.Tensor:
        from flashinfer import cutlass_fused_moe

        x = x.contiguous()
        weights = topk_weights.float()
        if routed_scaling_factor is not None and routed_scaling_factor != 1.0:
            weights = weights * float(routed_scaling_factor)
        weights = weights.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        out = torch.empty((x.shape[0], self.hidden), dtype=x.dtype, device=x.device)
        if x.shape[0] == 0:
            return out
        kwargs = dict(input=x, token_selected_experts=ids, token_final_scales=weights, fc1_expert_weights=self.fc1,
                      fc2_expert_weights=self.fc2, output_dtype=x.dtype, quant_scales=self.quant_scales, output=out,
                      activation_type=self.activation_type, tune_max_num_tokens=self.max_num_tokens)
        if self.ep_size > 1:
            kwargs.update(ep_size=self.ep_size, ep_rank=self.ep_rank)
        key = (type(self).__name__, int(x.shape[0]), x.dtype, self.top_k, self.activation_type, tuple(self.fc1.shape),
               self.fc1.dtype, tuple(self.fc2.shape), self.max_num_tokens, self.ep_size, self.ep_rank)
        tactics = _TACTICS.get(key)
        if tactics is not None:                          # the forward's tactics: no autotuner lookup
            cutlass_fused_moe(**kwargs, profile_ids=tactics)
        else:
            tactics = _recorded_tactics(lambda: cutlass_fused_moe(**kwargs))
            if tactics is not None:
                _TACTICS[key] = tactics
        return out

    def warm(self) -> int:
        """FlashInfer's autotuner chooses the kernel's tactics for every token bucket up to the workspace size (one
        tuned run per power of two: the buckets FlashInfer maps a serving forward's token count to), then one plain run
        per bucket; returns the runs. With --moe-autotune-cache the tactics come from that file where it has them and
        the measured ones are written back. The first run also builds the GPU's module (FlashInfer's JIT cache keeps it
        across servers)."""
        from flashinfer import autotune

        device = self.fc1.device
        gen = torch.Generator(device=device).manual_seed(0)
        counts = sorted({1 << p for p in range(self.max_num_tokens.bit_length())} | {self.max_num_tokens})
        counts = [m for m in counts if m <= self.max_num_tokens]
        ran = 0

        def once(m):
            x = torch.randn(m, self.hidden, generator=gen, device=device).to(torch.bfloat16)
            ids = torch.rand(m, self.num_global_experts, generator=gen, device=device).argsort(dim=1)[:, : self.top_k]
            self.run(x, torch.full((m, self.top_k), 1.0 / self.top_k, device=device), ids)

        with torch.no_grad():
            with autotune(True, cache=_AUTOTUNE_CACHE):
                for m in counts:
                    once(m)
            _TACTICS.clear()                             # tactics recorded before the tuning are stale
            for m in counts:
                try:
                    once(m)
                    ran += 1
                except Exception as exc:  # noqa: BLE001 - as B12xExperts.warm
                    logger.warning("%s: %d tokens failed: %s", self.flag, m, exc)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return ran


class CutlassFp4Experts(_Fp4Weights, _CutlassExperts):
    """One FusedMoE layer's NVFP4 experts through FlashInfer's CUTLASS grouped-GEMM MoE (``--moe-fp4-backend cutlass``),
    as vLLM's FLASHINFER_CUTLASS NVFP4 backend runs them, on SM120 (1.30 against b12x's 1.96 ms a canvas step at 30
    canvases) and on SM100.

    The same encoding as ``B12xExperts`` (ModelOpt NVFP4, per-expert scale_2 as the dequantization alpha, activations
    quantized by the kernel with global scale 1), FC1 as [up; gate], the scale factors in the 128x4 swizzled layout
    (vLLM's swizzle_blockscale, the same on SM100 and SM120), no padding of the intermediate size (vLLM pads it only for
    the TRT-LLM backend). The kernel's tactics are chosen by FlashInfer's autotuner in ``warm``."""

    def __init__(self, *, w13: torch.Tensor, w2: torch.Tensor, intermediate: int, top_k: int, activation: str):
        w13_c = self._setup(w13, w2, intermediate, top_k, activation)
        self.w1, self.w1_sf, self.w1_alpha = quantize_experts_swizzled(w13_c)
        self.w2, self.w2_sf, self.w2_alpha = quantize_experts_swizzled(w2.contiguous())
        del w13_c
        device = self.w1.device
        self.ones_e = torch.ones(self.num_experts, device=device, dtype=torch.float32)
        self.quant_scales = [self.ones_e, self.w1_sf.view(torch.int32), self.w1_alpha,
                             self.ones_e, self.w2_sf.view(torch.int32), self.w2_alpha]
        self.fc1, self.fc2 = self.w1.view(torch.long), self.w2.view(torch.long)


class CutlassBf16Experts(_CutlassExperts):
    """One FusedMoE layer's BF16 experts through FlashInfer's CUTLASS grouped-GEMM MoE (``--moe-bf16-backend cutlass``),
    as vLLM's FLASHINFER_CUTLASS unquantized backend runs them (vLLM's choice for Diffusion-Gemma on a B200): the
    layer's own BF16 weights with FC1 as [up; gate], no quantization (empty ``quant_scales``), the kernel's tactics chosen
    by FlashInfer's autotuner in ``warm``. FC2 keeps the layer's tensor; FC1 is the swapped copy, which replaces the
    layer's w13 (the conversion frees it), so the experts take the memory they took before."""

    flag = "--moe-bf16-backend cutlass"
    mode = "bf16"

    def __init__(self, *, w13: torch.Tensor, w2: torch.Tensor, intermediate: int, top_k: int, activation: str):
        if w13.dtype not in (torch.bfloat16, torch.float16) or w2.dtype != w13.dtype:
            raise ValueError(f"{self.flag}: BF16 or FP16 experts, got {w13.dtype} and {w2.dtype}")
        self.w1 = self._setup(w13, w2, intermediate, top_k, activation)
        self.w2 = w2.contiguous()
        self.quant_scales = []
        self.fc1, self.fc2 = self.w1, self.w2

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w1, self.w2))


def _check_gpu(flag: str, backend: str, bf16: bool) -> None:
    """The kernel family's GPUs (``_B12X_MAJORS``, ``_CUTLASS_FP4_MAJORS``, ``_CUTLASS_BF16_MAJORS``), checked before any
    expert is converted."""
    if bf16:
        majors, what = _CUTLASS_BF16_MAJORS, "FlashInfer's CUTLASS MoE, which needs an SM90, SM100 or SM120 GPU"
    elif backend == "cutlass":
        majors, what = _CUTLASS_FP4_MAJORS, "FlashInfer's CUTLASS NVFP4 MoE, which needs an SM100 (B200) or SM120 GPU"
    else:
        majors, what = _B12X_MAJORS, ("FlashInfer's b12x kernels, which need an SM120 / SM121 GPU (on an SM100 GPU such "
                                      "as the B200: --moe-fp4 w4a4 --moe-fp4-backend cutlass)")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in majors:
        raise RuntimeError(f"{flag} runs {what}")


def convert_model_moe_fp4(model: torch.nn.Module, mode: Optional[str] = None) -> int:
    """Moves the experts of every unquantized FusedMoE layer off the Triton kernel (``converts_experts``); returns the
    layers. ``--moe-fp4``: quantizes them to NVFP4 (b12x or CUTLASS) and frees their BF16 weights.
    ``--moe-bf16-backend cutlass`` (no --moe-fp4): hands the BF16 weights to the CUTLASS MoE, FC1 swapped to [up; gate]
    in a copy that replaces the layer's w13."""
    mode = mode or _MODE
    bf16 = mode is None and _BF16_BACKEND == "cutlass"
    if mode is None and not bf16:
        return 0
    import flashinfer

    from fluxserve.backend.layers.moe.fused_moe_triton.layer import FusedMoE
    from fluxserve.backend.layers.quantization.unquant import UnquantizedFusedMoEMethod

    backend = "cutlass" if bf16 else _BACKEND
    flag = "--moe-bf16-backend cutlass" if bf16 else f"--moe-fp4 {mode}"
    if backend == "b12x" and flashinfer.__version__ != _FLASHINFER_VERSION:
        raise RuntimeError(f"--moe-fp4 shares b12x workspaces as FlashInfer {_FLASHINFER_VERSION} lays them out; "
                           f"found {flashinfer.__version__}")
    _check_gpu(flag, backend, bf16)
    layers, before, after = 0, 0, 0
    device, allocated_before, geometries = None, 0, {}
    for name, module in model.named_modules():
        if not isinstance(module, FusedMoE) or not isinstance(module.quant_method, UnquantizedFusedMoEMethod):
            continue
        if (module.moe_ep_size > 1 and backend != "cutlass") or module.moe_tp_size > 1 \
                or module.num_fused_shared_experts:
            raise NotImplementedError(f"{flag}: {name} is split over ranks (b12x, or the experts' columns) or fuses "
                                      "shared experts; the CUTLASS backends take expert parallelism")
        if getattr(module, "w13_weight_bias", None) is not None:
            raise NotImplementedError(f"{flag}: {name} has expert biases")
        w13, w2 = module.w13_weight.data, module.w2_weight.data
        if device is None and w13.is_cuda:
            device = w13.device
            allocated_before = torch.cuda.memory_allocated(device)
        before += w13.numel() * w13.element_size() + w2.numel() * w2.element_size()
        geometry = dict(w13=w13, w2=w2, intermediate=module.intermediate_size_per_partition, top_k=module.top_k,
                        activation=module.moe_runner_config.activation)
        if bf16:
            experts = CutlassBf16Experts(**geometry)
        elif _BACKEND == "cutlass":
            experts = CutlassFp4Experts(**geometry)
        else:
            experts = B12xExperts(**geometry, mode=mode)
        if module.moe_ep_size > 1:
            experts.set_expert_parallel(module.moe_ep_size, module.moe_ep_rank)
        after += experts.nbytes
        module.b12x_experts = experts
        geometries.setdefault((experts.num_experts, experts.top_k, experts.hidden, experts.intermediate,
                               experts.activation), experts)
        # the layer's own experts are no longer read: drop the parameters (an empty tensor keeps the parameter's dtype
        # and device); what the experts object holds (BF16's FC2) stays allocated through it
        module.w13_weight = torch.nn.Parameter(w13.new_empty(0), requires_grad=False)
        module.w2_weight = torch.nn.Parameter(w2.new_empty(0), requires_grad=False)
        del w13, w2, geometry
        layers += 1
    views = release_expert_views(model)
    torch.cuda.empty_cache()
    if device is not None:
        check_experts_freed(allocated_before, torch.cuda.memory_allocated(device), before, after)
    if bf16:
        logger.info("%s: %d MoE layers, %.2f GiB of BF16 experts on FlashInfer's CUTLASS MoE", flag, layers,
                    after / 2**30)
    else:
        logger.info("--moe-fp4 %s: %d MoE layers, experts %.2f GiB in BF16 -> %.2f GiB in NVFP4", mode, layers,
                    before / 2**30, after / 2**30)
    t0 = time.perf_counter()
    counts = sum(experts.warm() for experts in geometries.values())
    torch.cuda.empty_cache()
    logger.info("%s: %d expert view dict(s) released; %s kernels warmed for %d token counts in %.1f s%s", flag, views,
                backend, counts, time.perf_counter() - t0,
                f" (tactics file {_AUTOTUNE_CACHE})" if backend == "cutlass" and _AUTOTUNE_CACHE else "")
    return layers
