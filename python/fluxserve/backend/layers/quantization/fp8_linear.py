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

"""W8A8 linear layers (``--linear-fp8 w8a8``): a dense model's projections as FP8 GEMMs, the scheme of vLLM's online
``fp8_per_tensor`` quantization. When the model is loaded, each unquantized linear layer's BF16 weight becomes E4M3
with one fp32 scale (448 / its largest magnitude; round to nearest even) and the BF16 weight is freed. At every call
the activations are quantized the same way with the scale of that call's tensor (dynamic, per tensor: a reduction
and a cast kernel, both on the device, so decode graphs capture them), the product runs as an FP8 GEMM with the two
scales folded into its BF16 output. Blackwell's tensor cores run E4M3 at twice BF16's rate, and the weights read are
half the bytes.

Backends (``--linear-fp8-backend``): ``scaled_mm`` is ``torch._scaled_mm`` (cuBLASLt); ``cutlass``, ``cublas`` and
``cudnn`` are FlashInfer's ``bmm_fp8`` with that backend. ``emulated`` multiplies the dequantized operands in fp32
(the quantization's numerics without an FP8 kernel: CPU tests). The vocabulary head and the embeddings stay BF16.
A call's scale is its batch's, so a row's result depends on the rows it is computed with, as the engine's other
batched FP8 and NVFP4 paths."""

from __future__ import annotations

import logging
import os

import torch

from fluxserve.backend.layers.quantization.base_config import LinearMethodBase

try:
    import triton
    import triton.language as tl
except ImportError:                 # the scaled cast falls back to torch ops
    triton = None

logger = logging.getLogger(__name__)

E4M3 = torch.float8_e4m3fn
FP8_MAX = 448.0
BACKENDS = ("scaled_mm", "cutlass", "cublas", "cudnn", "emulated")
# --linear-fp8-layers: the module name a layer's path must hold (a decoder layer's "mlp" or "self_attn"); None: every one
LAYERS = {"all": None, "mlp": "mlp", "attention": "self_attn"}
_FP8 = {"mode": None, "backend": "scaled_mm", "layers": "all"}


def set_linear_fp8(mode: str | None, backend: str = "scaled_mm", layers: str = "all") -> None:
    """Process-wide, before the model is loaded: ``mode`` None (BF16 linears) or "w8a8"; ``layers``: all of them, the
    MLPs' two projections (four fifths of a layer's GEMM work) or the attention's two."""
    if mode not in (None, "w8a8"):
        raise ValueError(f"--linear-fp8: unknown {mode!r} (w8a8)")
    if backend not in BACKENDS:
        raise ValueError(f"--linear-fp8-backend: unknown {backend!r} ({', '.join(BACKENDS)})")
    if layers not in LAYERS:
        raise ValueError(f"--linear-fp8-layers: unknown {layers!r} ({', '.join(LAYERS)})")
    _FP8.update(mode=mode, backend=backend, layers=layers)


def converts_linears() -> bool:
    return _FP8["mode"] == "w8a8"


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A BF16 weight [out, in] as (E4M3 [out, in], its fp32 scale): weight ~ E4M3 * scale, the largest magnitude at
    448. Row by row blocks, so that the fp32 copy stays small beside a 14B model's weights."""
    amax = weight.abs().amax().float().clamp_min(1e-12)
    scale = FP8_MAX / amax
    out = torch.empty(weight.shape, dtype=E4M3, device=weight.device)
    for start in range(0, weight.shape[0], 4096):
        block = weight[start:start + 4096].float() * scale
        out[start:start + 4096] = block.clamp_(-FP8_MAX, FP8_MAX).to(E4M3)
    return out, (amax / FP8_MAX)


if triton is not None:
    @triton.jit
    def _block_absmax_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
        """Each program's largest magnitude over its block of the tensor."""
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
        tl.store(part_ptr + pid, tl.max(tl.abs(x), axis=0))

    @triton.jit
    def _scaled_e4m3_kernel(x_ptr, y_ptr, amax_ptr, scale_ptr, n, BLOCK: tl.constexpr):
        """x * (448 / amax) as E4M3 (saturated, round to nearest even); the first program also stores the tensor's
        scale, amax / 448."""
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        amax = tl.maximum(tl.load(amax_ptr), 1e-12)
        x = tl.load(x_ptr + offs, mask=keep, other=0.0).to(tl.float32) * (448.0 / amax)
        x = tl.clamp(x, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
        tl.store(y_ptr + offs, x.to(tl.float8e4nv, fp_downcast_rounding="rtne"), mask=keep)
        if pid == 0:
            tl.store(scale_ptr, amax / 448.0)


class _Launcher:
    """A Triton kernel launched through its compiled form. The JIT's own launch binds the arguments, hashes a cache
    key and checks the kernel's globals at every call, about 30 us of host time: nothing inside a decode graph, but an
    eager forward (a prefill) quantizes the activations of every linear layer, two kernels each. The first call of a
    specialization goes through the JIT, which returns the compiled kernel; the next ones launch it
    (``CompiledKernel[grid]``). A specialization is what Triton compiles for: the tensors' dtypes, pointers aligned to
    16 bytes, and a count that is not 1 and fits 32 bits; any other call takes the JIT."""

    def __init__(self, fn, num_warps: int):
        self.fn, self.num_warps, self.compiled = fn, num_warps, {}

    def __call__(self, blocks: int, tensors: tuple, n: int, block: int) -> None:
        key = tuple(t.dtype for t in tensors)
        usual = 1 < n < 2 ** 31 and all(t.data_ptr() % 16 == 0 for t in tensors)
        kernel = self.compiled.get(key) if usual else None
        if kernel is not None:
            kernel[(blocks, 1, 1)](*tensors, n, block)
            return
        kernel = self.fn[(blocks,)](*tensors, n, BLOCK=block, num_warps=self.num_warps)
        if hasattr(kernel, "result"):
            kernel = kernel.result()
        if usual and kernel is not None:
            self.compiled[key] = kernel


if triton is not None:
    _block_absmax = _Launcher(_block_absmax_kernel, 4)
    _scaled_e4m3 = _Launcher(_scaled_e4m3_kernel, 8)


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous BF16 activations [tokens, in] as (E4M3, fp32 scale) with the tensor's largest magnitude at 448.
    Three launches, the scale never leaving the device: each block's largest magnitude, their maximum, and a kernel
    that scales, casts and stores the scale (``torch.aminmax`` and the scale's arithmetic as torch ops took 2-4 times
    as long at decode sizes: about ten launches)."""
    if triton is None or not x.is_cuda or not x.numel() or os.environ.get("TRITON_INTERPRET") == "1":
        low, high = torch.aminmax(x)
        amax = torch.maximum(-low, high).float().clamp_min(1e-12)
        return (x.float() * (FP8_MAX / amax)).clamp_(-FP8_MAX, FP8_MAX).to(E4M3), amax / FP8_MAX
    n = x.numel()
    blocks = triton.cdiv(n, 4096)
    partial = torch.empty(blocks, dtype=torch.float32, device=x.device)
    _block_absmax(blocks, (x, partial), n, 4096)
    amax = partial.amax()
    x8 = torch.empty(x.shape, dtype=E4M3, device=x.device)
    scale = torch.empty((), dtype=torch.float32, device=x.device)
    _scaled_e4m3(blocks, (x, x8, amax, scale), n, 4096)
    return x8, scale


def _fp8_gemm(backend: str, x8, x_scale, w8, w_scale) -> torch.Tensor:
    """E4M3 activations [tokens, in] times an E4M3 weight [out, in], the scales folded in: BF16 [tokens, out]."""
    if backend == "scaled_mm":
        return torch._scaled_mm(x8, w8.t(), scale_a=x_scale, scale_b=w_scale, out_dtype=torch.bfloat16)
    if backend == "emulated":
        return ((x8.float() @ w8.float().t()) * (x_scale * w_scale)).to(torch.bfloat16)
    import flashinfer

    out = torch.empty((1, x8.shape[0], w8.shape[0]), dtype=torch.bfloat16, device=x8.device)
    flashinfer.bmm_fp8(x8.unsqueeze(0), w8.t().unsqueeze(0), x_scale, w_scale, torch.bfloat16, out, backend)
    return out[0]


class Fp8LinearMethod(LinearMethodBase):
    """A linear layer's W8A8 product: ``weight`` E4M3 [out, in] and ``scale`` (fp32, 0-dim) with the BF16 weight ~
    weight * scale."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, backend: str):
        self.weight, self.scale, self.backend = weight, scale, backend

    def create_weights(self, layer, *args, **kwargs):
        raise RuntimeError("Fp8LinearMethod replaces a loaded layer's method (convert_model_linear_fp8)")

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        if not flat.is_contiguous():
            flat = flat.contiguous()
        x8, x_scale = quantize_activation(flat)
        out = _fp8_gemm(self.backend, x8, x_scale, self.weight, self.scale)
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], out.shape[-1])


def _check_gpu(backend: str, device: torch.device) -> None:
    if backend == "emulated":                       # fp32 products of the dequantized operands: any device
        return
    if device.type != "cuda":
        raise RuntimeError(f"--linear-fp8 w8a8 with --linear-fp8-backend {backend} needs a CUDA device")
    major, minor = torch.cuda.get_device_capability(device)
    if major * 10 + minor < 89:
        raise RuntimeError(f"--linear-fp8 w8a8 needs FP8 tensor cores (compute capability 8.9 or newer); got "
                           f"{major}.{minor}")


def convert_model_linear_fp8(model: torch.nn.Module) -> int:
    """``--linear-fp8 w8a8``: every unquantized linear layer of ``model`` (a BF16 weight whose sizes are multiples of
    16, as the FP8 GEMMs take them) gets its weight in E4M3 and ``Fp8LinearMethod``; its BF16 weight is freed.
    Returns the layers converted. The vocabulary head (not a linear layer here) and the embeddings are left."""
    if not converts_linears():
        return 0
    from fluxserve.backend.layers.linear import LinearBase
    from fluxserve.backend.layers.quantization.unquant import UnquantizedLinearMethod

    backend, part = _FP8["backend"], LAYERS[_FP8["layers"]]
    layers, before, after, checked = 0, 0, 0, False
    for name, module in model.named_modules():
        if not isinstance(module, LinearBase) or not isinstance(module.quant_method, UnquantizedLinearMethod):
            continue
        if part is not None and part not in name.split("."):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            continue
        if weight.shape[0] % 16 or weight.shape[1] % 16:
            logger.warning("--linear-fp8: %s stays BF16 (its sizes %s are not multiples of 16)", name,
                           tuple(weight.shape))
            continue
        if not checked:
            _check_gpu(backend, weight.device)
            checked = True
        w8, scale = quantize_weight(weight.data)
        before += weight.numel() * weight.element_size()
        after += w8.numel()
        del module._parameters["weight"]
        module.register_buffer("weight_fp8", w8, persistent=False)
        module.register_buffer("weight_scale", scale, persistent=False)
        module.quant_method = Fp8LinearMethod(w8, scale, backend)
        layers += 1
    if layers and torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("--linear-fp8 w8a8 (%s, layers %s): %d linear layers in E4M3, %.1f -> %.1f GiB of weights", backend,
                _FP8["layers"], layers, before / 2 ** 30, after / 2 ** 30)
    return layers


__all__ = ["BACKENDS", "LAYERS", "Fp8LinearMethod", "convert_model_linear_fp8", "converts_linears", "quantize_activation",
           "quantize_weight", "set_linear_fp8"]
