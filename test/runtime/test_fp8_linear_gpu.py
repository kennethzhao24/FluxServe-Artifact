"""W8A8 linear layers on a GPU with FP8 tensor cores (SM89 or newer; B200 and RTX PRO 6000 here): the activations'
fused quantization (block maxima, their maximum, one Triton cast) gives the torch ops' codes; each FP8 GEMM backend gives the
emulated product (the dequantized operands in fp32) at Nemotron's layer shapes; a converted layer stays within FP8 of
its BF16 product; and a captured CUDA graph requantizes the activations it is replayed with (the scale is made on the
device at every replay). Skipped elsewhere."""

import pytest
import torch
from fluxserve.backend.layers.linear import ReplicatedLinear
from fluxserve.backend.layers.quantization import fp8_linear


def _fp8_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor >= 89


pytestmark = pytest.mark.skipif(not _fp8_gpu(), reason="needs a GPU with FP8 tensor cores")

SHAPES = [(5120, 7168), (5120, 5120), (5120, 32768), (16384, 5120), (4096, 6144), (14336, 4096)]   # in -> out


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _operands(k, n, m, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, generator=gen, device="cuda") * k ** -0.5).to(torch.bfloat16)
    x = (torch.randn(m, k, generator=gen, device="cuda") * 3.0).to(torch.bfloat16)
    return w, x


@pytest.mark.parametrize("magnitude", [1e-3, 1.0, 200.0])
def test_the_fused_quantization_gives_the_torch_ops_codes(magnitude):
    """The kernels against torch ops: the same scale to fp32's last bit or the one beside it (the kernel divides
    once, in its own arithmetic), so the same E4M3 codes but for values on a rounding boundary, which take the
    neighbouring code."""
    x = (torch.randn(257, 5120, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
         * magnitude).to(torch.bfloat16)
    x8, scale = fp8_linear.quantize_activation(x)
    low, high = torch.aminmax(x)
    amax = torch.maximum(-low, high).float()
    want = (x.float() * (448.0 / amax)).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
    differ = x8.view(torch.uint8) != want.view(torch.uint8)
    assert differ.float().mean().item() < 1e-3
    assert torch.allclose(x8.float(), want.float(), rtol=0.126, atol=2 ** -9)       # neighbouring codes at most
    assert x8.float().abs().max().item() == 448.0
    assert scale.dtype == torch.float32 and scale.ndim == 0 and torch.allclose(scale, amax / 448.0, rtol=1e-6)


def test_the_compiled_kernels_are_launched_directly_after_the_first_call():
    """The second call of a specialization launches the compiled kernels (no JIT binding); a tensor that is not
    aligned to 16 bytes takes the JIT. Both give the first call's codes for the same values."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    base = torch.randn(64 * 5120 + 8, generator=gen, device="cuda").to(torch.bfloat16)
    x = base[:64 * 5120].view(64, 5120).clone()
    first, first_scale = fp8_linear.quantize_activation(x)
    assert fp8_linear._block_absmax.compiled and fp8_linear._scaled_e4m3.compiled
    second, second_scale = fp8_linear.quantize_activation(x.clone())
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8)) and torch.equal(first_scale, second_scale)
    odd = base[1:1 + 64 * 5120].view(64, 5120)                  # two bytes off: not aligned
    assert odd.data_ptr() % 16 and odd.is_contiguous()
    odd.copy_(x)
    third, third_scale = fp8_linear.quantize_activation(odd)
    assert torch.equal(first.view(torch.uint8), third.view(torch.uint8)) and torch.equal(first_scale, third_scale)
    y = (x.float() * 37.0).to(torch.bfloat16)                   # other values through the direct launch
    got, got_scale = fp8_linear.quantize_activation(y)
    assert torch.allclose(got.float() * got_scale, y.float(), rtol=0.07, atol=float(got_scale) * 2 ** -9)


def test_an_all_zero_tensor_stays_zero_on_the_gpu():
    x8, scale = fp8_linear.quantize_activation(torch.zeros(64, 5120, dtype=torch.bfloat16, device="cuda"))
    assert not bool(x8.float().any()) and bool(torch.isfinite(scale))


@pytest.mark.parametrize("backend", ["scaled_mm", "cutlass", "cublas", "cudnn"])
@pytest.mark.parametrize("shape", SHAPES[:4], ids=lambda s: f"{s[0]}x{s[1]}")
def test_a_backend_gives_the_emulated_product(backend, shape):
    k, n = shape
    w, x = _operands(k, n, 96)
    w8, w_scale = fp8_linear.quantize_weight(w)
    x8, x_scale = fp8_linear.quantize_activation(x)
    try:
        got = fp8_linear._fp8_gemm(backend, x8, x_scale, w8, w_scale)
    except (ImportError, ValueError, RuntimeError) as exc:
        if backend == "scaled_mm":
            raise
        pytest.skip(f"FlashInfer's {backend} backend is not available here: {exc!r}"[:200])
    want = fp8_linear._fp8_gemm("emulated", x8, x_scale, w8, w_scale)
    assert got.dtype == torch.bfloat16 and got.shape == (96, n)
    assert _rel(got, want) < 5e-3                               # the same operands; fp32 against the kernel's sums


@pytest.mark.parametrize("tokens", [1, 33, 137])
def test_any_token_count_is_taken(tokens):
    """A prefill chunk holds any number of tokens; the GEMM's other sizes are multiples of 16."""
    w, x = _operands(5120, 7168, tokens)
    w8, w_scale = fp8_linear.quantize_weight(w)
    x8, x_scale = fp8_linear.quantize_activation(x)
    got = fp8_linear._fp8_gemm("scaled_mm", x8, x_scale, w8, w_scale)
    assert _rel(got, fp8_linear._fp8_gemm("emulated", x8, x_scale, w8, w_scale)) < 5e-3


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_a_converted_layer_stays_within_fp8_of_its_bf16_product(monkeypatch, shape):
    k, n = shape
    monkeypatch.setitem(fp8_linear._FP8, "mode", "w8a8")
    monkeypatch.setitem(fp8_linear._FP8, "backend", "scaled_mm")
    w, x = _operands(k, n, 64)
    layer = ReplicatedLinear(k, n, bias=False, params_dtype=torch.bfloat16).cuda()
    layer.weight.data.copy_(w)
    want, _ = layer(x.view(2, 32, k))
    assert fp8_linear.convert_model_linear_fp8(torch.nn.Sequential(layer)) == 1
    got, _ = layer(x.view(2, 32, k))
    assert got.shape == want.shape and _rel(got, want) < 0.06


def test_a_captured_graph_requantizes_what_it_is_replayed_with(monkeypatch):
    monkeypatch.setitem(fp8_linear._FP8, "mode", "w8a8")
    monkeypatch.setitem(fp8_linear._FP8, "backend", "scaled_mm")
    k, n = 5120, 7168
    w, x = _operands(k, n, 64)
    layer = ReplicatedLinear(k, n, bias=False, params_dtype=torch.bfloat16).cuda()
    layer.weight.data.copy_(w)
    fp8_linear.convert_model_linear_fp8(torch.nn.Sequential(layer))
    static = x.clone()
    for _ in range(2):
        layer(static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = layer(static)
    for magnitude in (0.01, 50.0):                              # other magnitudes: the captured scale would be wrong
        static.copy_((x.float() * magnitude).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        eager, _ = layer(static.clone())
        assert torch.equal(out, eager)
