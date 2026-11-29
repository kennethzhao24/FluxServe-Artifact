"""W8A8 linear layers (--linear-fp8 w8a8; layers/quantization/fp8_linear.py) on the CPU: the weight's and the
activations' E4M3 quantization (the largest magnitude at 448, one fp32 scale), the layer's product on the emulated
backend (the dequantized operands in fp32: the scheme's numerics without an FP8 kernel) against the BF16 product, and
the conversion of a loaded model (the BF16 weight freed, the vocabulary head and odd-sized layers left). The FP8
kernels are checked on the GPU (test_fp8_linear_gpu.py)."""

import pytest
import torch
from fluxserve.backend.layers.linear import ReplicatedLinear
from fluxserve.backend.layers.quantization import fp8_linear
from fluxserve.backend.layers.quantization.unquant import UnquantizedLinearMethod


@pytest.fixture
def w8a8(monkeypatch):
    monkeypatch.setitem(fp8_linear._FP8, "mode", "w8a8")
    monkeypatch.setitem(fp8_linear._FP8, "backend", "emulated")
    monkeypatch.setitem(fp8_linear._FP8, "layers", "all")


def _linear(k, n, seed=0, bias=False):
    layer = ReplicatedLinear(k, n, bias=bias, params_dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(seed)
    layer.weight.data.copy_((torch.randn(n, k, generator=gen) * k ** -0.5).to(torch.bfloat16))
    if bias:
        layer.bias.data.copy_(torch.randn(n, generator=gen).to(torch.bfloat16))
    return layer


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_a_weight_s_largest_magnitude_goes_to_448():
    w = _linear(64, 48).weight.data
    w8, scale = fp8_linear.quantize_weight(w)
    assert w8.dtype == torch.float8_e4m3fn and w8.shape == w.shape and scale.dtype == torch.float32
    assert w8.float().abs().max().item() == 448.0
    assert _rel(w8.float() * scale, w) < 0.03                  # E4M3: 3 bits of mantissa, round to nearest even


@pytest.mark.parametrize("magnitude", [1e-3, 1.0, 300.0])
def test_activations_take_the_scale_of_their_tensor(magnitude):
    x = (torch.randn(8, 64, generator=torch.Generator().manual_seed(1)) * magnitude).to(torch.bfloat16)
    x8, scale = fp8_linear.quantize_activation(x)
    assert x8.float().abs().max().item() == 448.0
    assert _rel(x8.float() * scale, x) < 0.03                  # whatever the magnitude: the scale follows the tensor


def test_an_all_zero_tensor_stays_zero():
    x8, scale = fp8_linear.quantize_activation(torch.zeros(4, 32, dtype=torch.bfloat16))
    assert not x8.float().any() and torch.isfinite(scale)


@pytest.mark.parametrize("bias", [False, True])
def test_the_layer_s_product_is_the_bf16_product_within_fp8(w8a8, bias):
    layer = _linear(64, 48, bias=bias)
    x = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    want, _ = layer(x)
    model = torch.nn.Sequential(layer)
    assert fp8_linear.convert_model_linear_fp8(model) == 1
    got, _ = layer(x)
    assert got.shape == want.shape and got.dtype == torch.bfloat16
    assert _rel(got, want) < 0.05


def test_the_conversion_frees_the_bf16_weight_and_leaves_what_it_cannot_take(w8a8, caplog):
    even, odd = _linear(64, 48), _linear(40, 24)               # 40 and 24 are not multiples of 16
    head = torch.nn.Linear(64, 100, bias=False, dtype=torch.bfloat16)        # not one of the engine's linear layers
    model = torch.nn.ModuleDict({"even": even, "odd": odd, "head": head})
    with caplog.at_level("WARNING"):
        assert fp8_linear.convert_model_linear_fp8(model) == 1
    assert "weight" not in even._parameters and even.weight_fp8.dtype == torch.float8_e4m3fn
    assert isinstance(even.quant_method, fp8_linear.Fp8LinearMethod) and even.quant_method.weight is even.weight_fp8
    assert isinstance(odd.quant_method, UnquantizedLinearMethod) and odd.weight.dtype == torch.bfloat16
    assert "odd stays BF16" in caplog.text and head.weight.dtype == torch.bfloat16
    assert fp8_linear.convert_model_linear_fp8(model) == 0     # nothing left to convert


@pytest.mark.parametrize("layers,converted", [("all", {"mlp.down", "self_attn.o"}), ("mlp", {"mlp.down"}),
                                              ("attention", {"self_attn.o"})])
def test_the_layers_setting_picks_the_mlps_or_the_attention(w8a8, monkeypatch, layers, converted):
    monkeypatch.setitem(fp8_linear._FP8, "layers", layers)
    block = torch.nn.ModuleDict({"mlp": torch.nn.ModuleDict({"down": _linear(64, 48)}),
                                 "self_attn": torch.nn.ModuleDict({"o": _linear(48, 48)})})
    assert fp8_linear.convert_model_linear_fp8(torch.nn.ModuleDict({"layers": torch.nn.ModuleList([block])})) == len(
        converted)
    got = {name for name, module in block.named_modules() if isinstance(getattr(module, "quant_method", None),
                                                                        fp8_linear.Fp8LinearMethod)}
    assert got == converted


def test_without_the_flag_nothing_is_converted(monkeypatch):
    monkeypatch.setitem(fp8_linear._FP8, "mode", None)
    layer = _linear(64, 48)
    assert fp8_linear.convert_model_linear_fp8(torch.nn.Sequential(layer)) == 0
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)


def test_the_setting_is_checked(monkeypatch):
    monkeypatch.setitem(fp8_linear._FP8, "mode", None)
    monkeypatch.setitem(fp8_linear._FP8, "backend", "scaled_mm")
    monkeypatch.setitem(fp8_linear._FP8, "layers", "all")
    fp8_linear.set_linear_fp8("w8a8", "cutlass")
    assert fp8_linear.converts_linears() and fp8_linear._FP8["backend"] == "cutlass"
    with pytest.raises(ValueError, match="unknown 'w4a4'"):
        fp8_linear.set_linear_fp8("w4a4")
    with pytest.raises(ValueError, match="unknown 'b12x'"):
        fp8_linear.set_linear_fp8("w8a8", "b12x")
    with pytest.raises(ValueError, match="unknown 'head'"):
        fp8_linear.set_linear_fp8("w8a8", "scaled_mm", "head")
    with pytest.raises(RuntimeError, match="needs a CUDA device"):
        fp8_linear.convert_model_linear_fp8(torch.nn.Sequential(_linear(64, 48)))
