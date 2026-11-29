"""--moe-fp4 (layers/moe/fp4_b12x.py): the b12x layout keeps the MoE's
function (halves swapped, padding exact), the quantizer's per-expert scales, the call into the wrapper (routed scaling,
the shared buffer copied, the functional fallback), the conversion of FusedMoE layers (BF16 experts freed), and the
method's dispatch. FlashInfer is replaced by fakes: the kernels themselves are checked on the GPU
and the accuracy end to end."""

import contextlib
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from fluxserve.backend.layers.moe import fp4_b12x


def moe_reference(x, w13, w2, ids, tw, act, *, gate_first=True):
    """FP32 MoE over [E, 2I, H] and [E, H, I]; gate_first False reads w13 as [up; gate] (b12x's order)."""
    out = torch.zeros(x.shape[0], w2.shape[1])
    inter = w2.shape[2]
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            h = x[t].float() @ w13[e].float().t()
            gate, up = (h[:inter], h[inter:]) if gate_first else (h[inter:], h[:inter])
            a = (F.gelu(gate, approximate="tanh") if act == "gelu_tanh" else F.silu(gate)) * up
            out[t] += tw[t, k] * (a @ w2[e].float().t())
    return out


@pytest.mark.parametrize("inter,act", [(704 // 32, "gelu_tanh"), (512 // 32, "silu"), (128, "silu")])
def test_b12x_layout_keeps_the_moe_and_pads_exactly(inter, act):
    torch.manual_seed(0)
    E, H, T, K = 4, 32, 5, 2
    w13 = torch.randn(E, 2 * inter, H)
    w2 = torch.randn(E, H, inter)
    w13_b, w2_b = fp4_b12x.prepare_b12x_layout(w13, w2, inter)
    pad = fp4_b12x.padded_intermediate(inter)
    assert pad % 128 == 0 and pad - inter < 128
    assert w13_b.shape == (E, 2 * pad, H) and w2_b.shape == (E, H, pad)
    assert torch.equal(w13_b[:, :inter], w13[:, inter:])            # up first ...
    assert torch.equal(w13_b[:, pad:pad + inter], w13[:, :inter])   # ... then gate
    assert not w13_b[:, inter:pad].any() and not w13_b[:, pad + inter:].any() and not w2_b[:, :, inter:].any()
    x = torch.randn(T, H)
    ids = torch.randint(0, E, (T, K))
    tw = torch.rand(T, K)
    ref = moe_reference(x, w13, w2, ids, tw, act)
    got = moe_reference(x, w13_b, w2_b, ids, tw, act, gate_first=False)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


class _FakeWrapper:
    instances = []

    def __init__(self, *, num_experts, top_k, hidden_size, intermediate_size, use_cuda_graph=False, max_num_tokens=4096,
                 device="cpu", activation="silu", quant_mode=None, **_):
        self.args = dict(num_experts=num_experts, top_k=top_k, hidden_size=hidden_size,
                         intermediate_size=intermediate_size, activation=activation, quant_mode=quant_mode)
        self.use_cuda_graph, self.max_num_tokens = use_cuda_graph, max_num_tokens
        self._static_workspace = self._dynamic_workspace = self._moe_output = None
        if use_cuda_graph:
            self._static_workspace = object()
            self._moe_output = torch.zeros(max_num_tokens, hidden_size, dtype=torch.bfloat16)
        self.calls = []
        _FakeWrapper.instances.append(self)

    def run(self, *, x, token_selected_experts, token_final_scales, **kw):
        assert self.use_cuda_graph and x.shape[0] <= self.max_num_tokens
        self.calls.append(dict(x=x, ids=token_selected_experts, weights=token_final_scales, kw=kw))
        out = self._moe_output[: x.shape[0]]
        out.copy_(x * token_final_scales.sum(-1, keepdim=True))
        return out


def _install_fake_flashinfer(monkeypatch, quantized):
    fi = types.ModuleType("flashinfer")
    fi.__version__ = fp4_b12x._FLASHINFER_VERSION
    fi.B12xMoEWrapper = _FakeWrapper
    fi.functional_calls = []

    def b12x_fused_moe(**kw):
        fi.functional_calls.append(kw)
        return kw["x"] * 2

    fi.b12x_fused_moe = b12x_fused_moe

    class ActivationType:                         # FlashInfer's enum: the two gated members the CUTLASS experts use
        Swiglu, GegluTanh = 3, 8

    fi.ActivationType = ActivationType
    fi.cutlass_calls, fi.autotune_calls = [], []

    autotuner = types.ModuleType("flashinfer.autotuner")

    class AutoTuner:                              # FlashInfer's: two lookups a call, a tactic by the token count
        instance = None
        is_tuning_mode = False
        lookups = 0

        @classmethod
        def get(cls):
            cls.instance = cls.instance or cls()
            return cls.instance

        def choose_one(self, name, runners, config, inputs, **kw):
            AutoTuner.lookups += 1
            return runners[0], (100 if "gemm1" in name else 200) + inputs[0].shape[0]

    autotuner.AutoTuner = AutoTuner
    fi.AutoTuner = AutoTuner

    def cutlass_fused_moe(*, input, token_selected_experts, token_final_scales, fc1_expert_weights, fc2_expert_weights,
                          output_dtype, quant_scales, output, activation_type, tune_max_num_tokens, profile_ids=None,
                          **_):
        if profile_ids is None:                   # the wrapper's autotuner lookups
            tuner = AutoTuner.get()
            profile_ids = [tuner.choose_one("trtllm::fused_moe::gemm1", [object()], None, [input])[1],
                           tuner.choose_one("trtllm::fused_moe::gemm2", [object()], None, [input])[1]]
        fi.cutlass_calls.append(dict(x=input, ids=token_selected_experts, weights=token_final_scales,
                                     fc1=fc1_expert_weights, fc2=fc2_expert_weights, scales=quant_scales,
                                     activation=activation_type, tune_max=tune_max_num_tokens,
                                     output_dtype=output_dtype, tactics=list(profile_ids)))
        if not quant_scales:                      # BF16: the kernel's function, FC1 read as [up; gate]
            act = "gelu_tanh" if activation_type == ActivationType.GegluTanh else "silu"
            output.copy_(moe_reference(input, fc1_expert_weights, fc2_expert_weights, token_selected_experts,
                                       token_final_scales, act, gate_first=False).to(output.dtype))
        return output

    @contextlib.contextmanager
    def autotune(tune_mode=True, cache=None):
        fi.autotune_calls.append((tune_mode, cache))
        yield

    fi.cutlass_fused_moe = cutlass_fused_moe
    fi.autotune = autotune
    fp4 = types.ModuleType("flashinfer.fp4_quantization")

    def fp4_quantize(w, global_scale, sf_vec_size, is_sf_swizzled_layout):
        quantized.append(float(global_scale))
        m, k = w.shape
        return torch.zeros(m, k // 2, dtype=torch.uint8), torch.full((m, k // sf_vec_size), len(quantized),
                                                                   dtype=torch.uint8)

    fp4.fp4_quantize = fp4_quantize
    cute = types.ModuleType("flashinfer.cute_dsl")
    utils = types.ModuleType("flashinfer.cute_dsl.utils")
    utils.mma_calls = []

    def convert_sf_to_mma_layout(sf, m, k, num_groups, sf_vec_size):
        utils.mma_calls.append((sf.numel(), m, k, num_groups))
        return sf.clone()

    utils.convert_sf_to_mma_layout = convert_sf_to_mma_layout
    fi.mma_calls = utils.mma_calls
    for name, mod in (("flashinfer", fi), ("flashinfer.fp4_quantization", fp4), ("flashinfer.cute_dsl", cute),
                      ("flashinfer.cute_dsl.utils", utils), ("flashinfer.autotuner", autotuner)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(fp4_b12x, "_WORKSPACES", {})
    monkeypatch.setattr(fp4_b12x, "_TACTICS", {})
    _FakeWrapper.instances = []
    return fi


def test_quantizer_takes_one_global_scale_per_expert(monkeypatch):
    quantized = []
    fi = _install_fake_flashinfer(monkeypatch, quantized)
    w = torch.stack([torch.full((128, 64), 1.0), torch.full((128, 64), 4.0)])
    w[1, 0, 0] = -8.0
    q, sf, scale_2 = fp4_b12x.quantize_experts(w)
    assert q.shape == (2, 128, 32) and q.dtype == torch.uint8
    assert torch.allclose(scale_2, torch.tensor([1.0, 8.0]) / (448.0 * 6.0))
    assert quantized == pytest.approx([448.0 * 6.0 / 1.0, 448.0 * 6.0 / 8.0])
    assert fi.mma_calls == [(2 * 128 * 4, 128, 64, 2)] and sf.numel() == 2 * 128 * 4   # experts concatenated
    with pytest.raises(ValueError, match="rows % 128"):
        fp4_b12x.quantize_experts(torch.ones(1, 96, 64))


def _experts(monkeypatch, mode="w4a16", inter=22, act="silu", max_tokens=8):
    quantized = []
    fi = _install_fake_flashinfer(monkeypatch, quantized)
    monkeypatch.setattr(fp4_b12x, "_MAX_NUM_TOKENS", max_tokens)
    E, H = 3, 128                                       # hidden sizes are multiples of 128 (2048, 2816)
    experts = fp4_b12x.B12xExperts(w13=torch.randn(E, 2 * inter, H), w2=torch.randn(E, H, inter), intermediate=inter,
                                   top_k=2, activation=act, mode=mode)
    return experts, fi, quantized


def test_layers_share_the_workspace_and_keep_their_own_wrapper(monkeypatch):
    a, fi, _ = _experts(monkeypatch)
    b = fp4_b12x.B12xExperts(w13=torch.randn(3, 44, 128), w2=torch.randn(3, 128, 22), intermediate=22, top_k=2,
                             activation="silu", mode="w4a16")
    shared = [w for w in _FakeWrapper.instances if w.args["intermediate_size"] == 128 and w is not a.wrapper
              and w is not b.wrapper]
    assert len(shared) == 1 and len(fp4_b12x._WORKSPACES) == 1           # one workspace per geometry
    assert a.wrapper is not b.wrapper
    assert a.wrapper._moe_output is shared[0]._moe_output is b.wrapper._moe_output
    assert a.wrapper.use_cuda_graph and a.wrapper.max_num_tokens == 8
    assert a.intermediate == 128 and a.wrapper.args["quant_mode"] == "w4a16"


def test_run_scales_the_routing_and_copies_the_shared_buffer(monkeypatch):
    experts, fi, _ = _experts(monkeypatch)
    x = torch.ones(4, 128, dtype=torch.bfloat16)
    tw = torch.full((4, 2), 0.25)
    ids = torch.zeros(4, 2, dtype=torch.int64)
    out = experts.run(x, tw, ids, routed_scaling_factor=2.5)
    call = experts.wrapper.calls[-1]
    assert call["ids"].dtype == torch.int32
    assert torch.allclose(call["weights"], torch.full((4, 2), 0.625))
    assert "fc2_input_scale" not in call["kw"]                           # W4A16: activations stay BF16
    assert out.data_ptr() != experts.wrapper._moe_output.data_ptr()      # the next layer may overwrite the buffer
    assert torch.allclose(out.float(), torch.full((4, 128), 1.25))
    experts.run(x, tw, ids, routed_scaling_factor=None)
    assert torch.allclose(experts.wrapper.calls[-1]["weights"], tw)


def test_more_tokens_than_the_workspace_take_the_functional_api(monkeypatch):
    experts, fi, _ = _experts(monkeypatch, mode="w4a4", act="gelu_tanh", max_tokens=8)
    x = torch.ones(9, 128, dtype=torch.bfloat16)
    out = experts.run(x, torch.ones(9, 2), torch.zeros(9, 2, dtype=torch.int32))
    assert torch.equal(out, x * 2) and len(fi.functional_calls) == 1
    kw = fi.functional_calls[0]
    assert kw["quant_mode"] == "nvfp4" and kw["activation"] == "gelu_tanh"
    assert kw["fc2_input_scale"].tolist() == [1.0] and kw["input_global_scale"].tolist() == [1.0] * 3
    assert experts.run(torch.ones(0, 128), torch.ones(0, 2), torch.zeros(0, 2, dtype=torch.int32)).shape == (0, 128)


def test_only_gated_activations(monkeypatch):
    with pytest.raises(ValueError, match="activation"):
        _experts(monkeypatch, act="relu2")
    # FlashInfer 0.6.18's W4A16 path takes silu only; W4A4 takes gelu_tanh
    with pytest.raises(ValueError, match="w4a16.*gelu_tanh"):
        _experts(monkeypatch, mode="w4a16", act="gelu_tanh")
    assert _experts(monkeypatch, mode="w4a4", act="gelu_tanh")[0].activation == "gelu_tanh"
    assert fp4_b12x.w4a16_activations() == ("silu",)          # the fake FlashInfer has no W4A16 module
    with pytest.raises(ValueError, match="--moe-fp4 takes"):
        fp4_b12x.set_moe_fp4("int4")


def _fused_moe_stub(inter=22, act="gelu_tanh", ep=1):
    from fluxserve.backend.layers.moe.fused_moe_triton.layer import FusedMoE
    from fluxserve.backend.layers.moe.moe_runner import MoeRunnerConfig
    from fluxserve.backend.layers.quantization.unquant import UnquantizedFusedMoEMethod

    m = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(m)
    method = UnquantizedFusedMoEMethod()
    m.quant_method = method
    m.moe_ep_size, m.moe_tp_size, m.num_fused_shared_experts = ep, 1, 0
    m.top_k, m.intermediate_size_per_partition = 2, inter
    m.moe_runner_config = MoeRunnerConfig(activation=act, routed_scaling_factor=None)
    m.w13_weight = torch.nn.Parameter(torch.randn(3, 2 * inter, 128, dtype=torch.bfloat16), requires_grad=False)
    m.w2_weight = torch.nn.Parameter(torch.randn(3, 128, inter, dtype=torch.bfloat16), requires_grad=False)
    return m


def test_conversion_frees_the_bf16_experts(monkeypatch):
    _install_fake_flashinfer(monkeypatch, [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    model = torch.nn.ModuleDict({"a": _fused_moe_stub(), "b": _fused_moe_stub()})
    assert fp4_b12x.convert_model_moe_fp4(model, "w4a4") == 2
    for m in model.values():
        assert m.w13_weight.numel() == 0 and m.w2_weight.numel() == 0
        assert m.b12x_experts.intermediate == 128 and m.b12x_experts.activation == "gelu_tanh"
    gemma = torch.nn.ModuleDict({"e": _fused_moe_stub()})
    with pytest.raises(ValueError, match="w4a16"):
        fp4_b12x.convert_model_moe_fp4(gemma, "w4a16")
    assert gemma["e"].w13_weight.numel() > 0                  # refused before anything was freed
    silu = torch.nn.ModuleDict({"f": _fused_moe_stub(act="silu")})
    assert fp4_b12x.convert_model_moe_fp4(silu, "w4a16") == 1
    assert fp4_b12x.convert_model_moe_fp4(torch.nn.ModuleDict({"c": _fused_moe_stub()}), None) == 0
    with pytest.raises(NotImplementedError, match="split over ranks"):
        fp4_b12x.convert_model_moe_fp4(torch.nn.ModuleDict({"d": _fused_moe_stub(ep=2)}), "w4a16")


def test_conversion_releases_the_models_expert_views_and_warms_each_geometry_once(monkeypatch):
    """models/llada2.py's routed_experts_weights_of_layer kept the BF16 experts alive under --moe-fp4
    (2649 KV pages against 6504), and Diffusion-Gemma compiled 69 b12x kernels while serving."""
    import gc
    import weakref

    _install_fake_flashinfer(monkeypatch, [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    model = torch.nn.ModuleDict({"a": _fused_moe_stub(), "b": _fused_moe_stub()})
    model.routed_experts_weights_of_layer = {i: [m.w13_weight.data, m.w2_weight.data] for i, m in enumerate(model.values())}
    view = weakref.ref(model.routed_experts_weights_of_layer[0][0])
    assert fp4_b12x.convert_model_moe_fp4(model, "w4a4") == 2
    gc.collect()
    assert model.routed_experts_weights_of_layer == {} and view() is None
    first, second = model["a"].b12x_experts, model["b"].b12x_experts
    counts = fp4_b12x.warm_counts(3, 2, 4096, 640)          # the fake FlashInfer has no dispatch module: 640 pairs
    assert [c["x"].shape[0] for c in first.wrapper.calls] == counts and second.wrapper.calls == []
    assert all(len(set(c["ids"][i].tolist())) == 2 for c in first.wrapper.calls[:5] for i in range(c["x"].shape[0]))
    assert fp4_b12x.release_expert_views(torch.nn.Linear(2, 2)) == 0


def test_warm_counts_cover_every_static_count_and_each_dynamic_tile():
    llada = fp4_b12x.warm_counts(256, 8, 4096, 640)          # LLaDA2.0-mini: E 256, top-8
    assert llada[:80] == list(range(1, 81))                  # micro and static kernels: one per count
    assert llada[80:] == [81, 128, 256, 480, 512, 1024, 1536, 2048, 3072, 4096]   # tiles 16 / 32 / 64 / 128
    gemma = fp4_b12x.warm_counts(128, 8, 4096, 640)          # Diffusion-Gemma: E 128, top-8
    assert gemma[80:] == [81, 128, 240, 256, 512, 768, 1024, 1536, 2048, 4096]
    assert fp4_b12x.warm_counts(128, 8, 32, 640) == list(range(1, 33))   # a workspace below the cutover
    assert fp4_b12x.warm_counts(8, 2, 4, 640) == [1, 2, 3, 4]


def test_the_workspace_holds_the_largest_graph_and_the_step_budget():
    """128 LLaDA rows of 64 and 32 Gemma canvases of 256 make 8192 tokens a forward, inside the
    decode graphs, where the functional fallback is refused; the old workspace held 4096."""
    ns = types.SimpleNamespace
    llada = ns(cuda_graph_capture_batch_sizes=tuple(range(2, 129, 2)), block_length=64, enable_prefill_cuda_graph=False,
               cuda_graph_capture_sizes=(65536,))
    assert fp4_b12x.workspace_tokens(llada, 8192) == 8192
    assert fp4_b12x.workspace_tokens(llada, 4096) == 8192                      # the graph decides, not the budget
    gemma = ns(cuda_graph_capture_batch_sizes=(1, 2, 4, 8, 16, 32), block_length=256)
    assert fp4_b12x.workspace_tokens(gemma, 8192) == 8192
    agents = ns(cuda_graph_capture_batch_sizes=(1, 2, 4, 8, 16), block_length=64)
    assert fp4_b12x.workspace_tokens(agents, 4096) == 4096                     # never below the old size
    prefill = ns(cuda_graph_capture_batch_sizes=None, block_length=64, enable_prefill_cuda_graph=True,
                 cuda_graph_capture_sizes=(2048, 6144))
    assert fp4_b12x.workspace_tokens(prefill, 0) == 6144


def test_the_conversion_fails_when_the_bf16_experts_stay_allocated():
    gib = 2**30
    bf16, nvfp4, rest = int(28.50 * gib), int(8.02 * gib), 4 * gib       # LLaDA2.0-mini's experts
    fp4_b12x.check_experts_freed(rest + bf16, rest + nvfp4 + gib // 2, bf16, nvfp4)          # freed, a workspace
    with pytest.raises(RuntimeError, match="still allocated"):
        fp4_b12x.check_experts_freed(rest + bf16, rest + bf16 + nvfp4 + gib // 2, bf16, nvfp4)   # the experts-kept-alive case


def test_conversion_refuses_another_flashinfer_or_gpu(monkeypatch):
    fi = _install_fake_flashinfer(monkeypatch, [])
    fi.__version__ = "0.7.0"
    with pytest.raises(RuntimeError, match="FlashInfer"):
        fp4_b12x.convert_model_moe_fp4(torch.nn.ModuleDict({"a": _fused_moe_stub()}), "w4a16")
    fi.__version__ = fp4_b12x._FLASHINFER_VERSION
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 0))
    with pytest.raises(RuntimeError, match="SM120"):
        fp4_b12x.convert_model_moe_fp4(torch.nn.ModuleDict({"a": _fused_moe_stub()}), "w4a16")


def test_the_bf16_backend_runs_bf16_experts_only(monkeypatch):
    for name in ("_MODE", "_BACKEND", "_BF16_BACKEND", "_AUTOTUNE_CACHE", "_MAX_NUM_TOKENS"):
        monkeypatch.setattr(fp4_b12x, name, getattr(fp4_b12x, name))      # restored after the test
    with pytest.raises(ValueError, match="runs BF16 experts"):
        fp4_b12x.set_moe_fp4("w4a4", backend="cutlass", bf16_backend="cutlass")
    with pytest.raises(ValueError, match="--moe-bf16-backend takes"):
        fp4_b12x.set_moe_fp4(None, bf16_backend="cuda")
    fp4_b12x.set_moe_fp4(None, 8192, bf16_backend="cutlass", autotune_cache="t.json")
    assert fp4_b12x.converts_experts() and fp4_b12x.moe_bf16_backend() == "cutlass"
    assert fp4_b12x._AUTOTUNE_CACHE == "t.json" and fp4_b12x._MAX_NUM_TOKENS == 8192
    fp4_b12x.set_moe_fp4(None)
    assert not fp4_b12x.converts_experts() and fp4_b12x._AUTOTUNE_CACHE is None


def test_cutlass_bf16_experts_run_the_layer_s_moe_unquantized(monkeypatch):
    """--moe-bf16-backend cutlass: the kernel reads FC1 as [up; gate], so the experts hand it a swapped copy (the fake
    kernel computes the MoE in that order and must give the layer's own function); no quantization scales, the routing
    scaled and the ids in int32; FC2 is the layer's tensor."""
    fi = _install_fake_flashinfer(monkeypatch, [])
    torch.manual_seed(0)
    E, H, inter, T, K = 3, 16, 6, 5, 2
    w13 = torch.randn(E, 2 * inter, H, dtype=torch.bfloat16)
    w2 = torch.randn(E, H, inter, dtype=torch.bfloat16)
    experts = fp4_b12x.CutlassBf16Experts(w13=w13, w2=w2, intermediate=inter, top_k=K, activation="gelu_tanh")
    assert torch.equal(experts.w1[:, :inter], w13[:, inter:]) and torch.equal(experts.w1[:, inter:], w13[:, :inter])
    assert experts.w2.data_ptr() == w2.data_ptr() and experts.nbytes == (w13.numel() + w2.numel()) * 2
    x = torch.randn(T, H, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (T, K))
    tw = torch.rand(T, K)
    out = experts.run(x, tw, ids, routed_scaling_factor=2.5)
    call = fi.cutlass_calls[-1]
    assert call["scales"] == [] and call["fc1"] is experts.w1 and call["fc2"] is experts.w2
    assert call["activation"] == fi.ActivationType.GegluTanh and call["ids"].dtype == torch.int32
    assert torch.allclose(call["weights"], tw * 2.5) and call["output_dtype"] == torch.bfloat16
    ref = moe_reference(x, w13, w2, ids, tw * 2.5, "gelu_tanh")
    assert float((out.float() - ref).norm() / ref.norm()) < 1e-2                # the output is BF16
    assert experts.run(x[:0], tw[:0], ids[:0]).shape == (0, H) and len(fi.cutlass_calls) == 1
    with pytest.raises(ValueError, match="BF16 or FP16"):
        fp4_b12x.CutlassBf16Experts(w13=w13.float(), w2=w2.float(), intermediate=inter, top_k=K, activation="silu")
    with pytest.raises(ValueError, match="activation"):
        fp4_b12x.CutlassBf16Experts(w13=w13, w2=w2, intermediate=inter, top_k=K, activation="relu2")


def test_a_forwards_cutlass_moe_calls_reuse_its_first_calls_tactics(monkeypatch):
    """FlashInfer's wrapper looks its tactics up in the autotuner at every call; every layer of a forward has the same
    shapes, so the first call of a token count records them and the others pass them as profile_ids (no lookup). A
    new token count looks up again; nothing is recorded while the autotuner tunes."""
    fi = _install_fake_flashinfer(monkeypatch, [])
    tuner = fi.AutoTuner
    E, H, inter, K = 3, 16, 6, 2
    layers = [fp4_b12x.CutlassBf16Experts(w13=torch.randn(E, 2 * inter, H, dtype=torch.bfloat16),
                                          w2=torch.randn(E, H, inter, dtype=torch.bfloat16), intermediate=inter,
                                          top_k=K, activation="gelu_tanh") for _ in range(3)]

    def forward(tokens):
        x = torch.randn(tokens, H, dtype=torch.bfloat16)
        ids, tw = torch.randint(0, E, (tokens, K)), torch.rand(tokens, K)
        return [layer.run(x, tw, ids) for layer in layers]

    outs = forward(5)
    assert tuner.lookups == 2                                       # the first layer's two lookups only
    assert [c["tactics"] for c in fi.cutlass_calls] == [[105, 205]] * 3
    for layer, out in zip(layers, outs):                            # the replayed tactics change nothing else
        assert out.shape == (5, H)
    forward(5)
    assert tuner.lookups == 2                                       # the next forward of 5 tokens: none
    forward(7)
    assert tuner.lookups == 4 and fi.cutlass_calls[-1]["tactics"] == [107, 207]
    tuner.is_tuning_mode = True                                     # the warm-up's tuning: every call looks up
    try:
        forward(9)
        assert tuner.lookups == 10 and not any(k[1] == 9 for k in fp4_b12x._TACTICS)
    finally:
        tuner.is_tuning_mode = False


def _cutlass_gpu(monkeypatch, capability=(10, 0), max_tokens=8):
    fi = _install_fake_flashinfer(monkeypatch, [])
    for name in ("_MODE", "_BACKEND", "_BF16_BACKEND", "_AUTOTUNE_CACHE"):
        monkeypatch.setattr(fp4_b12x, name, getattr(fp4_b12x, name))
    monkeypatch.setattr(fp4_b12x, "_MAX_NUM_TOKENS", max_tokens)
    cap = {"v": capability}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap["v"])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return fi, cap


def test_bf16_cutlass_conversion_keeps_the_experts_memory_and_warms_with_the_tactics_file(monkeypatch):
    fi, _ = _cutlass_gpu(monkeypatch)
    fp4_b12x.set_moe_fp4(None, 8, bf16_backend="cutlass", autotune_cache="/tmp/tactics.json")
    model = torch.nn.ModuleDict({"a": _fused_moe_stub(), "b": _fused_moe_stub()})
    w2_a = model["a"].w2_weight.data
    assert fp4_b12x.converts_experts() and fp4_b12x.convert_model_moe_fp4(model) == 2
    for m in model.values():
        assert isinstance(m.b12x_experts, fp4_b12x.CutlassBf16Experts)
        assert m.w13_weight.numel() == 0 and m.w2_weight.numel() == 0
        assert m.b12x_experts.mode == "bf16" and m.b12x_experts.activation == "gelu_tanh"
    assert model["a"].b12x_experts.w2.data_ptr() == w2_a.data_ptr()          # FC2 is the layer's own tensor
    # one geometry, one warm-up: tuned over the powers of two up to the workspace, with the tactics file, then plain
    assert fi.autotune_calls == [(True, "/tmp/tactics.json")]
    assert [c["x"].shape[0] for c in fi.cutlass_calls] == [1, 2, 4, 8] * 2
    assert {c["tune_max"] for c in fi.cutlass_calls} == {8}


def test_each_kernel_family_takes_its_gpus(monkeypatch):
    """b12x (and W4A16): SM120 only, with the way to run on a B200 in the message; the CUTLASS NVFP4 MoE: SM100 and
    SM120; the CUTLASS BF16 MoE: SM90 as well. The b12x workspace's FlashInfer pin does not bind the CUTLASS experts."""
    fi, cap = _cutlass_gpu(monkeypatch)

    def stub():
        return torch.nn.ModuleDict({"a": _fused_moe_stub(inter=128)})     # NVFP4 needs columns % 64

    monkeypatch.setattr(fp4_b12x, "_BACKEND", "b12x")
    with pytest.raises(RuntimeError, match="--moe-fp4-backend cutlass"):
        fp4_b12x.convert_model_moe_fp4(stub(), "w4a4")
    fi.__version__ = "0.7.0"
    monkeypatch.setattr(fp4_b12x, "_BACKEND", "cutlass")
    model = stub()
    assert fp4_b12x.convert_model_moe_fp4(model, "w4a4") == 1                # W4A4 on the CUTLASS MoE of a B200
    assert isinstance(model["a"].b12x_experts, fp4_b12x.CutlassFp4Experts)
    assert fi.cutlass_calls[-1]["fc1"].dtype == torch.long and len(fi.cutlass_calls[-1]["scales"]) == 6
    cap["v"] = (9, 0)
    with pytest.raises(RuntimeError, match="SM100"):
        fp4_b12x.convert_model_moe_fp4(stub(), "w4a4")
    monkeypatch.setattr(fp4_b12x, "_BACKEND", "b12x")
    monkeypatch.setattr(fp4_b12x, "_BF16_BACKEND", "cutlass")
    assert fp4_b12x.convert_model_moe_fp4(stub()) == 1                       # BF16 on the CUTLASS MoE of an H100
    cap["v"] = (8, 0)
    with pytest.raises(RuntimeError, match="SM90"):
        fp4_b12x.convert_model_moe_fp4(stub())


def test_the_method_dispatches_to_the_nvfp4_experts():
    from fluxserve.backend.layers.moe.topk import StandardTopKOutput

    m = _fused_moe_stub()
    m.moe_runner_config.routed_scaling_factor = 2.5
    seen = {}

    class _Experts:
        def run(self, x, weights, ids, scale):
            seen.update(x=x, weights=weights, ids=ids, scale=scale)
            return x + 1

    m.b12x_experts = _Experts()
    m.quant_method.moe_runner_config = m.moe_runner_config
    x = torch.zeros(2, 64)
    topk = StandardTopKOutput(torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, 3))
    dispatch = types.SimpleNamespace(hidden_states=x, topk_output=topk)
    out = m.quant_method.forward_cuda(m, dispatch)
    assert torch.equal(out.hidden_states, x + 1) and seen["scale"] == 2.5 and seen["ids"] is topk.topk_ids


def test_the_flag_reaches_the_server_args():
    from fluxserve.backend.utils.server_args import ServerArgs

    assert ServerArgs.__dataclass_fields__["moe_fp4"].default is None
    assert ServerArgs.__dataclass_fields__["moe_bf16_backend"].default == "triton"
    assert ServerArgs.__dataclass_fields__["moe_autotune_cache"].default is None
    src = open(sys.modules["fluxserve.cli.launch"].__file__ if "fluxserve.cli.launch" in sys.modules
               else __import__("fluxserve.cli.launch", fromlist=["x"]).__file__).read()
    assert '"--moe-fp4"' in src and "moe_fp4=args.moe_fp4" in src
    assert '"--moe-bf16-backend"' in src and "moe_bf16_backend=str(args.moe_bf16_backend)" in src
    assert '"--moe-autotune-cache"' in src and "moe_autotune_cache=args.moe_autotune_cache" in src


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _dequantize(w, scale_2):
    """The NVFP4 weights b12x reads, back in FP32: the same payload with linear-layout scales (FlashInfer's quantizer)."""
    from flashinfer.fp4_quantization import fp4_quantize

    lut = torch.tensor(_E2M1, device=w.device)
    out = []
    for e in range(w.shape[0]):
        q, sf = fp4_quantize(w[e], global_scale=(1.0 / scale_2[e]).reshape(1).float(), sf_vec_size=16,
                             is_sf_swizzled_layout=False)
        m, k = w[e].shape
        vals = torch.stack([lut[(q & 0x0F).long()], lut[(q >> 4).long()]], dim=-1).reshape(m, k)
        sc = sf.view(torch.float8_e4m3fn).float().reshape(m, k // 16)
        out.append((vals.reshape(m, k // 16, 16) * sc.unsqueeze(-1)).reshape(m, k) * scale_2[e])
    return torch.stack(out)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                    reason="b12x runs on SM120 / SM121")
@pytest.mark.parametrize("inter,act", [(704, "gelu_tanh"), (512, "silu")])
def test_b12x_experts_match_the_dequantized_reference_on_sm120(inter, act, monkeypatch):
    """The integration on the real kernel: layout, padding, scales and the shared workspace give W4A16 the FP32 result
    of the dequantized NVFP4 weights (relative L2 <= 2e-2), and W4A4 a finite one. W4A16 runs where FlashInfer's W4A16
    path takes the activation (0.6.18: silu; gelu_tanh is refused there), W4A4 everywhere."""
    monkeypatch.setattr(fp4_b12x, "_WORKSPACES", {})
    torch.manual_seed(0)
    E, H, T, K = 8, 256, 64, 2
    w13 = (torch.randn(E, 2 * inter, H, device="cuda") * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(E, H, inter, device="cuda") * 0.05).to(torch.bfloat16)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    tw, ids = torch.topk(torch.softmax(torch.randn(T, E, device="cuda"), dim=-1), K, dim=-1)
    tw, ids = (tw / tw.sum(-1, keepdim=True)).float(), ids.to(torch.int32)
    for mode in ("w4a16", "w4a4"):
        if mode == "w4a16" and act not in fp4_b12x.w4a16_activations():
            with pytest.raises(ValueError, match="w4a16"):
                fp4_b12x.B12xExperts(w13=w13, w2=w2, intermediate=inter, top_k=K, activation=act, mode=mode)
            continue
        experts = fp4_b12x.B12xExperts(w13=w13, w2=w2, intermediate=inter, top_k=K, activation=act, mode=mode)
        out = experts.run(x, tw, ids, routed_scaling_factor=2.5).float()
        assert torch.isfinite(out).all(), mode
        if mode == "w4a16":
            w13_b, w2_b = fp4_b12x.prepare_b12x_layout(w13, w2, inter)
            ref = moe_reference(x.float().cpu(), _dequantize(w13_b, experts.w1_alpha).cpu(),
                                _dequantize(w2_b, experts.w2_alpha).cpu(), ids.cpu(), tw.cpu() * 2.5, act,
                                gate_first=False)
            err = float((out.cpu() - ref).norm() / ref.norm())
            assert err <= 2e-2, err


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                    reason="b12x runs on SM120 / SM121")
def test_the_warm_up_runs_the_real_kernels_on_sm120(monkeypatch):
    """warm() on the real kernel, with a workspace of 4 tokens (counts 1-4: the micro and static kernels)."""
    monkeypatch.setattr(fp4_b12x, "_WORKSPACES", {})
    monkeypatch.setattr(fp4_b12x, "_MAX_NUM_TOKENS", 4)
    torch.manual_seed(0)
    w13 = (torch.randn(8, 1024, 256, device="cuda") * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(8, 256, 512, device="cuda") * 0.05).to(torch.bfloat16)
    experts = fp4_b12x.B12xExperts(w13=w13, w2=w2, intermediate=512, top_k=2, activation="silu", mode="w4a4")
    assert experts.warm() == 4


_CUTLASS_GPU = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (10, 12)


@pytest.mark.skipif(not _CUTLASS_GPU, reason="FlashInfer's CUTLASS MoE, BF16 and NVFP4: SM100 or SM120")
@pytest.mark.parametrize("inter,act", [(704, "gelu_tanh"), (512, "silu")])
def test_cutlass_experts_match_the_reference_on_the_gpu(inter, act, monkeypatch, tmp_path):
    """The real kernel: the BF16 experts give the FP32 MoE of the layer's weights (relative L2 <= 1e-2: BF16 inputs and
    activations), the NVFP4 W4A4 experts a result near it (<= 0.3: weights and activations in E2M1); the warm-up runs
    every bucket and keeps its tactics in the file."""
    monkeypatch.setattr(fp4_b12x, "_MAX_NUM_TOKENS", 64)
    monkeypatch.setattr(fp4_b12x, "_AUTOTUNE_CACHE", str(tmp_path / "tactics.json"))
    torch.manual_seed(0)
    E, H, T, K = 8, 256, 64, 2
    w13 = (torch.randn(E, 2 * inter, H, device="cuda") * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(E, H, inter, device="cuda") * 0.05).to(torch.bfloat16)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    tw, ids = torch.topk(torch.softmax(torch.randn(T, E, device="cuda"), dim=-1), K, dim=-1)
    tw, ids = (tw / tw.sum(-1, keepdim=True)).float(), ids.to(torch.int32)
    ref = moe_reference(x.float().cpu(), w13.float().cpu(), w2.float().cpu(), ids.cpu(), tw.cpu() * 2.5, act)
    bf16 = fp4_b12x.CutlassBf16Experts(w13=w13, w2=w2, intermediate=inter, top_k=K, activation=act)
    err = float((bf16.run(x, tw, ids, routed_scaling_factor=2.5).float().cpu() - ref).norm() / ref.norm())
    assert err <= 1e-2, err
    assert bf16.warm() == 7                                                  # 1, 2, 4, ..., 64 tokens
    assert (tmp_path / "tactics.json").is_file()
    # a forward's later calls pass the recorded tactics (profile_ids): the same kernels, the same bits
    monkeypatch.setattr(fp4_b12x, "_TACTICS", {})
    first = bf16.run(x, tw, ids, routed_scaling_factor=2.5)
    assert len(fp4_b12x._TACTICS) == 1
    again = bf16.run(x, tw, ids, routed_scaling_factor=2.5)
    assert torch.equal(first, again)
    w4a4 = fp4_b12x.CutlassFp4Experts(w13=w13, w2=w2, intermediate=inter, top_k=K, activation=act)
    out4 = w4a4.run(x, tw, ids, routed_scaling_factor=2.5).float().cpu()
    assert torch.isfinite(out4).all()
    err4 = float((out4 - ref).norm() / ref.norm())
    assert err4 <= 0.3, err4
