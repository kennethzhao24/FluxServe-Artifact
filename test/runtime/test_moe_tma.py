"""TMA in the fused MoE (configs/README.md).

Table keys choose how the GEMMs read through TMA:
- USE_TMA_B (ours, either GEMM): only B, the weights, through TMA;
- USE_TMA (SGLang's, the down GEMM): A and B through TMA, A in the order of the sort, padded per block.
  For silu the activation writes that order itself (flux_kernel's silu_and_mul_sorted). Without that op,
  the first GEMM writes it instead and the activation runs over every row (SGLang's layout).
The tiles and the order of the K loop never change, so every mode must give the bits of the same table
without TMA, eagerly and under a CUDA graph. The GPU tests need sm_90 or later and Triton tensor descriptors
(DeltaAI's GH200)."""

import json

import pytest
import torch
import triton

pytest.importorskip("flux_kernel")

from fluxserve.backend.layers.moe.fused_moe_triton import fused_moe as fm
from fluxserve.backend.layers.moe.fused_moe_triton import fused_moe_triton_config as cfg
from fluxserve.backend.layers.moe.fused_moe_triton.fused_moe_triton_kernels import support_tensor_descriptor
from fluxserve.backend.layers.moe.fused_moe_triton.moe_align_block_size import moe_align_block_size

E, N, K, TOPK = 256, 512, 2048, 8  # LLaDA2.0-mini: 256 experts of width 512, hidden 2048, top-8
# Entries of SGLang's H200 tables (sgl-project/sglang#35374): the first table at M = 256 and 1024, the
# down table at M = 64 and 1024. The down GEMM takes the first GEMM's BLOCK_SIZE_M.
UP = {
    "64": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 16, "num_warps": 4, "num_stages": 2},
    "1024": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
}
DOWN = {
    "64": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 3},
    "1024": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 16, "num_warps": 4, "num_stages": 3},
}
MS = [1, 64, 512, 2048]  # one position, one row of 64, 8 rows, 32 rows
# mode: (keys of the first table's entries, keys of the down table's entries)
MODES = {
    "plain": ({}, {}),
    "up_b": ({"USE_TMA_B": True}, {}),
    "down_b": ({}, {"USE_TMA_B": True}),
    "down_ab": ({}, {"USE_TMA": True}),
    "both": ({"USE_TMA_B": True}, {"USE_TMA": True}),
}

hopper = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9
    or not support_tensor_descriptor(),
    reason="needs sm_90 or later and Triton tensor descriptors",
)


def test_pop_tma(monkeypatch):
    monkeypatch.setattr(fm, "support_tensor_descriptor", lambda: True)
    for up, down, expected in [
        ({}, {}, (False, "")),
        ({"USE_TMA_B": True}, {}, (True, "")),
        ({}, {"USE_TMA_B": True}, (False, "b")),
        ({}, {"USE_TMA": True}, (False, "ab")),
        ({}, {"USE_TMA": True, "USE_TMA_B": True}, (False, "ab")),
        ({"USE_TMA_B": True}, {"USE_TMA": False}, (True, "")),
    ]:
        config, down_config = {"BLOCK_SIZE_M": 16, **up}, {"BLOCK_SIZE_M": 16, **down}
        assert fm._pop_tma(config, down_config, quantized=False) == expected
        assert set(config) == set(down_config) == {"BLOCK_SIZE_M"}  # never kernel arguments
    assert fm._pop_tma({"USE_TMA_B": True}, None, quantized=False) == (True, "")
    assert fm._pop_tma({"USE_TMA_B": True}, {"USE_TMA": True}, quantized=True) == (False, "")
    monkeypatch.setattr(fm, "support_tensor_descriptor", lambda: False)
    assert fm._pop_tma({"USE_TMA_B": True}, {"USE_TMA": True}, quantized=False) == (False, "")


def _tables(root, up_keys, down_keys):
    table = root / "configs" / f"triton_{triton.__version__.replace('.', '_')}"
    table.mkdir(parents=True)
    up = {m: {**entry, **up_keys} for m, entry in UP.items()}
    down = {m: {**entry, **down_keys} for m, entry in DOWN.items()}
    (table / cfg.get_config_file_name(E, N, None)).write_text(json.dumps(up))
    (table / cfg.get_config_file_name(E, N, None, down_moe=True)).write_text(json.dumps(down))
    return root


def _weights():
    g = torch.Generator(device="cuda").manual_seed(7)
    w1 = torch.randn(E, 2 * N, K, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    w2 = torch.randn(E, K, N, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    return w1.contiguous(), w2.contiguous()


def _inputs(M):
    g = torch.Generator(device="cuda").manual_seed(M)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
    w, ids = torch.topk(torch.rand(M, E, device="cuda", generator=g), TOPK, dim=1)
    return x, (w / w.sum(dim=1, keepdim=True)).float(), ids.to(torch.int32)


def _run(root, monkeypatch, fn):
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(root))
    cfg.get_moe_configs.cache_clear()
    try:
        return fn()
    finally:
        cfg.get_moe_configs.cache_clear()


def _bits(t):
    return t.view(torch.int16)


@hopper
def test_silu_and_mul_sorted_gives_silu_and_muls_rows():
    from flux_kernel.ops import silu_and_mul, silu_and_mul_sorted

    g = torch.Generator(device="cuda").manual_seed(3)
    for M, bm in [(1, 16), (64, 16), (512, 32), (2048, 64)]:
        ids = torch.topk(torch.rand(M, E, device="cuda", generator=g), TOPK, dim=1)[1].to(torch.int32)
        sids, eids, ntpp = moe_align_block_size(ids, bm, E)
        x = torch.randn(M * TOPK, 2 * N, device="cuda", dtype=torch.bfloat16, generator=g) * 4
        plain = torch.empty(M * TOPK, N, device="cuda", dtype=torch.bfloat16)
        silu_and_mul(x, plain)
        rows = M * TOPK + min(M * TOPK, E + 1) * (bm - 1)
        out = torch.full((rows, N), float("nan"), device="cuda", dtype=torch.bfloat16)
        silu_and_mul_sorted(x, out, sids, ntpp, M * TOPK)
        n = int(ntpp.item())
        assert n <= rows
        pos = torch.arange(n, device="cuda")
        valid = sids[:n] < M * TOPK
        assert torch.equal(_bits(out[pos[valid]]), _bits(plain[sids[:n][valid].long()])), M
        assert out[pos[~valid]].isnan().all() and out[n:].isnan().all(), M  # padding and the tail untouched


@hopper
@pytest.mark.parametrize("mode", [m for m in MODES if m != "plain"])
def test_every_tma_mode_gives_the_same_bits(mode, tmp_path, monkeypatch):
    w1, w2 = _weights()
    calls = []
    invoke = fm.invoke_fused_moe_kernel

    def recording(*args, **kwargs):
        calls.append({k: kwargs.get(k, False) for k in ("a_use_tma", "b_use_tma", "c_sorted")})
        return invoke(*args, **kwargs)

    monkeypatch.setattr(fm, "invoke_fused_moe_kernel", recording)
    tma, plain = _tables(tmp_path / mode, *MODES[mode]), _tables(tmp_path / "plain", *MODES["plain"])
    up_b, down = bool(MODES[mode][0]), ("ab" if "USE_TMA" in MODES[mode][1] else "b" if MODES[mode][1] else "")
    expected = [
        {"a_use_tma": False, "b_use_tma": up_b, "c_sorted": False},
        {"a_use_tma": down == "ab", "b_use_tma": bool(down), "c_sorted": False},
    ]
    for M in MS:
        x, tw, ids = _inputs(M)
        call = lambda: fm.fused_experts_impl(x, w1, w2, tw, ids, inplace=False, activation="silu")
        calls.clear()
        y_tma = _run(tma, monkeypatch, call)
        assert calls == expected, (M, calls)
        calls.clear()
        y = _run(plain, monkeypatch, call)
        assert all(not any(c.values()) for c in calls), M
        torch.cuda.synchronize()
        assert torch.equal(_bits(y_tma), _bits(y)), (mode, M)


@hopper
def test_sglangs_layout_without_the_sorted_activation(tmp_path, monkeypatch):
    # An older flux_kernel: the first GEMM writes the sorted order and the activation runs over every row.
    w1, w2 = _weights()
    monkeypatch.setattr(fm, "flux_silu_and_mul_sorted", None)
    tma, plain = _tables(tmp_path / "ab", *MODES["down_ab"]), _tables(tmp_path / "plain", *MODES["plain"])
    for M in (64, 2048):
        x, tw, ids = _inputs(M)
        call = lambda: fm.fused_experts_impl(x, w1, w2, tw, ids, inplace=False, activation="silu")
        assert torch.equal(_bits(_run(tma, monkeypatch, call)), _bits(_run(plain, monkeypatch, call))), M


@hopper
@pytest.mark.parametrize("mode", ["both", "down_b"])
def test_tma_under_a_cuda_graph(mode, tmp_path, monkeypatch):
    w1, w2 = _weights()
    root = _tables(tmp_path / mode, *MODES[mode])
    M = 2048
    x, tw, ids = _inputs(M)
    call = lambda: fm.fused_experts_impl(x, w1, w2, tw, ids, inplace=False, activation="silu")
    eager = _run(root, monkeypatch, call)

    def capture():
        call()  # compile outside the capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = call()
        return graph, out

    graph, out = _run(root, monkeypatch, capture)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(eager))
