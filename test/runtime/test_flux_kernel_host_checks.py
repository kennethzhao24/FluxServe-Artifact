"""CPU tests of flux-kernel's host-side checks and the shared E4M3 saturation (Triton's interpreter, float32)."""

import os

os.environ["TRITON_INTERPRET"] = "1"                    # before Triton is imported: the kernels run on the CPU

import pytest
import torch
import triton
import triton.language as tl

from flux_kernel.attention.e4m3 import e4m3_saturate


@triton.jit
def _saturate_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(y_ptr + offs, e4m3_saturate(tl.load(x_ptr + offs)))


def test_rope_returns_on_an_empty_batch_and_checks_its_layout():
    from flux_kernel.ops.rope import apply_rope_with_cos_sin_cache_inplace as rope

    cache = torch.zeros(16, 64)
    empty = torch.empty(0, 128, dtype=torch.bfloat16)
    rope(torch.empty(0, dtype=torch.long), empty, empty.clone(), 64, cache)     # the kernel divides by the tokens
    q = torch.zeros(2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="contiguous"):
        rope(torch.zeros(2, dtype=torch.long), q, q.clone(), 64, torch.zeros(64, 16).t())
    with pytest.raises(ValueError, match="contiguous heads"):
        rope(torch.zeros(2, dtype=torch.long), torch.zeros(2, 256, dtype=torch.bfloat16)[:, ::2], q.clone(), 64, cache)


def test_activation_refuses_a_row_too_narrow_for_one_thread():
    from flux_kernel.ops.activation import silu_and_mul

    x = torch.zeros(3, 8, dtype=torch.bfloat16)            # half width 4 < 8 bf16 values a thread
    with pytest.raises(ValueError, match="half width"):
        silu_and_mul(x, torch.empty(3, 4, dtype=torch.bfloat16))


def test_moe_gate_refuses_strided_logits():
    from flux_kernel.ops.moe import moe_fused_gate

    logits = torch.zeros(16, 4).t()                        # [4, 16], not row-major
    with pytest.raises(ValueError, match="contiguous"):
        moe_fused_gate(logits, torch.zeros(16), 4, 2, 2, 0, 1.0, False)


def test_e4m3_saturation_keeps_nan():
    x = torch.tensor([float("nan"), 1000.0, -1000.0, 3.5, -448.0, 448.0, 0.0, -0.0])
    y = torch.empty_like(x)
    _saturate_kernel[(1,)](x, y, BLOCK=8)
    assert torch.isnan(y[0]) and y[1:].tolist() == [448.0, -448.0, 3.5, -448.0, 448.0, 0.0, 0.0]
    # what to_e4m3's clamp gives
    assert torch.equal(torch.isnan(y), torch.isnan(x.clamp(-448.0, 448.0)))


def test_a_cuda_library_is_rebuilt_only_when_what_it_was_built_from_changes(tmp_path, monkeypatch):
    import flux_kernel.cuda.build as build

    root = tmp_path / "lib"
    (root / "csrc").mkdir(parents=True)
    (root / "csrc" / "x.cu").write_text("// x\n")
    calls = []

    def compile_or_link(cmd):
        calls.append(cmd[0])
        (tmp_path / cmd[cmd.index("-o") + 1]).write_text("built")

    arches = ["90,100a,120"]
    monkeypatch.setattr(build.subprocess, "check_call", compile_or_link)
    monkeypatch.setattr(build, "CUDA_HOME", build.CUDA_HOME or "/usr/local/cuda")
    monkeypatch.setattr(build, "resolve_cuda_arches", lambda default_arches, nvcc: tuple(arches[0].split(",")))
    monkeypatch.setattr(build, "include_paths", lambda device_type: [])
    monkeypatch.setattr(build, "library_paths", lambda device_type: [])

    def built_after(n):
        build.build_cuda_library(root, "x", force=False, verbose=False)
        return len(calls) == n

    assert built_after(2)                          # compile and link, into temporary files renamed into place
    assert sorted(p.name for p in (root / "objs").iterdir()) == ["x.build", "x.lock", "x.o", "x.so"]
    arches[0] = "120"
    assert built_after(2)                          # a build for more architectures serves fewer
    arches[0] = "120,121"
    assert built_after(4)
    (root / "csrc" / "x.cuh").write_text("// a header\n")
    assert built_after(6)                          # a header's bytes, not its time, decide
    assert (root / "objs" / "x.build").read_text().splitlines()[-1] == "arch=120,121"


def test_fi8_refuses_tables_and_ranges_it_would_misread():
    try:
        from flux_kernel.attention.sm120_fp8.paged import paged_prefill
    except ImportError as exc:                          # the kernel's CUTLASS DSL is not installed here
        pytest.skip(f"fi8 is not importable: {exc}")

    q = torch.zeros(8, 2, 64)
    pool = torch.zeros(4, 16, 1, 64)
    seqlens, cu = torch.tensor([8, 8], dtype=torch.int32), torch.tensor([0, 4, 8], dtype=torch.int32)
    table = torch.zeros(2, 8, dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous"):
        paged_prefill(q, pool, pool, q, table[:, ::2], seqlens, cu, kv_layout="NHD")
    with pytest.raises(ValueError, match="one entry a request"):
        paged_prefill(q, pool, pool, q, table, seqlens[:1], cu, kv_layout="NHD")
    # one request's pages cut from a wider table: its row stride is the wider table's, and it is contiguous
    one = table[:1, :4]
    assert one.stride(0) != one.shape[1] and one.is_contiguous()
    with pytest.raises(ValueError, match="one entry a request"):     # past the table's check
        paged_prefill(q[:4], pool, pool, q[:4], one, seqlens, cu[:2], kv_layout="NHD")
    with pytest.raises(ValueError, match="LSE"):
        paged_prefill(q, pool, pool, q, table, seqlens, cu, kv_layout="NHD", kv_tile_ranges=torch.zeros(4, 2))
