"""Nemotron's attention on one B200: the engine's FA4 against FlashInfer, per forward of 40 layers.

Nemotron-Labs-Diffusion-14B's geometry (32 heads, 8 KV heads, head_dim 128, pages and blocks of 32 tokens). Every row
denoises: one block of 32 queries over its whole key range, without a causal mask. That is FlashInfer's best case, one
call a layer; a forward whose rows also commit needs two FlashInfer calls (a causal and a non-causal group), while FA4
serves both kinds in one. For each row count and key length, the GPU time of the 40 layers' attention, read from a
captured CUDA graph (decode forwards run as graphs, so no host time):
  fa4_e4m3         FA4PagedAttention on the flash-attn-dllm fork, E4M3 queries and KV: the B200 engine's setting
                   (its B200 configurations leave FA4's SplitKV off, --fa4-split-kv-min-len 0)
  fa4_e4m3_s<n>    the same with each row's KV split n ways (FA4 SplitKV; n = 2, 4, 8, 16)
  fa4_bf16         FA4 in BF16
  fi_<backend>_<kv>   FlashInfer's BatchPrefillWithPagedKVCacheWrapper, BF16 queries over a BF16 or E4M3 paged cache.
                   The engine's Nemotron FlashInfer path runs backend fa2 over a BF16 cache. A backend or KV type the
                   installed FlashInfer refuses is recorded with its error.
Before the timings, FA4's and each FlashInfer backend's BF16 outputs, and FA4's with 16 splits, are compared with an
fp32 reference at one size (largest absolute difference), so that every kernel computes the same attention. FA4
returns [rows, heads, 32, head_dim] and FlashInfer [tokens, heads, head_dim]; both are compared as tokens.

    PYTHONPATH=experiments/vllm:python python bench_nemotron_attn_b200.py --out nemotron_attn_b200.json
"""

import argparse
import dataclasses
import json

import torch
from bench_nemotron_fa4_b200 import CACHES, D, FP8, H, HKV, LAYERS, PAGE, _metadata
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention, to_e4m3

BACKENDS = ("fa2", "auto", "trtllm-gen", "cutlass", "cudnn")
_WORKSPACE: list[torch.Tensor] = []


def graph_us(fn, reps: int = 20) -> float:
    """The GPU time of one call of ``fn`` (40 layers) replayed from a captured graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / reps


def fa4_fn(adapter, qs, caches, meta):
    return lambda: [adapter.forward_packed(qs[i % CACHES], caches[i % CACHES], meta) for i in range(LAYERS)]


def fa4_tokens(out: torch.Tensor) -> torch.Tensor:
    """FA4's [rows, heads, 32, head_dim] as [tokens, heads, head_dim]."""
    return out.transpose(1, 2).reshape(-1, H, D)


def reference(q: torch.Tensor, cache, meta, rows: int, kv: int) -> torch.Tensor:
    """fp32 attention of each row's 32 queries over its first ``kv`` keys, without a mask: [tokens, heads, head_dim]."""
    pages = kv // PAGE
    out = []
    for r in range(rows):
        slots = meta.page_table[r, :pages].long()
        k = cache[0][slots].reshape(kv, HKV, D).float().repeat_interleave(H // HKV, dim=1)
        v = cache[1][slots].reshape(kv, HKV, D).float().repeat_interleave(H // HKV, dim=1)
        qr = q[r * PAGE:(r + 1) * PAGE].float()
        p = torch.softmax(torch.einsum("qhd,khd->hqk", qr, k) * D ** -0.5, dim=-1)
        out.append(torch.einsum("hqk,khd->qhd", p, v))
    return torch.cat(out)


def fi_wrapper(backend: str, kv_dtype, meta, rows: int, kv: int):
    """A FlashInfer prefill wrapper planned for ``rows`` denoising rows over ``kv`` keys, with fixed buffers so that
    its runs can be captured."""
    import flashinfer

    if not _WORKSPACE:
        _WORKSPACE.append(torch.empty(512 << 20, dtype=torch.uint8, device="cuda"))
    pages = kv // PAGE
    qo_indptr = torch.arange(rows + 1, dtype=torch.int32) * PAGE
    kv_indptr = torch.arange(rows + 1, dtype=torch.int32) * pages
    kv_indices = meta.page_table[:, :pages].to(torch.int32).reshape(-1).contiguous()
    last = torch.full((rows,), PAGE, dtype=torch.int32)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _WORKSPACE[0], "NHD", use_cuda_graph=True, qo_indptr_buf=qo_indptr.cuda(), paged_kv_indptr_buf=kv_indptr.cuda(),
        paged_kv_indices_buf=kv_indices.clone(), paged_kv_last_page_len_buf=last.cuda(), backend=backend)
    wrapper.plan(qo_indptr, kv_indptr, kv_indices.cpu(), last, num_qo_heads=H, num_kv_heads=HKV, head_dim_qk=D,
                 page_size=PAGE, causal=False, q_data_type=torch.bfloat16, kv_data_type=kv_dtype, sm_scale=D ** -0.5)
    return wrapper


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,4,8,16,32,64")
    ap.add_argument("--kv", default="256,512,1024,2048,4096,8192")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert torch.cuda.get_device_capability()[0] == 10, "an SM100 GPU (B200)"
    import flashinfer

    adapter = FA4PagedAttention(AttentionForwardConfig(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                       num_key_value_groups=H // HKV, scale=D ** -0.5))
    rows_list = [int(x) for x in args.rows.split(",")]
    kv_list = [int(x) for x in args.kv.split(",")]
    pool = max(rows_list) * max(kv_list) // PAGE + 8
    gen = torch.Generator(device="cuda").manual_seed(0)
    bf16 = [tuple(torch.randn(pool, PAGE, HKV, D, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(2))
            for _ in range(CACHES)]
    e4m3 = [tuple(to_e4m3(t) for t in pair) for pair in bf16]
    caches = {"bf16": bf16, "e4m3": e4m3}

    # The same attention: every kernel's BF16 output against an fp32 reference, at 4 rows over 1,024 keys.
    meta = _metadata(4, 1024, False, pool)
    q = torch.randn(4 * PAGE, H, D, generator=gen, device="cuda").to(torch.bfloat16)
    ref = reference(q, bf16[0], meta, 4, 1024)
    checks = {"fa4": float((fa4_tokens(adapter.forward_packed(q, bf16[0], meta)).float() - ref).abs().max()),
              "fa4_s16": float((fa4_tokens(adapter.forward_packed(q, bf16[0], dataclasses.replace(meta, num_splits=16)))
                                .float() - ref).abs().max())}
    for backend in BACKENDS:
        try:
            out = fi_wrapper(backend, torch.bfloat16, meta, 4, 1024).run(q, bf16[0])
            checks[backend] = float((out.float().reshape(ref.shape) - ref).abs().max())
        except Exception as exc:  # noqa: BLE001 - a backend this FlashInfer refuses is a result
            checks[backend] = f"refused: {type(exc).__name__}: {str(exc)[:160]}"
    print(f"flashinfer {flashinfer.__version__}; largest |kernel - fp32 reference| in BF16 (4 rows, 1,024 keys; the "
          f"outputs' largest magnitude {float(ref.abs().max()):.3f}):", flush=True)
    for backend, value in checks.items():
        print(f"  {backend}: {value}", flush=True)

    results = []
    for rows in rows_list:
        q_bf16 = [torch.randn(rows * PAGE, H, D, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(CACHES)]
        q_e4m3 = [to_e4m3(x) for x in q_bf16]
        for kv in kv_list:
            meta = _metadata(rows, kv, False, pool)
            row = {"rows": rows, "kv": kv,
                   "fa4_e4m3": graph_us(fa4_fn(adapter, q_e4m3, e4m3, meta)),
                   "fa4_bf16": graph_us(fa4_fn(adapter, q_bf16, bf16, meta))}
            for n in (2, 4, 8, 16):
                try:
                    row[f"fa4_e4m3_s{n}"] = graph_us(fa4_fn(adapter, q_e4m3, e4m3, dataclasses.replace(meta, num_splits=n)))
                except Exception as exc:  # noqa: BLE001
                    row[f"fa4_e4m3_s{n}"] = f"refused: {type(exc).__name__}: {str(exc)[:120]}"
            for backend in BACKENDS:
                if not isinstance(checks.get(backend), float):
                    continue
                for kv_name, kv_dtype in (("bf16", torch.bfloat16), ("e4m3", FP8)):
                    key = f"fi_{backend}_{kv_name}"
                    try:
                        wrapper = fi_wrapper(backend, kv_dtype, meta, rows, kv)
                        cache = caches[kv_name]
                        row[key] = graph_us(lambda w=wrapper, c=cache: [w.run(q_bf16[i % CACHES], c[i % CACHES])
                                                                         for i in range(LAYERS)])
                    except Exception as exc:  # noqa: BLE001
                        row[key] = f"refused: {type(exc).__name__}: {str(exc)[:120]}"
            timed = {k: v for k, v in row.items() if k.startswith("fi_") and isinstance(v, float)}
            best = min(timed, key=timed.get) if timed else None
            row["best_fi"] = best
            row["best_fi_over_fa4_e4m3"] = timed[best] / row["fa4_e4m3"] if best else None
            fa4s = {k: v for k, v in row.items() if k.startswith("fa4_e4m3") and isinstance(v, float)}
            row["best_fa4"] = min(fa4s, key=fa4s.get)
            row["best_fi_over_best_fa4"] = timed[best] / fa4s[row["best_fa4"]] if best else None
            results.append(row)
            print(f"rows {rows:3d} kv {kv:5d}: " + ", ".join(f"{k} {v:.1f}" for k, v in fa4s.items())
                  + f", fa4_bf16 {row['fa4_bf16']:.1f}; " + ", ".join(f"{k} {v:.1f}" for k, v in timed.items())
                  + (f"; best FlashInfer {best} = {row['best_fi_over_fa4_e4m3']:.2f} x fa4_e4m3, "
                     f"{row['best_fi_over_best_fa4']:.2f} x the best FA4 ({row['best_fa4']})" if best else ""),
                  flush=True)
    faster = [(r["rows"], r["kv"], r["best_fi"], round(r["best_fi_over_fa4_e4m3"], 3)) for r in results
              if r["best_fi"] and r["best_fi_over_fa4_e4m3"] < 0.97]
    faster_split = [(r["rows"], r["kv"], r["best_fi"], r["best_fa4"], round(r["best_fi_over_best_fa4"], 3))
                    for r in results if r["best_fi"] and r["best_fi_over_best_fa4"] < 0.97]
    print(f"sizes where a FlashInfer variant is more than 3% faster than fa4_e4m3: {faster or 'none'}", flush=True)
    print(f"... and than FA4 with its best split count: {faster_split or 'none'}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"layers": LAYERS, "geometry": [H, HKV, D, PAGE], "flashinfer": flashinfer.__version__,
                   "checks": checks, "results": results, "faster_than_fa4_e4m3": faster,
                   "faster_than_best_fa4": faster_split}, f, indent=1)


if __name__ == "__main__":
    main()
