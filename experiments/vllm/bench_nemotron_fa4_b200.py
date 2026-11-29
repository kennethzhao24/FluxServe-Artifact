"""Nemotron's attention on one B200: FA4PagedAttention at Nemotron-Labs-Diffusion-14B's geometry (32 heads, 8 KV heads,
head_dim 128, blocks and pages of 32 tokens, 40 layers), on the flash-attn-dllm fork's forward (rows that commit and rows
that denoise as two calls into one output; a forward's later layers replaying its first layer's compiled call) against
the path before it (flash_attn_varlen_func: two calls and a merge, the interface at every layer), BF16 and E4M3 caches.

Per forward of 40 layers, for each row count and key length:
  graph_us   the GPU time of the layers' attention, from a captured CUDA graph (decode graphs: no host time)
  eager_us   the wall time of an eager forward's attention calls, synchronised at its end (prefill and every forward
             that no graph serves: mostly host time at small row counts)
Rows "mixed": every other row commits (causal); "denoise": every row denoises (one call a layer).

    python bench_nemotron_fa4_b200.py --out nemotron_fa4_b200.json
"""

import argparse
import dataclasses
import json
import time

import torch
from fluxserve.backend.layers.attention import fa4_sm100
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention, to_e4m3
from fluxserve.backend.layers.attention.metadata import (
    build_block_diffusion_paged_metadata,
)

H, HKV, D, PAGE, LAYERS, CACHES = 32, 8, 128, 32, 40, 4
FP8 = torch.float8_e4m3fn


def _metadata(rows: int, kv: int, mixed: bool, pool: int):
    pages = kv // PAGE
    gen = torch.Generator().manual_seed(rows * 7 + kv)
    table = torch.stack([torch.randperm(pool, generator=gen)[:pages] for _ in range(rows)]).to(torch.int32).cuda()
    meta = build_block_diffusion_paged_metadata(
        phase="decode", q_offsets=torch.full((rows,), kv - PAGE), q_lens=torch.full((rows,), PAGE),
        page_table=table, max_input_len=PAGE, block_length=PAGE, page_size=PAGE)
    if mixed:
        meta = dataclasses.replace(meta, row_causal=(torch.arange(rows, device="cuda") % 2 == 0))
    return meta


def _forward(adapter, qs, caches, meta, new: bool):
    fa4_sm100._SM100["force"] = None if new else False
    try:
        return [adapter.forward_packed(qs[i % CACHES], caches[i % CACHES], meta) for i in range(LAYERS)]
    finally:
        fa4_sm100._SM100["force"] = None


def _graph_us(adapter, qs, caches, meta, new: bool, reps: int = 20) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            _forward(adapter, qs, caches, meta, new)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _forward(adapter, qs, caches, meta, new)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / reps


def _eager_us(adapter, qs, caches, rows, kv, mixed, pool, new: bool, reps: int = 10) -> float:
    times = []
    for rep in range(reps + 2):
        meta = _metadata(rows, kv, mixed, pool)        # each eager forward its own metadata, as the runner builds
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _forward(adapter, qs, caches, meta, new)
        torch.cuda.synchronize()
        if rep >= 2:
            times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2] * 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,8,32,64,128")
    ap.add_argument("--kv", default="512,2048")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert torch.cuda.get_device_capability()[0] == 10, "an SM100 GPU (B200)"
    adapter = FA4PagedAttention(AttentionForwardConfig(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                       num_key_value_groups=H // HKV, scale=D ** -0.5))
    rows_list = [int(x) for x in args.rows.split(",")]
    kv_list = [int(x) for x in args.kv.split(",")]
    pool = max(rows_list) * max(kv_list) // PAGE + 8
    results = []
    print(f"{'dtype':6} {'rows':>4} {'kv':>5} {'kind':8} {'graph old':>10} {'graph new':>10} {'eager old':>10} "
          f"{'eager new':>10}  (us per forward of {LAYERS} layers)")
    for dtype in (torch.bfloat16, FP8):
        gen = torch.Generator(device="cuda").manual_seed(0)
        caches = []
        for _ in range(CACHES):
            pair = [torch.randn(pool, PAGE, HKV, D, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(2)]
            caches.append(tuple(to_e4m3(t) if dtype == FP8 else t for t in pair))
        for rows in rows_list:
            qs = [torch.randn(rows * PAGE, H, D, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(CACHES)]
            qs = [to_e4m3(q) if dtype == FP8 else q for q in qs]
            for kv in kv_list:
                for mixed in (True, False):
                    row = {"dtype": str(dtype).replace("torch.", ""), "rows": rows, "kv": kv,
                           "kind": "mixed" if mixed else "denoise"}
                    for new in (False, True):
                        name = "new" if new else "old"
                        row[f"graph_us_{name}"] = _graph_us(adapter, qs, caches, _metadata(rows, kv, mixed, pool), new)
                        row[f"eager_us_{name}"] = _eager_us(adapter, qs, caches, rows, kv, mixed, pool, new)
                    results.append(row)
                    print(f"{row['dtype'][:6]:6} {rows:4d} {kv:5d} {row['kind']:8} {row['graph_us_old']:10.1f} "
                          f"{row['graph_us_new']:10.1f} {row['eager_us_old']:10.1f} {row['eager_us_new']:10.1f}",
                          flush=True)
            del qs
        del caches
        torch.cuda.empty_cache()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"layers": LAYERS, "geometry": [H, HKV, D, PAGE], "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
