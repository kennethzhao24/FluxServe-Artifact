"""Diffusion-Gemma's sliding-window layer (16 heads, 8 KV heads, head_dim 256, window 1024, 256-token pages) on one
SM100 GPU, per kernel and forward size: the GPU time of one layer's attention (every kernel the path launches, from
the profiler), for
  fa4/<s>     the flash-attn-dllm fork's head_dim-256 2CTA kernel on the BF16 cache read as 128-token TMA pages, s KV
              splits (--gemma-sliding-attention fa4; s > 1 from a --gemma-sliding-table);
  fi_native   FlashInfer's own causal / non-causal modes with window_left (--fused-ops mask, what the B200 configuration
              runs today);
  fi_custom   FlashInfer with the custom mask (no --fused-ops mask).
Forwards: decode, R denoising rows of a 256-token canvas each (keys per row drawn from --keys), and prefill, one row of
T fresh tokens. Prints the table and writes --out, a --gemma-sliding-table with, per forward size, the faster of FA4
(its best split count) and fi_native.

    python experiments/vllm/bench_gemma_sliding_b200.py --out sliding_b200.json
"""

from __future__ import annotations

import argparse
import json
import random

import torch
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg
from fluxserve.backend.layers.fused_ops import set_fused_ops

H, HKV, D, W, PAGE, CANVAS = 16, 8, 256, 1024, 256, 256


def gpu_us(fn, iters: int) -> float:
    """Mean GPU time of ``fn`` in microseconds: every kernel it launches, summed by the profiler."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    total = 0.0
    for event in prof.key_averages():
        total += float(getattr(event, "self_device_time_total", getattr(event, "self_cuda_time_total", 0.0)))
    return total / iters


def make_cache(rows: int, row_pages: int, seed: int):
    pool = rows * row_pages
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D)], max_length=row_pages * PAGE, page_size=PAGE,
        dtype=torch.bfloat16, device="cuda", batch_size=rows, num_pages=pool)
    for t in cache.layer_paged_kv(0):
        t.normal_()
    perm = torch.randperm(pool, generator=torch.Generator().manual_seed(seed)).tolist()
    cache.set_page_tables(tuple(range(rows)), [perm[i * row_pages:(i + 1) * row_pages] for i in range(rows)])
    return cache


def metadata(cache, phase: str, q_lens, kv_lens):
    n = len(q_lens)
    return cache.build_metadata(phase=phase, seq_ids=tuple(range(n)),
                                q_offsets=tuple(kv - q for q, kv in zip(q_lens, kv_lens)), q_lens=tuple(q_lens),
                                kv_lens=tuple(kv_lens), max_q_len=max(q_lens))


def time_variants(cache, phase, q_lens, kv_lens, splits, iters):
    attention = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                scale=D ** -0.5, sliding_window=W)
    q = torch.randn(sum(q_lens), H, D, device="cuda").to(torch.bfloat16)
    times = {}
    for s in splits:
        dg.configure_gemma_sliding_attention("fa4", window=W, kv_dtype=torch.bfloat16, tma_page=128)
        dg._SLIDING["force"] = ("fa4", s)
        md = metadata(cache, phase, q_lens, kv_lens)                    # a fresh view: its split count
        try:
            times[f"fa4/{s}"] = gpu_us(lambda md=md: attention.attend(q, cache=cache, metadata=md), iters)
        finally:
            dg._SLIDING["force"] = None
    dg.configure_gemma_sliding_attention("flashinfer")
    for name, spec in (("fi_native", "mask"), ("fi_custom", None)):
        set_fused_ops(spec)
        md = metadata(cache, phase, q_lens, kv_lens)
        times[name] = gpu_us(lambda md=md: attention.attend(q, cache=cache, metadata=md), iters)
    set_fused_ops(None)
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", default="1,2,4,8,12,16,24,32")
    parser.add_argument("--keys", default="300,1300", help="decode rows' key lengths, uniform in [lo, hi]")
    parser.add_argument("--prefill", default="256,512,1024,2048,4096")
    parser.add_argument("--splits", default="1,2,4")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if torch.cuda.get_device_capability()[0] != 10:
        raise SystemExit("an SM100 GPU is needed")
    rows = [int(x) for x in args.rows.split(",")]
    lo, hi = (int(x) for x in args.keys.split(","))
    splits = [int(x) for x in args.splits.split(",")]
    rng = random.Random(args.seed)
    results = {"decode": [], "prefill": []}
    cache = make_cache(max(rows), -(-hi // PAGE), args.seed)
    for r in rows:
        kv = [rng.randint(lo, hi) for _ in range(r)]
        times = time_variants(cache, "denoise", [CANVAS] * r, kv, splits, args.iters)
        results["decode"].append({"units": r, "keys": kv, "us": times})
        print(f"decode {r:3d} rows, keys {min(kv)}-{max(kv)}: " + "  ".join(f"{k} {v:8.1f}" for k, v in times.items()),
              flush=True)
    for t in (int(x) for x in args.prefill.split(",")):
        cache = make_cache(1, -(-t // PAGE), args.seed)
        times = time_variants(cache, "prefill", [t], [t], splits, args.iters)
        results["prefill"].append({"units": -(-t // CANVAS), "tokens": t, "us": times})
        print(f"prefill {t:5d} tokens: " + "  ".join(f"{k} {v:8.1f}" for k, v in times.items()), flush=True)
    table = {"canvas": CANVAS, "geometry": [H, HKV, D, W], "decode": [], "prefill": [],
             "source": "experiments/vllm/bench_gemma_sliding_b200.py", "measured": results}
    for kind in ("decode", "prefill"):
        for entry in results[kind]:
            times = entry["us"]
            name = min((k for k in times if k.startswith("fa4/")), key=times.get)
            kernel, s = ("fa4", int(name.split("/")[1])) if times[name] < times["fi_native"] else ("flashinfer", 1)
            table[kind].append([entry["units"], kernel, s])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    print("table:", json.dumps({k: table[k] for k in ("decode", "prefill")}))


if __name__ == "__main__":
    main()
