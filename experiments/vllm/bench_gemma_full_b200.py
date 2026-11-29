"""Diffusion-Gemma's full-attention layer (16 heads, 2 KV heads, head_dim 512, 256-token pages) on one SM100 GPU, per
kernel and forward size: the GPU time of one layer's attention (every kernel the path launches, from the profiler), for
  fi_native     FlashInfer's own causal / non-causal modes over the full K cache (--fused-ops mask without attn512);
  attn512       attn512 over the full K cache (--fused-ops all: what the B200 configuration runs today);
  attn512_kfv   attn512 over K from V, the 128-wide K cache (--gemma-full-k-from-v);
  mla           FA4 MLA over K from V on the flash-attn-dllm fork's 2CTA kernel (--gemma-full-k-from-v
                --gemma-full-mla), the cache read as 128-token TMA pages.
Forwards: decode, R denoising rows of a 256-token canvas each (keys per row drawn from --keys), and prefill, one row of
T fresh tokens. Prints the table and writes it to --out (JSON).

    python experiments/vllm/bench_gemma_full_b200.py --out full_b200.json
"""

from __future__ import annotations

import argparse
import json
import random

import torch
from bench_gemma_sliding_b200 import gpu_us
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg
from fluxserve.backend.layers.fused_ops import set_fused_ops

H, HKV, D, KD, PAGE, CANVAS, C = 16, 2, 512, 128, 256, 256, 0.6


def make_cache(rows: int, row_pages: int, k_from_v: bool, seed: int):
    pool = rows * row_pages
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D, key_head_dim=KD if k_from_v else None)],
        max_length=row_pages * PAGE, page_size=PAGE, dtype=torch.bfloat16, device="cuda", batch_size=rows,
        num_pages=pool)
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


def time_variants(rows, row_pages, phase, q_lens, kv_lens, iters, seed):
    q = torch.randn(sum(q_lens), H, D, device="cuda").to(torch.bfloat16)
    times = {}
    full = make_cache(rows, row_pages, False, seed)
    attention = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                scale=D ** -0.5, sliding_window=None)
    for name, spec in (("fi_native", "mask"), ("attn512", "mask,attn512")):
        set_fused_ops(spec)
        md = metadata(full, phase, q_lens, kv_lens)
        times[name] = gpu_us(lambda md=md: attention.attend(q, cache=full, metadata=md), iters)
    set_fused_ops(None)
    kfv = make_cache(rows, row_pages, True, seed)
    attention.k_from_v = C
    dg.configure_gemma_k_from_v(True, num_heads=H, num_kv_heads=HKV)
    for name, on in (("attn512_kfv", False), ("mla", True)):
        dg.configure_gemma_full_mla(on)
        md = metadata(kfv, phase, q_lens, kv_lens)
        times[name] = gpu_us(lambda md=md: attention.attend(q, cache=kfv, metadata=md), iters)
    dg.configure_gemma_full_mla(False)
    dg.configure_gemma_k_from_v(False)
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", default="1,2,4,8,12,16,24,32")
    parser.add_argument("--keys", default="300,1300", help="decode rows' key lengths, uniform in [lo, hi]")
    parser.add_argument("--prefill", default="256,512,1024,2048,4096")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if torch.cuda.get_device_capability()[0] != 10:
        raise SystemExit("an SM100 GPU is needed")
    lo, hi = (int(x) for x in args.keys.split(","))
    rng = random.Random(args.seed)
    results = {"decode": [], "prefill": []}
    for r in (int(x) for x in args.rows.split(",")):
        kv = [rng.randint(lo, hi) for _ in range(r)]
        times = time_variants(r, -(-hi // PAGE), "denoise", [CANVAS] * r, kv, args.iters, args.seed)
        results["decode"].append({"rows": r, "keys": kv, "us": times})
        print(f"decode {r:3d} rows, keys {min(kv)}-{max(kv)}: " + "  ".join(f"{k} {v:8.1f}" for k, v in times.items()),
              flush=True)
    for t in (int(x) for x in args.prefill.split(",")):
        times = time_variants(1, -(-t // PAGE), "prefill", [t], [t], args.iters, args.seed)
        results["prefill"].append({"tokens": t, "us": times})
        print(f"prefill {t:5d} tokens: " + "  ".join(f"{k} {v:8.1f}" for k, v in times.items()), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"geometry": [H, HKV, D, KD], "page": PAGE, "measured": results}, f, indent=1)


if __name__ == "__main__":
    main()
