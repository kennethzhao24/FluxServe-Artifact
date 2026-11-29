"""What moving a Diffusion-Gemma request's KV from one GPU's server to another's costs over NVLink: a feasibility
measurement for preemption across GPUs (dev_note Section 62), not a migration in the engine.

    python experiments/vllm/bench_kv_migrate_b200.py [--pages 1,2,4,8,16] [--out f.json]

Two processes on GPUs 0 and 1 stand for two data-parallel replicas. The source allocates a page pool shaped as
the engine's BF16 cache of 26B-A4B (per layer K and V of [pages, 256, heads, dim]: 25 sliding layers of 8 heads x 256,
5 full layers with K from V: K of 2 heads x 128 and V of 2 heads x 512) and hands it to the destination through CUDA
IPC (torch.multiprocessing shares the storage). The destination pulls n pages of every layer into pages of its own
pool, as a migration would, and its canvas state (256 tokens and the self-conditioning embeddings, [256, 2816] BF16)
with them:
  per_page    one copy_ per layer, K and V, per page (peer copies; 60 n copies)
  per_run     the n pages consecutive in both pools: one copy per layer, K and V (60 copies)
  staged      the source packs the n pages of every layer into one buffer (one gather kernel a layer on its GPU),
              the destination copies the buffer in one transfer and scatters it (what a migration of scattered pages
              would do with one NVLink transfer)
Times are CUDA-event medians over 20 repetitions on the destination's stream; the bytes and the achieved GB/s are
reported. Checks that the copied pages equal the source's.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch
import torch.multiprocessing as mp

PAGE = 256
SLIDING = (25, 8, 256, 256)        # layers, KV heads, K dim, V dim
FULL = (5, 2, 128, 512)


def make_pool(pages: int, device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    pool = []
    for layers, heads, kdim, vdim in (SLIDING, FULL):
        for _ in range(layers):
            k = torch.randn(pages, PAGE, heads, kdim, device=device).to(torch.bfloat16)
            v = torch.randn(pages, PAGE, heads, vdim, device=device).to(torch.bfloat16)
            pool.append((k, v))
    return pool


def page_bytes() -> int:
    total = 0
    for layers, heads, kdim, vdim in (SLIDING, FULL):
        total += layers * PAGE * heads * (kdim + vdim) * 2
    return total


def source(q_out, q_in, pages):
    torch.cuda.set_device(0)
    pool = make_pool(pages, torch.device("cuda", 0))
    canvas = torch.randint(0, 262144, (PAGE,), device="cuda:0")
    soft = torch.randn(PAGE, 2816, device="cuda:0").to(torch.bfloat16)
    staging = torch.empty(64 * page_bytes() // 2, dtype=torch.bfloat16, device="cuda:0")
    torch.cuda.synchronize()
    q_out.put((pool, canvas, soft, staging))
    q_in.get()                                     # keep the storage alive until the destination is done


def _time(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def destination(args):
    q_out, q_in = mp.Queue(), mp.Queue()
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=source, args=(q_out, q_in, args.pool_pages))
    proc.start()
    src_pool, canvas, soft, staging = q_out.get()
    torch.cuda.set_device(1)
    dev = torch.device("cuda", 1)
    can = torch.cuda.can_device_access_peer(1, 0)
    dst_pool = [(torch.empty_like(k, device=dev), torch.empty_like(v, device=dev)) for k, v in src_pool]
    dst_stage = torch.empty(staging.numel(), dtype=staging.dtype, device=dev)
    canvas_d = torch.empty_like(canvas, device=dev)
    soft_d = torch.empty_like(soft, device=dev)
    results = {"peer_access": bool(can), "page_bytes": page_bytes(), "points": []}
    gen = torch.Generator().manual_seed(0)
    for n in [int(x) for x in args.pages.split(",")]:
        src_ids = torch.randperm(args.pool_pages, generator=gen)[:n].tolist()
        dst_ids = torch.randperm(args.pool_pages, generator=gen)[:n].tolist()

        def per_page():
            for (sk, sv), (dk, dv) in zip(src_pool, dst_pool):
                for a, b in zip(src_ids, dst_ids):
                    dk[b].copy_(sk[a], non_blocking=True)
                    dv[b].copy_(sv[a], non_blocking=True)
            canvas_d.copy_(canvas, non_blocking=True)
            soft_d.copy_(soft, non_blocking=True)

        def per_run():
            for (sk, sv), (dk, dv) in zip(src_pool, dst_pool):
                dk[:n].copy_(sk[:n], non_blocking=True)
                dv[:n].copy_(sv[:n], non_blocking=True)
            canvas_d.copy_(canvas, non_blocking=True)
            soft_d.copy_(soft, non_blocking=True)

        src_idx = torch.tensor(src_ids, device="cuda:0")
        dst_idx = torch.tensor(dst_ids, device=dev)
        total_elems = n * page_bytes() // 2

        def staged():
            # gather on the source GPU (a kernel there), one peer transfer, scatter on the destination
            off = 0
            with torch.cuda.device(0):
                for sk, sv in src_pool:
                    for t in (sk, sv):
                        chunk = t.index_select(0, src_idx).reshape(-1)
                        staging[off:off + chunk.numel()].copy_(chunk)
                        off += chunk.numel()
                torch.cuda.current_stream(0).synchronize()
            dst_stage[:total_elems].copy_(staging[:total_elems], non_blocking=True)
            off = 0
            for dk, dv in dst_pool:
                for t in (dk, dv):
                    per = t[0].numel() * n
                    t.index_copy_(0, dst_idx, dst_stage[off:off + per].view(n, *t.shape[1:]))
                    off += per
            canvas_d.copy_(canvas, non_blocking=True)
            soft_d.copy_(soft, non_blocking=True)

        point = {"pages": n, "bytes": n * page_bytes() + canvas.numel() * 8 + soft.numel() * 2}
        for name, fn in (("per_page", per_page), ("per_run", per_run), ("staged", staged)):
            ms = _time(fn)
            point[name + "_ms"] = round(ms, 4)
            point[name + "_GBps"] = round(point["bytes"] / ms / 1e6, 1)
        per_page()
        torch.cuda.synchronize()
        ok = all(torch.equal(dk[b].cpu(), sk[a].cpu()) for (sk, _), (dk, _) in zip(src_pool[:3], dst_pool[:3])
                 for a, b in zip(src_ids, dst_ids))
        point["copied_equal"] = bool(ok)
        results["points"].append(point)
        print(json.dumps(point), flush=True)
    q_in.put("done")
    proc.join()
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="1,2,4,8,16")
    ap.add_argument("--pool-pages", type=int, default=64)
    ap.add_argument("--out", default="kv_migrate_b200.json")
    args = ap.parse_args()
    if torch.cuda.device_count() < 2:
        print("needs two GPUs", file=sys.stderr)
        return 1
    mp.set_start_method("spawn", force=True)
    print(f"page: {page_bytes() / 2**20:.1f} MiB over 30 layers (BF16 K and V)")
    destination(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
