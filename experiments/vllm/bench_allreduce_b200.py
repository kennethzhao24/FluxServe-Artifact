"""All-reduce kernels on the node's GPUs at Diffusion-Gemma's message sizes, eager and inside a CUDA graph.

    python experiments/vllm/bench_allreduce_b200.py [--world 4] [--hidden 2816] [--tokens 256,1024,...] [--out f.json]

One process per GPU. For each token count T (a forward's tokens: 256 a canvas row), a [T, hidden] BF16 tensor (and
[2, T, hidden], the dense MLP's and the experts' outputs reduced as one) is summed over the GPUs by:
  nccl            torch.distributed.all_reduce (NCCL; on NVSwitch it picks NVLS by itself)
  symm_one / symm_two / symm_multimem   torch's symmetric memory: one-shot, two-shot, NVLink SHARP multimem
  fi_trtllm_1 / fi_trtllm_2   FlashInfer's TRT-LLM IPC all-reduce (allreduce_fusion, kAllReduce), one-shot / two-shot
  fi_trtllm_norm  the same with the residual add and RMSNorm fused (kARResidualRMSNorm), for comparison
  fi_mnnvl        FlashInfer's multicast (MNNVL) all-reduce
Each kernel's result is checked against NCCL's; the time is the median of CUDA-event timings of a loop of calls,
eager and as one captured CUDA graph (what decode graphs see). A kernel that fails is reported, not fatal.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _time(fn, iters: int, graph: bool) -> float:
    """Median microseconds a call, over 5 repetitions of ``iters`` calls (one CUDA graph of them with ``graph``)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    runner = fn
    if graph:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=s):
                for _ in range(iters):
                    fn()
        torch.cuda.current_stream().wait_stream(s)
        runner = g.replay
    times = []
    for _ in range(5):
        dist.barrier()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        if graph:
            runner()
        else:
            for _ in range(iters):
                runner()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0 / iters)
    return statistics.median(times)


def worker(rank: int, world: int, init: str, args, out_path: str) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    group = dist.group.WORLD
    group_name = group.group_name
    hidden = args.hidden
    tokens = [int(t) for t in args.tokens.split(",")]
    max_tokens = 2 * max(tokens)
    device = torch.device("cuda", rank)
    results = []

    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    # ---- backends' state ----
    symm = None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        symm = symm_mem.empty(max_tokens * hidden, dtype=torch.bfloat16, device=device)
        symm_mem.rendezvous(symm, group=group_name)
    except Exception as exc:  # noqa: BLE001
        log(f"symmetric memory unavailable: {exc}")
        symm = None
    fi_ws = None
    try:
        from flashinfer.comm import create_allreduce_fusion_workspace

        fi_ws = create_allreduce_fusion_workspace(backend="trtllm", world_size=world, rank=rank,
                                                  max_token_num=max_tokens, hidden_dim=hidden, dtype=torch.bfloat16,
                                                  group=group)
    except Exception as exc:  # noqa: BLE001
        log(f"FlashInfer trtllm workspace failed: {exc}")
        traceback.print_exc()
    mn_ws = None
    if args.mnnvl:
        try:
            from flashinfer.comm import create_allreduce_fusion_workspace

            mn_ws = create_allreduce_fusion_workspace(backend="mnnvl", world_size=world, rank=rank,
                                                      max_token_num=max_tokens, hidden_dim=hidden,
                                                      dtype=torch.bfloat16)
        except Exception as exc:  # noqa: BLE001
            log(f"FlashInfer mnnvl workspace failed: {type(exc).__name__}: {exc}")
    gamma = torch.randn(hidden, device=device, dtype=torch.bfloat16)

    for rows in (1, 2):
        for t in tokens:
            n = rows * t
            gen = torch.Generator(device=device).manual_seed(1234 + rank)
            x = torch.randn(n, hidden, generator=gen, device=device, dtype=torch.bfloat16)
            ref = x.clone()
            dist.all_reduce(ref)
            mb = n * hidden * 2 / 2**20
            entry = {"tokens": t, "rows": rows, "MiB": round(mb, 2)}
            buf = x.clone()

            def nccl():
                dist.all_reduce(buf)

            cands = {"nccl": (nccl, None)}
            if symm is not None:
                sview = symm[: n * hidden].view(n, hidden)

                def symm_one():
                    return torch.ops.symm_mem.one_shot_all_reduce(sview, "sum", group_name)

                def symm_two():
                    torch.ops.symm_mem.two_shot_all_reduce_(sview, "sum", group_name)
                    return sview

                def symm_multimem():
                    torch.ops.symm_mem.multimem_all_reduce_(sview, "sum", group_name)
                    return sview

                cands.update(symm_one=(symm_one, sview), symm_two=(symm_two, sview), symm_multimem=(symm_multimem, sview))
            if fi_ws is not None:
                from flashinfer.comm import AllReduceFusionPattern, allreduce_fusion

                out = torch.empty_like(x)
                res = torch.zeros_like(x)
                res_out = torch.empty_like(x)
                norm_out = torch.empty_like(x)

                def make(oneshot):
                    def f():
                        return allreduce_fusion(input=x, workspace=fi_ws, pattern=AllReduceFusionPattern.kAllReduce,
                                                launch_with_pdl=True, output=out, use_oneshot=oneshot)
                    return f

                def fi_norm():
                    allreduce_fusion(input=x, workspace=fi_ws, pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                                     launch_with_pdl=True, residual_in=res, residual_out=res_out, norm_out=norm_out,
                                     rms_gamma=gamma, rms_eps=1e-6)
                    return res_out

                cands.update(fi_trtllm_1=(make(True), out), fi_trtllm_2=(make(False), out),
                             fi_trtllm_auto=(make(None), out), fi_trtllm_norm=(fi_norm, res_out))
            if mn_ws is not None:
                from flashinfer.comm import AllReduceFusionPattern, allreduce_fusion

                mout = torch.empty_like(x)

                def fi_mnnvl():
                    return allreduce_fusion(input=x, workspace=mn_ws, pattern=AllReduceFusionPattern.kAllReduce,
                                            launch_with_pdl=True, output=mout)

                cands["fi_mnnvl"] = (fi_mnnvl, mout)
            for name, (fn, dst) in cands.items():
                try:
                    if dst is not None and name.startswith("symm"):
                        dst.copy_(x)
                        fn()
                        got = dst
                    elif name == "nccl":
                        buf.copy_(x)
                        fn()
                        got = buf
                    else:
                        got = fn()
                        got = dst if got is None else got
                    torch.cuda.synchronize()
                    err = ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
                    if name.startswith("symm"):           # in place: refill before each timed call is not needed
                        pass
                    eager = _time(fn, args.iters, graph=False)
                    graph = None
                    try:
                        graph = _time(fn, args.iters, graph=True)
                    except Exception as exc:  # noqa: BLE001
                        log(f"  {name} T={t} rows={rows}: graph capture failed: {type(exc).__name__}: {exc}")
                    entry[name] = {"eager_us": round(eager, 1), "graph_us": None if graph is None else round(graph, 1),
                                   "max_rel_err": err}
                except Exception as exc:  # noqa: BLE001
                    entry[name] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
                    torch.cuda.synchronize()
                dist.barrier()
            results.append(entry)
            if rank == 0:
                cols = " ".join(f"{k}={v.get('graph_us') or v.get('eager_us') or 'ERR'}" for k, v in entry.items()
                                if isinstance(v, dict))
                log(f"T={t:6d} rows={rows} {mb:7.2f} MiB  {cols}")
    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=torch.cuda.device_count())
    ap.add_argument("--hidden", type=int, default=2816)
    ap.add_argument("--tokens", default="256,512,1024,2048,4096,8192,16384")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--mnnvl", action="store_true")
    ap.add_argument("--out", default="allreduce_b200.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(worker, args=(args.world, f"file://{d}/store", args, os.path.abspath(args.out)), nprocs=args.world)
    return 0


if __name__ == "__main__":
    sys.exit(main())
