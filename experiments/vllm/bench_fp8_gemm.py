"""W8A8 against BF16 linear layers at Nemotron's shapes, on the GPU it runs on (B200 = SM100: the 14B; RTX PRO 6000 =
SM120: the 8B), with the engine's own functions (fluxserve.backend.layers.quantization.fp8_linear). Per layer shape
(in -> out) and token count, GPU time in us from captured CUDA graphs of 20 calls (as decode graphs run them: no host
time):
  bf16      F.linear on the BF16 weight
  quant     the activations' quantization (one reduction, one Triton cast)
  <backend> the FP8 GEMM alone on quantized operands (--backends; scaled_mm = torch._scaled_mm, the others FlashInfer's
            bmm_fp8 backends)
  w8a8      the layer's whole W8A8 product (quant + the first backend)
and the relative L2 error of the W8A8 product against the fp32 product of the BF16 operands (random operands). The last
rows sum a transformer layer's four projections (qkv, o, gate_up, down).

    python bench_fp8_gemm.py --model 14b --out fp8_gemm.json
"""

import argparse
import json

import torch
import torch.nn.functional as F
from fluxserve.backend.layers.quantization import fp8_linear

# hidden, intermediate, q (32 heads of 128 in both: the 14B's queries are narrower than its hidden size), vocabulary;
# k and v are 8 heads of 128 each
MODELS = {
    "14b": (5120, 16384, 4096, 131072),
    "8b": (4096, 14336, 4096, 131072),
}
CALLS = 20


def _graph_us(fn, replays=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        keep = [fn() for _ in range(CALLS)]
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / (replays * CALLS))
    del keep, graph
    return sorted(times)[len(times) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="14b", choices=sorted(MODELS))
    ap.add_argument("--tokens", default="32,256,1024,2048,4096")
    ap.add_argument("--backends", default="scaled_mm,cutlass")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    hidden, inter, q, vocab = MODELS[args.model]
    layers = {"qkv": (hidden, q + 2048), "o": (q, hidden), "gate_up": (hidden, 2 * inter), "down": (inter, hidden),
              "head": (hidden, vocab)}
    backends = args.backends.split(",")
    tokens = [int(t) for t in args.tokens.split(",")]
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "torch", torch.__version__, flush=True)
    gen = torch.Generator(device="cuda").manual_seed(0)
    results, totals = [], {m: {} for m in tokens}
    for name, (k, n) in layers.items():
        w = (torch.randn(n, k, generator=gen, device="cuda") * k ** -0.5).to(torch.bfloat16)
        w8, w_scale = fp8_linear.quantize_weight(w)
        for m in tokens:
            x = torch.randn(m, k, generator=gen, device="cuda").to(torch.bfloat16)
            x8, x_scale = fp8_linear.quantize_activation(x)
            row = {"layer": name, "k": k, "n": n, "m": m}
            row["bf16"] = _graph_us(lambda: F.linear(x, w))                                  # noqa: B023
            row["quant"] = _graph_us(lambda: fp8_linear.quantize_activation(x))             # noqa: B023
            for backend in backends:
                try:
                    row[backend] = _graph_us(
                        lambda: fp8_linear._fp8_gemm(backend, x8, x_scale, w8, w_scale))    # noqa: B023
                except Exception as exc:  # noqa: BLE001
                    row[backend + "_fail"] = repr(exc)[:160]
            method = fp8_linear.Fp8LinearMethod(w8, w_scale, backends[0])
            row["w8a8"] = _graph_us(lambda: method.apply(None, x))                          # noqa: B023
            ref = x.float() @ w.float().t()
            row["w8a8_err"] = ((method.apply(None, x).float() - ref).norm() / ref.norm()).item()
            results.append(row)
            cols = ["bf16", "quant", *backends, "w8a8"]
            print(f"{name:8} {k:6d}->{n:6d} m={m:5d} " + " ".join(
                f"{c}={row[c]:8.1f}" if c in row else f"{c}=     n/a" for c in cols)
                + f"  w8a8/bf16={row['w8a8'] / row['bf16']:.2f} err={row['w8a8_err']:.4f}", flush=True)
            if name != "head":
                for c in ("bf16", "w8a8"):
                    totals[m][c] = totals[m].get(c, 0.0) + row[c]
        torch.cuda.empty_cache()
    for m in tokens:
        t = totals[m]
        print(f"layer (qkv + o + gate_up + down) m={m:5d} bf16={t['bf16']:8.1f} w8a8={t['w8a8']:8.1f} "
              f"w8a8/bf16={t['w8a8'] / t['bf16']:.2f}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "model": args.model, "results": results,
                   "layer_totals": totals}, f, indent=1)


if __name__ == "__main__":
    main()
