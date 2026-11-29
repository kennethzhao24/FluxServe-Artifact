"""W8A8's error on a served model's own activations, layer by layer: `fluxserve launch` with --linear-fp8 w8a8, whose
conversion this script replaces by a shadow. Every linear layer the flag would convert keeps its BF16 weight and (by
always) its BF16 product in the served forward, so the server answers as a BF16 one; at every FP8_DIAG_EVERY-th forward each layer also
computes, on that call's input, the engine's W8A8 product (Fp8LinearMethod: the kernels that serve) and fp32 products
of dequantized operands, and adds to its statistics (FP8_DIAG_OUT, JSON, rewritten as the run goes):

  per layer and kind of call ("decode": rows of one block; "prefill": a forward holding a longer row), relative L2
  errors against the fp32 product of the BF16 operands:
    bf16      the BF16 GEMM itself
    w8a8      the engine's W8A8 product
    kernel    the engine's product against the fp32 product of the same quantized operands (the FP8 GEMM's own error)
    act, wgt  only the activations, only the weight quantized
    row       both quantized, the activations with one scale a token instead of one a tensor
  per token: the mean and largest relative error of w8a8 and row, tokens above 10% and 30%
  activations: the tensor's largest magnitude over its rms, the elements that land in E4M3's subnormals or at zero
  (below 2^-6 / 2^-10 after scaling to 448) and their share of the energy, and a histogram of
  log2(tensor's largest magnitude / token's largest magnitude): what one scale a tensor costs a quiet token
  weights (once): largest magnitude over rms, subnormal and zero shares, the quantized weight's relative error; for a
  QKV projection also each of q, k and v under the one scale.

End to end: a measured forward also runs with W8A8 in every shadowed layer ("all"), in the MLPs' only ("mlp"), in the
attention's only ("attn"), and in BF16 with Gaussian noise of 2.5% of each token's output added by every shadowed layer
("noise": errors of W8A8's size without its structure), each on the same inputs and the same BF16 context in the KV
cache, before the BF16 forward that is served (run last, so the cache keeps its keys and values). Per variant and kind
of call, against that BF16 forward: the relative L2 error of the final hidden states (pooled, and the mean over tokens),
and on up to 1,024 tokens of the forward the vocabulary head's distributions: tokens whose most likely token changes,
KL(BF16 || variant), tokens whose confidence crosses the 0.9 threshold either way, the mean change of the confidence,
and for the end-of-sequence token: tokens where it is the most likely in BF16, of those the ones that lose it, the
tokens that gain it, and the mean change of its log-probability where BF16 gives it at least 1%.

FP8_DIAG_SERVE=noise | all | mlp | attn | wgt | act serves that variant instead, in every forward and without
measurements: with "noise", a BF16 server whose every GEMM carries W8A8's amount of error and none of its structure (no
shared scale between a batch's rows, no error that repeats), to tell what the quantization does from what any error
of its size does; "wgt": BF16 GEMMs on the weights rounded to E4M3 and back (the same rounded model at every call, the
activations exact); "act": BF16 GEMMs on the activations rounded to E4M3 and back with each call's scale (the weights
exact).

Run without decode graphs (a graph replays no Python):

    FP8_DIAG_OUT=diag.json python diag_fp8_linear.py launch --model ... --linear-fp8 w8a8 [the server's flags]
"""

import json
import math
import os
import sys

import torch
import torch.nn.functional as F

E4M3 = torch.float8_e4m3fn
BINS = 9            # log2 ratios [0,2) [2,4) ... [14,16) [16,inf)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _block_stats(w: torch.Tensor, w8: torch.Tensor, scale: torch.Tensor, amax: float) -> dict:
    wf = w.float()
    mag = wf.abs() * (448.0 / amax)
    n = wf.numel()
    return {
        "amax": wf.abs().max().item(), "rms": wf.pow(2).mean().sqrt().item(),
        "subnormal": ((mag < 2.0 ** -6) & (mag > 0)).sum().item() / n,
        "zero": ((mag < 2.0 ** -10) & (mag > 0)).sum().item() / n,
        "rel_err": _rel(w8.float() * scale, wf),
    }


STATE = {"forward": 0, "measured": 0, "measure": False, "mode": "bf16", "every": 8, "layers": {}, "end": {},
         "out": None}
VARIANTS = ("all", "mlp", "attn", "noise")
SERVED_ONLY = ("wgt", "act")
NOISE = 0.025


class Shadow:
    """A layer's method: the BF16 product, and at measured forwards the W8A8 products beside it."""

    def __init__(self, name, weight, w8, scale, backend):
        from fluxserve.backend.layers.quantization.fp8_linear import Fp8LinearMethod

        self.name, self.weight, self.w8, self.scale = name, weight, w8, scale
        self.part = "mlp" if "mlp" in name.split(".") else "attn"
        self.rounded = None             # the E4M3 weight back in BF16, made when "wgt" is served
        self.engine = Fp8LinearMethod(w8, scale, backend)
        self.stats = STATE["layers"].setdefault(name, {"calls": {}})

    def apply(self, layer, x, bias=None):
        mode = STATE["mode"]
        if mode in ("all", self.part):
            return self.engine.apply(layer, x, bias)
        if mode == "wgt":
            if self.rounded is None:
                self.rounded = (self.w8.float() * self.scale).to(self.weight.dtype)
            return F.linear(x, self.rounded, bias)
        if mode == "act":
            from fluxserve.backend.layers.quantization.fp8_linear import (
                quantize_activation,
            )

            x8, xs = quantize_activation(x.reshape(-1, x.shape[-1]).contiguous())
            return F.linear((x8.float() * xs).to(x.dtype).view(x.shape), self.weight, bias)
        y = F.linear(x, self.weight, bias)
        if mode == "noise":
            yf = y.float()
            rms = yf.pow(2).mean(dim=-1, keepdim=True).sqrt()
            return (yf + torch.randn_like(yf) * (NOISE * rms)).to(y.dtype)
        if STATE["measure"]:
            with torch.no_grad():
                self.measure(x, y, self.engine.apply(layer, x, bias))
        return y

    def measure(self, x, y, y8):
        from fluxserve.backend.layers.quantization.fp8_linear import quantize_activation

        kind = "prefill" if x.dim() == 3 and x.shape[1] > 32 else "decode"
        s = self.stats["calls"].setdefault(kind, {"n": 0, "tokens": 0, "ref2": 0.0, "bins": [0] * BINS, "tok": {}})
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        xf, wf = flat.float(), self.weight.float()
        wq = self.w8.float() * self.scale
        x8, xs = quantize_activation(flat)
        xq = x8.float() * xs
        tok_amax = xf.abs().amax(dim=1).clamp_min(1e-30)
        xr = ((xf * (448.0 / tok_amax[:, None])).clamp_(-448.0, 448.0).to(E4M3).float()
              * (tok_amax[:, None] / 448.0))
        ref = xf @ wf.t()
        prods = {
            "bf16": y.reshape(-1, y.shape[-1]).float(), "w8a8": y8.reshape(-1, y8.shape[-1]).float(),
            "act": xq @ wf.t(), "wgt": xf @ wq.t(), "row": xr @ wq.t(),
        }
        emul = xq @ wq.t()
        s["n"] += 1
        s["tokens"] += flat.shape[0]
        s["ref2"] += ref.pow(2).sum().item()
        for key, prod in prods.items():
            s[key + "2"] = s.get(key + "2", 0.0) + (prod - ref).pow(2).sum().item()
        s["kernel2"] = s.get("kernel2", 0.0) + (prods["w8a8"] - emul).pow(2).sum().item()
        s["emul2"] = s.get("emul2", 0.0) + emul.pow(2).sum().item()
        ref_tok = ref.norm(dim=1).clamp_min(1e-30)
        for key in ("w8a8", "row"):
            e = (prods[key] - ref).norm(dim=1) / ref_tok
            t = s["tok"].setdefault(key, {"sum": 0.0, "max": 0.0, "gt10": 0, "gt30": 0})
            t["sum"] += e.sum().item()
            t["max"] = max(t["max"], e.max().item())
            t["gt10"] += (e > 0.1).sum().item()
            t["gt30"] += (e > 0.3).sum().item()
        amax = tok_amax.max().item()
        mag = xf.abs() * (448.0 / amax)
        sub = (mag < 2.0 ** -6) & (mag > 0)
        energy = xf.pow(2).sum().item()
        for key, value in (
            ("crest", amax / max(math.sqrt(energy / xf.numel()), 1e-30)),
            ("subnormal", sub.sum().item() / xf.numel()),
            ("zero", ((mag < 2.0 ** -10) & (mag > 0)).sum().item() / xf.numel()),
            ("subnormal_energy", xf[sub].pow(2).sum().item() / max(energy, 1e-30)),
            ("nonfinite", float((~torch.isfinite(xf)).sum().item())),
        ):
            s[key] = s.get(key, 0.0) + value
        s["crest_max"] = max(s.get("crest_max", 0.0), amax / max(math.sqrt(energy / xf.numel()), 1e-30))
        ratio = (torch.log2(amax / tok_amax) / 2).floor().clamp_(0, BINS - 1).long()
        counts = torch.bincount(ratio, minlength=BINS).tolist()
        s["bins"] = [a + b for a, b in zip(s["bins"], counts, strict=True)]


def end_to_end(outs: dict, ref: torch.Tensor, head: torch.Tensor, eos: int) -> None:
    """The variants' final hidden states against the BF16 forward's, and the head's distributions on a sample."""
    kind = "prefill" if ref.dim() == 3 and ref.shape[1] > 32 else "decode"
    h_ref = ref.reshape(-1, ref.shape[-1])
    pick = torch.arange(0, h_ref.shape[0], max(1, -(-h_ref.shape[0] // 1024)), device=ref.device)
    logp = F.log_softmax(F.linear(h_ref[pick], head).float(), dim=-1)
    conf, top = logp.max(dim=-1)
    ref_norm = h_ref.float().norm(dim=1).clamp_min(1e-30)
    eos_seen = logp[:, eos] > math.log(0.01)
    for mode, out in outs.items():
        s = STATE["end"].setdefault(mode, {}).setdefault(kind, {})
        h = out.reshape(-1, out.shape[-1])
        diff = (h.float() - h_ref.float()).norm(dim=1)
        logq = F.log_softmax(F.linear(h[pick], head).float(), dim=-1)
        conf_q, top_q = logq.max(dim=-1)
        for key, value in (
            ("forwards", 1), ("tokens", h.shape[0]), ("err2", diff.pow(2).sum()), ("ref2", ref_norm.pow(2).sum()),
            ("tok_rel", (diff / ref_norm).sum()), ("sampled", pick.numel()), ("flip", (top_q != top).sum()),
            ("kl", (logp.exp() * (logp - logq)).sum()),
            ("cross", ((conf >= math.log(0.9)) != (conf_q >= math.log(0.9))).sum()),
            ("conf_ref", conf.exp().sum()), ("dconf", (conf_q.exp() - conf.exp()).sum()),
            ("eos_top", (top == eos).sum()), ("eos_lost", ((top == eos) & (top_q != eos)).sum()),
            ("eos_gained", ((top != eos) & (top_q == eos)).sum()), ("eos_seen", eos_seen.sum()),
            ("eos_dlogp", (logq[:, eos] - logp[:, eos])[eos_seen].sum()),
        ):
            s[key] = s.get(key, 0.0) + float(value)


def wrap_forward(inner: torch.nn.Module, head: torch.Tensor, eos: int) -> None:
    """The transformer's forward: every STATE["every"]-th one runs the variants first, then the BF16 forward with
    the layers' own statistics."""
    orig = inner.forward

    def forward(*args, **kwargs):
        st = STATE
        st["forward"] += 1
        if st["forward"] % st["every"]:
            return orig(*args, **kwargs)
        outs = {}
        try:
            with torch.no_grad():
                for mode in VARIANTS:
                    st["mode"] = mode
                    outs[mode] = orig(*args, **kwargs)[0]
            st["mode"], st["measure"] = "bf16", True
            result = orig(*args, **kwargs)
        finally:
            st["mode"], st["measure"] = "bf16", False
        with torch.no_grad():
            end_to_end(outs, result[0], head, eos)
        st["measured"] += 1
        if st["measured"] % 5 == 0:
            dump()
        return result

    inner.forward = forward


def dump() -> None:
    st = STATE
    if not st["out"]:
        return
    tmp = st["out"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"forwards": st["forward"], "measured": st["measured"], "every": st["every"], "noise": NOISE,
                   "serve": st.get("serve"),
                   "gpu": st.get("gpu"), "end": st["end"], "layers": st["layers"]}, f)
    os.replace(tmp, st["out"])


def shadow_convert(model: torch.nn.Module) -> int:
    """convert_model_linear_fp8's layers, each with its BF16 weight kept and a Shadow method."""
    from fluxserve.backend.layers.linear import LinearBase
    from fluxserve.backend.layers.quantization import fp8_linear
    from fluxserve.backend.layers.quantization.unquant import UnquantizedLinearMethod

    backend, part = fp8_linear._FP8["backend"], fp8_linear.LAYERS[fp8_linear._FP8["layers"]]
    st = STATE
    st["gpu"] = torch.cuda.get_device_name()
    layers = 0
    for name, module in model.named_modules():
        if not isinstance(module, LinearBase) or not isinstance(module.quant_method, UnquantizedLinearMethod):
            continue
        if part is not None and part not in name.split("."):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            continue
        w8, scale = fp8_linear.quantize_weight(weight.data)
        module.quant_method = Shadow(name, weight.data, w8, scale, backend)
        amax = weight.data.float().abs().max().item()
        stats = {"shape": list(weight.shape), "all": _block_stats(weight.data, w8, scale, amax)}
        if name.endswith("qkv_proj"):       # q, then k and v of 8 heads of 128 each, under the one scale
            q = weight.shape[0] - 2048
            for key, rows in (("q", slice(0, q)), ("k", slice(q, q + 1024)), ("v", slice(q + 1024, None))):
                stats[key] = _block_stats(weight.data[rows], w8[rows], scale, amax)
        st["layers"][name]["weight"] = stats
        layers += 1
    serve = os.environ.get("FP8_DIAG_SERVE", "bf16")
    assert serve == "bf16" or serve in VARIANTS + SERVED_ONLY, serve
    if serve == "bf16":                 # NemotronLabsDiffusionLLM: the transformer, and the vocabulary head beside it
        wrap_forward(model.model, model.lm_head.weight.data, int(model.config.eos_token_id))
    st["mode"] = st["serve"] = serve
    print(f"fp8 diag: {layers} shadowed linear layers, serving {serve}, a forward in {st['every']} measured",
          flush=True)
    dump()
    return layers


def main() -> None:
    from fluxserve.backend.layers.quantization import fp8_linear
    from fluxserve.cli.app import main as cli

    st = STATE
    st["out"] = os.environ["FP8_DIAG_OUT"]
    st["every"] = int(os.environ.get("FP8_DIAG_EVERY", "8"))
    fp8_linear.convert_model_linear_fp8 = shadow_convert
    sys.argv[0] = "fluxserve"
    cli()


if __name__ == "__main__":
    main()
