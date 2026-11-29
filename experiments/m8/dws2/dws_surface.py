"""DWS's predictor as its paper describes it, for one model: the table the DWS baseline ranks by.

Written 2026-11-10 (user: "换成L12重训并且目标换成块*步的概率表吧"). It replaces m8/c1/dws_b32.py and m8/dws/dws_model_w3.py,
whose predictor was all-MiniLM-L6-v2 regressing the log of a request's total forwards. The paper is "Denoising Surface"
(arXiv 2610.00499; read 2026-11-10 from arxiv.org/html/2610.00499; no code is released). What it states, and what this
file does where it states nothing:

  paper                                                       here
  ----------------------------------------------------------  -------------------------------------------------------
  encoder all-MiniLM-L12-v2, token embeddings pooled into     the same encoder (m8/dws2/minilm_l12), mean pooling over
  z(x) (pooling not stated); at most 512 tokens, a longer      the tokens (sentence-transformers' own for this model),
  prompt keeps its last 512                                    512 tokens kept from the end
  "the prompt text and a prompt-length feature" (how the      log(1 + prompt tokens) / 8 appended to z(x); the count is
  feature enters is not stated)                                the request's metadata.prompt_tokens, known at arrival
  block head: p_block[k] = P(n = k | x), k = 1..N_max          a linear layer on [z, length], softmax over N_max
  step head: p_step[b, t] = P(s_b = t | n >= b, x),            tanh(linear([z, length]) + an embedding of b), then a
  t = 1..B, one distribution per block (the head's layers      linear layer and a softmax over the steps; the weights
  and whether blocks share weights are not stated)             are shared across blocks (614 traces, not 100,000)
  Eq. 8: D[b, s] = (sum_{k >= b} p_block[k]) *                 the same
         (sum_{t >= s} p_step[b, t])
  Stage A: a workload head predicts T(h) = sum_b min(s_b, h)   the same loss and horizons (nu_h: the training set's
  for h in {1, 4, 8, 12, ..., B}; loss = mean over h of        standard deviation of T(h)); the head alone first, on
  SmoothL1((T^(h) - T(h)) / nu_h); the head alone for 1        the frozen encoder until its validation loss stops
  epoch, then head and all 12 layers for 20 epochs; rates      falling, then 20 epochs with the encoder; the paper's
  3e-4 (head) and 4e-5 (encoder), constant for the first       rates and schedule; batches of 16 (614 traces give 5
  half of a phase and then linear to 0; batches of 128;        batches of 128 an epoch); the checkpoint by the
  the checkpoint by the validation workload MAE                validation workload MAE
  Stage B: the Brier loss mean_{b,s} (D^[b,s] - A[b,s])^2;     the same loss, rates and schedule; the heads alone on
  4 epochs with the encoder frozen, then 4 with its top 4      the frozen encoder until the validation loss stops
  layers; rates 2e-4 (heads) and 5e-6 (encoder), a 3% warm-    falling (their 4 epochs of 100,000 traces are 1,560
  up and a cosine to 5%; batches of 256 (the checkpoint's      steps), then 4 epochs with the top 4 layers; batches of
  rule is not stated)                                          16; the checkpoint by the validation Brier loss
  optimizer, weight decay, seed: not stated                    AdamW, weight decay 0.01, seed 0
  100,000 training, 10,000 validation traces                   the model's 614 calibration traces (the set FS's
                                                               profiles come from), 1 in 10 of them for validation
  Eq. 6: C^ = alpha m + beta sum_b D[b, 1] + <K(m), D>,        this engine's fitted costs of the same form: the prefill
  K[b, s](m) = W[b, s] + delta (m - m_bar), in ms, with        a m + b m^2 / 2000 ms and a forward at context k costing
  alpha, beta, W, delta profiled on requests served alone      step + ctx k / 1000 ms, k = m + block tokens x (b - 1)
                                                               (m8/w4/in/<workload>_<name>: prefill_cost.txt,
                                                               delta.txt, ctxcost.txt; fitted from the capacity runs'
                                                               plan timing, not from requests served alone). There is
                                                               no separate cost per block (beta = 0): a block's
                                                               forwards are all in its s_b
  INT8 on one CPU core (its accuracy loss is 0.5%)             not quantised: the tables are made offline

The table's value is C^ / step, the predicted cost in forwards of one row at an empty context, prefill included. The
DWS lane (BLEND=1 BLENDW=0) ranks waiting requests by it with the paper's aging and never changes it.

Output, m8/dws/<name>_w3s/:
  prior_table_dws_surface.json   {"eval": {id: C^ / step} for the 8,000 prompts of the chat and reasoning pools,
                                  "calib": {id: the same from a model that did not train on it (2 folds)}, "meta"}.
                                  With BLENDW=0 the engine reads "calib" but does not rank by it.
  surface_eval.npz               per pool prompt: E[n], E[total steps], C^ (ms)
  report.md                      the fit's validation numbers and, where the Oracle's table of the pools exists
                                  (m5/oracle/oracle_<oracle name>.json, OT1), the ranking's accuracy on the pools.
                                  The Oracle's table is read for this report only.

    python m8/dws2/dws_surface.py <name> [--threads N] [--dry] [--smoke]
    names: llada20_b32, llada21_b32s, llada22_b32, gemma_c2k_fi8, nemotron8, nemotron14_b200
--dry: the inputs and sizes, nothing trained. --smoke: 48 traces, 1 epoch per phase, 64 pool prompts, written to a
temporary directory (a test of the code on a login node, not a result)."""
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # the tokenizer's own thread pool cannot start on a login node

# The experiments' root: this file is <root>/m8/dws2/dws_surface.py
FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ENC = f"{FS}/m8/dws2/minilm_l12"
# profile name -> (name of the cell inputs and of the Oracle's table, tokens a block, output cap in tokens)
MODELS = {"llada20_b32": ("llada20_b32", 32, 2048), "llada21_b32s": ("llada21_b32s", 32, 2048),
          "llada22_b32": ("llada22_b32", 32, 2048), "gemma_c2k_fi8": ("gemma_w3", 256, 2048),
          "nemotron8": ("nemotron8", 32, 4096),
          # Nemotron-Labs-Diffusion-14B on a B200 (the 614 of profile_nemotron14_b200.npz; the B200 runs' cap of 2,048)
          "nemotron14_b200": ("nemotron14_b200", 32, 2048)}
POOLS = {"chat": f"{FS}/data/chat/chat_eval.jsonl", "reasoning": f"{FS}/data/reasoning/reasoning_eval.jsonl"}
CALIB = f"{FS}/data/calib_all.jsonl"
MAXLEN, BATCH, SEED = 512, 16, 0
CHUNK = 64          # prompts a forward without gradients


def records(path):
    """{task id: (the user turns' text, prompt tokens)} of a request file."""
    out = {}
    for line in open(path):
        d = json.loads(line)
        text = " ".join(m["content"] for m in d["messages"] if m.get("role") == "user")
        out[d["metadata"]["task_id"]] = (text, int(d["metadata"]["prompt_tokens"]))
    return out


def costs(cell, workload):
    """(step ms, prefill a, prefill b, context ms per forward per 1,000 tokens) of a cell's fitted inputs."""
    d = f"{FS}/m8/w4/in/{workload}_{cell}"
    a, b = (float(v) for v in open(f"{d}/prefill_cost.txt").read().split()[0].split(","))
    return float(open(f"{d}/delta.txt").read().split()[0]), a, b, float(open(f"{d}/ctxcost.txt").read().split()[0])


def cost_ms(m, surface, cost, block_tokens):
    """Eq. 6 with this engine's costs. m: prompt tokens [N]; surface: D or A, [N, blocks, steps]."""
    step, a, b, ctx = cost
    m = np.asarray(m, dtype=np.float64)
    context = m[:, None] + block_tokens * np.arange(surface.shape[1])[None, :]       # tokens before block b
    forward = step + ctx * context / 1000.0                                           # ms, [N, blocks]
    return a * m + b * m * m / 2000.0 + (surface.sum(axis=2) * forward).sum(axis=1)


def activity(steps, nb, ns):
    """A[b, s] = 1 if the request ran step s of block b (b <= n, s <= s_b), for one trace's steps per block."""
    a = np.zeros((nb, ns), dtype=np.float32)
    for b, s in enumerate(steps[:nb]):
        a[b, :min(int(s), ns)] = 1.0
    return a


def kendall(a, b, n=400000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = np.random.default_rng(seed).integers(0, len(a), (n, 2))
    da, db = np.sign(a[i[:, 0]] - a[i[:, 1]]), np.sign(b[i[:, 0]] - b[i[:, 1]])
    keep = (da != 0) & (db != 0)
    return float((da[keep] * db[keep]).mean())


def main():
    name = sys.argv[1]
    cell, block_tokens, cap = MODELS[name]
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 1
    smoke = "--smoke" in sys.argv
    maxlen, batch, chunk_size = (128, 4, 4) if smoke else (MAXLEN, BATCH, CHUNK)   # a login node holds 8 GB
    out = tempfile.mkdtemp(prefix="dws_smoke_") if smoke else f"{FS}/m8/dws/{name}_w3s"
    z = np.load(f"{FS}/m5/profiles/profile_{name}.npz", allow_pickle=True)
    calib_text = records(CALIB)
    traces = {r["rid"]: [int(s) for s in r["s"]] for r in json.loads(str(z["traces"])) if r["rid"] in calib_text}
    pools = {w: records(p) for w, p in POOLS.items()}
    nb = cap // block_tokens + 1                                  # a trace has at most cap / block + 1 blocks
    ns = max(max(s) for s in traces.values())                     # the deepest block of the calibration traces
    horizons = sorted({1, ns} | set(range(4, ns + 1, 4)))
    assert max(len(s) for s in traces.values()) <= nb, "a calibration trace has more blocks than the cap allows"
    cost = {w: costs(cell, w) for w in ("chat", "reasoning", "mixed")}
    print(f"{name}: {len(traces)} calibration traces, surface {nb} blocks x {ns} steps, {len(horizons)} horizons; "
          f"pools {', '.join(f'{w} {len(p)}' for w, p in pools.items())}; step ms {cost['chat'][0]} / {cost['reasoning'][0]}"
          f"; would write {out}/prior_table_dws_surface.json{' (exists: refused)' if os.path.exists(out) and not smoke else ''}",
          flush=True)
    if "--dry" in sys.argv:
        return
    if os.path.exists(out) and not smoke:
        sys.exit(f"{out} exists: not overwritten")
    os.makedirs(out, exist_ok=True)

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(ENC)
    tok.truncation_side = "left"                                  # a long prompt keeps its last 512 tokens

    def batch_of(items):
        t = tok([text for text, _ in items], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
        return t, torch.tensor([math.log1p(n) / 8.0 for _, n in items], dtype=torch.float32)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(ENC)
            width = self.enc.config.hidden_size + 1
            self.work = torch.nn.Linear(width, len(horizons))     # Stage A: T(h) / nu_h
            self.block = torch.nn.Linear(width, nb)
            self.trunk, self.bemb, self.step = torch.nn.Linear(width, 128), torch.nn.Embedding(nb, 128), torch.nn.Linear(128, ns)

        def features(self, t, length):
            h = self.enc(**t).last_hidden_state
            mask = t["attention_mask"].unsqueeze(-1).float()
            return torch.cat([(h * mask).sum(1) / mask.sum(1).clamp(min=1), length[:, None]], dim=1)

        def surface(self, f):
            """Eq. 8 from the features: (D [N, blocks, steps], p_block [N, blocks])."""
            p_block = torch.softmax(self.block(f), dim=1)
            p_step = torch.softmax(self.step(torch.tanh(self.trunk(f)[:, None, :] + self.bemb.weight[None, :, :])), dim=2)
            reach = torch.flip(torch.cumsum(torch.flip(p_block, [1]), 1), [1])            # P(n >= b)
            deeper = torch.flip(torch.cumsum(torch.flip(p_step, [2]), 2), [2])            # P(s_b >= s | n >= b)
            return reach[:, :, None] * deeper, p_block

    def fit(train_ids, tag):
        """Stages A and B on the given traces; returns predict(items) -> (D [N, blocks, steps], p_block)."""
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        ids = list(train_ids)
        rng.shuffle(ids)
        val, tr = ids[:max(2, len(ids) // 10)], ids[max(2, len(ids) // 10):]
        item = {k: calib_text[k] for k in ids}
        act = {k: torch.tensor(activity(traces[k], nb, ns)) for k in ids}
        work = {k: torch.tensor([sum(min(s, h) for s in traces[k]) for h in horizons], dtype=torch.float32) for k in ids}
        nu = torch.stack([work[k] for k in tr]).std(0).clamp(min=1.0)
        net = Net()
        with torch.no_grad():
            net.work.bias.copy_(torch.stack([work[k] for k in tr]).mean(0) / nu)
        log = []

        @torch.no_grad()
        def feats(keys):
            net.eval()
            order = sorted(keys, key=lambda k: len(item[k][0]))
            f = {}
            for i in range(0, len(order), chunk_size):
                chunk = order[i:i + chunk_size]
                for k, row in zip(chunk, net.features(*batch_of([item[k] for k in chunk]))):
                    f[k] = row
            return torch.stack([f[k] for k in keys])

        def loss_a(f, keys):
            return torch.nn.functional.smooth_l1_loss(net.work(f), torch.stack([work[k] for k in keys]) / nu)

        def loss_b(f, keys):
            return ((net.surface(f)[0] - torch.stack([act[k] for k in keys])) ** 2).mean()

        @torch.no_grad()
        def validate(stage):
            f = feats(val)
            if stage == "A":                                      # the workload MAE: total steps, the last horizon
                return float((net.work(f)[:, -1] * nu[-1] - torch.stack([work[k] for k in val])[:, -1]).abs().mean())
            return float(loss_b(f, val))

        def heads_only(stage, params, lr, loss_fn, max_epochs):
            """The heads on the frozen encoder's features until the validation value has not improved for 10 epochs."""
            ftr = feats(tr)
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            best, state, since = None, None, 0
            for ep in range(max_epochs):
                perm = rng.permutation(len(tr))
                for i in range(0, len(perm), batch):
                    b = perm[i:i + batch]
                    opt.zero_grad()
                    loss_fn(ftr[b], [tr[j] for j in b]).backward()
                    opt.step()
                v = validate(stage)
                if best is None or v < best:
                    best, state, since = v, {k: t.clone() for k, t in net.state_dict().items() if not k.startswith("enc.")}, 0
                else:
                    since += 1
                    if since >= 10:
                        break
            net.load_state_dict(state, strict=False)
            log.append(f"{tag} stage {stage}, heads on the frozen encoder: {ep + 1} epochs, validation {best:.4f}")
            print(log[-1], flush=True)

        def joint(stage, groups, loss_fn, epochs, schedule):
            """The heads with the encoder (the groups' own rates), the checkpoint by the validation value."""
            opt = torch.optim.AdamW(groups, weight_decay=0.01)
            base = [g["lr"] for g in groups]
            total, step = epochs * math.ceil(len(tr) / batch), 0
            best, state = validate(stage), {k: t.clone() for k, t in net.state_dict().items()}
            for ep in range(epochs):
                net.train()
                perm, t0 = rng.permutation(len(tr)), time.time()
                for i in range(0, len(perm), batch):
                    keys = [tr[j] for j in perm[i:i + batch]]
                    for g, lr in zip(opt.param_groups, base):
                        g["lr"] = lr * schedule(step / total)
                    opt.zero_grad()
                    loss_fn(net.features(*batch_of([item[k] for k in keys])), keys).backward()
                    opt.step()
                    step += 1
                v = validate(stage)
                if v < best:
                    best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
                print(f"    {tag} stage {stage} epoch {ep + 1}/{epochs}: {time.time() - t0:.0f} s, validation {v:.4f}", flush=True)
            net.load_state_dict(state)
            log.append(f"{tag} stage {stage}, with the encoder: {epochs} epochs, validation {best:.4f}")

        epochs_a, epochs_b, head_max = (1, 1, 2) if smoke else (20, 4, 400)
        # Stage A: constant for the first half of a phase, then linear to zero
        heads_only("A", list(net.work.parameters()), 3e-4, loss_a, head_max)
        joint("A", [{"params": net.enc.parameters(), "lr": 4e-5}, {"params": net.work.parameters(), "lr": 3e-4}], loss_a,
              epochs_a, lambda p: 1.0 if p < 0.5 else 2.0 * (1.0 - p))
        # Stage B: a 3% warm-up and a cosine to 5% of the rate, over both of its phases in the paper; here over the
        # phase with the encoder, the heads' own phase running at the constant rate until it stops improving
        heads = [p for m in (net.block, net.trunk, net.bemb, net.step) for p in m.parameters()]
        heads_only("B", heads, 2e-4, loss_b, head_max)
        for p in net.enc.parameters():
            p.requires_grad_(False)
        top = [p for layer in net.enc.encoder.layer[-4:] for p in layer.parameters()]
        for p in top:
            p.requires_grad_(True)
        joint("B", [{"params": top, "lr": 5e-6}, {"params": heads, "lr": 2e-4}], loss_b, epochs_b,
              lambda p: p / 0.03 if p < 0.03 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (p - 0.03) / 0.97)))

        @torch.no_grad()
        def predict(items):
            net.eval()
            order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
            d = np.zeros((len(items), nb, ns), dtype=np.float32)
            pb = np.zeros((len(items), nb), dtype=np.float32)
            for i in range(0, len(order), chunk_size):
                chunk = order[i:i + chunk_size]
                surface, p_block = net.surface(net.features(*batch_of([items[j] for j in chunk])))
                d[chunk], pb[chunk] = surface.numpy(), p_block.numpy()
            return d, pb
        return predict, log

    report = [f"# DWS's surface predictor, {name} (m8/dws2/dws_surface.py)", "",
              f"{len(traces)} calibration traces, surface {nb} blocks x {ns} steps, MiniLM-L12, {threads} threads.", ""]
    ids = sorted(traces)
    if smoke:
        ids = ids[:48]
    t0 = time.time()
    predict, log = fit(ids, "all")
    report += [f"- {line}" for line in log]
    eval_ids, eval_ms, eval_n, eval_t = [], [], [], []
    for w, pool in pools.items():
        keys = sorted(pool)[:64] if smoke else sorted(pool)
        d, pb = predict([pool[k] for k in keys])
        eval_ids += keys
        eval_ms.append(cost_ms([pool[k][1] for k in keys], d, cost[w], block_tokens) / cost[w][0])
        eval_n.append((pb * np.arange(1, nb + 1)).sum(1))
        eval_t.append(d.sum((1, 2)))
        print(f"{w}: {len(keys)} prompts predicted, {time.time() - t0:.0f} s", flush=True)
    eval_cost, eval_n, eval_t = np.concatenate(eval_ms), np.concatenate(eval_n), np.concatenate(eval_t)
    np.savez(f"{out}/surface_eval.npz", ids=np.array(eval_ids), cost_forwards=eval_cost, blocks=eval_n, steps=eval_t)

    calib_cost = {}
    folds = np.random.default_rng(SEED).permutation(len(ids)) % 2
    for fold in (0, 1):                                           # each half predicted by a model of the other half
        held = [k for k, f in zip(ids, folds) if f == fold]
        p, log = fit([k for k, f in zip(ids, folds) if f != fold], f"fold {fold}")
        report += [f"- {line}" for line in log]
        d, _ = p([calib_text[k] for k in held])
        c = cost_ms([calib_text[k][1] for k in held], d, cost["mixed"], block_tokens) / cost["mixed"][0]
        calib_cost.update(zip(held, map(float, c)))
        print(f"fold {fold}: {len(held)} calibration prompts predicted, {time.time() - t0:.0f} s", flush=True)
    truth = np.array([cost_ms([calib_text[k][1]], activity(traces[k], nb, ns)[None], cost["mixed"], block_tokens)[0]
                      / cost["mixed"][0] for k in ids])
    held_pred = np.array([calib_cost[k] for k in ids])
    report += ["", f"Calibration traces, each predicted by the model of the other half ({len(ids)}): Kendall tau of the cost "
               f"{kendall(held_pred, truth):.3f}, median relative error {np.median(np.abs(held_pred - truth) / truth):.3f}."]

    oracle = f"{FS}/m5/oracle/oracle_{cell}.json"
    if os.path.exists(oracle) and not smoke:                      # the pools' measured steps (OT1): for this report only
        measured = {k: v for k, v in json.load(open(oracle)).items() if isinstance(v, list)}
        where = {k: w for w, pool in pools.items() for k in pool}
        keep = [i for i, k in enumerate(eval_ids) if k in measured]
        true_cost = np.array([cost_ms([pools[where[eval_ids[i]]][eval_ids[i]][1]], activity(measured[eval_ids[i]], nb, ns)[None],
                                      cost[where[eval_ids[i]]], block_tokens)[0] / cost[where[eval_ids[i]]][0] for i in keep])
        true_steps = np.array([sum(measured[eval_ids[i]]) for i in keep], dtype=float)
        report += ["", f"The pools, against OT1's measured steps ({len(keep)} prompts): Kendall tau of the predicted cost "
                   f"against the measured cost {kendall(eval_cost[keep], true_cost):.3f}, against the measured total steps "
                   f"{kendall(eval_cost[keep], true_steps):.3f}; of the predicted total steps against the measured "
                   f"{kendall(eval_t[keep], true_steps):.3f}; total-step MAE {np.abs(eval_t[keep] - true_steps).mean():.1f} "
                   f"(measured mean {true_steps.mean():.1f})."]
    assert (eval_cost > 0).all() and all(v > 0 for v in calib_cost.values())
    json.dump({"eval": dict(zip(eval_ids, map(float, eval_cost))), "calib": calib_cost,
               "meta": {"predictor": "DWS surface, all-MiniLM-L12-v2 (m8/dws2/dws_surface.py)", "profile": name,
                        "unit": "predicted cost in forwards of one row at an empty context, prefill included",
                        "surface": [nb, ns], "calibration_traces": len(ids), "smoke": smoke}},
              open(f"{out}/prior_table_dws_surface.json", "w"))
    open(f"{out}/report.md", "w").write("\n".join(report) + "\n")
    print("\n".join(report[4:]))
    print(f"=== {name}: table with {len(eval_ids)} evaluation and {len(calib_cost)} calibration entries in {out}; cost "
          f"median {np.median(eval_cost):.1f}, P10 {np.percentile(eval_cost, 10):.1f}, P90 {np.percentile(eval_cost, 90):.1f} "
          f"forwards; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
