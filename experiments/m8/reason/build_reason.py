"""The request files of three of the 2026-11-08 design's four workloads: chat, reasoning and mixed (the fourth, agent,
replays recorded sessions and has its own builder). User, 2026-11-08: "现在是chat, reasoning, mixed 和agent这四个";
"但是真实trace是llm，所以我觉得就用ShareGPT、LMSYS、GSM8K、HumanEval、MBPP 这类短 prompt就行了，最多加一个LongBench";
"主要是现在的dllm最大模型也就100B，所以不要给太复杂的任务".

Every request is a benchmark prompt, answered by the serving model itself; real traces give only arrival times, which the
schedules add later. No request uses a thinking mode: the rows carry the user's messages only, as the earlier short
workload's did.

  chat       Alpaca and LMSYS-Chat-1M, the earlier short workload's splits (data/{eval,calib}_{alpaca,lmsys}.jsonl:
             1,800 evaluation and 200 calibration prompts each), filled with ShareGPT first turns (data/sharegpt/
             sg_eval.jsonl, 6,000, filtered as vLLM's serving benchmark filters ShareGPT) to --eval-n distinct
             evaluation prompts
  reasoning  GSM8K test and BigCodeBench, the earlier short workload's splits (data/{eval,calib}_{gsm8k,bigcodebench}
             .jsonl: 1,219 / 100 and 1,026 / 114), HumanEval (the repository's prompts, repo/data/humaneval.jsonl, 164)
             and MBPP (google-research-datasets/mbpp full, all four splits, 974, with its original prompt and three
             asserts), each of the last two split 90 / 10, filled with GSM8K train problems (openai/gsm8k main/train, the
             test rows' wording) to --eval-n distinct evaluation prompts
  mixed      chat and reasoning requests 1:1 from those two pools: each evaluation row's class is drawn i.i.d. with
             probability 1/2 from a fixed seed (PASCAL, arXiv 2602.11530, builds its chat-and-reasoning scenario the same
             way), each prompt at most once; the calibration file holds the two classes in equal numbers
A prompt longer than 3,072 tokens after LLaDA2.0's rendering is dropped, as the earlier short workload's builder did. The
calibration and evaluation rows of a workload never share a prompt.

The output cap: every row carries max_tokens 2,048, and the lanes' MAXTOK sets the cap a server actually applies, as for
the earlier short workload (MAXTOK=2048 on the LLaDA models and Diffusion-Gemma, 4096 on Nemotron; the clients'
--max-tokens overrides a row's own value). metadata.prompt_tokens is LLaDA2.0's count of the server's rendering, as in the
earlier files; m8/reason/window_check.py counts each model's own.

Rows: {"messages", "max_tokens", "temperature": 0, "metadata": {"dataset", "task_id", "prompt_tokens", "workload",
"class": "chat" | "reasoning", and "entry_point" for HumanEval}}. Grading references for GSM8K (test and train), HumanEval
and MBPP are in data/reasoning/refs.jsonl, keyed by task_id (m8/reason/grade_reason.py); BigCodeBench is graded by
m8/acc/bcb_grade.py from its own dataset.

    env RAYON_NUM_THREADS=1 pyenv/sglang_0522/bin/python m8/reason/build_reason.py
writes data/{chat,reasoning,mixed}/<workload>_{eval,calib}.jsonl, data/reasoning/refs.jsonl and a STATS.md per workload.
The thinking-variant files this script wrote earlier on 2026-11-08 are in data/archive/2026-11-08_thinking/."""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

# The login node caps processes and threads per user; the Rust tokenizers start a thread pool per process unless told
# not to, and fail when the cap is reached.
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# The jobs' Hugging Face cache, whatever the login shell sets: the tokenizers and datasets must be the ones the servers
# read.
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO}/python")
from fluxserve.backend.entrypoints.prompt_utils import render_openai_messages  # noqa: E402

HUB = f"{os.environ['HF_HOME']}/hub"
SEED = 0
CAP = 2048
MAX_PROMPT_TOKENS = 3072
GSM8K_PROMPT = "Solve the following grade school math problem. Return the final answer after the reasoning.\n\n"
MBPP_PROMPT = "You are an expert Python programmer, and here is your task: {text} Your code should pass these tests:\n\n{tests}"
CHAT = ("alpaca", "lmsys", "sharegpt")
REASONING = ("gsm8k", "bigcodebench", "humaneval", "mbpp", "gsm8k_train")
DATASETS = [("openai/gsm8k", "main/train-00000-of-00001.parquet"),
            ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
            ("google-research-datasets/mbpp", "full/*.parquet")]


def snapshot(repo):
    """(revision, snapshot dir) of a dataset in the local hub cache."""
    d = glob.glob(f"{HUB}/datasets--{repo.replace('/', '--')}/snapshots/*")
    if len(d) != 1:
        raise SystemExit(f"{repo}: expected one snapshot in {HUB}, found {d}")
    return os.path.basename(d[0]), d[0]


def jsonl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def row(messages, dataset, task_id, **meta):
    return {"messages": messages, "max_tokens": CAP, "temperature": 0,
            "metadata": {"dataset": dataset, "task_id": task_id, **meta}}


def recap(r, dataset=None):
    """A source row as this design's row: the cap, the dataset name, nothing but the messages and the metadata."""
    m = dict(r["metadata"])
    m["dataset"] = dataset or m.get("dataset")
    return {"messages": r["messages"], "max_tokens": CAP, "temperature": 0, "metadata": m}


def split(items, n_calib, rng):
    """(calibration, evaluation) of a list: n_calib items drawn by rng, the rest in source order."""
    idx = set(rng.sample(range(len(items)), n_calib))
    return [x for i, x in enumerate(items) if i in idx], [x for i, x in enumerate(items) if i not in idx]


def sources():
    """{source: (calibration rows, evaluation rows)} of the fixed splits, {source: [rows]} of the pools that are split
    or drawn here, and the grading references {task_id: ref}."""
    fixed = {name: ([recap(r) for r in jsonl(f"{FS}/data/calib_{name}.jsonl")],
                    [recap(r) for r in jsonl(f"{FS}/data/eval_{name}.jsonl")])
             for name in ("alpaca", "lmsys", "gsm8k", "bigcodebench")}
    refs = {}
    gold = json.load(open(f"{FS}/m0/gsm8k_test_answers.json"))
    for r, g in zip(jsonl(f"{REPO}/data/gsm8k.jsonl"), gold):
        tid = r["metadata"]["task_id"]
        refs[tid] = {"task_id": tid, "dataset": "gsm8k", "answer": g.rsplit("####", 1)[1].strip(), "solution": g}
    pools = {"sharegpt": [recap(r, "sharegpt") for r in jsonl(f"{FS}/data/sharegpt/sg_eval.jsonl")]}
    _, d = snapshot("openai/gsm8k")
    pools["gsm8k_train"] = []
    for i, t in enumerate(pq.read_table(f"{d}/main/train-00000-of-00001.parquet").to_pylist()):
        tid = f"gsm8k_train/{i}"
        pools["gsm8k_train"].append(row([{"role": "user", "content": GSM8K_PROMPT + t["question"]}], "gsm8k_train", tid))
        refs[tid] = {"task_id": tid, "dataset": "gsm8k_train", "answer": t["answer"].rsplit("####", 1)[1].strip(),
                     "solution": t["answer"]}
    _, d = snapshot("openai/openai_humaneval")
    tests = {t["task_id"]: t for t in pq.read_table(f"{d}/openai_humaneval/test-00000-of-00001.parquet").to_pylist()}
    pools["humaneval"] = []
    for r in jsonl(f"{REPO}/data/humaneval.jsonl"):
        t = tests[r["metadata"]["task_id"]]
        pools["humaneval"].append(row(r["messages"], "humaneval", t["task_id"], entry_point=t["entry_point"]))
        refs[t["task_id"]] = {"task_id": t["task_id"], "dataset": "humaneval", "prompt": t["prompt"], "test": t["test"],
                              "entry_point": t["entry_point"], "canonical_solution": t["canonical_solution"]}
    _, d = snapshot("google-research-datasets/mbpp")
    mb = []
    for f in sorted(glob.glob(f"{d}/full/*.parquet")):
        mb += pq.read_table(f).to_pylist()
    mb.sort(key=lambda t: int(t["task_id"]))
    pools["mbpp"] = []
    for t in mb:
        tid = f"mbpp/{t['task_id']}"
        text = MBPP_PROMPT.format(text=t["text"].strip(), tests="\n".join(t["test_list"]))
        pools["mbpp"].append(row([{"role": "user", "content": text}], "mbpp", tid))
        refs[tid] = {"task_id": tid, "dataset": "mbpp", "test_list": list(t["test_list"]),
                     "test_setup_code": t["test_setup_code"], "code": t["code"]}
    return fixed, pools, refs


def fill(pool, need, calib_frac, label):
    """need evaluation rows and their calibration share, drawn from pool: (calibration, evaluation)."""
    if need <= 0:
        return [], []
    n = math.ceil(need / (1 - calib_frac))
    drawn = random.Random(f"{SEED}-{label}").sample(pool, n)
    return split(drawn, n - need, random.Random(f"{SEED}-{label}-split"))


def stats(rows, key="dataset"):
    lines = [f"| {key} | rows | prompt tokens mean | p50 | p90 | max |", "|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault(r["metadata"][key], []).append(r)
    for g in sorted(groups):
        p = np.array([r["metadata"]["prompt_tokens"] for r in groups[g]])
        lines.append(f"| {g} | {len(p)} | {p.mean():.0f} | {np.median(p):.0f} | {np.percentile(p, 90):.0f} | {p.max()} |")
    p = np.array([r["metadata"]["prompt_tokens"] for r in rows])
    lines.append(f"| all | {len(p)} | {p.mean():.0f} | {np.median(p):.0f} | {np.percentile(p, 90):.0f} | {p.max()} |")
    return "\n".join(lines)


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{FS}/data")
    ap.add_argument("--eval-n", type=int, default=4000, help="distinct evaluation prompts per workload (a W2 schedule "
                    "takes up to 3,874)")
    ap.add_argument("--calib-frac", type=float, default=0.10)
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("inclusionAI/LLaDA2.0-mini", trust_remote_code=True)

    def tokens(r):
        return len(tok.encode(render_openai_messages(r["messages"]), add_special_tokens=False))

    fixed, pools, refs = sources()
    dropped = {}
    for name, (c, e) in list(fixed.items()):
        keep = [[r for r in rows if tokens(r) <= MAX_PROMPT_TOKENS] for rows in (c, e)]
        dropped[name] = len(c) + len(e) - len(keep[0]) - len(keep[1])
        fixed[name] = tuple(keep)
    for name, rows in list(pools.items()):
        keep = [r for r in rows if tokens(r) <= MAX_PROMPT_TOKENS]
        dropped[name] = len(rows) - len(keep)
        pools[name] = keep

    # The two pools: the fixed splits, HumanEval and MBPP split 90 / 10 here, then the fill
    parts = {}
    for name in ("humaneval", "mbpp"):
        items = pools[name]
        parts[name] = split(items, round(args.calib_frac * len(items)), random.Random(f"{SEED}-{name}"))
    for name in ("alpaca", "lmsys", "gsm8k", "bigcodebench"):
        parts[name] = fixed[name]
    data = {}
    for wl, names, fill_name in (("chat", ("alpaca", "lmsys"), "sharegpt"),
                                 ("reasoning", ("gsm8k", "bigcodebench", "humaneval", "mbpp"), "gsm8k_train")):
        calib = [r for n in names for r in parts[n][0]]
        evals = [r for n in names for r in parts[n][1]]
        parts[fill_name] = fill(pools[fill_name], args.eval_n - len(evals), args.calib_frac, fill_name)
        calib += parts[fill_name][0]
        evals += parts[fill_name][1]
        for r in calib + evals:
            r["metadata"].update({"workload": wl, "class": wl, "prompt_tokens": tokens(r)})
        random.Random(f"{SEED}-{wl}-calib").shuffle(calib)
        random.Random(f"{SEED}-{wl}-eval").shuffle(evals)
        data[wl] = {"calib": calib, "eval": evals}

    # Mixed: the class of each evaluation row i.i.d. with probability 1/2; the calibration file balanced
    data["mixed"] = {}
    for s in ("eval", "calib"):
        rng = random.Random(f"{SEED}-mixed-{s}")
        if s == "eval":
            draws = [rng.random() < 0.5 for _ in range(args.eval_n)]
        else:
            k = min(len(data["chat"][s]), len(data["reasoning"][s]))
            draws = [True] * k + [False] * k
            rng.shuffle(draws)
        it = {True: iter(data["reasoning"][s]), False: iter(data["chat"][s])}
        rows = []
        for d in draws:
            r = json.loads(json.dumps(next(it[d])))
            r["metadata"]["workload"] = "mixed"
            rows.append(r)
        data["mixed"][s] = rows

    for wl in ("chat", "reasoning", "mixed"):
        ids = {s: [r["metadata"]["task_id"] for r in data[wl][s]] for s in ("eval", "calib")}
        for s in ids:
            assert len(ids[s]) == len(set(ids[s])), f"{wl} {s}: a prompt appears twice"
        assert not set(ids["eval"]) & set(ids["calib"]), f"{wl}: a prompt is in both files"
        for s in ("eval", "calib"):
            write(f"{args.out}/{wl}/{wl}_{s}.jsonl", data[wl][s])
    used = {r["metadata"]["task_id"] for r in data["reasoning"]["eval"] + data["reasoning"]["calib"]}
    written = [refs[t] for t in sorted(refs) if t in used]       # BigCodeBench keeps its own references
    write(f"{args.out}/reasoning/refs.jsonl", written)

    when = time.strftime("%Y-%m-%d %H:%M %Z")
    revs = "\n".join(f"- `{repo}` revision `{snapshot(repo)[0]}`, `{f}`" for repo, f in DATASETS)
    head = (f"Built {when} by `m8/reason/build_reason.py` (--eval-n {args.eval_n} --calib-frac {args.calib_frac}; "
            f"seed {SEED}). No thinking mode on any model; every row carries max_tokens {CAP}, and the lanes' MAXTOK "
            "sets the applied cap (2,048; Nemotron 4,096). `prompt_tokens` is LLaDA2.0's count of the server's "
            "rendering; each model's own counts and the window check are in `m8/reason/window_check.py`'s output. "
            "Schedules are built once each model's C is measured.\n\nSources:\n"
            "- the earlier short workload's splits: `data/{eval,calib}_{alpaca,lmsys,gsm8k,bigcodebench}.jsonl`\n"
            "- ShareGPT first turns: `data/sharegpt/sg_eval.jsonl` (`m8/load/make_sharegpt.py`)\n"
            "- HumanEval prompts: `repo/data/humaneval.jsonl`; GSM8K test answers: `m0/gsm8k_test_answers.json`\n"
            f"{revs}\n")
    drop = ", ".join(f"{k} {v}" for k, v in dropped.items() if v) or "none"
    for wl, names in (("chat", CHAT), ("reasoning", REASONING), ("mixed", CHAT + REASONING)):
        lines = [f"# The {wl} workload's requests\n\n{head}",
                 f"Dropped as longer than {MAX_PROMPT_TOKENS} prompt tokens: {drop}.\n\n## Prompts per source\n\n"
                 "| source | calibration | evaluation |\n|---|---|---|"]
        for n in names:
            c = sum(r["metadata"]["dataset"] == n for r in data[wl]["calib"])
            e = sum(r["metadata"]["dataset"] == n for r in data[wl]["eval"])
            if c or e:
                lines[-1] += f"\n| {n} | {c} | {e} |"
        if wl == "mixed":
            lines.append("Each evaluation row is a reasoning request with probability 1/2 (seed "
                         f"{SEED}), else a chat request, drawn from `data/chat` and `data/reasoning`'s pools; the "
                         "calibration file holds the two classes in equal numbers.")
        for s in ("eval", "calib"):
            lines.append(f"## {wl}_{s}.jsonl\n\n" + (stats(data[wl][s], "class") + "\n\n" if wl == "mixed" else "")
                         + stats(data[wl][s]))
        open(f"{args.out}/{wl}/STATS.md", "w").write("\n\n".join(lines) + "\n")
    print(json.dumps({"dropped": dropped, **{wl: {s: len(data[wl][s]) for s in data[wl]} for wl in data},
                      "mixed eval reasoning": sum(r["metadata"]["class"] == "reasoning" for r in data["mixed"]["eval"]),
                      "fill": {n: [len(parts[n][0]), len(parts[n][1])] for n in ("sharegpt", "gsm8k_train")},
                      "refs": len(written), "seconds": round(time.time() - t0)}, indent=1))


if __name__ == "__main__":
    main()
