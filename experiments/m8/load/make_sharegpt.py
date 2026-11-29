"""JL1's ShareGPT evaluation set (2026-11-01; user: "可以加一个 ShareGPT 迁移实验"): the first human turn of ShareGPT
conversations, filtered as vLLM's serving benchmark filters ShareGPT (benchmarks/benchmark_dataset.py, ShareGPTDataset and
is_valid_sequence: the first two turns, the prompt and the reference answer each of at least 4 tokens, a prompt of at most
1,024 tokens, prompt + reference answer at most 2,048), on LLaDA2.0-mini's tokenizer, in a seeded random order (seed 0).
Here the first turn must be the human's and the second the model's, and repeated conversation ids and repeated prompt
texts are dropped, since each request's id (x-request-id = task_id) keys DWS's prior table. The reference answer is
used only to filter, as in vLLM; outputs are the model's own, capped at 2,048 tokens like the short workload's.
Source: anon8231489123/ShareGPT_Vicuna_unfiltered, ShareGPT_V3_unfiltered_cleaned_split.json (the file vLLM's benchmark
README names). Writes data/sharegpt/sg_eval.jsonl (the first N valid conversations of the order) and STATS.md.
    python m8/load/make_sharegpt.py [--n 6000]"""
import glob
import json
import os
import sys

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = f"{FS}/data/sharegpt"
SRC = glob.glob(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")) + "/hub/datasets--anon8231489123--ShareGPT_Vicuna_unfiltered/snapshots/*/"
                "ShareGPT_V3_unfiltered_cleaned_split.json")[0]
N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 6000


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("inclusionAI/LLaDA2.0-mini", trust_remote_code=True)
    data = json.load(open(SRC))
    order = np.random.default_rng(0).permutation(len(data))
    rows, seen_id, seen_text = [], set(), set()
    why = {"fewer than 2 turns": 0, "first two turns not human, gpt": 0, "repeated id or prompt": 0,
           "prompt or answer under 4 tokens": 0, "prompt over 1,024 tokens": 0, "prompt + answer over 2,048": 0}
    looked = 0
    for i in order:
        if len(rows) == N:
            break
        looked += 1
        c = data[i].get("conversations") or []
        if len(c) < 2:
            why["fewer than 2 turns"] += 1
            continue
        if c[0].get("from") != "human" or c[1].get("from") != "gpt":
            why["first two turns not human, gpt"] += 1
            continue
        prompt, answer, cid = c[0]["value"], c[1]["value"], str(data[i].get("id"))
        if cid in seen_id or prompt in seen_text:
            why["repeated id or prompt"] += 1
            continue
        p, o = len(tok(prompt).input_ids), len(tok(answer).input_ids)
        if p < 4 or o < 4:
            why["prompt or answer under 4 tokens"] += 1
            continue
        if p > 1024:
            why["prompt over 1,024 tokens"] += 1
            continue
        if p + o > 2048:
            why["prompt + answer over 2,048"] += 1
            continue
        seen_id.add(cid)
        seen_text.add(prompt)
        rows.append({"messages": [{"role": "user", "content": prompt}], "max_tokens": 2048, "temperature": 0,
                     "metadata": {"dataset": "sharegpt", "task_id": f"sharegpt/{cid}", "prompt_tokens": p,
                                  "ref_answer_tokens": o}})
    assert len(rows) == N, f"only {len(rows)} valid conversations"
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/sg_eval.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    p = np.array([r["metadata"]["prompt_tokens"] for r in rows])
    o = np.array([r["metadata"]["ref_answer_tokens"] for r in rows])
    st = [f"# ShareGPT evaluation set of JL1 (m8/load/make_sharegpt.py)", "",
          f"- Source: `{SRC}` ({len(data):,} conversations); order: seed 0 permutation; the first {N:,} valid ones kept "
          f"after looking at {looked:,}.",
          "- Dropped on the way: " + "; ".join(f"{k} {v:,}" for k, v in why.items()) + ".",
          f"- Prompt tokens (LLaDA2.0-mini tokenizer, raw text): mean {p.mean():.0f}, median {np.median(p):.0f}, "
          f"P90 {np.percentile(p, 90):.0f}, max {p.max()}.",
          f"- Reference answer tokens (filter only): mean {o.mean():.0f}, median {np.median(o):.0f}, P90 "
          f"{np.percentile(o, 90):.0f}, max {o.max()}.",
          "- Outputs in the runs are the model's own, capped at 2,048 tokens (MAXTOK=2048), as the short workload's."]
    open(f"{OUT}/STATS.md", "w").write("\n".join(st) + "\n")
    print("\n".join(st))


if __name__ == "__main__":
    main()
