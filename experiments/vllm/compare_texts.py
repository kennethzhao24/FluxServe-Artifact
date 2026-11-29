"""Whether runs answered each prompt with the same text at one point of the concurrency sweep:
    python experiments/vllm/compare_texts.py <point> <run> <run> [...]
A run is <outputs>/<date_time>/<benchmark>/<config>[_TAG]/. Every run is compared with the first, prompt by prompt
(a prompt sent more than once: its first answer). At one client a server that keeps its numerics answers as before:
Nemotron's texts are the same from server to server there; Diffusion-Gemma's are not (it samples), so its check is
the GSM8K accuracy."""
import base64
import glob
import os
import pickle
import sqlite3
import sys


def load(run: str, point: str) -> dict:
    found = glob.glob(os.path.join(run, f"concurrency_{point}", "*", "parallel_*", "benchmark_data.db"))
    if not found:
        sys.exit(f"{run} has no concurrency_{point} point")
    answers: dict = {}
    rows = sqlite3.connect(found[0]).execute(
        "select request, completion_tokens, response_messages from result where success=1")
    for request, tokens, response in rows:
        # evalscope's own record of the response, written by the run being read
        text = pickle.loads(base64.b64decode(response))[0]["choices"][0]["message"]["content"]
        answers.setdefault(request, (tokens, text))
    return answers


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    point, runs = sys.argv[1], sys.argv[2:]
    first = load(runs[0], point)
    print(f"{runs[0]}: {len(first)} prompts")
    differ = False
    for run in runs[1:]:
        other = load(run, point)
        shared = [k for k in first if k in other]
        same = sum(first[k][1] == other[k][1] for k in shared)
        tokens = sum(first[k][0] == other[k][0] for k in shared)
        differ |= same != len(shared) or not shared
        print(f"{run}: {len(shared)} shared prompts, {same} with the same text, {tokens} with the same token count")
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
