"""Grades of the reasoning requests of the chat, reasoning and mixed workloads (data/reasoning, data/mixed;
m8/reason/build_reason.py), from the run files' "text". BigCodeBench is graded by m8/acc/bcb_grade.py with its official
harness; this file grades the rest.
  GSM8K, GSM8K train  the earlier short workload's extraction (m4/report_sched.py: the last \\boxed{}, else the last
                      number) against the reference's "#### <answer>"
  HumanEval           the last fenced code block (else the whole answer) after the prompt, then the dataset's test and
                      check(<entry_point>): pass@1 of one greedy sample
  MBPP                the code block, the dataset's setup code, then the three asserts
  MATH-500            (no workload uses it since the 2026-11-08 design) the last \\boxed{...} against the reference, both
                      normalized by the MATH benchmark's string equivalence (Hendrycks et al., github.com/hendrycks/math,
                      modeling/math_equivalence.py, reproduced below with its exceptions caught)
No request uses a thinking mode; a text that still holds "</think>" is graded on what follows its last one.
A code program runs in a fresh `python -I` with a 10 s timeout and a 2 GiB address-space limit. Model-written code must
run on a CPU compute node, as BigCodeBench's grading does (m8/reason/code_grade.sbatch), never on a login node: the
program refuses code datasets unless --allow-exec is given.

    pyenv/sglang_0522/bin/python m8/reason/grade_reason.py --check          # the references against themselves
    pyenv/sglang_0522/bin/python m8/reason/grade_reason.py [--allow-exec] [--out <json>] [--grade-dir <dir>] <run file> ...
--check grades each reference answer and each reference solution (trusted code, so the login node may run it).
--grade-dir writes one file per run file, <dir>/<run file name>.json = {"<task_id>@<arrival_s, 4 decimals>": true | false},
the key format of m8/acc/bcb's grade files, for the readers (m8/w4/read_w3.py)."""
import argparse
import concurrent.futures as cf
import json
import os
import re
import resource
import subprocess
import sys
import tempfile

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{FS}/m4")
import report_sched as rs  # noqa: E402

REFS = f"{FS}/data/reasoning/refs.jsonl"
CODE = {"humaneval", "mbpp"}
PYTHON = sys.executable


def strip_thinking(text):
    text = text or ""
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


# --- MATH: the benchmark's normalization (hendrycks/math, modeling/math_equivalence.py) ---------------------------
def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if substr and substr[0] == "{":
            new_str += substr
            continue
        if len(substr) < 2:
            return string
        a, b = substr[0], substr[1]
        if b != "{":
            new_str += "{" + a + "}{" + b + "}" + substr[2:]
        else:
            new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a, b = int(a), int(b)
        assert string == f"{a}/{b}"
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except (AssertionError, ValueError):
        return string


def _remove_right_units(string):
    if "\\text{ " in string:
        return string.split("\\text{ ")[0]
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def _strip_string(string):
    string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    return _fix_a_slash_b(string)


def is_equiv(a, b):
    if a is None or b is None:
        return False
    try:
        return _strip_string(a) == _strip_string(b)
    except Exception:
        return a == b


def last_boxed(text):
    """The content of the last \\boxed{...} or \\fbox{...} of text, braces balanced; None if there is none."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    if text.startswith("\\boxed ", idx):          # "\boxed 5": up to the next "$" or space
        return re.split(r"[\s$]", text[idx + len("\\boxed "):], maxsplit=1)[0]
    depth, start = 0, None
    for i in range(idx, len(text)):
        if text[i] == "{":
            depth += 1
            start = i if start is None else start
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    return None


# --- code ---------------------------------------------------------------------------------------------------------
def code_block(text):
    """The last fenced code block of text (a python one if any), else the whole text."""
    blocks = re.findall(r"```[ \t]*([\w+-]*)[ \t]*\n(.*?)```", text, re.S)
    if not blocks:
        return text
    py = [b for lang, b in blocks if lang.lower() in ("python", "py", "python3", "")]
    return (py or [b for _, b in blocks])[-1]


def _limit():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))


def run_program(program, timeout=10):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        open(path, "w").write(program)
        try:
            p = subprocess.run([PYTHON, "-I", path], cwd=d, capture_output=True, timeout=timeout, preexec_fn=_limit)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def humaneval_program(ref, answer):
    code = code_block(answer)
    joint = "\n" if re.search(rf"def\s+{re.escape(ref['entry_point'])}\s*\(", code) else ""
    return ref["prompt"] + joint + code + "\n\n" + ref["test"] + f"\n\ncheck({ref['entry_point']})\n"


def mbpp_program(ref, answer):
    # the setup code comes after the solution: two tasks' setups build trees from the Node class the solution defines
    return code_block(answer) + "\n\n" + (ref["test_setup_code"] or "") + "\n" + "\n".join(ref["test_list"]) + "\n"


# --- one row --------------------------------------------------------------------------------------------------------
def grade(ref, text, allow_exec=False):
    """True / False for one response; None when the dataset needs execution and allow_exec is off."""
    answer = strip_thinking(text)
    ds = ref["dataset"]
    if ds in ("gsm8k", "gsm8k_train"):
        return rs.extract(answer) is not None and rs.extract(answer) == rs.norm(ref["answer"])
    if ds == "math500":
        return is_equiv(last_boxed(answer), ref["answer"])
    if not allow_exec:
        return None
    if ds == "humaneval":
        return run_program(humaneval_program(ref, answer))
    if ds == "mbpp":
        return run_program(mbpp_program(ref, answer))
    raise ValueError(ds)


def check(workers):
    """Each reference graded as a response: GSM8K's and MATH-500's solutions, HumanEval's canonical solutions (as a
    completion of the prompt) and MBPP's reference code (in a fenced block)."""
    refs = [json.loads(x) for x in open(REFS)]
    texts = {}
    for r in refs:
        if r["dataset"] in ("gsm8k", "gsm8k_train", "math500"):
            texts[r["task_id"]] = r["solution"]
        elif r["dataset"] == "humaneval":
            texts[r["task_id"]] = r["canonical_solution"]
        else:
            texts[r["task_id"]] = "```python\n" + r["code"].replace("\r\n", "\n") + "\n```"
    with cf.ThreadPoolExecutor(workers) as ex:
        res = dict(zip([r["task_id"] for r in refs],
                       ex.map(lambda r: grade(r, texts[r["task_id"]], allow_exec=True), refs)))
    summary = {}
    for r in refs:
        s = summary.setdefault(r["dataset"], [0, 0, []])
        s[0] += bool(res[r["task_id"]])
        s[1] += 1
        if not res[r["task_id"]]:
            s[2].append(r["task_id"])
    for ds, (ok, n, bad) in summary.items():
        print(f"{ds:12s} {ok} / {n} references pass" + (f"; failing: {bad[:12]}" if bad else ""))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--allow-exec", action="store_true", help="run model-written code (CPU compute nodes only)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--grade-dir", help="write <dir>/<run file name>.json per run file (task_id@arrival keys)")
    args = ap.parse_args()
    if args.check:
        check(args.workers)
        return
    refs = {r["task_id"]: r for r in (json.loads(x) for x in open(REFS))}
    out = {}
    for f in args.files:
        rows = [json.loads(x) for x in open(f) if x.strip()]
        rows = [r for r in rows if r.get("task_id") in refs and r.get("ok", True)]
        if not args.allow_exec:
            rows = [r for r in rows if refs[r["task_id"]]["dataset"] not in CODE]
        with cf.ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(lambda r: grade(refs[r["task_id"]], r.get("text"), args.allow_exec), rows))
        per = {}
        for r, v in zip(rows, res):
            per.setdefault(refs[r["task_id"]]["dataset"], []).append(bool(v))
        out[f] = {"per_task": {r["task_id"]: bool(v) for r, v in zip(rows, res)},
                  "accuracy": {ds: sum(v) / len(v) for ds, v in per.items()}, "n": {ds: len(v) for ds, v in per.items()}}
        print(os.path.basename(f), {ds: f"{sum(v)}/{len(v)}" for ds, v in sorted(per.items())})
        if args.grade_dir:
            os.makedirs(args.grade_dir, exist_ok=True)
            keyed = {f"{r['task_id']}@{r['arrival_s']:.4f}": bool(v) for r, v in zip(rows, res)}
            json.dump(keyed, open(os.path.join(args.grade_dir, os.path.basename(f)[:-len(".jsonl")] + ".json"), "w"))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
