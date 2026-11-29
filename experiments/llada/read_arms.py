"""The compared algorithms' latencies, one table a cell and schedule, from experiments/llada/run_arms.sh's files
(<model>_<workload>_<arm>_<schedule>.jsonl):

    python experiments/llada/read_arms.py runs/              # aligned columns for the terminal
    python experiments/llada/read_arms.py runs/ --markdown   # Markdown tables, for a document

E2E latency is a request's time from its arrival to its last token, over the requests after the first 10% of
arrivals (the load client's warm-up, as its ONLINE SUMMARY line counts them). "served" counts the measured requests
that finished; requests still open when a client was stopped are not served, and the percentiles that count them as
infinitely late are the client's e2e_p90_all / e2e_p99_all. The last column divides an arm's mean by FS's on the same
schedule.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "sched"))
from online_client import summarize  # noqa: E402

ORDER = ("fcfs", "dws", "lo", "mlfq", "fs", "oracle", "cap")
HEAD = ("arm", "requests", "served", "mean E2E (s)", "P50", "P90", "P99", "mean / FS")


def num(x, digits: int = 2) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def table(rows: list, markdown: bool) -> str:
    """rows of strings under HEAD: the arm's column left-aligned, the numbers right-aligned"""
    if markdown:
        lines = ["| " + " | ".join(HEAD) + " |", "|---|" + "---:|" * (len(HEAD) - 1)]
        return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])
    widths = [max(map(len, column)) for column in zip(HEAD, *rows)]

    def line(cells) -> str:
        return "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))

    return "\n".join([line(HEAD), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run directories or .jsonl files")
    ap.add_argument("--markdown", action="store_true", help="Markdown tables instead of aligned columns")
    args = ap.parse_args()
    files = []
    for path in args.runs:
        files += sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else [path]
    cells = {}
    for path in files:
        stem = os.path.basename(path)[: -len(".jsonl")]
        parts = stem.split("_", 3)
        if len(parts) != 4 or stem.endswith("_warmup"):
            continue
        model, workload, arm, schedule = parts
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if rows:
            cells.setdefault((model, workload, schedule), {})[arm] = summarize(rows)
    if not cells:
        sys.exit("no <model>_<workload>_<arm>_<schedule>.jsonl files")
    for (model, workload, schedule), arms in sorted(cells.items()):
        print(f"\n## {model} {workload} {schedule}\n" if args.markdown else f"\n{model} {workload} {schedule}")
        fs = arms.get("fs", {}).get("e2e_mean")
        rows = []
        for arm in sorted(arms, key=lambda a: (ORDER.index(a) if a in ORDER else len(ORDER), a)):
            s = arms[arm]
            ratio = num(s["e2e_mean"] / fs, 3) if fs and s["e2e_mean"] is not None else ""
            rows.append((arm, str(s["n"]), f"{s['measured']} of {s['measured'] + s['failed']}", num(s["e2e_mean"]),
                         num(s["e2e_p50"]), num(s["e2e_p90"]), num(s["e2e_p99"]), ratio))
        print(table(rows, args.markdown))


if __name__ == "__main__":
    main()
