"""The runs under output directories of evalscope_fluxserve.sh / evalscope_vllm.sh, one table a run:
    python experiments/vllm/read_runs.py experiments/vllm/outputs/<date_time> [...]
Each argument is an output directory (or any directory above runs); a run is <...>/<benchmark>/<config>[_TAG]/ with
its points <sweep>_<point>/ and, with ACC=1, gsm8k_acc.json. Per point, from evalscope's benchmark_summary.json:
requests (failed), throughput, mean latency and mean output tokens. Read finished runs only."""
import glob
import json
import os
import sys


def points(run: str) -> list:
    rows = []
    for summary in glob.glob(os.path.join(run, "*_*", "*", "*", "benchmark_summary.json")):
        sweep, _, point = os.path.relpath(summary, run).split(os.sep)[0].rpartition("_")
        with open(summary, encoding="utf-8") as f:
            rows.append((sweep, float(point), json.load(f)))
    return sorted(rows, key=lambda r: (r[0], r[1]))


def main() -> None:
    runs = sorted({os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(s))))
                   for root in sys.argv[1:]
                   for s in glob.glob(os.path.join(root, "**", "benchmark_summary.json"), recursive=True)})
    if not runs:
        sys.exit("no benchmark_summary.json under the given directories")
    for run in runs:
        line = f"== {run}"
        acc = os.path.join(run, "gsm8k_acc.json")
        if os.path.exists(acc):
            with open(acc, encoding="utf-8") as f:
                a = json.load(f)
            line += f"\n   GSM8K {a['accuracy']:.4f} ({a['correct']} of {a['n']}, {a['failed']} failed)"
        print(line)
        print(f"   {'point':>16} {'requests':>9} {'failed':>6} {'req/s':>7} {'latency s':>9} {'out tokens':>10} {'tok/s':>8}")
        for sweep, point, s in points(run):
            print(f"   {sweep + ' ' + format(point, 'g'):>16} {s['Total Requests']:>9} {s['Failed Requests']:>6} "
                  f"{s['Req Throughput (req/s)']:>7.2f} {s['Avg Latency (s)']:>9.2f} {s['Avg Output Tokens']:>10.1f} "
                  f"{s['Output Throughput (tok/s)']:>8.0f}")


if __name__ == "__main__":
    main()
