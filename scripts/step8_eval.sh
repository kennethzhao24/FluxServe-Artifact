#!/usr/bin/env bash
# Step 8: the latency of the compared algorithms (experiments/llada/read_arms.py), one table per model, workload and
# trace: each arm's requests, served, mean E2E, P50 / P90 / P99 and its mean over FS's. It reads every
# <model>_<workload>_<arm>_<trace>.jsonl in a folder and its subfolders, and prints LLaDA2.0-mini's tables, then
# LLaDA2.0-flash's.
# Inside the container, from the repository root:
#   bash scripts/step8_eval.sh                             runs/test_runs, the samples
#   bash scripts/step8_eval.sh <folder>                    another folder
#   bash scripts/step8_eval.sh runs/test_runs --markdown   Markdown tables (any further argument goes to read_arms.py)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
DIR="${1:-runs/test_runs}"
(( $# )) && shift
[[ -d "$DIR" ]] || { echo "no folder $DIR" >&2; exit 1; }

# the result files (a warm-up's are not results); step 4's and step 4b's files have fewer underscores
mapfile -t files < <(find "$DIR" -type f -name '*_*_*_*.jsonl' ! -name '*_warmup.jsonl' | sort)
(( ${#files[@]} )) || { echo "no <model>_<workload>_<arm>_<trace>.jsonl under $DIR" >&2; exit 1; }
# one run a name: two copies of a run (a folder that holds a run and a copy of it) would be read as one
dups=$(printf '%s\n' "${files[@]##*/}" | sort | uniq -d)
if [[ -n "$dups" ]]; then
    echo "these runs are under $DIR more than once; point at the folder that holds one copy:" >&2
    echo "$dups" >&2
    exit 1
fi

status=0
for tag in $(printf '%s\n' "${files[@]##*/}" | cut -d_ -f1 | sort -u); do
    case "$tag" in
        llada20)       name=LLaDA2.0-mini ;;
        llada21)       name=LLaDA2.1-mini ;;
        llada22)       name=LLaDA2.2-mini ;;
        llada20-flash) name=LLaDA2.0-flash ;;
        *)             name=$tag ;;
    esac
    mine=()
    for f in "${files[@]}"; do [[ "${f##*/}" == "${tag}"_* ]] && mine+=("$f"); done
    echo
    echo "===== $name"
    python experiments/llada/read_arms.py "${mine[@]}" "$@" || status=1
done
exit "$status"
