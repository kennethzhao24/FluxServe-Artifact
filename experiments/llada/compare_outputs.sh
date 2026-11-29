#!/usr/bin/env bash
# Two checkouts of this repository serve LLaDA with the same command line (experiments/vllm/configs/flux_llada.sh, the
# REF checkout's copy) and answer the same prompts. For a change that must not change outputs (a refactor):
#   seq    the first 24 prompts of the mixed pool, one at a time, at most 256 tokens each: one row a forward, so every
#          text must be identical
#   burst  256 prompts at t = 0 (seed 1), at most 512 tokens: every request must be answered; identical texts are
#          counted for information only (which rows share a forward depends on when each request reached the server)
# Usage, from either checkout, in the environment the servers run in (experiments/vllm/flux_env.sh on a B200):
#   BASE=<checkout before> REF=<checkout after> MODEL=llada22 [ARM=cap|fs] [PORT=8001] [OUT=<dir>] \
#       bash experiments/llada/compare_outputs.sh
# Each server runs with its checkout's python/ first on PYTHONPATH; flux_kernel and flux_scheduler are the
# environment's, so the two checkouts must not differ in flux-kernel or flux-scheduler. The command line reads the
# engine from REF's configs/ (fluxserve launch --config), so BASE must have that option too. Exit status 1 on a
# difference.
set -uo pipefail
: "${BASE:?BASE=<checkout before the change>}" "${REF:?REF=<checkout after the change>}"
MODEL="${MODEL:-llada22}"; ARM="${ARM:-cap}"; PORT="${PORT:-8001}"
OUT="${OUT:-compare_${MODEL}_${ARM}}"
DATA="$REF/experiments/data"
for code in "$BASE" "$REF"; do
    [[ -f "$code/python/fluxserve/cli/launch.py" ]] || { echo "$code is not a checkout of this repository" >&2; exit 1; }
    grep -q '"--config"' "$code/python/fluxserve/cli/launch.py" || {
        echo "$code predates fluxserve launch --config, which flux_llada.sh's command line uses" >&2; exit 1; }
done
mkdir -p "$OUT"
for which in base ref; do
    if [[ $which == base ]]; then code="$BASE"; else code="$REF"; fi
    echo "=== $which: $code $(git -C "$code" rev-parse --short HEAD 2>/dev/null) $(date +%T)"
    PYTHONPATH="$code/python${PYTHONPATH:+:$PYTHONPATH}" MODEL="$MODEL" ARM="$ARM" WORKLOAD=mixed PORT="$PORT" \
        setsid bash "$REF/experiments/vllm/configs/flux_llada.sh" > "$OUT/${which}_server.log" 2>&1 &
    server=$!; t0=$SECONDS
    until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
        kill -0 $server 2>/dev/null || { echo "the $which server stopped: $OUT/${which}_server.log" >&2; exit 1; }
        (( SECONDS - t0 < 1800 )) || { echo "the $which server did not come up in 30 minutes" >&2; kill -TERM -$server; exit 1; }
        sleep 5
    done
    python "$code/tools/sched/online_client.py" --port "$PORT" --data "$DATA/warmup.jsonl" --rate inf \
        --out "$OUT/${which}_warmup.jsonl" | tail -n 1
    python "$code/tools/sched/calib_client.py" --port "$PORT" --data "$DATA/mixed/mixed_eval.jsonl" \
        --concurrency 1 --limit 24 --max-tokens 256 --out "$OUT/${which}_seq.jsonl" | tail -n 1
    python "$code/tools/sched/online_client.py" --port "$PORT" --data "$DATA/mixed/mixed_eval.jsonl" \
        --rate inf --limit 256 --seed 1 --max-tokens 512 --out "$OUT/${which}_burst.jsonl" | tail -n 1
    kill -TERM -$server 2>/dev/null; wait $server 2>/dev/null
done
python - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
def rows(name):
    with open(f"{out}/{name}.jsonl", encoding="utf-8") as f:
        return {r["task_id"]: r for r in map(json.loads, filter(str.strip, f)) if "task_id" in r}
seq = {w: rows(f"{w}_seq") for w in ("base", "ref")}
burst = {w: rows(f"{w}_burst") for w in ("base", "ref")}
same = [t for t in seq["base"] if t in seq["ref"] and seq["base"][t].get("ok")
        and seq["base"][t].get("text") == seq["ref"][t].get("text")]
ok = {w: sum(1 for r in burst[w].values() if r.get("ok")) for w in burst}
ident = sum(1 for t in burst["base"] if t in burst["ref"] and burst["base"][t].get("text") == burst["ref"][t].get("text"))
print(f"seq: {len(same)} of 24 texts identical; burst: answered {ok['base']} / {ok['ref']} of 256, "
      f"{ident} texts identical")
for t in seq["base"]:
    if t not in same:
        print(f"  differs: {t}")
sys.exit(0 if len(same) == 24 and len(seq["base"]) == 24 and ok["base"] == ok["ref"] == 256 else 1)
EOF
