#!/usr/bin/env bash
# Step 4b (LLaDA2.0-flash only): FS's two profiles for LLaDA2.0-flash, which step 6's FS needs (PROFILE, MASKPROFILE).
# The mini's profiles cannot stand in: their vectors live in the mini's 2,048-wide space (flash's is 4,096) and their
# traces are the mini's own decoding. As the mini's were made: the 854 calibration prompts
# (experiments/data/{chat,reasoning}/*_calib.jsonl, none of the evaluation pools') traced once on the model, block by
# block and eagerly, at R 64 and B_f 32, then packed without training into
# flux-scheduler/profiles/profile_llada20-flash_b32_c854.npz (the prompt's mean input embedding) and
# profile_llada20-flash_b32_c854_mask.npz (a hidden layer's mean over the masked positions of the first forward).
# Inside the container, from the repository root:
#   bash scripts/step4b_flash_profiles.sh                    # trace, then build
#   STAGE=build MASKLAYER=11 FORCE=1 bash scripts/step4b_flash_profiles.sh   # rebuild from the trace, another layer
# GPUS (default 0,1,2,3: TP=EP=4 over them), PORT (default 8003), OUT (default runs/trace_llada20-flash_calib),
# STAGE=all|trace|build, MASKLAYER (default: the layer whose mask vectors rank the calibration requests best, by
# layer_sweep.py at the server's n_pc 2), FORCE=1 to replace existing profiles, HF_DIR as in step 3.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export HF_HOME="${HF_DIR:-$ROOT/hf_home}"
GPUS="${GPUS:-0,1,2,3}" PORT="${PORT:-8003}" OUT="${OUT:-runs/trace_llada20-flash_calib}" STAGE="${STAGE:-all}"
TAG=llada20-flash_c854 MODEL=inclusionAI/LLaDA2.0-flash
PROFILE=flux-scheduler/profiles/profile_llada20-flash_b32_c854.npz
MASKPROFILE=flux-scheduler/profiles/profile_llada20-flash_b32_c854_mask.npz
TRACE="$OUT/trace_$TAG"
case "$STAGE" in all|trace|build) ;; *) echo "STAGE must be all, trace or build, got '$STAGE'" >&2; exit 1 ;; esac
IFS=, read -ra gpu_list <<< "$GPUS"
TP=${#gpu_list[@]}
die() { echo "$*" >&2; exit 1; }

# every check first: a profile half-written or a trace appended to an old one should not happen hours in
if [[ "$STAGE" != trace && "${FORCE:-0}" != 1 ]]; then
    for f in "$PROFILE" "$MASKPROFILE"; do
        [[ -e "$f" ]] && die "$f exists: FORCE=1 replaces it"
    done
fi
if [[ "$STAGE" != build ]]; then
    # the tracer appends to its files: an earlier trace in the same place would be read as this one's
    [[ -d "$TRACE" && -n "$(ls -A "$TRACE" 2>/dev/null)" ]] \
        && die "$TRACE holds an earlier trace: remove it, set OUT, or STAGE=build"
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && die "a server already answers on port $PORT: stop it first"
    while IFS=, read -r idx used; do
        (( used > 2048 )) && die "GPU $idx already holds $used MiB: pick free GPUS (another job runs there)"
    done < <(nvidia-smi -i "$GPUS" --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ')
fi

# ---- 1. the trace: flash's engine (flux_llada_flash.sh's: configs/llada2.0-mini.yaml's decoding and kernels with
# the flash checkpoint), block by block (FLUX_DECODE_TRACE refuses plans) and without decode graphs (FLUX_TRACE_LAYERS'
# hooks do not fire in a graph replay). The fused step and the masked head live in the decode graph only: the eager
# path decodes with the same threshold rule, and the tracer reads every position's logits.
if [[ "$STAGE" != build ]]; then
    mkdir -p "$TRACE"
    cat experiments/data/chat/chat_calib.jsonl experiments/data/reasoning/reasoning_calib.jsonl > "$OUT/calib854.jsonl"
    CMD=(fluxserve launch --model "$MODEL" --tp-size "$TP" --ep-size "$TP" --dp-size 1 --host 127.0.0.1 --port "$PORT"
         --parallel-decoding threshold --threshold 0.95 --block-length 32
         --scheduler-policy paged --max-num-seqs 64 --max-forward-batch 32 --max-scheduled-tokens 8192
         --max-model-len 32768 --gpu-memory-utilization 0.8
         --attention-backend fa4 --kv-cache-dtype fp8_e4m3 --fp8-attention-kernel auto
         --moe-fp4 w4a4 --moe-fp4-backend cutlass --moe-tuned-configs)
    printf '%s\n' "${CMD[*]}" > "$OUT/command.txt"
    echo "=== trace of $(wc -l < "$OUT/calib854.jsonl") calibration prompts on $MODEL," \
         "GPUs $GPUS, port $PORT $(date +%T)"
    CUDA_VISIBLE_DEVICES="$GPUS" FLUX_DECODE_TRACE="$TRACE/trace" FLUX_TRACE_LAYERS=1 \
        setsid "${CMD[@]}" > "$OUT/server.log" 2>&1 &
    server=$!
    stop_server() {     # the server's process group: TERM, then KILL after two minutes
        kill -TERM -"$server" 2>/dev/null
        for _ in $(seq 120); do kill -0 "$server" 2>/dev/null || break; sleep 1; done
        kill -KILL -"$server" 2>/dev/null
        wait "$server" 2>/dev/null
    }
    trap stop_server EXIT
    started=$SECONDS
    until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
        if ! kill -0 "$server" 2>/dev/null; then
            tail -n 30 "$OUT/server.log" >&2
            die "the trace server died: $OUT/server.log"
        fi
        (( SECONDS - started > 1800 )) && die "the trace server did not come up in 30 minutes: $OUT/server.log"
        sleep 5
    done
    echo "=== server up after $((SECONDS - started)) s"
    # each tensor-parallel rank may write its own trace.<pid>.jsonl: the build reads rank 0's
    rank0=$(pgrep -P "$server" -f "fluxserve:rank0" | head -n 1)
    [[ -n "$rank0" ]] || rank0=$(pgrep -f "fluxserve:rank0" | head -n 1)
    echo "$rank0" > "$OUT/rank0.pid"
    python tools/sched/calib_client.py --data experiments/data/warmup.jsonl --port "$PORT" --concurrency 32 \
        --out "$OUT/warmup.jsonl" | tail -n 1
    python tools/sched/calib_client.py --data "$OUT/calib854.jsonl" --port "$PORT" --concurrency 64 \
        --max-tokens 2048 --out "$OUT/${TAG}_results.jsonl" | tail -n 1 || die "the calibration client failed"
    stop_server
    trap - EXIT
    echo "=== traced $(wc -l < "$OUT/${TAG}_results.jsonl") requests in $(((SECONDS - started) / 60)) min $(date +%T)"

    shopt -s nullglob
    files=("$TRACE"/trace.*.jsonl)
    (( ${#files[@]} )) || die "no trace files in $TRACE: see $OUT/server.log"
    if (( ${#files[@]} > 1 )); then
        keep="$TRACE/trace.$(cat "$OUT/rank0.pid").jsonl"
        [[ -f "$keep" ]] || die "${#files[@]} trace files in $TRACE and none is rank 0's" \
            "($(cat "$OUT/rank0.pid")): keep one, move the others"
        mkdir -p "$OUT/other_ranks"
        for f in "${files[@]}"; do [[ "$f" == "$keep" ]] || mv "$f" "$OUT/other_ranks/"; done
        echo "=== kept rank 0's trace $(basename "$keep"); the other ranks' are in $OUT/other_ranks"
    fi
fi

# ---- 2. the profiles, from the trace (no training: the vectors and each block's steps, packed)
if [[ "$STAGE" != trace ]]; then
    [[ -f "$OUT/${TAG}_results.jsonl" ]] || die "no $OUT/${TAG}_results.jsonl: run the trace first (STAGE=all or trace)"
    python flux-scheduler/tools/merge_layer_trace.py --run "$OUT" --tag "$TAG" --out "$OUT/layers.npz" \
        || die "merge_layer_trace.py failed"
    if [[ -z "${MASKLAYER:-}" ]]; then
        echo "=== mask layer sweep (10-fold Kendall tau of the kNN estimate against the true steps, n_pc 2)"
        python flux-scheduler/tools/layer_sweep.py --run "$OUT" --tag "$TAG" --emb-file "$OUT/layers.npz" \
            --arrays mask --pcs 2 --out "$OUT/SWEEP_mask.md" || die "layer_sweep.py failed"
        MASKLAYER=$(python - "$OUT/SWEEP_mask.md" <<'EOF'
import sys
rows = [line.strip().strip("|").split("|") for line in open(sys.argv[1]) if line.startswith("| mask |")]
best = max(rows, key=lambda r: float(r[2]))
print(int(best[1]))
EOF
        ) || die "cannot read the best layer from $OUT/SWEEP_mask.md"
        echo "=== mask layer $MASKLAYER (the sweep's best; the mini's is 11)"
    fi
    python flux-scheduler/tools/build_profile.py --run "$OUT" --tag "$TAG" --emb-file "$OUT/layers.npz" \
        --emb prompt --emb-layer 0 --out "$PROFILE" || die "build_profile.py (prompt) failed"
    python flux-scheduler/tools/build_profile.py --run "$OUT" --tag "$TAG" --emb-file "$OUT/layers.npz" \
        --emb mask --emb-layer "$MASKLAYER" --out "$MASKPROFILE" || die "build_profile.py (mask) failed"
    cat <<EOF
=== done $(date +%T). FS on LLaDA2.0-flash (step 6):
FLASH=1 ARMS=fs PROFILE=$PROFILE \\
    MASKPROFILE=$MASKPROFILE \\
    bash scripts/step6_run_main.sh --workload chat --trace 0.9
EOF
fi
