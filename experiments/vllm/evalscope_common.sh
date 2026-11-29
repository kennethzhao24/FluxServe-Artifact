# shellcheck shell=bash
# Sourced by evalscope_fluxserve.sh and evalscope_vllm.sh: what the two drivers share. One server (configs/<config>.sh)
# is started, optionally scored on GSM8K, loaded with evalscope perf at each point of a sweep, and stopped.
#
# The caller sets, before sourcing:
#   SCRIPT_DIR, REPO_ROOT   this directory and the repository root
#   PORT                    the server's port (the configs read it too)
#   HF_HUB_CACHE            the hub cache that holds MODEL_REPO
#   SERVER_NAME             "FluxServe" or "vLLM" (messages)
#   BASE_PYTHON             a python for the evalscope venv, the port probe and (ACC_PYTHON, default it) gsm8k_acc.py
#   EVALSCOPE_VENV          where evalscope is installed (made at the first run)
#   VENV_COPIES             1: the venv copies its python (inside an image, whose python the host does not have)
#   READY_TIMEOUT           seconds a server may take to answer /health
#   DEFAULT_EXTRA           the JSON every sweep request carries unless PERF_EXTRA is given
# and the user may set:
#   SWEEP                   concurrency (default): closed loop at each of CONCURRENCIES_LIST (default "1 2 4 8 16 32"),
#                           NUM_PER_POINT requests per client (default 64), at least NUM_MIN;
#                           rate: open loop, Poisson arrivals at each of RATES_LIST req/s (default "1 2 3 4 5 6") for
#                           RATE_DURATION seconds of arrivals (default 120)
#                           points: each of POINTS_LIST in turn, "cN" a closed loop of N clients (NUM_PER_POINT
#                           requests per client, at least NUM_MIN) and "rX" Poisson arrivals at X req/s, e.g.
#                           POINTS_LIST="c1 r4 r8 c64 c256" (latency at low load and the peak in one server's life)
#   MODEL_REPO              the checkpoint the config serves (its tokenizer counts the tokens)
#   PERF_EXTRA              the request body's extras (e.g. '{}' for no thinking on Nemotron)
#   MAX_TOKENS              a request's limit of output tokens (default 2048)
#   TAG                     names a variant of one config in the output directory
#   ACC=1                   GSM8K accuracy (gsm8k_acc.py, 1,319 test prompts, ACC_CONCURRENCY clients, ACC_EXTRA) on
#                           the same server before the sweep
# Outputs: outputs/<date_time>/<benchmark>/<config>[_TAG]/{gsm8k_acc.json, <sweep>_<point>/...} and, beside that
# directory, <config>[_TAG]_server.log.

EVALSCOPE_COMMIT=acd09b44384d53174768bb1063f675420f76fae9
VENV_PYTHON="${EVALSCOPE_VENV}/bin/python"
if [[ ! -x "${VENV_PYTHON}" ]] || ! "${VENV_PYTHON}" -c 'import sys; print(sys.executable)' >/dev/null 2>&1; then
    if [[ "${VENV_COPIES:-0}" == 1 ]]; then
        "${BASE_PYTHON}" -m venv --clear --copies "${EVALSCOPE_VENV}"
    else
        "${BASE_PYTHON}" -m venv --clear "${EVALSCOPE_VENV}"
    fi
fi
if command -v git >/dev/null 2>&1; then
    EVALSCOPE_SPEC="evalscope[perf] @ git+https://github.com/modelscope/evalscope.git@${EVALSCOPE_COMMIT}"
else
    # An image may have pip but not git: the same pinned revision from GitHub's source archive.
    EVALSCOPE_SPEC="evalscope[perf] @ https://github.com/modelscope/evalscope/archive/${EVALSCOPE_COMMIT}.tar.gz"
fi
"${VENV_PYTHON}" -m pip install "${EVALSCOPE_SPEC}"

OUTPUTS_DIR="${SCRIPT_DIR}/outputs/$(date +%Y%m%d_%H%M%S)"
SERVER_PID=
SERVER_LOG=
read -r -a CONCURRENCIES <<< "${CONCURRENCIES_LIST:-1 2 4 8 16 32}"   # env overrides: space-separated points
# SWEEP=rate: requests arrive as a Poisson process at each of RATES (open loop), for DURATION seconds of arrivals,
# instead of at a fixed concurrency. The arrival gaps come from numpy's generator, which is seeded here (evalscope's
# own --seed would also send a seed with every request): every rate, and every server, gets the same draw of gaps
# scaled by 1 / rate, and the same prompts in the same order.
SWEEP="${SWEEP:-concurrency}"
read -r -a RATES <<< "${RATES_LIST:-1 2 3 4 5 6}"
DURATION="${RATE_DURATION:-120}"
ARRIVAL_SEED=0
SEEDED_PERF="import sys, numpy; numpy.random.seed(${ARRIVAL_SEED}); sys.argv[0] = 'evalscope'; from evalscope.cli.cli import run_cmd; run_cmd()"
case "$SWEEP" in concurrency|rate|points) ;; *) echo "SWEEP must be concurrency, rate or points" >&2; exit 1 ;; esac
read -r -a POINTS <<< "${POINTS_LIST:-c1 r2 r4 c64}"

MODEL_REPO="${MODEL_REPO:-google/diffusiongemma-26B-A4B-it}"
PERF_EXTRA="${PERF_EXTRA:-$DEFAULT_EXTRA}"
MODEL_CACHE="$HF_HUB_CACHE/models--${MODEL_REPO//\//--}"
[[ -s "$MODEL_CACHE/refs/main" ]] || { echo "$MODEL_REPO is absent from $HF_HUB_CACHE" >&2; exit 1; }
TOKENIZER_PATH="$MODEL_CACHE/snapshots/$(cat "$MODEL_CACHE/refs/main")"
[[ -s "$TOKENIZER_PATH/tokenizer_config.json" ]] || { echo "Tokenizer not found: $TOKENIZER_PATH" >&2; exit 1; }

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping ${SERVER_NAME} (pgid $SERVER_PID)..."
        kill -TERM -"$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=
}

wait_for_ready() {
    local start=$SECONDS
    until curl -sf -o /dev/null "http://127.0.0.1:${PORT}/health" 2>/dev/null; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Server died early. Last log lines:" >&2
            tail -100 "$SERVER_LOG" >&2
            return 1
        fi
        if (( SECONDS - start > READY_TIMEOUT )); then
            echo "Timeout waiting for server" >&2
            return 1
        fi
        sleep 5
    done
}

wait_for_port_free() {
    for _ in {1..90}; do
        if "${BASE_PYTHON}" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', ${PORT})); s.close()" 2>/dev/null; then
            return
        fi
        sleep 1
    done
    echo "Port ${PORT} is still in use" >&2
    return 1
}

# run_perf <benchmark> <config> <model> <dataset file under data/>
run_perf() {
    local benchmark=$1
    local config=$2
    local model=$3
    local dataset=$4
    local name="${config}${TAG:+_$TAG}"
    local output_dir="${OUTPUTS_DIR}/${benchmark}/${name}"
    local dataset_path="${REPO_ROOT}/data/${dataset}"

    if [[ ! -f "$dataset_path" ]]; then
        echo "Dataset not found: $dataset_path" >&2
        return 1
    fi

    SERVER_LOG="${output_dir}_server.log"
    export FLUX_SERVER_LOG="$SERVER_LOG"            # a config that starts several servers logs them beside it
    mkdir -p "$output_dir"

    echo "=== Running ${benchmark}/${config} ==="
    wait_for_port_free
    setsid bash "${SCRIPT_DIR}/configs/${config}.sh" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    wait_for_ready

    if [[ "${ACC:-0}" == 1 ]]; then                 # no thinking unless ACC_EXTRA asks
        local acc_extra="${ACC_EXTRA:-}"
        [[ -n "$acc_extra" ]] || acc_extra='{}'
        echo "=== GSM8K accuracy of ${benchmark}/${config} ==="
        "${ACC_PYTHON:-$BASE_PYTHON}" "${SCRIPT_DIR}/gsm8k_acc.py" --url "http://127.0.0.1:${PORT}" --model "$model" \
            --concurrency "${ACC_CONCURRENCY:-32}" --extra "$acc_extra" --out "${output_dir}/gsm8k_acc.json" \
            || echo "GSM8K accuracy run failed or had failed requests" >&2
    fi

    local points=("${CONCURRENCIES[@]}")
    [[ $SWEEP == rate ]] && points=("${RATES[@]}")
    [[ $SWEEP == points ]] && points=("${POINTS[@]}")
    local point perf_args kind value label
    for point in "${points[@]}"; do
        kind=$SWEEP value=$point
        if [[ $SWEEP == points ]]; then
            case "$point" in
                c[0-9]*) kind=concurrency value="${point#c}" ;;
                r[0-9]*) kind=rate value="${point#r}" ;;
                *) echo "a point is cN or rX, got $point" >&2; return 1 ;;
            esac
        fi
        label="${kind}_${value}"
        local point_output_dir="${output_dir}/${label}"
        mkdir -p "$point_output_dir"

        if [[ $kind == rate ]]; then
            perf_args=(-c "$SEEDED_PERF" perf --rate "$value" --open-loop
                       --num "$("$BASE_PYTHON" -c "print(max(1, round($value * $DURATION)))")")
        else
            local num=$(( ${NUM_PER_POINT:-64} * value ))
            (( num < ${NUM_MIN:-0} )) && num=${NUM_MIN:-0}
            perf_args=(-m evalscope.cli.cli perf --parallel "$value" --num "$num")
        fi
        perf_args+=(
            --model "$model"
            --url "http://127.0.0.1:${PORT}/v1/chat/completions"
            --api openai
            --tokenizer-path "$TOKENIZER_PATH"
            --dataset line_by_line
            --dataset-path "$dataset_path"
            --max-tokens "${MAX_TOKENS:-2048}"
            --extra-args "$PERF_EXTRA"
            --no-stream
            --name "${benchmark}_${name}_${label}"
            --outputs-dir "$point_output_dir"
            --no-timestamp
        )

        echo "=== Running ${benchmark}/${config} at ${kind} ${value} $(date +%T) ==="
        "${VENV_PYTHON}" "${perf_args[@]}"
    done
    stop_server
    wait_for_port_free
}

trap stop_server EXIT
