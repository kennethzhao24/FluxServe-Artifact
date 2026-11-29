#!/usr/bin/env bash
# SGLang serving Diffusion-Gemma 26B-A4B (google/diffusiongemma-26B-A4B-it) on B200s: DP independent servers, each on
# TP GPUs of its own, behind experiments/vllm/dp_proxy.py on PORT (the least-load front that every engine's DP form
# uses here); with DP=1 the one server listens on PORT itself. It runs in the foreground until it is killed (TERM or
# INT), and then stops every server it started; if a server or the front dies, it stops the others and exits 1.
#
#   DP=<n> TP=<m> PORT=<p> bash experiments/gemma/sglang_b200/sglang_gemma_b200.sh
#
# The decoding and the API are experiments/gemma/sglang/sglang_gemma.sh's (the RTX PRO 6000 baseline): SGLang 0.5.22
# + PR #48943 (6dda4e7d2 cherry-picked), Gemma4Renoise with the checkpoint's generation config (gemma_ckpt.yaml), BF16
# weights and KV, FCFS, SGLang's own dLLM scheduler with first-done-first-out (its default), /v1/chat/completions with
# usage counts (clients read token counts with --usage). Only the sizes are the B200's.
#   MODEL=gemma         gemma, or nemotron: Nemotron-Labs-Diffusion (NEMOHF, default nvidia/Nemotron-Labs-Diffusion-14B)
#                       on SGLang's NemotronFastDiffuser with nemotron_fast.yaml (blocks of 32, threshold 0.9, greedy:
#                       requests must set temperature 0), FlashInfer attention by default, --trust-remote-code (the
#                       checkpoint's config class)
#   DP=1, TP=1          servers, and GPUs a server: DP x TP of CUDA_VISIBLE_DEVICES, in order
#   EP=0                1: --ep-size TP, the experts split over a server's GPUs (attention and the dense MLP stay TP)
#   PORT=8001           the front's port; the servers take PORT+1.. when free, else other free ports (DP=1: PORT)
#   MAXRUN=64           --max-running-requests, a server's
#   MEMFRAC=0.5         --mem-fraction-static: weights and KV pool; the rest holds the CUDA graphs and the denoiser's
#                       full-vocabulary fp32 transients (about 0.6 GB a running request), which the static share
#                       leaves out
#   CTX=8192            --context-length: the longest prompt here plus the 2,048-token output cap fit
#   ATTN=triton         --attention-backend: triton (Gemma4Renoise's default) or fa4; MODEL=nemotron: flashinfer
#                       (NemotronFastDiffuser's default) or fa4
#   DECODEGRAPH=full    --cuda-graph-backend-decode: full, breakable or disabled
#   PREFILLGRAPH=0      1: --cuda-graph-backend-prefill full (Gemma4Renoise allows it with ATTN=fa4 only)
#   FDFO=1              0: --no-dllm-fdfo (the running requests' blocks in lockstep)
#   MOE=auto            --moe-runner-backend (auto is the Triton fused MoE for BF16 experts)
#   DLLM_CONFIG         the dLLM algorithm's YAML (default gemma_ckpt.yaml next to this script; MODEL=nemotron:
#                       nemotron_fast.yaml)
#   SGLANG_EXTRA_ARGS   more server flags, appended
#   SGLANG_PY           the interpreter that has SGLang (default the venv below)
#   HF_DIR              the Hugging Face home (default /blue/juwang.ucf/yo493393.ucf/huggingface; offline). The
#                       shell's HF_HOME is not read: it may be an image's mount point.
#   LOG_BASE            server i logs to <LOG_BASE>_dp<i>.log (default: FLUX_SERVER_LOG without ".log", which
#                       evalscope_common.sh sets, else ${TMPDIR:-/tmp}/sglang_gemma_<pid>)
#   DRY=1               print the command lines and stop
# Weights are read from the HF cache only (HF_HUB_OFFLINE=1). Gemma4Renoise turns the radix cache, chunked prefill
# and (except on fa4) prefill CUDA graphs off itself, and refuses a request's sampling seed or penalties (HTTP 400);
# every request uses the YAML's one seed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
B=/blue/juwang.ucf/yo493393.ucf
DP="${DP:-1}"
TP="${TP:-1}"
EP="${EP:-0}"
PORT="${PORT:-8001}"
MODEL="${MODEL:-gemma}"
case "$MODEL" in
    gemma) MODEL_PATH=google/diffusiongemma-26B-A4B-it ALGO=Gemma4Renoise ATTN="${ATTN:-triton}"
           DLLM_CONFIG="${DLLM_CONFIG:-gemma_ckpt.yaml}" ;;
    nemotron) MODEL_PATH="${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-14B}" ALGO=NemotronFastDiffuser ATTN="${ATTN:-flashinfer}"
              DLLM_CONFIG="${DLLM_CONFIG:-nemotron_fast.yaml}" ;;
    *) echo "MODEL must be gemma or nemotron, got '$MODEL'" >&2; exit 1 ;;
esac
[[ "$DLLM_CONFIG" == /* ]] || DLLM_CONFIG="$HERE/$DLLM_CONFIG"
[[ -f "$DLLM_CONFIG" ]] || { echo "no Gemma4Renoise config '$DLLM_CONFIG'" >&2; exit 1; }
SGLANG_PY="${SGLANG_PY:-$B/venv/sglang_gemma/bin/python}"
[[ -x "$SGLANG_PY" ]] || { echo "SGLANG_PY=$SGLANG_PY is not an interpreter" >&2; exit 1; }
log_base="${LOG_BASE:-${FLUX_SERVER_LOG:-${TMPDIR:-/tmp}/sglang_gemma_$$.log}}"
log_base="${log_base%.log}"

export HF_HOME="${HF_DIR:-$B/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# kernel caches shared between jobs (Triton, TorchInductor, FlashInfer's JIT), as the RTX PRO 6000 runs keep them
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$B/.cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$B/.cache/triton}" TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$B/.cache/inductor}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$B/.cache}"
if [[ -z "${CUDA_HOME:-}" ]]; then                  # nvcc for kernels compiled at first use
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh 2>/dev/null || true
    if module load cuda/13.0.2 2>/dev/null && command -v nvcc >/dev/null; then
        CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
        export CUDA_HOME
    fi
fi

IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $(( DP * TP - 1 )))}"
(( ${#gpus[@]} >= DP * TP )) || { echo "DP=$DP x TP=$TP needs $(( DP * TP )) GPUs, have ${#gpus[@]}" >&2; exit 1; }

# The servers' API ports (PORT itself when DP=1) and their NCCL rendezvous ports: free on this node now, distinct,
# and below the kernel's ephemeral range (as SGLang's own choice), where no outgoing connection can take one before
# the server binds it (a port in that range was taken so within a minute, job 52127505).
read -r -a ports <<< "$("$SGLANG_PY" - "$PORT" "$DP" <<'EOF'
import random, socket, sys
port, n = int(sys.argv[1]), int(sys.argv[2])
try:
    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        ephemeral = int(f.read().split()[0])
except (OSError, ValueError, IndexError):
    ephemeral = 32768
chosen = {port}
def free(p):
    s = socket.socket()
    try:
        s.bind(("0.0.0.0", p))
        return True
    except OSError:
        return False
    finally:
        s.close()
def pick(prefer=None):
    if prefer is not None and prefer < ephemeral and prefer not in chosen and free(prefer):
        chosen.add(prefer)
        return prefer
    for p in random.sample(range(20000, ephemeral), 2000):
        if p not in chosen and free(p):
            chosen.add(p)
            return p
    raise SystemExit("no free port")
api = [port] if n == 1 else [pick(port + 1 + i) for i in range(n)]
nccl = [pick() for _ in range(n)]
print(*(api + nccl))
EOF
)"
(( ${#ports[@]} == 2 * DP )) || { echo "could not choose ports" >&2; exit 1; }

server_cmd() {   # <api port> <nccl port>: one server's command line
    cmd=("$SGLANG_PY" -m sglang.launch_server --model-path "$MODEL_PATH"
         --host 127.0.0.1 --port "$1" --nccl-port "$2" --tensor-parallel-size "$TP" --data-parallel-size 1
         --max-running-requests "${MAXRUN:-64}" --dtype bfloat16 --mem-fraction-static "${MEMFRAC:-0.5}"
         --context-length "${CTX:-8192}" --schedule-policy fcfs --disable-radix-cache
         --dllm-algorithm "$ALGO" --dllm-algorithm-config "$DLLM_CONFIG"
         --attention-backend "$ATTN" --cuda-graph-backend-decode "${DECODEGRAPH:-full}")
    [[ "$MODEL" == nemotron ]] && cmd+=(--trust-remote-code)
    [[ "$EP" == 1 ]] && cmd+=(--ep-size "$TP")
    [[ "${PREFILLGRAPH:-0}" == 1 ]] && cmd+=(--cuda-graph-backend-prefill full)
    [[ "${FDFO:-1}" == 0 ]] && cmd+=(--no-dllm-fdfo)
    [[ "${MOE:-auto}" != auto ]] && cmd+=(--moe-runner-backend "$MOE")
    if [[ -n "${SGLANG_EXTRA_ARGS:-}" ]]; then
        read -r -a extra <<< "$SGLANG_EXTRA_ARGS"
        cmd+=("${extra[@]}")
    fi
    return 0
}

pids=()
proxy=
stop_all() {
    trap - EXIT TERM INT
    set +e
    [[ -n "$proxy" ]] && kill -TERM "$proxy" 2>/dev/null
    local pid alive deadline=$(( SECONDS + 90 ))
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; done
    while (( SECONDS < deadline )); do
        alive=0
        for pid in "${pids[@]}"; do kill -0 -- "-$pid" 2>/dev/null && alive=1; done
        (( alive )) || break
        sleep 1
    done
    for pid in "${pids[@]}"; do kill -KILL -- "-$pid" 2>/dev/null; done
    [[ -n "$proxy" ]] && kill -KILL "$proxy" 2>/dev/null
    wait 2>/dev/null
    echo "sglang_gemma_b200: stopped $(( ${#pids[@]} )) server(s) $(date +%T)"
}
trap stop_all EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

backends=()
for (( i = 0; i < DP; i++ )); do
    port="${ports[$i]}"
    devs=$(IFS=,; echo "${gpus[*]:$(( i * TP )):$TP}")
    server_cmd "$port" "${ports[$(( DP + i ))]}"
    if [[ -n "${DRY:-}" ]]; then
        echo "CUDA_VISIBLE_DEVICES=$devs ${cmd[*]}"
        continue
    fi
    # each server in a session of its own, so that stop_all reaches its scheduler and TP workers as a group
    CUDA_VISIBLE_DEVICES="$devs" setsid "${cmd[@]}" > "${log_base}_dp$i.log" 2>&1 &
    pids+=("$!")
    backends+=("127.0.0.1:$port")
    echo "server $i on GPUs $devs, port $port (NCCL ${ports[$(( DP + i ))]}), pid $!, log ${log_base}_dp$i.log"
done
if [[ -n "${DRY:-}" ]]; then
    (( DP > 1 )) && echo "$SGLANG_PY $REPO_ROOT/experiments/vllm/dp_proxy.py --port $PORT --backends <the servers>"
    trap - EXIT
    exit 0
fi
if (( DP > 1 )); then
    "$SGLANG_PY" "$REPO_ROOT/experiments/vllm/dp_proxy.py" --port "$PORT" --backends "$(IFS=,; echo "${backends[*]}")" &
    proxy=$!
    echo "front (dp_proxy.py) on port $PORT"
fi
set +e
wait -n "${pids[@]}" ${proxy:+"$proxy"}
echo "sglang_gemma_b200: a server or the front exited ($?) $(date +%T); stopping the rest" >&2
exit 1
