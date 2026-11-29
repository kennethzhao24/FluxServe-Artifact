#!/usr/bin/env bash
set -euo pipefail

# Data parallelism on one node: DP replicas of flux_fcfs_gemma_b200.sh (its variables pass through: MOE, R, BF, GMU,
# ...), each on TP GPUs of its own (DP x TP GPUs in all, the allocation's), behind dp_proxy.py, which sends each
# request to the replica with the fewest in flight. PORT is the proxy's; the replicas serve on PORT+1.. and log beside
# the driver's server log (FLUX_SERVER_LOG, set by evalscope_common.sh).
#   DP=4, TP=1     replicas, and GPUs a replica (TP=2 with DP=2: two tensor-parallel replicas)
#   MOE_TACTICS    the CUTLASS MoE's tactics file: each replica reads a private copy of it
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DP="${DP:-4}"
TP="${TP:-1}"
PORT="${PORT:-8001}"
log_base="${FLUX_SERVER_LOG:-/tmp/flux_dp_$$.log}"
log_base="${log_base%.log}"
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $(( DP * TP - 1 )))}"
(( ${#gpus[@]} >= DP * TP )) || { echo "DP=$DP x TP=$TP needs $(( DP * TP )) GPUs, have ${#gpus[@]}" >&2; exit 1; }
backends=()
for (( i = 0; i < DP; i++ )); do
    port=$(( PORT + 1 + i ))
    devs=$(IFS=,; echo "${gpus[*]:$(( i * TP )):$TP}")
    tactics_env=()
    if [[ -n "${MOE_TACTICS:-}" ]]; then
        copy="${MOE_TACTICS%.json}_dp$i.json"
        [[ -f "$MOE_TACTICS" ]] && cp "$MOE_TACTICS" "$copy"
        tactics_env=(MOE_TACTICS="$copy")
    fi
    env CUDA_VISIBLE_DEVICES="$devs" PORT="$port" TP="$TP" "${tactics_env[@]}" \
        bash "$HERE/flux_fcfs_gemma_b200.sh" > "${log_base}_dp$i.log" 2>&1 &
    backends+=("127.0.0.1:$port")
    echo "replica $i on GPUs $devs, port $port, log ${log_base}_dp$i.log"
done
exec python "$HERE/../dp_proxy.py" --port "$PORT" --backends "$(IFS=,; echo "${backends[*]}")"
