#!/usr/bin/env bash
#SBATCH --job-name=b200-gemma-variant
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96gb
#SBATCH --time=01:30:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# One configuration on one GPU: GSM8K accuracy (ACC=1), then the Poisson sweep (1-6 req/s, 120 s each).
# VARIANT:
#   vllm[:rN]        configs/tp1_gemma_vllm.sh through evalscope_vllm.sh (rN: --max-num-seqs N, MAXSEQS)
#   vllm:tp4[:rN]    configs/tp4_gemma_vllm.sh on four GPUs (sbatch --gres=gpu:b200:4): TP 4 with expert parallelism
#   gemma:tpN / :dpN on N GPUs (sbatch --gres=gpu:b200:N): tpN one server at TP = EP = N; dpN N replicas of the
#                    variant behind dp_proxy.py (configs/flux_dp_gemma_b200.sh; with tpM, N replicas of M GPUs each);
#                    with multi-GPU: arX --tp-allreduce X, nofa SLIDING=flashinfer, nofo FUSED=0, triton / tuned the
#                    Triton experts
#   gemma[:opt...]   Diffusion-Gemma on a B200 with configs/flux_fcfs_gemma_b200.sh's defaults, the fastest measured
#                    (FCFS, R = B_f = 32, plans of 2, decode with prefill; NVFP4 W4A4 experts on the CUTLASS MoE, the
#                    fused commit, --fused-ops all, decode graphs at every row count, the sliding layers on FA4, the
#                    full layers as FA4 MLA, mixed graphs), with options: cutlass MOE=cutlass (BF16 experts: vLLM's
#                    numerics), nofc FUSECOMMIT=0, fc8 FUSEROWS=8, nomg MIXEDGRAPHS=0, nomla FULLMLA=0 KFROMV=0 (which
#                    also takes the mixed graphs away), rN R = B_f = N, bfN BF=N, gmuNN GMU=0.NN
#   config:<name>    configs/<name>.sh as it is (flux_fs_gemma_b200, flux_fs_nemotron, flux_fs_gemma: the request scheduler FS;
#                    flux_fcfs_gemma: the earlier FCFS baseline); a Nemotron config is loaded without thinking
#   nemo[:opt...]    Nemotron-Labs-Diffusion, configs/flux_fcfs_nemotron.sh (FCFS, R = B_f = 64, plans of 2, decode
#                    with prefill, FP8 KV, the masked head, --fused-ops qkv,norms; no thinking). The checkpoint
#                    follows the GPU (configs/nemotron_defaults.sh): the 14B on a B200, the 8B with FI8=auto on an
#                    RTX PRO 6000. Options: m8b / m14b the checkpoint whatever the GPU, fi8 FI8=auto, fa4 FI8=0 (FA4
#                    in every call on SM120), bfN R = B_f = N, kv16 KVFP8=0 (BF16 KV and attention), old
#                    FLUX_FA4_SM100_FORWARD=0 (FA4 through flash_attn_varlen_func: two calls and a merge, the
#                    interface at every layer), gmuNN GMU=0.NN, w8 LINFP8=1 (the linear layers as W8A8 FP8 GEMMs),
#                    w8cut the same on FlashInfer's CUTLASS bmm_fp8, w8mlp / w8attn only the MLPs' / the attention's
#                    projections (LINFP8LAYERS), diag (with w8: diag_fp8_linear.py's shadow in place of the
#                    conversion, no decode graphs; the server answers as a BF16 one and writes W8A8's error per
#                    layer on its own activations to outputs/fp8_diag_<job>.json)
#                    On an RTX PRO 6000 (SM120), where FA4 is flux-kernel's vendored tree, give the partition and the
#                    path:  VARIANT=nemo FLUX_KERNEL_PATH=<checkout with built ops>/flux-kernel/python \
#                           sbatch --partition=hpg-rtx6000 --gres=gpu:1 experiments/vllm/b200_variant.sbatch
#   <MOE>[:opt...]   Diffusion-Gemma from the bare engine, for ablations: configs/flux_fcfs_gemma_b200.sh with nothing
#                    on but what the options name (no fused kernels, graphs at the powers of two, FlashInfer
#                    attention), MOE=<MOE> (cutlass, tuned, triton, w4a4) and options (the config's variables): fo FUSED=1
#                    (--fused-ops all), g GRAPHBS=all (decode graphs at every row count to 32), kv8 KVFP8=1, gf8
#                    GFULL8=1, kfv KFROMV=1, fc FUSECOMMIT=1, fc8 FUSECOMMIT=1 FUSEROWS=8, fa SLIDING=fa4 (the
#                    sliding layers on the SM100 FA4 kernel), mla KFROMV=1 FULLMLA=1 (the full layers as FA4 MLA),
#                    rN R=N with B_f = N (the config's R; FCFS keeps them equal), bfN BF=N, gmuNN GMU=0.NN, mg MIXEDGRAPHS=1 (forwards
#                    with committing rows in graphs of their own; with fa and kfv or mla)
# One job per variant, so that they run side by side on their own GPUs (from the repository root):
#   for v in vllm gemma gemma:cutlass; do
#       VARIANT=$v sbatch --job-name="gemma-${v//:/-}" experiments/vllm/b200_variant.sbatch
#   done
# Jobs may share a node: each serves on its own port, and each keeps a private copy of the CUTLASS tactics file.
# SWEEP, ACC and CONCURRENCIES_LIST / RATES_LIST pass through (defaults: the rate sweep with accuracy). PROFILE=1: the
# server writes FLUX_TORCH_PROFILE (kernels of a window of plans held by at least PROFILE_MIN_STATES requests),
# FLUX_PLAN_TIMING and FLUX_OVERHEAD_TIMING records into experiments/vllm/outputs/profile_<job>/, e.g.
#   VARIANT=cutlass:fo:g PROFILE=1 PROFILE_MIN_STATES=1 SWEEP=concurrency CONCURRENCIES_LIST=1 ACC=0 sbatch ...
# Different GPUs differ by a few percent: compare variants with that in mind (or repeat one).
set -uo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$REPO/experiments/vllm/evalscope_fluxserve.sh" ]] || { echo "submit from the repository root" >&2; exit 1; }
cd "$REPO" || exit 1
VARIANT="${VARIANT:?set VARIANT (vllm, gemma, nemo or <MOE>, each with its options)}"
export FLUX_VENV="${FLUX_VENV:-/blue/juwang.ucf/yo493393.ucf/venv/fluxserve}"
# the job's own port, or a free one when another process on the node holds it (job 51937180 lost its run so)
PORT=$("$FLUX_VENV/bin/python" - "$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))" <<'EOF'
import socket, sys
want = int(sys.argv[1])
for port in (want, 0):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        print(s.getsockname()[1])
        break
    except OSError:
        continue
    finally:
        s.close()
EOF
)
export PORT
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export SWEEP="${SWEEP:-rate}" ACC="${ACC:-1}"
if [[ "${PROFILE:-0}" == 1 ]]; then
    pdir="$REPO/experiments/vllm/outputs/profile_${SLURM_JOB_ID:-local}"
    mkdir -p "$pdir"
    export FLUX_TORCH_PROFILE="$pdir/torch" FLUX_TORCH_PROFILE_MIN_STATES="${PROFILE_MIN_STATES:-1}"
    export FLUX_PLAN_TIMING="$pdir/plan_timing.jsonl" FLUX_OVERHEAD_TIMING=1
fi

hostname; date
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "=== variant $VARIANT on port $PORT $(date +%T)"
if [[ "$VARIANT" == vllm:tp4* ]]; then             # vLLM on the allocation's four GPUs, TP 4 with EP
    if [[ "$VARIANT" == vllm:tp4:r* ]]; then
        export MAXSEQS="${VARIANT#vllm:tp4:r}"
    fi
    CONFIG=tp4_gemma_vllm TAG="tp4${MAXSEQS:+_r$MAXSEQS}" bash experiments/vllm/evalscope_vllm.sh || echo "vLLM failed"
elif [[ "$VARIANT" == vllm || "$VARIANT" == vllm:r* ]]; then
    if [[ "$VARIANT" == vllm:r* ]]; then
        export MAXSEQS="${VARIANT#vllm:r}" TAG="r${VARIANT#vllm:r}"
    fi
    bash experiments/vllm/evalscope_vllm.sh || echo "vLLM failed"
elif [[ "$VARIANT" == nemo || "$VARIANT" == nemo:* ]]; then
    IFS=: read -r -a parts <<< "$VARIANT"
    tag=nemo
    export R=64 BF=64 KVFP8=1 GMU=0.85
    for opt in "${parts[@]:1}"; do
        case "$opt" in
            bf[0-9]*) R="${opt#bf}"; BF="${opt#bf}" ;;
            kv16) KVFP8=0 ;;
            old) export FLUX_FA4_SM100_FORWARD=0 ;;
            gmu[0-9]*) GMU="0.${opt#gmu}" ;;
            m8b) NEMOHF=nvidia/Nemotron-Labs-Diffusion-8B ;;
            m14b) NEMOHF=nvidia/Nemotron-Labs-Diffusion-14B ;;
            fa4) FI8=0 ;;
            w8) export LINFP8=1 ;;
            w8cut) export LINFP8=1 LINFP8BACKEND=cutlass ;;
            w8mlp) export LINFP8=1 LINFP8LAYERS=mlp ;;
            w8attn) export LINFP8=1 LINFP8LAYERS=attention ;;
            fi8) FI8=auto ;;
            diag) export GRAPHS=0 FLUX_LAUNCH="$FLUX_VENV/bin/python $REPO/experiments/vllm/diag_fp8_linear.py"
                  export FP8_DIAG_OUT="$REPO/experiments/vllm/outputs/fp8_diag_${SLURM_JOB_ID:-local}.json" ;;
            *) echo "unknown option $opt in $VARIANT" >&2; exit 1 ;;
        esac
        tag="${tag}_$opt"
    done
    # the output directory is named by the second and the tag: two diag jobs that differ only in what they serve
    # and start together would share one (jobs 51985561 and 51985568 did)
    [[ -n "${FP8_DIAG_SERVE:-}" ]] && tag="${tag}_${FP8_DIAG_SERVE}"
    # SM120: flux-kernel's vendored FA4 (its E4M3 kernels) before the venv's flash_attn.cute, the SM100 fork
    [[ -n "${FLUX_KERNEL_PATH:-}" ]] && export PYTHONPATH="$FLUX_KERNEL_PATH${PYTHONPATH:+:$PYTHONPATH}"
    # the checkpoint and the FP8 attention kernel the options left open: the GPU's
    # shellcheck source=experiments/vllm/configs/nemotron_defaults.sh
    source "$REPO/experiments/vllm/configs/nemotron_defaults.sh"
    export NEMOHF
    [[ -n "${FI8+set}" ]] && export FI8
    echo "=== Nemotron: $NEMOHF, FI8=${FI8:-none}"
    CONFIG=flux_fcfs_nemotron MODEL_REPO="$NEMOHF" PERF_EXTRA='{}' TAG="$tag" \
        bash experiments/vllm/evalscope_fluxserve.sh || echo "FluxServe $VARIANT failed"
elif [[ "$VARIANT" == gemma || "$VARIANT" == gemma:* ]]; then
    IFS=: read -r -a parts <<< "$VARIANT"
    tag=gemma
    moe=w4a4
    config=flux_fcfs_gemma_b200
    for opt in "${parts[@]:1}"; do
        case "$opt" in
            tp[0-9]*) export TP="${opt#tp}" ;;
            dp[0-9]*) export DP="${opt#dp}"; config=flux_dp_gemma_b200 ;;
            nofa) export SLIDING=flashinfer ;;
            nograph) export GRAPHS=0 ;;
            nofo) export FUSED=0 ;;
            ar[a-z]*) export COMM_ARGS="${COMM_ARGS:-} --tp-allreduce ${opt#ar}" ;;
            triton|tuned) moe="$opt" ;;
            r[0-9]*) export R="${opt#r}" BF="${opt#r}" ;;
            bf[0-9]*) export BF="${opt#bf}" ;;
            gmu[0-9]*) export GMU="0.${opt#gmu}" ;;
            cutlass) moe=cutlass ;;
            nofc) export FUSECOMMIT=0 ;;
            fc8) export FUSECOMMIT=1 FUSEROWS=8 ;;
            nomg) export MIXEDGRAPHS=0 ;;
            nomla) export FULLMLA=0 KFROMV=0 ;;
            *) echo "unknown option $opt in $VARIANT" >&2; exit 1 ;;
        esac
        tag="${tag}_$opt"
    done
    shared="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
    tactics="${TMPDIR:-/tmp}/cutlass_tactics_b200.json"
    [[ -f "$shared" ]] && cp "$shared" "$tactics"
    CONFIG="$config" MOE="$moe" MOE_TACTICS="$tactics" TAG="$tag" \
        bash experiments/vllm/evalscope_fluxserve.sh || echo "FluxServe $VARIANT failed"
elif [[ "$VARIANT" == config:* ]]; then
    config="${VARIANT#config:}"
    [[ -f "$REPO/experiments/vllm/configs/$config.sh" ]] || { echo "no configs/$config.sh" >&2; exit 1; }
    [[ -n "${FLUX_KERNEL_PATH:-}" ]] && export PYTHONPATH="$FLUX_KERNEL_PATH${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$config" == *nemotron* ]]; then
        [[ "$config" == flux_fs_nemotron ]] && NEMOHF=nvidia/Nemotron-Labs-Diffusion-8B    # the config's own
        # shellcheck source=experiments/vllm/configs/nemotron_defaults.sh
        source "$REPO/experiments/vllm/configs/nemotron_defaults.sh"
        export NEMOHF MODEL_REPO="$NEMOHF" PERF_EXTRA="${PERF_EXTRA:-{\}}"
        [[ -n "${FI8+set}" ]] && export FI8
        echo "=== Nemotron: $NEMOHF, FI8=${FI8:-none}"
    fi
    if [[ "$config" == *gemma_b200* ]]; then        # a private copy of the CUTLASS MoE's tactics, as the gemma variant
        shared="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
        export MOE_TACTICS="${TMPDIR:-/tmp}/cutlass_tactics_b200.json"
        [[ -f "$shared" ]] && cp "$shared" "$MOE_TACTICS"
    fi
    CONFIG="$config" TAG="${TAG:-}" bash experiments/vllm/evalscope_fluxserve.sh || echo "FluxServe $VARIANT failed"
else
    IFS=: read -r -a parts <<< "$VARIANT"
    moe="${parts[0]}"
    tag="$moe"
    export FUSED=0 GRAPHBS="1 2 4 8 16 32" KVFP8=0 GFULL8=0 KFROMV=0 FUSECOMMIT=0 FUSEROWS=0 SLIDING=flashinfer FULLMLA=0 MIXEDGRAPHS=0
    export R=32 BF=32 GMU=0.8
    for opt in "${parts[@]:1}"; do
        case "$opt" in
            fa) SLIDING=fa4 ;;
            mg) MIXEDGRAPHS=1 ;;
            r[0-9]*) R="${opt#r}"; BF="${opt#r}" ;;
            bf[0-9]*) BF="${opt#bf}" ;;
            gmu[0-9]*) GMU="0.${opt#gmu}" ;;
            mla) KFROMV=1; FULLMLA=1 ;;
            fo) FUSED=1 ;;
            g) GRAPHBS=all ;;
            kv8) KVFP8=1 ;;
            gf8) GFULL8=1 ;;
            kfv) KFROMV=1 ;;
            fc) FUSECOMMIT=1 ;;
            fc8) FUSECOMMIT=1; FUSEROWS=8 ;;
            *) echo "unknown option $opt in $VARIANT" >&2; exit 1 ;;
        esac
        tag="${tag}_$opt"
    done
    shared="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
    tactics="${TMPDIR:-/tmp}/cutlass_tactics_b200.json"
    [[ -f "$shared" ]] && cp "$shared" "$tactics"
    CONFIG=flux_fcfs_gemma_b200 MOE="$moe" MOE_TACTICS="$tactics" TAG="$tag" \
        bash experiments/vllm/evalscope_fluxserve.sh || echo "FluxServe $VARIANT failed"
fi
echo "=== done $(date +%T)"
