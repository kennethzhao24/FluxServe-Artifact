# shellcheck shell=bash
# Sourced by flux_fcfs_nemotron.sh and b200_variant.sbatch: Nemotron's checkpoint and FP8 attention kernel by the GPU,
# where the caller has not set them.
#   B200 (SM100)           NEMOHF=nvidia/Nemotron-Labs-Diffusion-14B, FA4's E4M3 forward in every call
#   RTX PRO 6000 (SM120)   NEMOHF=nvidia/Nemotron-Labs-Diffusion-8B, and with FP8 KV FI8=auto (fi8 or FA4 per forward
#                          by the RTX PRO 6000 table), the paper engine's setting
# NEMOHF and FI8 given by the caller are kept (FI8=0: FA4 in every call). Another GPU needs NEMOHF.
_nemo_gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
case "$_nemo_gpu" in
    *B200*)
        NEMOHF="${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-14B}" ;;
    *"RTX PRO 6000"*)
        NEMOHF="${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-8B}"
        if [[ -z "${FI8+set}" && "${KVFP8:-1}" == 1 ]]; then
            FI8=auto
        fi ;;
    *)
        if [[ -z "${NEMOHF:-}" ]]; then
            echo "no default Nemotron checkpoint for GPU '${_nemo_gpu:-none}': set NEMOHF" >&2
            exit 1
        fi ;;
esac
unset _nemo_gpu
