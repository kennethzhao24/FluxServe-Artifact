#!/usr/bin/env bash
#SBATCH --job-name=b200-gemma-fa4-check
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=00:45:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# Diffusion-Gemma's FA4 on one B200 before any server runs it: the GPU tests (the sliding layers on the flash-attn-dllm
# fork's head_dim-256 kernel against FlashInfer and fp32, KV splits, a captured graph; the full layers as FA4 MLA
# against attn512 and fp32, a captured graph), then the layers' kernel times per forward size: BENCH=sliding
# (bench_gemma_sliding_b200.py, which writes the --gemma-sliding-table candidate into $OUT), full
# (bench_gemma_full_b200.py), all (the default: sliding and full), nemotron (bench_nemotron_fa4_b200.py: Nemotron's
# attention on the fork's forward against flash_attn_varlen_func), nemoattn (bench_nemotron_attn_b200.py: Nemotron's
# FA4 against FlashInfer's prefill backends, BF16 and E4M3 caches), fp8gemm (bench_fp8_gemm.py: W8A8 against BF16
# linear layers; on an RTX PRO 6000 with --partition=hpg-rtx6000 --gres=gpu:1 FP8_MODEL=8b) or none. GPU_TESTS: the test
# files (default the two Diffusion-Gemma ones; none for none), TESTS: more of them.
#
#   cd <repository root> && sbatch experiments/vllm/b200_fa4_check.sbatch
set -uo pipefail

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f "$REPO/experiments/vllm/bench_gemma_sliding_b200.py" ]] || { echo "submit from the repository root" >&2; exit 1; }
cd "$REPO" || exit 1
VENV="${FLUX_VENV:-/blue/juwang.ucf/yo493393.ucf/venv/fluxserve}"
OUT="${CHECK_OUT:-$REPO/experiments/vllm/outputs/fa4_check_${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT"
export PYTHONPATH="$REPO/python"                     # this tree's fluxserve; flash_attn.cute is the venv's fork
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton-cache-$(id -un)"
export TRITON_CACHE_DIR

hostname; date
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$VENV/bin/python" -c "import flash_attn.cute as c, torch; print('flash_attn.cute', c.__file__, 'torch', torch.__version__)"
status=0
GPU_TESTS="${GPU_TESTS:-test/runtime/test_diffusion_gemma_fa4_sm100_gpu.py test/runtime/test_diffusion_gemma_fa4_mla_gpu.py}"
[[ "$GPU_TESTS" == none ]] && GPU_TESTS=""
if [[ -n "$GPU_TESTS${TESTS:-}" ]]; then
    # shellcheck disable=SC2086
    "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs $GPU_TESTS ${TESTS:-} 2>&1 | tee "$OUT/pytest.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || status=1
fi
BENCH="${BENCH:-all}"
if [[ "$BENCH" == all || "$BENCH" == sliding ]]; then
    "$VENV/bin/python" experiments/vllm/bench_gemma_sliding_b200.py --out "$OUT/sliding_table_b200.json" \
        2>&1 | tee "$OUT/bench.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || status=1
fi
if [[ "$BENCH" == all || "$BENCH" == full ]]; then
    PYTHONPATH="$REPO/experiments/vllm:$PYTHONPATH" "$VENV/bin/python" experiments/vllm/bench_gemma_full_b200.py \
        --out "$OUT/full_b200.json" 2>&1 | tee "$OUT/bench_full.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || status=1
fi
if [[ "$BENCH" == fp8gemm ]]; then      # W8A8 against BF16 linear layers (FP8_MODEL=14b on a B200, 8b on an RTX PRO 6000)
    "$VENV/bin/python" experiments/vllm/bench_fp8_gemm.py --model "${FP8_MODEL:-14b}" \
        --out "$OUT/fp8_gemm_${FP8_MODEL:-14b}.json" 2>&1 | tee "$OUT/bench_fp8_gemm.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || status=1
fi
if [[ "$BENCH" == nemoattn ]]; then     # Nemotron's FA4 against FlashInfer's backends (BF16 and E4M3 caches)
    PYTHONPATH="$REPO/experiments/vllm:$PYTHONPATH" "$VENV/bin/python" experiments/vllm/bench_nemotron_attn_b200.py \
        --out "$OUT/nemotron_attn_b200.json" 2>&1 | tee "$OUT/bench_nemoattn.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || status=1
fi
if [[ "$BENCH" == nemotron ]]; then
    "$VENV/bin/python" experiments/vllm/bench_nemotron_fa4_b200.py --out "$OUT/nemotron_fa4_b200.json" \
        2>&1 | tee "$OUT/bench_nemotron.txt"
    [[ "${PIPESTATUS[0]}" == 0 ]] || status=1
fi
date
exit "$status"
