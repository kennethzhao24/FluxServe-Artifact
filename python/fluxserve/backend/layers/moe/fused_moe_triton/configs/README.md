# Tuned tables for the fused MoE kernel

`triton_<version>/E=<experts>,N=<expert width>,device_name=<GPU>[_down].json` maps a token count M to the
Triton tile configuration of `fused_moe_kernel`; `_down` is the table of the second (down) GEMM. They are
read only when the server runs with `--moe-tuned-configs` (or `SGLANG_MOE_CONFIG_DIR` is set); otherwise
the kernel keeps its default tiles (`fused_moe_triton_config.py`).

Lookup, for this GPU's device name:
1. the table of the running Triton version;
2. the table of another Triton version, newest first;
3. the table of another GPU of the same architecture (`_SAME_ARCH_DEVICES`):
   - sm_90 (H100, GH200): the GH200's, then the H200's;
   - sm_100 (B200): the B200's;
   - sm_120 (RTX PRO 6000 editions): the Server Edition's;
4. for the down GEMM only: the first GEMM's table;
5. otherwise the default tiles.

TMA keys of an entry:
- `USE_TMA` is SGLang's, in down entries only. It makes the down GEMM read A and B through TMA descriptors, with A in the order of the sort, padded per block.
- `USE_TMA_B` is ours, in either table. It makes that GEMM read only B, the weights, through TMA; the layout is unchanged.
- Only the GH200 tables, tuned on our node, set `USE_TMA_B`.

| File | Source |
|---|---|
| `triton_3_6_0/E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition.json` | SGLang, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/`, commit `e76d36214b` ([#26496](https://github.com/sgl-project/sglang/pull/26496), 2026-06-04; Apache-2.0), unchanged |
| `triton_3_6_0/E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition_down.json` | same commit, unchanged; its `USE_TMA` entries are all false |
| `triton_3_6_0/E=256,N=512,device_name=NVIDIA_H200.json`, `..._down.json` | SGLang, same directory, commit `dc10483` ([#35374](https://github.com/sgl-project/sglang/pull/35374); Apache-2.0), unchanged; identical to main on 2026-10-15 (blobs `2f1c396`, `1e2a85e`). Tuned for Qwen3.6-35B-A3B-BF16. All 9 down entries have `USE_TMA: true`. On a GH200 (through the sm_90 fallback, or copied under its name): bit-exact, +13.4% capacity |
| `triton_3_6_0/E=256,N=512,device_name=NVIDIA_GH200_120GB.json`, `..._down.json` | Ours: tuned on a GH200 (2026-10-16). Search space: 432 tile configurations, each with the TMA options of both GEMMs. Grid: M = 16, 64, 128, 256, 512, 1024, 2048, 3072, 4096. Routing: uniform random. The tuned tables' bits equal the default tiles' at every M. The engine is level with the H200 tables plus `USE_TMA_B` (7.314 against 7.319 req/s). The first GEMM reads B through TMA at every M except 1024. The down GEMM uses `USE_TMA_B` up to M = 2048 and `USE_TMA` (BLOCK_SIZE_M 128) from 3072. The sm_90 fallback's first choice (H100) |
| `triton_3_4_0/E=256,N=512,device_name=NVIDIA_B200.json` | SGLang, `.../configs/triton_3_4_0/`, identical to main on 2026-10-15 (blob `500e5f0`; last touched by #23019, a move). First GEMM only, so the down GEMM reuses it. Not run on a B200 by us |
| `triton_3_6_0/E=128,N=704,device_name=NVIDIA_B200.json`, `..._down.json` | Ours: Diffusion-Gemma's experts (E = 128, N = 704, K = 2816, top-8, GELU (tanh)) tuned on a B200 (HiPerGator job 51909211, 2026-11-18) by `experiments/vllm/tune_moe_gemma_b200.sbatch` (`tools/moe/tune_moe.py`). Grid: M = 16, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192. Routing: uniform random. The tuned tables' bits equal the default tiles' at every M. Both GEMMs per layer: 238 us at M = 256 (one canvas), 399 us at 2048, 1,033 us at 8192 (32 canvases). BLOCK_SIZE_M 16 up to M = 256, 128 from 1024; the first GEMM reads B through TMA at every M but 8192, the down GEMM at every M |

Diffusion-Gemma's B200 table (E = 128, N = 704) is retuned with `experiments/vllm/tune_moe_gemma_b200.sbatch`, which runs
`tools/moe/tune_moe.py` on a B200 and copies its two files here. The B200's other kernel for these experts is
FlashInfer's CUTLASS MoE (`--moe-bf16-backend cutlass`).

SGLang tuned the RTX PRO 6000 and H200 tables for Qwen3.6-35B (E = 256, N = 512) with
`benchmark/kernels/fused_moe_triton`. LLaDA2.0-mini has the same E and N and hidden size 2048. To tune on our
node instead, run that script for E = 256, N = 512, K = 2048, bf16, and replace the files.
