# FluxServe against vLLM on one GPU: Diffusion-Gemma and Nemotron

Serving runs of FluxServe and vLLM under the same load generator (evalscope perf on GSM8K prompts), one server on one
GPU. They cover three model and GPU pairs:

| model | GPU | external baseline | FluxServe config |
|---|---|---|---|
| Diffusion-Gemma 26B-A4B | B200 (SM100) | vLLM 0.26 | `configs/flux_fcfs_gemma_b200.sh` |
| Nemotron-Labs-Diffusion-14B | B200 (SM100) | none run here; the baseline is FluxServe in BF16 | `configs/flux_fcfs_nemotron.sh` |
| Nemotron-Labs-Diffusion-8B | RTX PRO 6000 (SM120) | none run here; the baseline is FluxServe in BF16 | `configs/flux_fcfs_nemotron.sh` |

The engine runs are FCFS measurements on HiPerGator. They are not the paper's capacity references: those belong to
the frozen engine and its own inputs (`CLAUDE.md`, Section 0). The measurements, their jobs and the prior art are in
`develop_doc/dev_note.md`, Sections 53–61. This file is meant to be enough to repeat them: the environment
(Section 2), how each configuration runs (Section 3), what each model's engine keeps (Section 4), the scheduler's
settings (Section 5), the load and the outputs (Section 6), the checks (Section 7) and the pitfalls (Section 8).

## 1. Files

| file | what it does |
|---|---|
| `b200_variant.sbatch` | **the entry point**: one configuration (`VARIANT`) on one GPU, GSM8K accuracy and then the sweep |
| `evalscope_fluxserve.sh`, `evalscope_vllm.sh` | start one server (`configs/$CONFIG.sh`), run the accuracy and the sweep, stop it; the vLLM one runs inside the vLLM image |
| `evalscope_common.sh` | what the two drivers share (sourced): the evalscope environment, the sweep, the server's start and stop |
| `configs/tp1_gemma_vllm.sh`, `configs/tp4_gemma_vllm.sh` | vLLM serving Diffusion-Gemma on one GPU, and on four with expert parallelism |
| `configs/flux_fcfs_gemma_b200.sh` | FluxServe, Diffusion-Gemma on a B200: FCFS, every option a variable |
| `configs/flux_fcfs_nemotron.sh` | FluxServe, Nemotron on a B200 or an RTX PRO 6000: FCFS, every option a variable |
| `configs/nemotron_defaults.sh` | Nemotron's checkpoint and FP8 attention kernel by the GPU (sourced) |
| `configs/flux_fs_gemma_b200.sh`, `configs/flux_fs_nemotron.sh` | FluxServe with the request scheduler FS: Diffusion-Gemma on a B200, Nemotron-8B on an RTX PRO 6000 |
| `configs/flux_fs_gemma.sh` | FS on a BF16 Diffusion-Gemma engine with the RTX PRO 6000's costs (the first version; Section 5.3) |
| `configs/flux_llada.sh` | FluxServe, LLaDA2.x-mini on an RTX PRO 6000 or a B200: the engine and every compared algorithm (`ARM`); its guide is `experiments/llada/README.md` |
| `capacity.sbatch`, `measure_capacity.py`, `fit_scheduler_inputs.py` | the scheduler's time inputs on a GPU: one capacity run and its fit (Section 5.4) |
| `scheduler_inputs.json` | the inputs measured here, with their jobs |
| `flux_env.sh` | the environment a FluxServe server of this checkout runs in (sourced) |
| `configs/flux_fcfs_gemma.sh` | FluxServe, Diffusion-Gemma: the earlier FCFS baseline (one forward a plan, prefill first) |
| `gsm8k_acc.py` | GSM8K accuracy against a running server (1,319 test prompts) |
| `read_runs.py` | a finished run's table: accuracy, and per point requests, failures, req/s, latency, output tokens |
| `compare_texts.py` | whether two runs answered each prompt with the same text at one concurrency |
| `b200_fa4_check.sbatch` | the GPU tests and the kernel benches (`bench_*.py`) on one GPU |
| `diag_fp8_linear.py` | W8A8's error per layer on a server's own activations, and servers with a chosen error in their GEMMs |
| `sweep_mns_vllm.sh` | vLLM's `--max-num-seqs` swept, one server each |
| `tune_moe_gemma_b200.sbatch`, `b200_moe_ab.sbatch` | the Triton MoE table for a B200; the first, serial A/B of the experts' kernels (superseded by one job a variant) |

## 2. The environment

### 2.1 What the runs used

| part | version |
|---|---|
| GPUs | NVIDIA B200 (SM100, 183 GB) and RTX PRO 6000 Blackwell Server Edition (SM120, 98 GB), driver 580.178, one GPU a server |
| FluxServe | this branch; torch 2.11.0+cu130, Triton 3.6.0, FlashInfer 0.6.18 |
| FA4 on a B200 | FLX-OSS's flash-attn-dllm fork, branch `gemma-hd256-local` at `2dc319e`, installed as `flash_attn.cute` |
| FA4 on an RTX PRO 6000 | flux-kernel's vendored tree, `flux-kernel/python/flash_attn/cute` |
| vLLM | 0.26, in an Apptainer image with CUDA 12.9 |
| load generator | evalscope at `acd09b4` (the drivers install it into a venv of its own at the first run) |
| prompts | `data/gsm8k.jsonl` (in the repository) |

| checkpoint | revision |
|---|---|
| `google/diffusiongemma-26B-A4B-it` | `f7f5b7f5` |
| `nvidia/Nemotron-Labs-Diffusion-14B` | `f8c3e2c0` |
| `nvidia/Nemotron-Labs-Diffusion-8B` | `16c67f05` |

### 2.2 Setting it up

1. **FluxServe's environment.** `scripts/install_sm100.sh` holds the steps for a B200 (a venv, `pip install -e
   ".[sm100,dev]"`, flux-kernel's ops, the native scheduler `flux-scheduler`); put your own venv path in it. On an
   RTX PRO 6000 the image `docker://flxoss/fluxserve:v0.1-cu130-sm120` has the same stack
   (`docs/guides/scheduler.md`, "Environment"), or build the venv's flux-kernel ops for SM120 too.
2. **The checkpoints** into a Hugging Face home (`hf download <repo>`); the runs are offline (`HF_HUB_OFFLINE=1`).
3. **vLLM** as an Apptainer image (Diffusion-Gemma only).
4. **Point the scripts at them.** Their defaults are this cluster's paths:

   | variable | meaning |
   |---|---|
   | `FLUX_VENV` | the environment of step 1 |
   | `HF_DIR` | the Hugging Face home (FluxServe's runs) |
   | `APPTAINER_IMAGE`, `HF_BIND` | the vLLM image, and `<Hugging Face home>:/mnt/huggingface` |
   | `FLUX_KERNEL_PATH` | RTX PRO 6000 with a venv built for a B200: `<checkout with built ops>/flux-kernel/python`, so that the vendored FA4 comes before the fork |
   | `MOE_TACTICS_SHARED` | a file that keeps the CUTLASS MoE's tactics between servers (made at the first start) |

   The `#SBATCH` lines name this cluster's account and partitions: give yours on the command line
   (`sbatch --account=... --qos=... --partition=... --gres=...`).

### 2.3 Rules of a run

- **Run from a frozen copy.** A job reads its scripts and code while it runs, so submit from a read-only copy of the
  tree (`rsync` without `.git`, `outputs` and caches; `chmod -R a-w` except `experiments/vllm/outputs`), never from a
  checkout that is being edited.
- **One job a configuration**, each on its own GPU and port (`b200_variant.sbatch` picks the port).
- **Compare runs of the same hour**, and repeat a configuration before reading a small difference: two GPUs differ
  by a few percent, and one snapshot gave 0.74 s at night and 0.82 s in the afternoon at one client.

## 3. How to run each configuration

Submit from the repository root (of the frozen copy). `VARIANT` names the configuration; the other variables are the
sweep's (Section 6).

```bash
VARIANT=<variant> sbatch --job-name=<name> experiments/vllm/b200_variant.sbatch
```

### 3.1 vLLM (Diffusion-Gemma)

| `VARIANT` | server |
|---|---|
| `vllm` | `configs/tp1_gemma_vllm.sh`: `--max-num-seqs 32`, `--gpu-memory-utilization 0.4`, `TRITON_ATTN`, decode graphs (`FULL_DECODE_ONLY`) |
| `vllm:rN` | the same at `--max-num-seqs N` |

- `--max-num-seqs 32` gives about 93% of vLLM's peak throughput on a B200 at about half the latency of 64.
- `--gpu-memory-utilization 0.4`: vLLM's memory profile leaves out the full-canvas fp32 logits (8 GiB at 32
  sequences), so its default runs out of memory.
- The requests carry `"temperature": null`: vLLM refuses a temperature for this model and evalscope sends 0.0.
- Four GPUs: `PORT=8000 CONFIG=tp4_gemma_vllm bash experiments/vllm/evalscope_vllm.sh` in a four-GPU allocation.

### 3.2 FluxServe, Diffusion-Gemma on a B200

`VARIANT=gemma[:option...]` runs the config's defaults, the fastest configuration measured (Section 4.1):

| option | meaning |
|---|---|
| `cutlass` | BF16 experts: vLLM's numerics |
| `nofc`, `fc8` | without the fused commit; the fused commit with 8 more graph rows |
| `nomg`, `nomla` | without mixed graphs; without MLA and K from V (and so without mixed graphs) |
| `rN`, `bfN`, `gmuNN` | R = B_f = N, B_f alone, `--gpu-memory-utilization 0.NN` |

| what | `VARIANT` |
|---|---|
| the default (W4A4 experts, the fused commit) | `gemma` |
| the same at vLLM's numerics (BF16 experts and KV) | `gemma:cutlass` |
| a larger batch, for the peak throughput | `gemma:r96:gmu60` |

**Ablations** start from the bare engine instead (no fused kernels, graphs at the powers of two, FlashInfer
attention): `VARIANT=<MOE>[:letter...]` turns on only what it names. The runs of `dev_note.md`, Sections 53–56, are
named this way: `gemma` is `w4a4:fo:g:fc:fa:mla:mg` and `gemma:cutlass:nofc` is `cutlass:fo:g:fa:mla:mg` (the same
command lines).

| part | values |
|---|---|
| `<MOE>` | `cutlass` BF16 experts on FlashInfer's CUTLASS MoE (vLLM's kernel on a B200); `w4a4` NVFP4 experts on it; `triton` / `tuned` the Triton kernel with default tiles / its B200 table |
| `fo` | `--fused-ops all` |
| `g` | decode graphs at every row count to B_f |
| `fa` | the sliding layers on FA4's SM100 kernel |
| `mla` | the full layers with K from V, as FA4 MLA (`kfv`: K from V on attn512) |
| `mg` | forwards with committing rows in decode graphs of their own (needs `fa` and `kfv` or `mla`) |
| `fc`, `fc8` | the fused commit, and with 8 more graph rows |
| `kv8`, `gf8` | FP8 KV, and the full layers on E4M3 products (not with `fa` or `mla`) |
| `rN`, `bfN`, `gmuNN` | R = B_f = N, B_f alone, `--gpu-memory-utilization 0.NN` |

### 3.3 FluxServe, Nemotron

`VARIANT=nemo[:option...]`; the requests run without thinking. The checkpoint follows the GPU
(`configs/nemotron_defaults.sh`): **the 14B on a B200, the 8B on an RTX PRO 6000**, the latter with fi8 or FA4 chosen
per forward. The job's log names what it chose.

| what | command |
|---|---|
| the 14B on a B200 | `VARIANT=nemo sbatch experiments/vllm/b200_variant.sbatch` |
| the 8B on an RTX PRO 6000 | `VARIANT=nemo FLUX_KERNEL_PATH=<...>/flux-kernel/python sbatch --partition=hpg-rtx6000 --gres=gpu:1 experiments/vllm/b200_variant.sbatch` |

| option | meaning |
|---|---|
| `m8b`, `m14b` | the checkpoint, whatever the GPU |
| `fi8`, `fa4` | SM120: fi8 or FA4 per forward by the RTX PRO 6000 table (the default there); FA4 in every call |
| `bfN`, `gmuNN` | R = B_f = N, `--gpu-memory-utilization 0.NN` |
| `kv16` | BF16 KV and attention |
| `old` | B200: FA4 through `flash_attn_varlen_func`, the path before `fa4_sm100.py` |
| `w8`, `w8mlp`, `w8attn`, `w8cut` | W8A8 linear layers: all, the MLPs only, the attention's only, all on FlashInfer's CUTLASS GEMM |
| `diag` | with `w8`: `diag_fp8_linear.py` in place of the conversion, no decode graphs |

The Nemotron runs of `dev_note.md` used
`SWEEP=concurrency CONCURRENCIES_LIST="1 32 64 128 256" NUM_PER_POINT=5 NUM_MIN=64 ACC=1`; their directories are
tagged `nemo` (the 14B) and `nemo_m8b_fi8` (the 8B).

### 3.4 FluxServe with the request scheduler, and the earlier baseline

`VARIANT=config:<name>` runs `configs/<name>.sh` as it is (Section 5 has their settings):

| what | command |
|---|---|
| FS, Nemotron-8B on an RTX PRO 6000 | `VARIANT=config:flux_fs_nemotron FLUX_KERNEL_PATH=<...>/flux-kernel/python sbatch --partition=hpg-rtx6000 --gres=gpu:1 experiments/vllm/b200_variant.sbatch` |
| its FCFS counterpart (R = B_f = 32) | `VARIANT=nemo:bf32 FLUX_KERNEL_PATH=<...> sbatch --partition=hpg-rtx6000 --gres=gpu:1 experiments/vllm/b200_variant.sbatch` |
| FS, Diffusion-Gemma on a B200 | `VARIANT=config:flux_fs_gemma_b200 sbatch experiments/vllm/b200_variant.sbatch` |
| its FCFS counterpart (R = B_f = 32) | `VARIANT=gemma sbatch experiments/vllm/b200_variant.sbatch` |
| the earlier FCFS baseline, Diffusion-Gemma | `VARIANT=config:flux_fcfs_gemma sbatch experiments/vllm/b200_variant.sbatch` |

Inside an allocation the driver runs alone: `CONFIG=flux_fs_gemma SWEEP=rate ACC=1 bash experiments/vllm/evalscope_fluxserve.sh`.

## 4. What each model keeps

### 4.1 Diffusion-Gemma 26B-A4B on a B200

Kept as the config's defaults:

| setting | value | why |
|---|---|---|
| policy | FCFS, R = B_f = 32 | vLLM's 32 sequences at a time; R = B_f, so nothing is preempted |
| execution | plans of 2 forwards, decode with prefill | the current baselines' execution |
| canvas, block, page | 256 tokens each | the model's canvas |
| experts | NVFP4 W4A4 on FlashInfer's CUTLASS MoE, tactics kept in a file | the CUTLASS MoE is the largest single gain; W4A4 is faster again than BF16 on it, GSM8K the same |
| commit | fused into the next canvas's first step | one forward less a canvas; the tokens are unchanged |
| KV cache | BF16 | both SM100 FA4 kernels read BF16 |
| layer kernels | `--fused-ops all` | 30–60% off the latency at the same experts |
| decode graphs | every row count to B_f | no forward padded to a power of two |
| sliding layers | FA4's SM100 head_dim-256 kernel over the BF16 cache | 12–28% off the latency |
| full layers | K from V, as FA4 MLA | pays at saturation and lets mixed graphs run |
| committing forwards | decode graphs of their own (mixed graphs) | with MLA, 10–16% below the same without at every rate |
| memory | `--gpu-memory-utilization 0.8`, `--max-scheduled-tokens` max(8192, 256 B_f) | lower the first at R ≥ 64 (0.6) |

Measured and left as options:

| option | finding |
|---|---|
| BF16 experts (`gemma:cutlass`) | vLLM's numerics, for the comparison at equal numerics |
| R = B_f of 64 or 96 (`gemma:r96:gmu60`) | changes little below 9 req/s; lifts the peak (BF16 experts: from 9.9 to 10.7 req/s). R stays 32, vLLM's 32 sequences |
| FP8 KV, K from V on attn512 | no clear gain at these short contexts; FP8 KV takes neither FA4 kernel |

Mean latency in seconds at each Poisson rate (GSM8K with thinking, about 645 output tokens a request):

| configuration | 1 | 2 | 3 | 4 | 5 | 6 req/s | GSM8K |
|---|---|---|---|---|---|---|---|
| vLLM (three runs) | 0.52 | 0.62 | 0.87 | 1.26 | 1.74 | 3.04 | 0.951 |
| `gemma`, the default (one run, job 52016099) | 0.31 | 0.37 | 0.42 | 0.49 | 0.59 | 0.78 | 0.955 |
| `gemma:cutlass:nofc`, vLLM's numerics (two runs) | 0.38 | 0.43 | 0.53 | 0.65 | 0.78 | 0.95 | 0.955 |

The default's latency is 0.60 → 0.26 of vLLM's from 1 to 6 req/s; at vLLM's numerics it is 0.73 → 0.31. GSM8K is
0.945–0.955 in every configuration against vLLM's 0.948–0.954 (`dev_note.md`, Sections 53.6, 54.8, 55.5, 56, 61.4).

### 4.2 Nemotron-Labs-Diffusion-14B on a B200

| setting | value | why |
|---|---|---|
| checkpoint | the 14B, chosen by the GPU | |
| mode | diffusion, threshold 0.9, no self-speculation | the paper's mode for Nemotron |
| policy | FCFS, R = B_f = 64 | B_f 128 is within ±3%: the server is bound by its GEMMs |
| execution | plans of 2 forwards, decode with prefill | the current baselines' execution |
| block, page | 32 tokens | the checkpoint's block |
| attention | FA4 over paged KV, through the fork's forward (`fa4_sm100.py`) | mixed rows as two calls into one output, replayed calls |
| KV cache | E4M3, attention in E4M3 | the same speed and accuracy as BF16 at short contexts; half the memory |
| decode graphs | every row count to B_f | |
| layer kernels | `--fused-ops qkv,norms`, the masked head | the paper's Nemotron engine |
| linear layers | **BF16** | W8A8 stays off (below) |
| limits | `--max-model-len 8192`, 2,048 output tokens in the sweep, `--gpu-memory-utilization 0.85` | |

### 4.3 Nemotron-Labs-Diffusion-8B on an RTX PRO 6000

As the 14B, and by the GPU:

| setting | value | why |
|---|---|---|
| checkpoint | the 8B | the paper's Nemotron |
| attention | flux-kernel's vendored FA4 and fi8, chosen per forward by the RTX PRO 6000 table (`FI8=auto`) | the paper engine's setting; every 8B run here had it, so it is not compared here with FA4 alone |
| linear layers | **BF16** | W8A8 stays off (below) |

### 4.4 W8A8 linear layers: implemented, off

`--linear-fp8 w8a8` (letters `w8`, `w8mlp`, `w8attn`) is in the engine and off by default (user, 2026-11-19: keep the
current state, no quantization). Without the flag no linear layer changes. What was measured, should it be turned on
(`dev_note.md`, Sections 59 and 60):

| model | setting to use | gain | cost |
|---|---|---|---|
| 8B, RTX PRO 6000 | all layers (`w8`) | +49–60% req/s at 32–256 clients | none seen: GSM8K and output lengths unchanged |
| 14B, B200 | the MLPs only (`w8mlp`) | +13–31% req/s | with all layers the outputs grow about 10% longer and more requests reach the 2,048-token limit |

- The 14B's longer outputs are the model's answer to any error of about 2.5% in its GEMMs, not a fault of the W8A8
  path; the 8B does not show it.
- A call's activation scale is its batch's, so a W8A8 server's answer to a prompt depends on the rows it is batched
  with: two runs give the same length for about 6% of prompts, against 80% in BF16.
- Turning it on in a campaign changes speed, so it needs its own capacity reference first.

## 5. The scheduler's settings

Every server here runs the paged scheduler; a configuration is FCFS or FS by the lines below. The request scheduler
itself (what it estimates and when) is described in `docs/guides/scheduler.md`.

### 5.1 The execution every server shares

| flag | value | meaning |
|---|---|---|
| `--scheduler-policy`, `--kv-cache-layout` | `paged` | rows are chosen plan by plan over a paged KV cache |
| `--decode-plan-forwards` | 2 | a plan is two forwards; rows are chosen again at every plan |
| `--decode-plan-lookahead` | 2 | |
| `--scheduler-decode-with-prefill` | on | a plan carries prefill beside its decode rows, each with its own token budget |
| `--max-num-seqs` (R) | per config | the residents: requests that hold KV on the device |
| `--max-forward-batch` (B_f) | per config | the rows of a forward |
| `--max-scheduled-tokens` | per config | a plan's token budget |

| config | policy | R | B_f | scheduled tokens | plan | decode with prefill |
|---|---|---|---|---|---|---|
| `flux_fcfs_gemma_b200` | FCFS | 32 | 32 | 8,192 | 2 forwards | yes |
| `flux_fcfs_nemotron` | FCFS | 64 | 64 | 4,096 | 2 forwards | yes |
| `flux_fs_gemma_b200` | FS | 128 | 32 | 8,192 | 2 forwards | yes |
| `flux_fs_gemma` | FS | 128 | 32 | 8,192 | 2 forwards | yes |
| `flux_fs_nemotron` | FS | 1,024 | 32 | 4,096 | 2 forwards | yes |
| `flux_fcfs_gemma` (the earlier baseline) | FCFS | 32 | 32 | 8,192 | 1 forward | no, prefill first |

- **FCFS** gives no `--request-policy` and keeps R = B_f: every resident has a row, so nothing waits for one and
  nothing is preempted.
- **FS** keeps more residents than rows (R > B_f), so a request can be paused in the middle of a block and another
  take its row, and ranks the residents by their estimated remaining work.

### 5.2 FS's flags and values

```
--request-policy srpt
--policy-profile      flux-scheduler/profiles/<profile>.npz
--policy-mask-profile flux-scheduler/profiles/<profile>_mask.npz
--policy-blend
--policy-boost-step-ms <delta>
--policy-prefill-cost  <a>,<b>
--policy-context-cost  <B>
--policy-row-contention 0.9,5
```

| flag | meaning |
|---|---|
| `--request-policy srpt` | rank requests by estimated remaining work |
| `--policy-profile` | 614 calibration requests of the model: the estimate at admission (from the prompt's mean input embedding), and the block statistics of the later stages |
| `--policy-mask-profile` | the estimate after a request's first denoising forward (from a hidden state over the mask positions) |
| `--policy-blend` | refresh the estimate at every block boundary from the blocks finished |
| `--policy-boost-step-ms` | δ: the time of one forward of a full batch divided by its rows, in ms; it converts forwards into time |
| `--policy-prefill-cost a,b` | a waiting request's prefill, `a·n + b·n·(p + n/2)/1000` ms for n new prompt tokens after p cached ones |
| `--policy-context-cost B` | ms per row-forward per 1,000 tokens of context |
| `--policy-row-contention 0.9,5` | the load's weight w on the remaining work: the share of recent plans with at least 0.9 B_f rows, over a 5 s time constant |

The values, each for one GPU and one engine:

| | Diffusion-Gemma, B200 | Diffusion-Gemma, RTX PRO 6000 | Nemotron-8B, RTX PRO 6000 | Nemotron-14B, B200 |
|---|---|---|---|---|
| config | `flux_fs_gemma_b200` | the paper's engine (`docs/guides/scheduler.md`) | `flux_fs_nemotron` | none: no profile (below) |
| source | measured here (Section 5.5) | `flux-scheduler/profiles/costs.json` | `costs.json` | measured here |
| profiles | `profile_gemma_c2k_fi8.npz`, `…_mask.npz` | the same | `profile_nemotron8.npz`, `…_mask.npz` | to be traced |
| R, B_f | 128, 32 | 128, 32 | 1,024, 32 | 1,024, 64 |
| δ (ms) | 2.782 | 5.523 chat / 5.488 reasoning / 5.527 mixed | 1.545 / 1.527 / 1.563 | 0.732 |
| prefill cost a,b | 0.007844, 0.000115 | 0.017254, 0.000504 | 0.041981, 0.000805 | 0.020098, 0.000658 |
| context cost B | 0.0509 | 0.12901 | 0.02575 | 0.0309 |
| row contention | 0.9, 5 | 0.9, 5 | 0.9, 5 | 0.9, 5 |
| besides | `--retract-by-priority` with `--preempt-recompute` | the same | | |

- The configs carry these values; `flux_fs_nemotron.sh` takes another workload's δ as `BOOSTMS`, and
  `flux_fcfs_gemma_b200.sh` with `POLICY=fs` takes `BOOSTMS`, `PREFILLCOST` and `CTXCOST`.
- The guard against starvation (`--policy-boost`) is off.
- LLaDA2.0 / 2.1 / 2.2-mini: `experiments/llada/README.md` has their default settings, the compared algorithms,
  the scheduler's values and the steps for a B200 (`configs/flux_llada.sh`); `docs/guides/scheduler.md` and
  `costs.json` have the RTX PRO 6000's full commands and values.

### 5.3 What these values belong to

- **The profiles** count forwards and blocks, not time: they hold for the model with the decoding they were traced
  with (Diffusion-Gemma: canvases of 256; Nemotron-8B: diffusion mode, blocks of 32, threshold 0.9), on any GPU.
  They were traced on the paper's prompts without thinking; on other prompts, or with thinking, the estimates are
  the nearest calibration requests', not wrong but less sharp.
- **A model without a profile cannot run FS.** Nemotron-14B has none in the repository (the 8B's does not fit it:
  another model, another embedding width), so its times are measured and its config is not written.
- **δ and the two costs are times**: they belong to one GPU and one engine setting, and hardly to the workload (the
  RTX PRO 6000's δ differs by 1–2% between chat, reasoning and mixed). A change of GPU, of B_f, or of an option that
  changes speed (the experts' kernel or precision, the fused commit, the attention kernels, the decode graphs) needs
  them again.
- **The capacity C is not a flag.** The scheduler does not take it: it reads the load from the share of full plans
  (`--policy-row-contention`). C sets an experiment's load levels (Poisson rates as multiples of C, traces scaled to
  it), and it belongs to the workload as much as to the GPU: on the RTX PRO 6000 it is 4.7, 8.8 and 5.8 req/s for
  Diffusion-Gemma's chat, reasoning and mixed workloads. Measure it with the prompts the experiment will send.
- `flux_fs_gemma.sh` is the first version: a BF16 engine with FlashInfer attention carrying the RTX PRO 6000's
  values of the paper's engine. Its δ and costs fit neither that engine nor a B200; use `flux_fs_gemma_b200.sh`
  on a B200.
- **The compared algorithms** (DWS, MLFQ, the Oracle) and their flags are in `docs/guides/scheduler.md`; no baseline
  has the progressive estimate or the preemption inside a block.

### 5.4 Measuring them: the scheduler's flow

For a model on a GPU, in this order:

1. **Fix the engine FS will run on**: the config with its options, and FS's R and B_f. Everything measured below
   is of that engine.
2. **One capacity run** on it, under FCFS (the scheduler's R and B_f, no request policy), with the server's plan
   timing on:
   ```bash
   CAP=gemma sbatch experiments/vllm/capacity.sbatch                 # Diffusion-Gemma on a B200: R = 128, B_f = 32
   CAP=nemo  sbatch experiments/vllm/capacity.sbatch                 # Nemotron-14B on a B200: R = 1,024, B_f = 64
   CAP=nemo FLUX_KERNEL_PATH=<...>/flux-kernel/python \
       sbatch --partition=hpg-rtx6000 --gres=gpu:1 experiments/vllm/capacity.sbatch   # Nemotron-8B: B_f = 32
   ```
   `measure_capacity.py` starts the server and sends four phases:

   | phase | load | gives |
   |---|---|---|
   | warm-up | 64 prompts at once, discarded | compiled kernels |
   | burst | 1,000 prompts all at t = 0 | C and δ |
   | ladder | prompts of 1,000 tokens and more, graded to the window, one at a time | the prefill cost a,b |
   | context | for each of a few prompt lengths, B_f prompts of that length at once | the context cost B |

   The run takes five to nine minutes and writes `outputs/capacity_<CAP>_<job>/inputs.json`; the job's log ends
   with the three flags.
3. **The fit** (`fit_scheduler_inputs.py`, run by the job; again by hand on a run directory):

   | value | definition |
   |---|---|
   | C | the completion rate of the burst's first 90%, 0.9 n / t_90 (the last requests' serial decode sets the makespan, not the server's rate) |
   | δ | over the burst's plans whose decode rows fill the forward and that carry no prefill: their time (a plan's start to the next plan's start) divided by their row-forwards |
   | a, b | non-negative least squares of T(prompt) = a·N + b·N²/2000 ms over the ladder; T from the plan timing, from the prompt's first prefill plan to the end of its first decode plan, less that decode plan's own time |
   | B | over the context phase's decode plans with at least half of B_f rows: a plan's time fitted as forwards·f + row-forwards·(r + B·k/1000), k the rows' context in tokens |

4. **Read the fit before using it**: the prefill fit's r² (0.99 and more here) and median error (about 2%); the
   context fit's r² and plans a length; the share of the burst's row-forwards in full plans (0.96–0.98 here: the
   burst saturates the server). Repeat the run: δ repeated within 2% here.
5. **Put δ, a,b and B into the config** (`--policy-boost-step-ms`, `--policy-prefill-cost`,
   `--policy-context-cost`) and record the jobs (`scheduler_inputs.json`).
6. **The profiles**, only for a model or a decoding that has none: trace the 614 calibration requests once and build
   both with `flux-scheduler/tools/build_profile.py` (its docstring has the two invocations).
7. **C for the experiment's workload**: the same run with that workload's prompts as the burst,
   `CAP_DATA=<prompts.jsonl>` (`tools/sched/online_client.py`'s format); δ of that run is the workload's. The chat,
   reasoning and mixed pools are in `experiments/data/`, whose README has the three commands and the pools' rules
   (`CAP_SEED=1` for the 1,000 requests the RTX PRO 6000's capacity runs sent). Build the arrival schedules from it
   (`flux-scheduler/tools/make_arrivals.py`).
8. **Run FS and its FCFS counterpart** on that engine (Section 3.4): FS at R above B_f with the policy's flags, FCFS
   at R = B_f without them, both with plans of 2 forwards and decode with prefill.

Three things the measurement taught (`dev_note.md`, Section 61.5):

- **a and b are a pair.** The form's two terms are nearly collinear over a model's window: three runs of one server
  gave T(N) within 3% with b from 0.00008 to 0.0011. Use the pair of one run; do not read b alone.
- **Fit the prefill on prompts of 1,000 tokens and more.** An eager prefill has about 10 ms of host time whatever
  its length; the form has no term for it, and with short prompts in the fit b came out 0.
- **B is measured, not derived.** The earlier values are L·b (a block's L queries over 1,000 keys), which inherits
  b's indeterminacy; measured directly on the RTX PRO 6000, Nemotron-8B's B is 0.062 against the shipped 0.026.

### 5.5 What was measured here

Each value from finished runs of one server a job (`scheduler_inputs.json` has every run); C is of GSM8K prompts, with
thinking on Diffusion-Gemma, and of nothing else.

| | Diffusion-Gemma, B200 | Nemotron-14B, B200 | Nemotron-8B, RTX PRO 6000 |
|---|---|---|---|
| engine | `flux_fcfs_gemma_b200.sh`'s defaults | `flux_fcfs_nemotron.sh` | `flux_fcfs_nemotron.sh`, `FI8=auto` |
| R, B_f | 128, 32 | 1,024, 64 | 1,024, 32 |
| jobs | 52020571, 52021211, 52021805, 52023070 | 52020572, 52021212, 52021806 | 52020570, 52021210, 52021804 |
| δ (ms), run by run | 2.775, 2.799, 2.781, 2.771 | 0.731, 0.731, 0.734 | 1.532, 1.560, 1.556 |
| a,b (the run with the best fit) | 0.007844, 0.000115 | 0.020098, 0.000658 | 0.044743, 0.000077 |
| B (context fit) | 0.0509 | 0.0309 | 0.0623 |
| C on GSM8K (req/s), run by run | 9.25, 9.05, 9.06, 9.11 | 10.45, 10.42, 10.37 | 3.74, 3.68, 3.69 |
| shipped for the paper's engine | (RTX PRO 6000: 5.523; 0.017254, 0.000504; 0.12901) | none | 1.545; 0.041981, 0.000805; 0.02575 |

- **Nemotron-8B checks the method**: its engine here is the paper's, on the same GPU model. δ agrees with the
  shipped values (1.527–1.563), and the prefill pair gives the shipped T(N) within 3% (180 against 174 ms at 4,000
  tokens), with another split between a and b. B does not: 0.062 measured against 0.026 shipped (L·b).
- **On a B200** a row-forward of Diffusion-Gemma takes about half the RTX PRO 6000's time and its prefill about half
  per token; the two engines differ too (W4A4 on both, but FA4 with BF16 KV here against FP8 KV there).
- FS's first run with these values on a B200 (`config:flux_fs_gemma_b200`, job 52021728): GSM8K 0.962, 256 requests
  at 128 clients, none failed. It shows that the config serves; FS against FCFS on a B200 is not measured yet, and
  needs C of the workload it will run (step 7).

## 6. The sweep and the outputs

| variable | meaning |
|---|---|
| `SWEEP` | `rate` (the sbatch's default): Poisson arrivals at each of `RATES_LIST` req/s (default `1 2 3 4 5 6`), 120 s each, the same seeded arrivals and prompts for every server. `concurrency`: closed loop at each of `CONCURRENCIES_LIST` |
| `NUM_PER_POINT`, `NUM_MIN` | closed loop: requests per client (default 64) and the least per point |
| `ACC` | 1 (the sbatch's default): GSM8K accuracy on the same server before the sweep, without thinking |
| `PERF_EXTRA` | the request body's extras; Diffusion-Gemma's sweeps think (as vLLM's do, about 645 output tokens a request), Nemotron's do not |
| `MAX_TOKENS` | a request's limit of output tokens, default 2,048 |
| `TAG` | names the run's directory (the sbatch sets it from the variant) |
| `PROFILE=1` | the server writes its plan and overhead timing and a torch profile into `outputs/profile_<job>/` |

No request is streamed.

```
experiments/vllm/outputs/<date_time>/gsm8k/<config>_<tag>/
    gsm8k_acc.json                      the accuracy
    <sweep>_<point>/.../benchmark_summary.json, benchmark_data.db
experiments/vllm/outputs/<date_time>/gsm8k/<config>_<tag>_server.log
experiments/vllm/outputs/<job name>-<job>.out
```

```bash
python experiments/vllm/read_runs.py experiments/vllm/outputs/<date_time>
```

Read finished runs only, and name the job with every number.

## 7. Checks after an engine change

1. **CPU tests**, one file a process (a file that sets Triton's interpreter cannot share a process with one that does
   not): `python -m pytest -q -p no:cacheprovider test/runtime/<file>.py`.
2. **GPU tests** on the GPU the change touches:
   ```bash
   GPU_TESTS="test/runtime/test_fa4_sm100_adapter_gpu.py test/runtime/test_diffusion_gemma_fa4_sm100_gpu.py \
   test/runtime/test_diffusion_gemma_fa4_mla_gpu.py test/runtime/test_fp8_linear_gpu.py" BENCH=none \
       sbatch experiments/vllm/b200_fa4_check.sbatch
   ```
3. **The same texts at one client.** Nemotron in BF16 answers each prompt with the same text from server to server
   at one client, so a change that keeps the numerics keeps the texts:
   ```bash
   VARIANT=nemo SWEEP=concurrency CONCURRENCIES_LIST=1 NUM_PER_POINT=5 NUM_MIN=64 ACC=0 sbatch ...
   python experiments/vllm/compare_texts.py 1 <run before> <run after>
   ```
   Diffusion-Gemma's texts differ between two servers of one configuration, so its check is the GSM8K accuracy
   (one standard error is about 0.006–0.0075).
4. **Kernel benches**: `BENCH=sliding|full|nemotron|fp8gemm` in `b200_fa4_check.sbatch`.

## 8. Pitfalls

- **Two jobs, one output directory.** The directory is named by the second and the tag; jobs that start in the same
  second with the same tag share it and overwrite each other. Give such jobs different variants or `TAG`s.
- **A port taken on the node.** The sbatch takes a free port when its own is in use; a server started by hand needs
  `PORT`.
- **FP8 KV on Diffusion-Gemma** takes neither SM100 FA4 kernel: `kv8` needs the FlashInfer sliding layers.
- **Large R on Diffusion-Gemma** without `mla` ran out of memory at 10 req/s (the KV pool fills
  `--gpu-memory-utilization`): use `mla` and `gmu60`.
- **Hooks do not fire in decode graphs.** A diagnostic that reads forward hooks runs with `GRAPHS=0` (Nemotron's
  config), eagerly and slower.
- **A cold server.** Without `ACC=1` before it, a sweep's first requests compile kernels (3.9 and 2.7 s against
  0.2–0.6 s at one client on Diffusion-Gemma): keep the accuracy run, or leave the first point out.
- **GSM8K differences under 0.01** between two runs are within the run-to-run spread.
- **Latencies of different hours.** The same snapshot of the 14B gave 0.74 s at one client at night and 0.82 s in the
  afternoon (`dev_note.md`, Section 61.2): compare configurations with runs of the same hour.
