# Running this repository on a B200 in the SM100 image

How to serve LLaDA2.x-mini from this checkout on a B200 (SM100) with the SM100 image
(`meiling0131/fluxserve:v0.1.1-cu130-sm100`, or flxoss's earlier `v0.1`), and what a correct setup measures.
Everything below was run on one B200 (180 GB, driver 580) on 2026-11-25, from branch `sm100_gemma_refactor`
(`dfa1905`) plus the fixes described in Section 7.

## 1. The image

`docker/Dockerfile.flux-sm100` builds it: CUDA 13.0.1, a Python 3.12 venv at `/opt/venv` (first on `PATH`), torch
2.11.0+cu130, FA4 from FLX-OSS's flash-attn-dllm fork (`2dc319e`, as `flash_attn.cute`), FlashInfer from
flashinfer-dllm (`a7d243e`, 0.6.18), CUTLASS DSL 4.8.0 and transformers 5.6.0. It holds the environment, not this
repository: a checkout is mounted into a container and installed into the image's venv (Section 3).

Two builds are published on Docker Hub:

| image | built from | FlashInfer's SM100 modules |
|---|---|---|
| `meiling0131/fluxserve:v0.1.1-cu130-sm100` (`sha256:92a0c7cc6b2b…291adf46`, 2026-11-25, public) | this Dockerfile, with the step that builds them | built in |
| `flxoss/fluxserve:v0.1-cu130-sm100` (`sha256:5f5aeb9b5ec5…`) | the Dockerfile before that step (`dfa1905`) | compiled by a container's first server |

FlashInfer compiles some of its CUDA modules the first time a process uses them. The SM100 engines need three: the
CUTLASS MoE (`fused_moe_100`, 266 CUDA files), its NVFP4 quantization and the MoE runner's helpers. The Dockerfile now
builds them into the image (22 minutes of the build on 20 cores, 0.3 GB), so a new container's first server is ready
in about 50 s with no module compiled (51 s measured; 50 s with `v0.1.1`). flxoss's `v0.1` image does not have them:
its first server in a new container compiles them for about 20 minutes (1,215 s to ready on 20 cores; the log stays
at `Autotuning process starts`). The modules are kept in the container's `/tmp/.cache/flashinfer`
(`FLASHINFER_WORKSPACE_BASE=/tmp`), so later servers of the same container start in about 50 s either way.

## 2. A container

```bash
REPO=<this checkout>; HF_DIR=<a Hugging Face home for the weights>
docker run -d --name fluxserve-sm100 --gpus all --ipc=host --network host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$REPO:$REPO" -v "$HF_DIR:$HF_DIR" -w "$REPO" \
    meiling0131/fluxserve:v0.1.1-cu130-sm100 sleep infinity
docker exec -it fluxserve-sm100 bash
```

- The container runs as root, so what it writes into the mounted checkout (build objects, `__pycache__`, run outputs)
  is root's: `chown -R $(id -u):$(id -g) "$REPO"` on the host afterwards.
- With flxoss's `v0.1` image, `-v <host dir>:/tmp/.cache/flashinfer` keeps FlashInfer's compiled modules across
  containers. Do not mount it over an image that has them built in: an empty directory hides them.

## 3. Installing the checkout into the image (once per container)

```bash
cd "$REPO"
git config --global --add safe.directory '*'     # the checkout belongs to another user than root
pip install --no-deps --no-build-isolation -e .
TORCH_CUDA_ARCH_LIST=10.0a MAX_JOBS=$(nproc) pip install --no-deps --no-build-isolation -e flux-kernel/python/
pip install --no-deps --no-build-isolation -e flux-scheduler
fluxserve env
```

flux-kernel's CUDA ops take about 2 minutes, the native scheduler about 10 s. `--no-deps --no-build-isolation` keeps
the image's pinned stack: the image already holds `pyproject.toml`'s `sm100` extras, and resolving them again changes
pins (FlashInfer's own metadata asks for newer packages than the stack runs). `scripts/install_sm100.sh` is the
equivalent for a venv outside the image.

## 4. Weights and environment

The LLaDA configs load `inclusionAI/LLaDA2.x-mini` by repository id and offline (`flux_env.sh` sets
`HF_HUB_OFFLINE=1`), so the weights must be in the Hugging Face cache layout of `$HF_DIR`:

```bash
HF_HOME="$HF_DIR" hf download inclusionAI/LLaDA2.0-mini     # the cache layout; not --local-dir
```

In every shell that starts a server or a client:

```bash
export REPO_ROOT="$REPO" FLUX_VENV=/opt/venv HF_DIR="$HF_DIR"
source experiments/vllm/flux_env.sh                        # PATH, PYTHONPATH (this checkout first), offline
(cd experiments/data && sha256sum -c SHA256SUMS)
```

`flux_env.sh`'s defaults for `FLUX_VENV` and `HF_DIR` are another cluster's paths: always set both.

## 5. A server

```bash
MODEL=llada20 PORT=8001 bash experiments/vllm/configs/flux_llada.sh > server.log 2>&1 &
until curl -sf http://127.0.0.1:8001/health > /dev/null; do sleep 5; done
```

`flux_llada.sh` starts `fluxserve launch --config configs/llada2.0-mini.yaml` (the engine, the same file on both GPUs)
with the algorithm's flags. On a B200 the server picks the kernels itself: FA4 in every attention call (the fork's E4M3
forward over the FP8 paged cache; `--fp8-attention-kernel auto` has no other kernel there) and the NVFP4 experts on
FlashInfer's CUTLASS MoE (`--moe-fp4-backend auto`); the start-up log names both. `KVFP8=0 MOEFP4=0` gives the BF16
engine. `DRY=1` prints the command line. The server renames its process to `fluxserve` (`setproctitle`): stop it by
that name or its process id, not by the port.

## 6. What a correct setup measures

**GSM8K** (all 1,319 test prompts; `--concurrency 1 --limit 24` twice for the texts one request at a time):

```bash
python experiments/vllm/gsm8k_acc.py --url http://127.0.0.1:8001 --model inclusionAI/LLaDA2.0-mini \
    --concurrency 256 --out runs/gsm8k_llada20.json
```

| LLaDA2.0-mini, one B200 | GSM8K | failed | the same texts one request at a time, two passes |
|---|---|---|---|
| W4A4 experts + FP8 KV (`flux_llada.sh`) | 0.9045 | 0 | 24 / 24 |
| BF16 experts + BF16 KV (`KVFP8=0 MOEFP4=0`) | 0.9105 | 0 | 24 / 24 |

The two engines do not differ (exact McNemar p = 0.45); the RTX PRO 6000's level is 0.910–0.917. About 5% of the
answers in either engine reach the 2,048-token cap: long, coherent reasoning that keeps reconsidering, the model's own
behaviour, not a numerical fault. `mean_output_tokens` reads 0 against FluxServe: its chat responses carry no
`usage` (the load clients read the token counts from the stream's final event instead).

**Capacity** (`experiments/llada/README.md` §5.2: the chat pool's burst of the RTX PRO 6000's seed, then the ladder
and the context phases):

| LLaDA2.0-mini, chat | C (req/s) | δ (ms) | prefill cost a, b | context cost B |
|---|---|---|---|---|
| B200, W4A4 + FP8 KV | 21.834 | 0.136 | 0.004424, 0.000098 | 0.00795 |
| B200, BF16 | 20.605 | 0.144 | 0.004605, 0.000130 | 0.0048 |
| RTX PRO 6000, W4A4 + FP8 KV | 14.815 | 0.202 | 0.006415, 0.000189 | 0.00606 |

## 7. Pitfalls met on the way

- **Open files.** Docker's default soft limit is 1,024 (its hard limit is usually 524,288). A server holds a socket
  per open request, so a burst of 1,000 requests failed at `accept()` (`socket.accept() out of system resource`, then
  `Too many open files` across the engine, hundreds of thousands of log lines). `fluxserve launch` and the load clients
  (`tools/sched/online_client.py`, `calib_client.py`) now raise their soft limit themselves; with an older checkout,
  add `--ulimit nofile=65535:524288` to `docker run` or run `ulimit -Sn 65535` first.
- **FlashInfer's module cache** lives in `/tmp/.cache/flashinfer`. Apptainer binds the host's `/tmp` over the image's,
  which hides the built-in modules: set `FLASHINFER_WORKSPACE_BASE` to a writable directory of your own there (the
  modules are then compiled once into it).
- **Running a check while another job uses the GPU** (a test, an autotuning run) changes the timings of both: the
  CUTLASS MoE autotunes at every server start and keeps what it measured. Measure alone on the GPU.
