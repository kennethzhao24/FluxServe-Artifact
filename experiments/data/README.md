# The prompt pools

The three workloads' prompts are in this directory: the files the experiments on the RTX PRO 6000 read, byte for byte.

| file | rows | sha256 (first 16 hex digits) | what |
|---|---|---|---|
| `chat/chat_eval.jsonl` | 4,000 | `f754547ebb961d53` | the chat workload's pool: Alpaca 1,800, LMSYS 1,800, ShareGPT 400 |
| `reasoning/reasoning_eval.jsonl` | 4,000 | `01ed6ec418dd43b6` | the reasoning workload's pool: GSM8K test 1,219, BigCodeBench 1,026, MBPP 876, GSM8K train 731, HumanEval 148 |
| `mixed/mixed_eval.jsonl` | 4,000 | `dfc915e710c5a156` | the mixed workload's pool: each row a reasoning request with probability 1/2, else a chat request |
| `chat/chat_calib.jsonl` | 445 | `09f41a237ab4fb8c` | the chat calibration split (disjoint from the pools) |
| `reasoning/reasoning_calib.jsonl` | 409 | `233003180600c45f` | the reasoning calibration split |
| `mixed/mixed_calib.jsonl` | 818 | `fb8b609971f0aaeb` | the mixed calibration split |
| `reasoning/refs.jsonl` | 3,269 | `80827879c1f758d0` | the grading references the readers use |
| `warmup.jsonl` | 5 | `f67a4ca2bf549143` | requests every server answers before its first schedule; their results are discarded |

Each workload's `STATS.md` has the prompts per source and their lengths, and `WINDOW.md` each model's own token
counts. Check a clone with `(cd experiments/data && sha256sum -c SHA256SUMS)`.

**Keep these files inside this private repository.** The chat and mixed files and `warmup.jsonl` hold conversations of
LMSYS-Chat-1M, whose terms do not allow passing them on. Before any part of this repository is published, take
`chat/`, `mixed/` and `warmup.jsonl` out of it and out of its history; "Rebuilding" below writes them again.

## The format

One request a line, as `tools/sched/online_client.py` reads it:

```json
{"messages": [{"role": "user", "content": "..."}], "max_tokens": 2048, "temperature": 0, "metadata": {"dataset": "alpaca", "task_id": "alpaca/43844", "prompt_tokens": 28, "workload": "chat", "class": "chat"}}
```

- No request thinks: a row has no `session` field (`chat_template_kwargs`).
- `max_tokens` is 2,048 on every row. The client's `--max-tokens` replaces it; the experiments ran 2,048 on the LLaDA
  models and Diffusion-Gemma and 4,096 on Nemotron-8B.
- `prompt_tokens` is LLaDA2.0-mini's count; the client does not send it.
- The client takes the first N rows of the file's permutation by `--seed`. The experiments' capacity runs took the
  first 1,000 of seed 1; a schedule takes the first rows of its order's seed (order 0: seed 0).

## Measuring a workload's capacity C with them

C belongs to the workload as much as to the GPU and the engine, so each of the three workloads has its own. Its
definition in the experiments: 1,000 requests of the pool, all sent at t = 0, under FCFS on the engine the scheduler
will run (the scheduler's R and B_f, no request policy); C is the completion rate up to the 900th finished request.

On a B200 (`experiments/vllm/capacity.sbatch`; `experiments/vllm/ReadMe.md`, Section 5.4, has the engine's set-up):

```bash
cd <repository root>
for w in chat reasoning mixed; do
    CAP=gemma CAP_DATA=experiments/data/$w/${w}_eval.jsonl CAP_SEED=1 sbatch experiments/vllm/capacity.sbatch
    CAP=nemo  CAP_DATA=experiments/data/$w/${w}_eval.jsonl CAP_SEED=1 CAP_MAX_TOKENS=4096 sbatch experiments/vllm/capacity.sbatch
done
```

- `CAP_DATA` is the burst's pool (a path from the repository root), `CAP_SEED=1` the experiments' 1,000 requests of
  it, `CAP_MAX_TOKENS` the output cap (default 2,048).
- Each job writes `experiments/vllm/outputs/capacity_<CAP>_<job>/inputs.json`: `capacity_rps` is C, and δ is that
  workload's too. The job also repeats the prefill and context phases, which do not depend on the workload.
- Build a workload's arrival schedules from its C (`flux-scheduler/tools/make_arrivals.py`).

For scale, C on the RTX PRO 6000 (req/s; `experiments/m8/w4/in/<workload>_<name>/capacity.txt` has every model's):
Diffusion-Gemma 4.747 on chat, 8.804 on reasoning and 5.790 on mixed.

With the main experiments' scripts (`experiments/README.md`) nothing is to be done: the jobs read
`data/<workload>/<workload>_eval.jsonl`, `data/warmup.jsonl` and `data/reasoning/refs.jsonl` below `FLUX_EXP_ROOT`,
which defaults to `experiments/`.

## The calibration splits

`chat_calib.jsonl` and `reasoning_calib.jsonl` are the 854 calibration prompts, about a tenth of each dataset (100 of
GSM8K test). The profiles in `flux-scheduler/profiles/` and DWS's predictor are of 614 of them: the rows of Alpaca,
LMSYS, GSM8K test and BigCodeBench. The other 240 are the rows of ShareGPT, MBPP, GSM8K train and HumanEval.

## Rebuilding

The files are rebuilt from the public datasets, and the rebuild is exact: on 2026-11-12 `build_reason.py` from this
directory tree wrote the seven pool and split files above byte for byte.

Datasets (in the Hugging Face cache, `HF_HOME`):

| dataset | used for |
|---|---|
| `tatsu-lab/alpaca`, `lmsys/lmsys-chat-1m` (gated: accept its terms first) | chat |
| `anon8231489123/ShareGPT_Vicuna_unfiltered`, snapshot `192ab218`, `ShareGPT_V3_unfiltered_cleaned_split.json` | chat |
| `openai/gsm8k` revision `740312ad`, `main/train` (the test prompts are `data/gsm8k.jsonl` of the repository) | reasoning |
| `openai/openai_humaneval` revision `7dce6050`; `google-research-datasets/mbpp` revision `4bb6404f`, `full` | reasoning |
| BigCodeBench: `data/bigcodebench.jsonl` of the repository | reasoning |

LLaDA2.0-mini's tokenizer must be in the cache too: prompt lengths are counted with it.

```bash
source experiments/setup_env.sh
D=$FLUX_EXP_ROOT/data
$FLUX_PY flux-scheduler/tools/make_splits.py --out $D      # Alpaca, LMSYS, GSM8K, BigCodeBench: 614 calibration, 5,845 evaluation
$FLUX_PY experiments/m8/load/make_sharegpt.py              # $D/sharegpt/sg_eval.jsonl: 6,000 first turns
$FLUX_PY experiments/m8/reason/build_reason.py             # $D/{chat,reasoning,mixed}/, $D/reasoning/refs.jsonl
```

Every step samples with seed 0. `make_splits.py` and `make_sharegpt.py` were not run again for the 2026-11-12 check:
`build_reason.py` read the splits and the ShareGPT file made in October 2026. Git ignores what these steps write
beside the three workloads' directories.

`warmup.jsonl` can be any few short prompts that are not in the pools, each with a `metadata.task_id` of its own:

```json
{"messages": [{"role": "user", "content": "..."}], "max_tokens": 1024, "temperature": 0, "metadata": {"dataset": "warmup", "task_id": "warmup/0"}}
```
