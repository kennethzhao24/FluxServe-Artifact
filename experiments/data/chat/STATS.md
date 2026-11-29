# The chat workload's requests

Built 2026-11-08 15:36 CST by `m8/reason/build_reason.py` (--eval-n 4000 --calib-frac 0.1; seed 0). No thinking mode on any model; every row carries max_tokens 2048, and the lanes' MAXTOK sets the applied cap (2,048; Nemotron 4,096). `prompt_tokens` is LLaDA2.0's count of the server's rendering; each model's own counts and the window check are in `m8/reason/window_check.py`'s output. Schedules are built once each model's C is measured.

Sources:
- the earlier short workload's splits: `data/{eval,calib}_{alpaca,lmsys,gsm8k,bigcodebench}.jsonl`
- ShareGPT first turns: `data/sharegpt/sg_eval.jsonl` (`m8/load/make_sharegpt.py`)
- HumanEval prompts: `repo/data/humaneval.jsonl`; GSM8K test answers: `m0/gsm8k_test_answers.json`
- `openai/gsm8k` revision `740312add88f781978c0658806c59bc2815b9866`, `main/train-00000-of-00001.parquet`
- `openai/openai_humaneval` revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`, `openai_humaneval/test-00000-of-00001.parquet`
- `google-research-datasets/mbpp` revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`, `full/*.parquet`


Dropped as longer than 3072 prompt tokens: mbpp 1.

## Prompts per source

| source | calibration | evaluation |
|---|---|---|
| alpaca | 200 | 1800 |
| lmsys | 200 | 1800 |
| sharegpt | 45 | 400 |

## chat_eval.jsonl

| dataset | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| alpaca | 1800 | 28 | 24 | 41 | 175 |
| lmsys | 1800 | 75 | 31 | 171 | 1153 |
| sharegpt | 400 | 114 | 37 | 317 | 1022 |
| all | 4000 | 58 | 26 | 94 | 1153 |

## chat_calib.jsonl

| dataset | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| alpaca | 200 | 28 | 24 | 41 | 117 |
| lmsys | 200 | 71 | 32 | 151 | 769 |
| sharegpt | 45 | 137 | 47 | 439 | 645 |
| all | 445 | 59 | 27 | 118 | 769 |
