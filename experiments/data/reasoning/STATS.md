# The reasoning workload's requests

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
| gsm8k | 100 | 1219 |
| bigcodebench | 114 | 1026 |
| humaneval | 16 | 148 |
| mbpp | 97 | 876 |
| gsm8k_train | 82 | 731 |

## reasoning_eval.jsonl

| dataset | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| bigcodebench | 1026 | 188 | 171 | 278 | 1371 |
| gsm8k | 1219 | 89 | 86 | 121 | 216 |
| gsm8k_train | 731 | 86 | 82 | 116 | 173 |
| humaneval | 148 | 169 | 150 | 264 | 436 |
| mbpp | 876 | 139 | 117 | 232 | 878 |
| all | 4000 | 128 | 106 | 214 | 1371 |

## reasoning_calib.jsonl

| dataset | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| bigcodebench | 114 | 188 | 175 | 253 | 672 |
| gsm8k | 100 | 84 | 82 | 110 | 162 |
| gsm8k_train | 82 | 86 | 82 | 122 | 150 |
| humaneval | 16 | 176 | 171 | 267 | 293 |
| mbpp | 97 | 138 | 108 | 232 | 779 |
| all | 409 | 130 | 104 | 216 | 779 |
