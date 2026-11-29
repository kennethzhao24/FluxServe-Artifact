# The mixed workload's requests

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
| alpaca | 188 | 887 |
| lmsys | 179 | 924 |
| sharegpt | 42 | 187 |
| gsm8k | 100 | 604 |
| bigcodebench | 114 | 514 |
| humaneval | 16 | 74 |
| mbpp | 97 | 432 |
| gsm8k_train | 82 | 378 |

Each evaluation row is a reasoning request with probability 1/2 (seed 0), else a chat request, drawn from `data/chat` and `data/reasoning`'s pools; the calibration file holds the two classes in equal numbers.

## mixed_eval.jsonl

| class | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| chat | 1998 | 58 | 27 | 102 | 1153 |
| reasoning | 2002 | 129 | 108 | 216 | 733 |
| all | 4000 | 93 | 75 | 193 | 1153 |

| dataset | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| alpaca | 887 | 28 | 24 | 43 | 175 |
| bigcodebench | 514 | 191 | 175 | 286 | 733 |
| gsm8k | 604 | 90 | 86 | 121 | 216 |
| gsm8k_train | 378 | 87 | 83 | 118 | 165 |
| humaneval | 74 | 165 | 148 | 258 | 369 |
| lmsys | 924 | 78 | 31 | 198 | 1153 |
| mbpp | 432 | 139 | 119 | 225 | 709 |
| sharegpt | 187 | 101 | 40 | 271 | 969 |
| all | 4000 | 93 | 75 | 193 | 1153 |

## mixed_calib.jsonl

| class | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| chat | 409 | 56 | 26 | 117 | 769 |
| reasoning | 409 | 130 | 104 | 216 | 779 |
| all | 818 | 93 | 74 | 194 | 779 |

| dataset | rows | prompt tokens mean | p50 | p90 | max |
|---|---|---|---|---|---|
| alpaca | 188 | 28 | 24 | 41 | 117 |
| bigcodebench | 114 | 188 | 175 | 253 | 672 |
| gsm8k | 100 | 84 | 82 | 110 | 162 |
| gsm8k_train | 82 | 86 | 82 | 122 | 150 |
| humaneval | 16 | 176 | 171 | 267 | 293 |
| lmsys | 179 | 66 | 31 | 153 | 769 |
| mbpp | 97 | 138 | 108 | 232 | 779 |
| sharegpt | 42 | 133 | 44 | 423 | 645 |
| all | 818 | 93 | 74 | 194 | 779 |
