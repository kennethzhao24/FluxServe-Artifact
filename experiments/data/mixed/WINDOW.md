# Window check of the mixed workload (4818 rows, evaluation and calibration)

Written 2026-11-08 15:37 CST by `m8/reason/window_check.py`: each model's own rendering and tokenizer.

| model | window | cap | prompt tokens p50 | p99 | max | prompts over the window (refused) | prompt + cap over the window |
|---|---|---|---|---|---|---|---|
| LLaDA2.0-mini | 32,768 | 2,048 | 74 | 448 | 1153 | 0 | 0 |
| LLaDA2.1-mini | 32,768 | 2,048 | 74 | 448 | 1153 | 0 | 0 |
| LLaDA2.2-mini (own template) | 32,768 | 2,048 | 72 | 446 | 1151 | 0 | 0 |
| LLaDA2.2-mini (LLaDA2.0 format) | 32,768 | 2,048 | 74 | 448 | 1153 | 0 | 0 |
| Diffusion-Gemma | 32,768 | 2,048 | 72 | 435 | 1525 | 0 | 0 |
| Nemotron-Labs-Diffusion-8B | 8,192 | 4,096 | 80 | 456 | 1160 | 0 | 0 |
