# Window check of the reasoning workload (4409 rows, evaluation and calibration)

Written 2026-11-08 15:37 CST by `m8/reason/window_check.py`: each model's own rendering and tokenizer.

| model | window | cap | prompt tokens p50 | p99 | max | prompts over the window (refused) | prompt + cap over the window |
|---|---|---|---|---|---|---|---|
| LLaDA2.0-mini | 32,768 | 2,048 | 106 | 362 | 1371 | 0 | 0 |
| LLaDA2.1-mini | 32,768 | 2,048 | 106 | 362 | 1371 | 0 | 0 |
| LLaDA2.2-mini (own template) | 32,768 | 2,048 | 104 | 360 | 1372 | 0 | 0 |
| LLaDA2.2-mini (LLaDA2.0 format) | 32,768 | 2,048 | 106 | 362 | 1374 | 0 | 0 |
| Diffusion-Gemma | 32,768 | 2,048 | 104 | 362 | 1350 | 0 | 0 |
| Nemotron-Labs-Diffusion-8B | 8,192 | 4,096 | 111 | 355 | 1387 | 0 | 0 |
