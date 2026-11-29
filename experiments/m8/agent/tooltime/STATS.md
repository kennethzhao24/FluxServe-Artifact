# Tool-call durations for the agent replay (source default, seed 0)

Built by `m8/agent/tooltime/build_tooltime.py --source default --seed 0` from `traces/tracelab/syfi_coding_trace.jsonl.gz` (TraceLab v0.0.1). Seconds; a session's last round has 0.

## Source latencies (TraceLab's effective latency, ms)

| replay kind | TraceLab tool | n | p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|
| bash | codex exec_command | 110497 | 323 | 1002 | 30000 | 48783805 |
| view | claude Read | 30701 | 33 | 253 | 820 | 1000 |
| edit | claude Edit | 14517 | 76 | 183 | 366 | 981 |
| create | claude Write | 2858 | 71 | 226 | 451 | 946 |
| task | claude TodoWrite | 438 | 5 | 113 | 822 | 921 |

## eval: 300 sessions, 17722 rounds

Gaps (all rounds but each session's last): mean 0.60 s, p50 0.09, p90 1.00, p99 10.00, max 30.0; bash samples capped: 80.

| tool after the round | rounds | mean s | p50 | p90 | p99 |
|---|---|---|---|---|---|
| execute_bash | 8811 | 1.103 | 0.322 | 1.002 | 30.000 |
| view | 4739 | 0.097 | 0.032 | 0.244 | 0.832 |
| create | 1505 | 0.101 | 0.072 | 0.228 | 0.495 |
| edit:str_replace | 1347 | 0.093 | 0.073 | 0.185 | 0.424 |
| think | 794 | 0.000 | 0.000 | 0.000 | 0.000 |
| task_tracker | 225 | 0.053 | 0.004 | 0.111 | 0.820 |
| none | 1 | 0.000 | 0.000 | 0.000 | 0.000 |

| per session | p10 | p50 | p90 | max |
|---|---|---|---|---|
| idle total (s) | 11.8 | 28.5 | 63.4 | 126.2 |
| idle share at capacity burst, 1.19 s / round | 0.18 | 0.28 | 0.48 | 0.66 |
| idle share at Poisson 1.5 C_A, 0.76 s / round | 0.25 | 0.38 | 0.59 | 0.75 |

## calib: 100 sessions, 6043 rounds

Gaps (all rounds but each session's last): mean 0.54 s, p50 0.09, p90 1.00, p99 10.00, max 30.0; bash samples capped: 21.

| tool after the round | rounds | mean s | p50 | p90 | p99 |
|---|---|---|---|---|---|
| execute_bash | 2903 | 1.015 | 0.325 | 1.002 | 20.595 |
| view | 1737 | 0.090 | 0.033 | 0.238 | 0.729 |
| create | 505 | 0.100 | 0.072 | 0.235 | 0.441 |
| edit:str_replace | 477 | 0.095 | 0.078 | 0.180 | 0.383 |
| think | 267 | 0.000 | 0.000 | 0.000 | 0.000 |
| task_tracker | 54 | 0.042 | 0.004 | 0.089 | 0.402 |

| per session | p10 | p50 | p90 | max |
|---|---|---|---|---|
| idle total (s) | 14.3 | 26.0 | 56.6 | 84.2 |
| idle share at capacity burst, 1.19 s / round | 0.17 | 0.28 | 0.43 | 0.60 |
| idle share at Poisson 1.5 C_A, 0.76 s / round | 0.25 | 0.38 | 0.54 | 0.70 |
