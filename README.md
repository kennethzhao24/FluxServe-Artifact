
# Artifacts for FluxServe Engine

- [x] LLaDA2.0-mini
- [x] LLaDA2.0-Flash

This provides a guide to run artifacts for LLaDA2.0-mini-16B/A1B, and LLaDA2.0-Flash-100B/A6B using FluxServe on B200-SM100 GPUs.
Steps 4 and 5 are optional, as you can use the already generated traces in `runs/`.
For steps 3, 6, 7, use `FLASH=1` to run the flash model.

## 1. Setup Docker Env
The container mounts `hf_home` and sets `HF_HOME` to it, so the weights are downloaded once into `hf_home`, and
SGLang's container (step 7) reads the same copy.
```bash
bash scripts/step1_install_docker.sh
```

## 2. Install FluxServe pkgs inside the docker env
```bash
bash scripts/step2_install_verify.sh
```

## 3. Start a server and verify the correctness
This will download two models and run the GSM8K test. You should see accuracy above 0.9.
The first command serves LLaDA2.0-mini on one GPU; the second serves LLaDA2.0-Flash on four GPUs.
```bash
bash scripts/step3_server_check.sh
FLASH=1 bash scripts/step3_server_check.sh
```

## 4. Offline calibration for each workload (optional)
This measures the capacity and FS's time inputs per workload, into `runs/capacity_<model>_<workload>`.
```bash
bash scripts/step4_calibration.sh
FLASH=1 bash scripts/step4_calibration.sh
```

## 5. Trace generations (optional)
This builds the Poisson arrival traces from step 4's capacity, into `runs/sched_<model>_<workload>`.
```bash
bash scripts/step5_generate_trace.sh
FLASH=1 bash scripts/step5_generate_trace.sh
```

## 6. Run main exps
This step runs the FCFS and FS for FluxServe.
This will sweep every workload (chat, reasoning, mixed) and every trace of step 5 (loads 0.9, 1.0, 1.1, 1.25, 1.5, 1.75 and
2.0 x C): 21 traces per algorithm, each on a fresh server and stopped after at most 30 minutes, so a sweep takes
hours. 
To run a specific workload or trace, use commands as `--workload chat --trace 0.9`.
```bash
bash scripts/step6_run_main.sh
FLASH=1 bash scripts/step6_run_main.sh
```

## 7. Run sglang baseline
Start another terminal and build the sglang docker.
This will apply a SM100 fix patch and run sglang baseline.
With `FLASH=1` it serves LLaDA2.0-Flash with TP=4 and EP=4 on GPUs 4-7 and port 8002 (`GPUS` and `PORT` change them),
so it can run beside FluxServe's Flash run on GPUs 0-3.
It sweeps the same 21 traces as step 6.
```bash
sudo bash scripts/step7_sglang_run.sh
sudo FLASH=1 bash scripts/step7_sglang_run.sh
```

## 8. Print the results
After step 6 and 7, corresponding output jsonl and logs are generated (see samples in ./runs/test_runs), and run the eval to summarize the results.
```bash
bash scripts/step8_eval.sh runs/
```

## Acknowledgments
We learned the system design and reused code from the following projects: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [TokenSpeed](https://github.com/lightseekorg/tokenspeed), [dInfer](https://github.com/inclusionAI/dInfer), [FlashInfer](https://github.com/flashinfer-ai/flashinfer/pull/2722), and [Flash-Attention](https://github.com/dao-ailab/flash-attention).
