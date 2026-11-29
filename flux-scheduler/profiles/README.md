# Scheduler profiles

The request scheduler's inputs for the five models of the experiments, ready for `fluxserve launch`
(`docs/guides/scheduler.md` has the commands).

| model | `--policy-profile` | `--policy-mask-profile` | decoding the profile was traced with |
|---|---|---|---|
| LLaDA2.0-mini | `profile_llada20_b32.npz` | `profile_llada20_b32_mask.npz` | blocks of 32, threshold 0.95 |
| LLaDA2.1-mini | `profile_llada21_b32s.npz` | `profile_llada21_b32s_mask.npz` | blocks of 32, speed mode (threshold 0.5, editing threshold 0.0) |
| LLaDA2.2-mini | `profile_llada22_b32.npz` | `profile_llada22_b32_mask.npz` | blocks of 32, its own chat template |
| Diffusion-Gemma 26B-A4B | `profile_gemma_c2k_fi8.npz` | `profile_gemma_c2k_fi8_mask.npz` | canvases of 256 |
| Nemotron-Labs-Diffusion-8B | `profile_nemotron8.npz` | `profile_nemotron8_mask.npz` | diffusion mode, blocks of 32, threshold 0.9 |

**FS's profiles on the LLaDA models** are `profile_<name>_c854.npz` and `profile_<name>_c854_mask.npz` (`<name>` as
in the table: `llada20_b32`, `llada21_b32s`, `llada22_b32`): the 614 calibration requests below and 240 more, of
ShareGPT, MBPP, GSM8K train and HumanEval, so that every dataset of the chat and reasoning workloads is covered (854:
about a tenth of each dataset; `experiments/data/README.md`). Nothing is trained: the 240 were traced once with the
614's settings and their records joined to the 614's. The files of the table stay DWS's, the Length-Oracle's and the
Oracle's `--policy-profile`, and FS's in the ablation with DWS's calibration set. Diffusion-Gemma has them too
(`profile_gemma_c2k_fi8_c854[_mask].npz`, 2026-11-20): the 240 traced on one RTX PRO 6000 with the 614's settings
(`experiments/gemma/calib_trace.sbatch`, job 52095962; `experiments/gemma/build_c854.py`), which also traced the 614
again: their prompt vectors are identical, their mask vectors at cosine 0.9915 or more (median 0.9986), 91% keep
their block count and their forwards a request are 28.5 against the stored 28.4 (Spearman 0.948). Nemotron-8B has
the 614's files only.

**Diffusion-Gemma on a B200.** On a B200, FS reads `profile_gemma_b200_c854[_mask].npz` (2026-11-21).
- **How they were built.** All 854 requests were traced again on one B200 with the B200 engine (`experiments/gemma/trace_b200.sbatch MODE=calib`, job 52236196). The profiles come from those traces through `experiments/gemma/build_c854.py --fresh gemma_b200`.
- **Against the RTX PRO 6000's 854.** The mask vectors' cosine has a median of 0.9985, 87% of the requests keep their block count, and the Spearman correlation is 0.943.
- **The Oracle's table.** On a B200 the Oracle reads `experiments/m5/oracle/oracle_gemma_b200.json`. It was built by `flux-scheduler/tools/build_oracle.py` from the chat and reasoning evaluation pools, traced the same way (`MODE=eval`, jobs 52236197-98).
- **The baselines.** DWS and the Length-Oracle keep the files above.

**Nemotron-Labs-Diffusion-14B on a B200.** On a B200, FS reads `profile_nemotron14_b200_c854[_mask].npz` (2026-11-21).
- **How they were built.** All 854 requests were traced on one B200 with the B200 engine, block by block and eagerly (`experiments/gemma/trace_b200.sbatch MODEL=nemotron MODE=calib`, job 52288360). `experiments/gemma/build_nemotron_b200.py` (job 52291788) builds the profiles from those traces.
  - The prompt vectors are each prompt's mean input embedding, rendered with the checkpoint's chat template.
  - The mask vectors are layer 19's: the layer with the best 10-fold cross-validated Kendall tau at no PCA (0.676).
  - A request takes 329 forwards and 17.5 blocks on average.
- **The 614.** `profile_nemotron14_b200[_mask].npz` holds the 614 of them, the requests of every model's 614 profile. It is DWS's `--policy-profile` and its predictor's training set.
- **The Oracle's table.** `experiments/m5/oracle/oracle_nemotron14_b200.json` holds 8,000 requests. It was built from the chat and reasoning evaluation pools, traced the same way (`MODE=eval`, jobs 52288361-62).
- **The time inputs.** C, δ and the costs on a B200 are in `experiments/gemma/inputs_b200_nemotron/inputs.json`, not in `costs.json`.
- **The 8B.** `profile_nemotron8*.npz` stay the 8B's.

A profile holds, for each of 614 calibration requests (Alpaca, LMSYS-Chat-1M, GSM8K and BigCodeBench prompts): the
request id, the prompt's token count, the denoising steps and in-block statistics of every block, and one vector (`emb`).
The vector is the mean input embedding of the prompt (the first file) or the mean of a hidden layer over the mask
positions of the first denoising forward (the `_mask` file). No prompt text is stored. A profile counts forwards and
blocks, not time, so it stays valid on a faster engine as long as the decoding (block length, thresholds, template)
is the one it was traced with. `meta` names the run each was built from, a path on the machine that built it.

`costs.json` holds what converts forwards into time: per model the prefill cost `a,b` and the context cost, and per
workload the capacity C and δ. They were measured on one RTX PRO 6000 at commit `472db54`; another GPU or engine
setting needs its own.

`flux-scheduler/tools/build_profile.py` builds a profile from a calibration run's traces.
