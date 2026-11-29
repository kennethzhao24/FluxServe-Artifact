#!/bin/bash
# The main runs as a load sweep (written 2026-11-09, before the jobs; user: "我觉得额度够了之后，主实验可以跑负载扫描了", loads
# "0.5、0.75、0.9、1.0、1.1、1.25、1.5 ，1.75, 2.0"; "主实验就是：Poisson 扫描作主图，然后burstgpt的W1和W2作为真实trace画柱状图";
# "保持 64，是 1.5 C，先把chat和reasoning 跑完"). The two-point version (W2 and Poisson 1.5 C only) is kept as
# m8/main/submit_main_2pt.sh. Chat and reasoning now; the mixed workload's schedules exist, no job has a mixed cell.
# Engine: one commit (RR_COMMIT) for every policy; the LLaDA models in blocks of 32 at B_f 256, LLaDA2.1 in its card's
# speed mode (threshold 0.5, editing threshold 0.0), Nemotron-8B at B_f 32, Diffusion-Gemma at B_f 32; no fused commit.
# Schedules per cell (a workload and a model; m8/w4/in/<cell>/arr_sweep, m8/main/sweep_arrivals.py): Poisson at 0.5,
#   0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75 and 2.0 x C, every load the same N requests in the same order with one draw of
#   gaps scaled (N 4,000 on LLaDA, 1,200 on Diffusion-Gemma, 600 on Nemotron-8B), and the two real traces: BurstGPT W2
#   at a mean of 0.5 C (one large burst) and BurstGPT W1 at a mean of 1.5 C (the steadier window; m8/main/w1_arrivals.py:
#   3,875 arrivals, 1,883 / 3,382 on Nemotron-8B chat / reasoning, as many as W2).
# Arms per cell, order 0, one server per arm that runs its schedules in sequence, W2, W1 and then the loads upward
#   (the lane script's SCENS is a list). The five arms of a cell's loads share one GPU of one job, and so do the five
#   arms of its traces (the two GPUs of a node differ by about 10%):
#   CC    the capacity reference: FCFS on FS's engine, 1,000 evaluation prompts at t = 0
#   FC    FCFS: plans of 2 forwards at R = B_f (no row changes inside a block, nothing waits for a row)
#   DW    DWS: as FCFS, ranked once at admission by its MiniLM table with aging 0.1 / 30 s, never refreshed
#   ML    MLFQ: plans of 2 at FS's R, rows changed at block boundaries only (BBROWS), queue levels by attained service,
#         its first quantum 64 forwards as before (user: "保持 64")
#   FS    ours: plans of 2 at FS's R, rows chosen again at every plan, the whole progressive formula, no guard
#   OR    the Oracle (user: "oracle也要测"): FS's engine and formula with each request's true remaining forwards (OT1's
#         table m5/oracle/oracle_<name>.json): FS's upper bound, not a baseline
# and per model one light run LT on the mixed workload's prompts (Poisson 0.2 C under FCFS on FS's engine, 300
# requests): the model's SLO reference, the median latency per output block. No baseline has load-aware progressive
# scheduling or preemption inside a block (rr_check_lanes with RR_EXEC=plans2, m8/rerun/actual_cfg.py, the checks
# below). SGLang's sweep is its own job (m8/main/submit_sgsweep.sh, after SG1).
# Inputs: m8/w4/in/<workload>_<name> from the capacity runs C1 = 3701064 and C2 = 3701311 on this commit (C, delta = the
# decode plans' value without a prefill, the prefill and context costs), the profiles m5/profiles/profile_<name>[_mask].npz,
# DWS's tables m8/dws/<name>_w3 (m8/main/dws_tables.sbatch) and the Oracle's tables (m8/main/submit_ot1.sh, then
# m8/main/oracle_from_log.py), both needed before these jobs.
# Jobs (m8/main/sweep_estimate.py: a start 4 min for a model's first on a GPU and 1 after; a load of N requests lasts
#   about N / (min(load, 1) C), nine loads 10.4 N / C; W2 its trace, W1 its arrivals / C; five servers a cell; about 2
#   SUs an hour):
#   p1  the pilot. GPU 0: LLaDA2.0 chat (C 14.8; N / C 4.5 min, W2 8.7 min, W1 4.4); GPU 1: LLaDA2.0 reasoning (22.9;
#       2.9, 5.6, 2.8), LT LLaDA2.0. 5.5 h and 3.8 h; limit 06:55:00; about 11.1 SUs.
#   l2  GPU 0: LLaDA2.2 chat (17.2); GPU 1: LLaDA2.1 chat (21.0), LT LLaDA2.1. 4.8 h and 4.1 h; limit 06:03:00; about
#       9.7 SUs.
#   l3  GPU 0: LLaDA2.1 reasoning (42.9), LLaDA2.2 reasoning (38.9), LT LLaDA2.2; GPU 1: Diffusion-Gemma chat's two
#       traces (W2 27.2 min, W1 13.6 min a policy). 4.7 h and 3.7 h; limit 05:53:00; about 9.4 SUs.
#   g1  GPU 0: Diffusion-Gemma chat, the loads (4.75; N / C 4.2 min); GPU 1: Diffusion-Gemma reasoning, the traces and
#       the loads (8.80), LT. 4.1 h and 4.4 h; limit 05:33:00; about 8.9 SUs.
#   n1  GPU 0: Nemotron-8B chat, the loads (1.40; N / C 7.2 min); GPU 1: Nemotron-8B chat's two traces (W2 45 min, W1
#       22.5 min a policy). 6.8 h and 6.1 h; limit 08:33:00; about 13.6 SUs.
#   n2  GPU 0: Nemotron-8B reasoning's two traces; GPU 1: Nemotron-8B reasoning, the loads (2.51; 4.0), LT. 6.0 h and
#       4.2 h; limit 07:33:00; about 12.0 SUs.
#   A cell whose traces run apart from its loads (Diffusion-Gemma chat, both Nemotron-8B cells) has a capacity
#   reference and all five arms in each of the two places; the trace servers' tags end in "w". In all 32.4 node-hours,
#   about 65 SUs; no job is above 7 hours. The limits are used by no job since 2026-10-18 (sacct and the submit
#   scripts, 2026-11-09 22:54; check again before submitting). Order: the DWS tables and OT1 (submitted 2026-11-09
#   22:51 as 3701724 and 3701725), the Oracle's builder, then p1; after p1's reading, l2, l3, g1, n1, n2 in any order.
# After the pilot (P1 = 3702487, 2026-11-10 05:34-11:12; its rules held), three changes, 2026-11-10:
#   - seven loads, 0.9 to 2.0 x C, without 0.5 C and 0.75 C (user: "去掉0.5的", then "0.75也一起去掉吧"; rr_common.sh's
#     W3SW): the arms tie below 1.0 C and those two are the longest schedules. The estimates and limits of the jobs
#     still to run:
#       l2 3.7 h, limit 04:39:00, 7.4 SUs; l3 3.7 h, 04:41:00, 7.5 SUs; g1 3.8 h, 04:42:00, 7.5 SUs;
#       n1 6.1 h, 07:38:00, 12.2 SUs; n2 6.0 h, 07:32:00, 12.0 SUs; with p1d about 49 SUs (limits unused since
#       2026-10-18 on 2026-11-10 12:45; check again before submitting).
#   - DWS's table is the paper's predictor's (MiniLM-L12 and the block-by-step surface, m8/dws2/dws_surface.py; user:
#     "换成L12重训并且目标换成块*步的概率表吧"; rr_common.sh's w3_dws_table). P1's DWS arm ran the earlier table, so job
#       p1d  LLaDA2.0's DWS arm again with the new table, after a capacity reference of its own: GPU 0 chat,
#            GPU 1 reasoning; the two traces and the seven loads. 0.9 h; limit 01:24:00; about 1.8 SUs.
#     It runs on another node than P1's other arms, as SGLang's sweep does; its capacity reference says how far its
#     GPU is from P1's (rule (v2), 3%). sweep_read.py reads an arm from the last run directory given that has it.
#   - the headline number is the SLO attainment at the fixed overload point 1.5 C (user: "那就选这个：固定过载点的达标率";
#     sweep_read.py's (h)), no longer (m2)'s largest load that keeps 90%.
# Reading rules (reader m8/main/sweep_read.py; thresholds written before the jobs):
#   (v1) a run (one arm, one schedule) is read only if every request completes, none is censored and its server log
#        has no error line; GSM8K per run, a run more than 0.03 below FCFS's or FS's on the same schedule is named;
#   (v2) each cell's CC capacity90 within 3% of the C its schedules were built from (capacity.txt); otherwise the
#        cell's loads are also printed as rate / measured capacity and named as moved;
#   The SLO (user, 2026-11-09: "可以，SLO这样设计可以，然后Poisson 扫描作主图，另外除了Poisson扫负载，再加个W2"): a request meets
#        it when its latency per output block is within s x the model's light-load median latency per block; the
#        reference is the model's light run LT, a separate run at 0.2 C and not one of the nine loads (main_read.py
#        slo); s = 5 for every model is the main result, s = 10 is printed beside it, s = 3, 4, 5, 6, 7 is the
#        sensitivity; a request that did not complete is a miss. For comparison one more row set under DiLaServe's
#        own definition: end to end within 5 x the mean end-to-end latency of the light run's requests of that
#        workload (one threshold per model and workload).
#   (m1) per cell, arm and load (Poisson, nine loads): the attainment at s = 5, the main figure (attainment against
#        load per arm); mean, P50, P90 and P99 latency (the first 10% of the arrivals left out) and throughput; per
#        load FCFS / arm and arm / FS of the mean and the P90 with paired-bootstrap 95% intervals, a gain or a loss
#        only if the interval excludes 1;
#   (m2) per arm the largest load at which it keeps attainment >= 90% (main) and >= 99% (second) at s = 5, by linear
#        interpolation between the sweep's points, "below 0.5 C" or "above 2.0 C" where the curve never crosses;
#   (tr) the two real traces, W2 (BurstGPT, mean 0.5 C) and W1 (BurstGPT, mean 1.5 C), once per arm, each a table per
#        cell (mean, P50, P90, P99, attainment at s = 5) and the data of a bar chart of the arms on the two traces;
#   (o1) the Oracle against FS on the same GPU: FS / OR, the same rule, with OT1's exactness numbers beside it.
#   Decision, written before the jobs: where (v1) holds these are the paper's chat and reasoning results for FCFS, DWS,
#   MLFQ, FS and the Oracle, whatever the curves show; a cell whose (v2) fails is reported with its measured loads.
# The pilot's rules (sweep_read.py pilot <p1 run dir>), which must hold before l2 ... n2 are submitted:
#   (p1) (v1) holds for every run of both cells (5 arms x 11 schedules each) and for both capacity references;
#   (p2) both cells' (v2) holds; if not, the other cells' loads are still built from C1 / C2's C and the gap is reported;
#   (p3) the curves are a sweep: per arm the mean latency does not fall by more than 5% from a load to the next higher
#        one, and FCFS's mean at 2.0 C is at least 3 times its mean at 0.5 C (the top loads are an overload);
#   (p4) time: each GPU's elapsed time within 25% of the estimate above (5.5 h, 3.8 h); otherwise the other jobs'
#        estimates and limits are scaled by the pilot's ratio before they are submitted.
#   If (p1) or (p3) fails, nothing more is submitted until the failing runs are understood. The arms' order (who is
#   faster) decides nothing here.
#   usage (login2): RR_COMMIT=<sha> bash m8/main/submit_main.sh p1|l2|l3|g1|n1|n2    (DRY=1: check and print the lanes
#   only; MAIN_NODWS=1 / MAIN_NOOR=1 with DRY=1 leave the DWS / Oracle entries out; W3_DWS_DIR=<dir> / W3_ORACLE_DIR=<dir>
#   with DRY=1 read stand-in tables)
set -euo pipefail
[ -n "${FLUX_REFUSE_HOST:-}" ] && [ "$(hostname -s)" = "$FLUX_REFUSE_HOST" ] && { echo "refused on $FLUX_REFUSE_HOST (FLUX_REFUSE_HOST)"; exit 3; }
JOB=${1:?p1 | p1d | p1b | l2 | l3 | g1 | n1 | n2}
# The baselines' execution (rr_common.sh's RR_BASE; 2026-11-10): SGLang's, one forward a plan and prefill-first, for every
# job from p1b on (user: "可以按照方案1来", "基线不要T=2，都是T=1吧", "dws也可以用T=1、prefill 优先来做"). p1 ran, and p1d
# runs, the baselines with our runtime (plans of 2 with decode with prefill): the ladder's rung between the two.
case $JOB in p1|p1d) export RR_BASE=plans2 ;; *) export RR_BASE=fdfo ;; esac
FS=${FLUX_EXP_ROOT:?source experiments/setup_env.sh first}; G=$FS/m8/gate; M=$FS/m8/main
PYLOGIN=${FLUX_PY:?FLUX_PY}; SIF=${FLUX_SIF:?FLUX_SIF}; : "${FLUX_LOGIN_SITE:?FLUX_LOGIN_SITE}" "${HF_HOME:?HF_HOME}" "${FLUX_BINDS:?FLUX_BINDS}"
: "${RR_COMMIT:?RR_COMMIT=<short sha of the commit that runs>}"
export RR_CODE=$FS/code/$RR_COMMIT/FluxServe RR_SITE=${RR_SITE:-$FS/pyenv/site_q36}
export RR_EXEC=plans2
source $FS/m8/rerun/rr_common.sh
SITE_NEW=$RR_SITE; INSIDE=$FS/m8/fused/inside_ov17.sh
rr_check_code
grep -qx "flux-scheduler tree $(git -C $CODE rev-parse HEAD:flux-scheduler)" $SITE_NEW/BUILT_FROM 2>/dev/null \
  || { echo "$SITE_NEW was not built from $RR_COMMIT's flux-scheduler"; exit 1; }
[ -n "${MAIN_NODWS:-}${MAIN_NOOR:-}${W3_ORACLE_DIR:-}${W3_DWS_DIR:-}" ] && [ -z "${DRY:-}" ] && { echo "MAIN_NODWS / MAIN_NOOR / W3_ORACLE_DIR / W3_DWS_DIR only with DRY=1"; exit 1; }
# a GPU's pieces: <workload>/<m>/<all|sw|tr> (the traces and the loads, the loads only, the traces only); LT: models
# with a light run
ONLY=""    # p1d, p1b: the arms kept of each cell (by their tag, in this order), all of them when empty
LOW=""     # p1b: the baselines also run the pilot's 0.5 C and 0.75 C
W3LOW="pois_L0.5cW,pois_L0.75cW"
case $JOB in
  p1) LIMIT=06:55:00; PIECES0="chat/20/all"; LT0=""; PIECES1="reasoning/20/all"; LT1="20" ;;
  p1d) LIMIT=01:24:00; PIECES0="chat/20/all"; LT0=""; PIECES1="reasoning/20/all"; LT1=""; ONLY="CC|DW" ;;
  # p1b (2026-11-10): LLaDA2.0's three baselines in SGLang's execution, with FS on the same GPU (P1's FS ran on another
  # node: FF1's FS was 1-7% from it) after a capacity reference. FS first, since its time is known. The baselines also
  # run 0.5 C and 0.75 C (LOW=1), the pilot's loads the sweep dropped: their capacity under prefill-first batches is not
  # known, and the loads below it are where they still hold the SLO. Estimate with the baselines as fast as P1's: GPU 0
  # 3.9 h, GPU 1 2.6 h; they may drain an overload up to about 1.5 times slower (5.4 h): limit 06:33:00, about 8-11 SUs.
  p1b) LIMIT=06:33:00; PIECES0="chat/20/all"; LT0=""; PIECES1="reasoning/20/all"; LT1=""; ONLY="CC|FS|FC|DW|ML"; LOW=1 ;;
  l2) LIMIT=04:39:00; PIECES0="chat/22/all"; LT0=""; PIECES1="chat/21/all"; LT1="21" ;;
  l3) LIMIT=04:41:00; PIECES0="reasoning/21/all reasoning/22/all"; LT0="22"; PIECES1="chat/g/tr"; LT1="" ;;
  g1) LIMIT=04:42:00; PIECES0="chat/g/sw"; LT0=""; PIECES1="reasoning/g/all"; LT1="g" ;;
  n1) LIMIT=07:38:00; PIECES0="chat/n/sw"; LT0=""; PIECES1="chat/n/tr"; LT1="" ;;
  n2) LIMIT=07:32:00; PIECES0="reasoning/n/tr"; LT0=""; PIECES1="reasoning/n/sw"; LT1="n" ;;
  *) echo "unknown job $JOB (p1, p1d, p1b, l2, l3, g1, n1 or n2)"; exit 1 ;;
esac
TABLE=$CODE/python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json
for f in $INSIDE $FS/m7/lanes5.sbatch $M/main_read.py $M/sweep_read.py $M/sweep_estimate.py $FS/m8/w4/read_w3.py $G/g1_check_launch.py $G/stub/bin/python $TABLE \
         $FS/data/warmup.jsonl $CODE/tools/sched/online_client.py $SIF; do
  [ -e $f ] || { echo "missing $f"; exit 1; }; done
grep -q '"llada@32"' $TABLE || { echo "$RR_COMMIT's kernel table has no llada@32"; exit 1; }
grep -q 'L21TH:-0.5' $INSIDE || { echo "$INSIDE does not default LLaDA2.1 to its speed mode"; exit 1; }
# every cell's inputs, and each model's profiles and DWS table
for piece in $PIECES0 $PIECES1; do
  IFS=/ read -r w m mode <<< "$piece"; d=$(w3_dir $w $m)
  for f in capacity.txt delta.txt prefill_cost.txt ctxcost.txt $(printf 'arr_sweep/%s.npy ' $W3W2 $W3W1 ${W3SW//,/ }); do
    [ -s $d/$f ] || { echo "missing $d/$f"; exit 1; }; done
  [ "$(wc -l < $FS/data/$w/${w}_eval.jsonl)" = 4000 ] || { echo "$FS/data/$w/${w}_eval.jsonl does not hold 4,000 prompts"; exit 1; }
  for f in $P/profile_${WPN[$m]}.npz $P/profile_${WPN[$m]}_mask.npz; do [ -s $f ] || { echo "missing $f"; exit 1; }; done
  [ -n "${MAIN_NODWS:-}" ] || w3_dws_table ${WPN[$m]} > /dev/null || { echo "DWS's table of ${WPN[$m]} is missing or incomplete (m8/main/dws_tables.sbatch)"; exit 1; }
  # the Oracle's table holds every prompt the cell's schedules serve: the first len(arrivals) of the client's order (seed 0)
  [ -n "${MAIN_NOOR:-}" ] || $PYLOGIN - $(w3_oracle_table $m) $FS/data/$w/${w}_eval.jsonl $d/arr_sweep <<'PY' || { echo "the Oracle's table of ${WN[$m]} is missing or does not cover $w (m8/main/submit_ot1.sh, m8/main/oracle_from_log.py)"; exit 1; }
import glob, json, os, sys
import numpy as np
table, data, arr = sys.argv[1:4]
if not os.path.exists(table):
    sys.exit(f"missing {table}")
t = json.load(open(table))
ids = [json.loads(x)["metadata"]["task_id"] for x in open(data)]
ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))]      # tools/sched/online_client.py, --seed 0
need = max(len(np.load(f)) for f in glob.glob(arr + "/*.npy"))
miss = [i for i in ids[:need] if not t.get(i)]
sys.exit(f"{table}: {len(miss)} of the {need} prompts served are missing, e.g. {miss[:3]}" if miss else 0)
PY
done
for m in $LT0 $LT1; do [ -s $(w3_dir mixed $m)/arr_light/$W3L.npy ] || { echo "missing $(w3_dir mixed $m)/arr_light/$W3L.npy"; exit 1; }; done
lane() {   # <pieces> <models with a light run>
  local out="" piece w m mode
  for piece in $1; do IFS=/ read -r w m mode <<< "$piece"; out="$out$(w3_sweep $w $m $mode)"; done
  for m in $2; do out="$out$(w3_light mixed $m)"; done
  echo "${out%;}"
}
LANE0=$(lane "$PIECES0" "$LT0"); LANE1=$(lane "$PIECES1" "$LT1")
drop() { LANE0=$(tr ';' '\n' <<< "$LANE0" | grep -v -- "$1" | paste -sd';'); LANE1=$(tr ';' '\n' <<< "$LANE1" | grep -v -- "$1" | paste -sd';'); }
[ -n "${MAIN_NODWS:-}" ] && drop ' PRIORTABLE='
[ -n "${MAIN_NOOR:-}" ] && drop ' POLICY=oracle '
if [ -n "$ONLY" ]; then   # keep the entries of the named arms, in the order they are named
  keep() { local a out=""; for a in ${ONLY//|/ }; do out="$out$(tr ';' '\n' <<< "$1" | grep -E "TAGSUF=_[a-z]+[0-9a-z]+${a}o0w?( |\$)" | paste -sd';');"; done; sed -E 's/;+/;/g; s/^;//; s/;$//' <<< "$out"; }
  LANE0=$(keep "$LANE0"); LANE1=$(keep "$LANE1")
fi
if [ -n "$LOW" ]; then    # the baselines' entries also run 0.5 C and 0.75 C, before the other loads
  low() { tr ';' '\n' <<< "$1" | sed -E "/TAGSUF=_[a-z]+[0-9a-z]+(FC|DW|ML)o0( |\$)/s#SCENS=$W3TR,$W3SW#SCENS=$W3TR,$W3LOW,$W3SW#" | paste -sd';'; }
  LANE0=$(low "$LANE0"); LANE1=$(low "$LANE1")
  for piece in $PIECES0 $PIECES1; do IFS=/ read -r w m mode <<< "$piece"
    for s in ${W3LOW//,/ }; do [ -s $(w3_dir $w $m)/arr_sweep/$s.npy ] || { echo "missing $(w3_dir $w $m)/arr_sweep/$s.npy"; exit 1; }; done; done
fi
grep -q " PRIORTABLE= " <<< "$LANE0;$LANE1" && { echo "a DWS entry without its table (m8/main/dws_tables.sbatch)"; exit 1; }
IFS=';' read -ra ENTRIES <<< "$LANE0;$LANE1"
NAMES=(); for e in "${ENTRIES[@]}"; do NAMES+=("$(grep -oE 'TAGSUF=[^ ]+' <<< "$e" | cut -d= -f2 | sed 's/^_//')"); done
# the campaign's lane rule: the engine entries (CC, LT) are FCFS on FS's engine and are named as such to the rule
rr_check_lanes "$(printf '%s;' "${ENTRIES[@]}" | tr ';' '\n' | sed -E '/TAGSUF=_[a-z]+[0-9a-z]+LTo0/s/$/ CAP_N=1 /; /TAGSUF=_[a-z]+[0-9a-z]+LTo0/s/ SCENS=[^ ]*//' | tr '\n' ';')"
want() { grep -q " $2 " <<< " $1 " || { echo "$3: $1"; exit 1; }; }
for e in "${ENTRIES[@]}"; do
  t=$(grep -oE 'TAGSUF=[^ ]+' <<< "$e" | cut -d= -f2); arm=$(sed -E 's/^_[a-z]{2}(20|21|22|g|n8)([A-Z]{2})o0w?$/\2/' <<< "$t")
  # an arm's server runs W2, W1 and then the nine loads upward, the loads only, or (tags ending in "w") the traces only
  sc=$(grep -oE ' SCENS=[^ ]+' <<< " $e" | cut -d= -f2 || true)
  case "$arm:$t:$sc" in
    CC:*:|LT:*:$W3L) ;;
    CC:*|LT:*) echo "$t: a reference entry with other schedules ($sc): $e"; exit 1 ;;
    *:*o0w:$W3TR|*:*o0:$W3TR,$W3SW|*:*o0:$W3SW) ;;
    FC:*o0:$W3TR,$W3LOW,$W3SW|DW:*o0:$W3TR,$W3LOW,$W3SW|ML:*o0:$W3TR,$W3LOW,$W3SW) [ -n "$LOW" ] || { echo "$t: the low loads outside p1b: $e"; exit 1; } ;;
    *) echo "$t: not the sweep's schedules ($sc): $e"; exit 1 ;;
  esac
  grep -q " ARRDIR=[^ ]*/arr_heavy " <<< " $e " && { echo "$t: the two-point schedules' directory: $e"; exit 1; }
  want "$e" "SITE_ALT=$SITE_NEW" "an entry without this commit's site"; want "$e" "SRC_ALT=$CODE" "an entry without this commit's checkout"
  case "$RR_BASE:$arm" in
    fdfo:FC|fdfo:DW|fdfo:ML) want "$e" "PLANFW=1" "a baseline that is not one forward a plan"
                             grep -q " DWP=" <<< " $e " && { echo "$t: a baseline with decode with prefill: $e"; exit 1; } ;;
    *) want "$e" "PLANFW=2" "an entry without plans of 2"; want "$e" "DWP=1" "an entry without decode with prefill" ;;
  esac
  want "$e" "NOPOLICYLOG=1" "an entry with the policy log"
  grep -qE " (FUSECOMMIT|FUSEROWS|BOOST|TRACE)=" <<< " $e " && { echo "an entry with the fused commit, the guard or a trace: $e"; exit 1; }
  r=$(grep -oE ' MAXSEQ=[0-9]+' <<< " $e" | cut -d= -f2); bf=$(grep -oE ' FWD=[0-9]+' <<< " $e" | cut -d= -f2)
  if grep -q " MODEL=llada2" <<< " $e "; then
    for v in LBLOCK FWD MAXSEQ; do [ "$(tr ' ' '\n' <<< "$e" | grep -c "^$v=")" = 1 ] || { echo "an entry names $v not once: $e"; exit 1; }; done
    want "$e" "LBLOCK=32" "a LLaDA entry without blocks of 32"; want "$e" "FWD=256" "a LLaDA entry without B_f 256"
    grep -q " MODEL=llada21 " <<< " $e " && { want "$e" "L21TH=0.5" "a LLaDA2.1 entry without its speed mode"; want "$e" "L21ETH=0.0" "a LLaDA2.1 entry without its speed mode"; }
  fi
  case $arm in
    CC|LT) [ "$r" -gt "$bf" ] || [ "$r" = 128 ] || { echo "$t: not FS's R: $e"; exit 1; }; grep -q " POLICY=" <<< " $e " && { echo "$t: an engine entry with a policy: $e"; exit 1; } ;;
    FC) [ "$r" = "$bf" ] || { echo "$t: FCFS at R $r != B_f $bf"; exit 1; }; grep -qE " (POLICY|BBROWS|MASK_PROFILE)=" <<< " $e " && { echo "$t: FCFS with a policy: $e"; exit 1; } ;;
    DW) [ "$r" = "$bf" ] || { echo "$t: DWS at R $r != B_f $bf"; exit 1; }; want "$e" "BLENDW=0" "$t: DWS that refreshes"; want "$e" "AGING=0.1/30" "$t: DWS without its aging"
        grep -qE " (MASK_PROFILE|ROWCONT|BBROWS|BOOSTMS_FILE)=" <<< " $e " && { echo "$t: DWS with a part of FS's formula: $e"; exit 1; } ;;
    ML) [ "$r" -gt "$bf" ] || { echo "$t: MLFQ at R $r <= B_f $bf"; exit 1; }; want "$e" "BBROWS=1" "$t: MLFQ whose rows may change inside a block"; want "$e" "POLICY=mlfq" "$t: not MLFQ"
        grep -qE " (PROFILE_NPZ|MASK_PROFILE|ROWCONT)=" <<< " $e " && { echo "$t: MLFQ with an estimate: $e"; exit 1; } ;;
    FS) [ "$r" -gt "$bf" ] || { echo "$t: FS at R $r <= B_f $bf"; exit 1; }; want "$e" "POLICY=srpt" "$t: not FS"; want "$e" "BLEND=1" "$t: FS without its refresh"; want "$e" "ROWCONT=0.9,5" "$t: FS without the row contention"
        grep -qE " (BBROWS|PRIORTABLE|BLENDW)=" <<< " $e " && { echo "$t: FS with a baseline's variable: $e"; exit 1; } ;;
    OR) [ "$r" -gt "$bf" ] || { echo "$t: the Oracle at R $r <= B_f $bf"; exit 1; }; want "$e" "POLICY=oracle" "$t: not the Oracle"; want "$e" "ROWCONT=0.9,5" "$t: the Oracle without FS's row contention"
        want "$e" "ORACLE=$(w3_oracle_table $(sed -E 's/^_[a-z]{2}(20|21|22|g|n)8?ORo0w?$/\1/' <<< "$t"))" "$t: not its model's table"
        grep -qE " (BBROWS|PRIORTABLE|BLENDW|MASK_PROFILE|BLEND)=" <<< " $e " && { echo "$t: the Oracle with an estimate's or a baseline's variable: $e"; exit 1; } ;;
    *) echo "unknown arm in $t"; exit 1 ;;
  esac
  for f in $(tr ' ' '\n' <<< "$e" | grep -oE "=$FS/[^ ,]*" | cut -c2-); do
    [ -e $f ] || { echo "an entry names a missing file: $f"; exit 1; }; done
done
tags=$(printf '%s\n' "${NAMES[@]}" | sort | uniq -d); [ -z "$tags" ] || { echo "a tag suffix is used twice: $tags"; exit 1; }
ls $FS/m7/$JOB/run_*/ 2>/dev/null | grep -qE "_(ch|re)(20|21|22|g|n8)(FC|FS|OR)o0w?_" && echo "note: $FS/m7/$JOB already holds a run with these tags (the reader takes one run dir)"
# what each entry would launch (the lane script run with stand-ins), then the server's own checks before the GPU
TMP=$(mktemp -d); trap 'rm -rf $TMP' EXIT
: > $TMP/launch.txt
for i in "${!ENTRIES[@]}"; do
  env PATH=$G/stub/bin:$PATH G1_STUB_OUT=$TMP/launch.txt SRC_ALT=$CODE PROFILE=1 ${ENTRIES[$i]} bash $INSIDE 9999 $TMP > $TMP/lane_${NAMES[$i]}.log 2>&1 \
    || { echo "the lane script refused ${NAMES[$i]}:"; tail -n 3 $TMP/lane_${NAMES[$i]}.log; exit 1; }
  [ "$(wc -l < $TMP/launch.txt)" = $((i + 1)) ] || { echo "the lane script launched no server for ${NAMES[$i]}:"; tail -n 3 $TMP/lane_${NAMES[$i]}.log; exit 1; }
  l="$(sed -n "$((i + 1))p" $TMP/launch.txt) "
  if [ "$RR_BASE" = fdfo ] && grep -qE "(FC|DW|ML)o0w?$" <<< "${NAMES[$i]}"; then
    grep -q -- "--decode-plan-forwards 1 " <<< "$l" || { echo "${NAMES[$i]} does not launch one forward a plan: $l"; exit 1; }
    grep -q -- "--scheduler-decode-with-prefill" <<< "$l" && { echo "${NAMES[$i]} launches decode with prefill: $l"; exit 1; }
  else
    grep -q -- "--decode-plan-forwards 2 " <<< "$l" || { echo "${NAMES[$i]} launches without plans of 2: $l"; exit 1; }
    grep -q -- "--scheduler-decode-with-prefill" <<< "$l" || { echo "${NAMES[$i]} launches without decode with prefill: $l"; exit 1; }
  fi
  grep -q -- "--decode-fuse-commit" <<< "$l" && { echo "${NAMES[$i]} launches the fused commit: $l"; exit 1; }
  if grep -q "LLaDA2" <<< "$l"; then
    grep -q -- "--block-length 32 " <<< "$l" && grep -q -- "--max-forward-batch 256 " <<< "$l" || { echo "${NAMES[$i]} does not launch blocks of 32 at B_f 256: $l"; exit 1; }
  fi
  if grep -q "LLaDA2.1" <<< "$l"; then
    grep -q -- "--threshold 0.5 --editing-threshold 0.0 " <<< "$l" || { echo "${NAMES[$i]} does not launch LLaDA2.1's speed mode: $l"; exit 1; }
  fi
done
(ulimit -Su 270; cd $TMP && env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH=$CODE/python:$CODE/flux-kernel/python:$FLUX_LOGIN_SITE \
   timeout 1500 $PYLOGIN $G/g1_check_launch.py $TMP/launch.txt "${NAMES[@]}") || { echo "a launch would be refused"; exit 1; }
PY="PYTHONPATH=$CODE/python:$CODE/flux-kernel/python:$SITE_NEW:\$SITE"
export PRETEST="cd $CODE/test/runtime && $PY python -m pytest -q -p no:cacheprovider -rfs test_sched_policy_row_contention.py test_sched_policy_prefill.py test_sched_context_cost.py test_sched_policy_mlfq.py test_plan_decode_golden.py"
export LANE0 LANE1 NAME=$JOB SRCQ=$CODE INSIDE
printf 'PRETEST=%s\n\nLANE0=%s\n\nLANE1=%s\n' "$PRETEST" "$LANE0" "$LANE1" > $TMP/dry.txt
# actual_cfg.py knows a light run (FCFS on FS's engine) by a tag suffix ending in "slt": the copy it reads names the LT
# entries so; the lanes themselves keep the design's tags
sed -E 's/(TAGSUF=_mx[0-9a-z]+LTo0)/\1slt/g' $TMP/dry.txt > $TMP/dry_cfg.txt
python3 $FS/m8/rerun/actual_cfg.py --frozen --exec plans2 --base $RR_BASE --tree $RR_COMMIT --dry $JOB=$TMP/dry_cfg.txt > $TMP/actual_cfg.txt 2>&1 \
  || { echo "m8/rerun/actual_cfg.py refuses the lanes:"; tail -n 15 $TMP/actual_cfg.txt; exit 1; }
tail -n 2 $TMP/actual_cfg.txt
if [ -n "${DRY:-}" ]; then
  cat $TMP/dry.txt; echo; OMP_NUM_THREADS=1 $PYLOGIN $M/sweep_estimate.py | grep "^$JOB:"
  echo "DRY $JOB: ${#ENTRIES[@]} entries, limit $LIMIT; nothing submitted"; exit 0; fi
squeue -u $USER -h -n flux_m7 2>/dev/null | grep -q . && echo "note: another lanes job is queued (rtx-small allows one running and two submitted)"
: "${SBATCH_ACCOUNT:?SBATCH_ACCOUNT=<the allocation to charge>}"
mkdir -p $FS/logs
sbatch -t ${MAIN_LIMIT:-$LIMIT} -o $FS/logs/m7lanes_%j.log ${FLUX_SBATCH_ARGS:-} $FS/m7/lanes5.sbatch
squeue -u $USER -o "%.10i %.14j %.2t %.10M %.10l %R"
