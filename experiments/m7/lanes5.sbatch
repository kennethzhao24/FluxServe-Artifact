#!/bin/bash
# lanes5.sbatch: one node, two lanes of servers, one lane a GPU. LANE0 / LANE1 are ';'-separated entries; an entry is a
# set of lane variables (MODEL=llada20 MAXSEQ=1024 ...) that the lane script INSIDE turns into one server and its
# schedules, or "@<cmd>", a command run in the image on the lane's GPU. NAME names the output directory
# $FS/m7/<NAME>/run_<job>; SRCQ is the checkout the servers run. PRETEST is a command run in the image before the lanes
# (the checkout's CPU tests): if it fails the job ends before any lane starts (its log is $OUT/pretest.log).
# The submit script sets all of these and passes the time limit, the log file and the allocation to sbatch.
# The job also logs the node's memory and GPU use every 30 s (monitor.log) and each GPU's power and clock every second
# (power.log).
#SBATCH -J flux_m7
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00
[ -n "${FLUX_MODULES:-}" ] && module load $FLUX_MODULES
SIF=${FLUX_SIF:?FLUX_SIF}
FS=${FLUX_EXP_ROOT:?FLUX_EXP_ROOT}; OUT=$FS/m7/${NAME:?NAME}/run_$SLURM_JOB_ID; mkdir -p $OUT
SRCQ=${SRCQ:?SRCQ}; cp $SRCQ/../COMMIT $OUT/; INSIDE=${INSIDE:?INSIDE}; cp $INSIDE $OUT/
printf 'LANE0=%s\nLANE1=%s\n' "${LANE0:-}" "${LANE1:-}" > $OUT/LANES
# the image starts from a clean environment: these two reach it by apptainer's APPTAINERENV_ prefix
export APPTAINERENV_FLUX_EXP_ROOT=$FS APPTAINERENV_HF_HOME=${HF_HOME:?HF_HOME}
RUN="apptainer exec --nv --cleanenv -B ${FLUX_BINDS:?FLUX_BINDS}"
hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
if [ -n "${PRETEST:-}" ]; then
  echo "=== pretest $(date +%T)"
  $RUN $SIF bash -c "source $FS/m0/env.sh; export SRC=$SRCQ OUT=$OUT PYTHONPATH=$SRCQ/python:$SRCQ/flux-kernel/python:\$SITE; $PRETEST" > $OUT/pretest.log 2>&1
  rc=$?; tail -n 15 $OUT/pretest.log
  if [ $rc -ne 0 ]; then echo "PRETEST FAILED (exit $rc): no lane started $(date)"; exit 3; fi
  echo "=== pretest passed $(date +%T)"
fi
( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';') mem $(free -g | awk 'NR==2{print $3"/"$2}')"; sleep 30; done ) > $OUT/monitor.log 2>&1 &
MON=$!
# lanes5 (2026-10-31): every GPU's power, SM clock, clock-event reasons and utilisation every second
( while :; do echo "$(date +%T.%N | cut -c1-12) $(nvidia-smi --query-gpu=index,power.draw,clocks.sm,clocks_event_reasons.active,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';')"; sleep 1; done ) > $OUT/power.log 2>&1 &
PMON=$!
lane() {
  local gpu=$1 port=$2 runs run
  IFS=';' read -ra runs <<< "$3"
  for run in "${runs[@]}"; do
    [ -n "${run// /}" ] || continue
    echo "=== lane $gpu: $run $(date +%T)"
    if [[ "$run" == @* ]]; then
      $RUN --env CUDA_VISIBLE_DEVICES=$gpu $SIF bash -c "source $FS/m0/env.sh; export SRC=$SRCQ OUT=$OUT; ${run#@}"
    else
      $RUN --env CUDA_VISIBLE_DEVICES=$gpu $SIF env SRC_ALT=$SRCQ PROFILE=1 $run bash $INSIDE $port $OUT
    fi
  done
}
lane 0 8000 "${LANE0:-}" > $OUT/lane_gpu0.log 2>&1 &
L0=$!
lane 1 8001 "${LANE1:-}" > $OUT/lane_gpu1.log 2>&1 &
L1=$!
wait $L0 $L1; kill $MON $PMON
cut -c1-400 $OUT/lane_gpu0.log $OUT/lane_gpu1.log
grep -hiE "Traceback|RuntimeError|OutOfMemory" $OUT/*_server.log | sort | uniq -c | head -20
echo "ALL DONE $(date)"
