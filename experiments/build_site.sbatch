#!/bin/bash
# build_site.sbatch: the native scheduler (flux_scheduler, C++) of one commit, built in the image into
# $FLUX_EXP_ROOT/pyenv/<site> (NB_SITE, default site_<sha>), then checked by the scheduler's own tests. A CPU node is
# enough (a few minutes on four cores). The image has another Python and compiler than a login node, so the jobs' site
# is built here and not by build_login_site.sh. The site holds the native package only: flux_policy, the request
# policy, stays the checkout's. Its file BUILT_FROM names the flux-scheduler tree it was built from, which the submit
# scripts compare with the commit they run.
#   NB_SHA=<short sha> sbatch -t 00:30:00 <partition and allocation> experiments/build_site.sbatch
#SBATCH -J flux_site
#SBATCH -N 1
#SBATCH -n 1
[ -n "${FLUX_MODULES:-}" ] && module load $FLUX_MODULES
set -uo pipefail
FS=${FLUX_EXP_ROOT:?FLUX_EXP_ROOT}; SIF=${FLUX_SIF:?FLUX_SIF}; SHA=${NB_SHA:?NB_SHA=<short sha>}
CODE=$FS/code/$SHA/FluxServe; SITE=${NB_SITE:-$FS/pyenv/site_$SHA}
NEW=$SITE.new_${SLURM_JOB_ID:-$$}; WORK=$FS/cache/build_$(basename $SITE)
[ -e $SITE ] && { echo "$SITE exists: not overwritten"; exit 1; }
[ "$(git -C $CODE rev-parse --short HEAD)" = "$SHA" ] || { echo "$CODE is not $SHA (experiments/prepare.sh $SHA)"; exit 1; }
TREE=$(git -C $CODE rev-parse HEAD:flux-scheduler)
rm -rf $NEW $WORK; mkdir -p $NEW $WORK/wheels
NATIVE="test_scheduler_defaults.py test_scheduler_retraction.py test_sched_requeue.py test_sched_fcfs_order.py \
test_sched_decode_with_prefill.py test_sched_mixed_prefill_decode.py test_sched_priority.py \
test_sched_policy_row_contention.py test_sched_policy_mlfq.py test_plan_decode_golden.py"
export APPTAINERENV_FLUX_EXP_ROOT=$FS APPTAINERENV_HF_HOME=${HF_HOME:?HF_HOME}
hostname; date
apptainer exec --cleanenv -B ${FLUX_BINDS:?FLUX_BINDS} $SIF bash -c "source $FS/m0/env.sh
set -o pipefail
echo '=== (1) build'; cp -r $CODE/flux-scheduler $WORK/src && rm -rf $WORK/src/build || exit 11
python -m pip wheel --no-build-isolation --no-deps -w $WORK/wheels $WORK/src 2>&1 | tail -n 6 || exit 11
python -m pip install --no-deps --upgrade --target $WORK/site $WORK/wheels/flux_scheduler-*.whl 2>&1 | tail -n 2 || exit 11
cp -r $WORK/site/flux_scheduler $NEW/ || exit 11
export PYTHONPATH=$CODE/python:$CODE/flux-kernel/python:$NEW:\$SITE
echo '=== (2) import'; python -c \"import flux_scheduler as f; assert f.__file__.startswith('$NEW/'), f.__file__; print('flux_scheduler', f.__file__)\" || exit 12
echo '=== (3) native scheduler tests'; cd $CODE/test/runtime && python -m pytest -q -p no:cacheprovider -rf $NATIVE 2>&1 | tail -n 12 || exit 13
exit 0"
rc=$?
if [ $rc -ne 0 ]; then echo "FAILED at step $rc: $SITE not made (left for reading: $NEW)"; exit $rc; fi
printf 'commit %s\nflux-scheduler tree %s\njob %s\nbuilt %s\ncontainer %s\n' "$SHA" "$TREE" "${SLURM_JOB_ID:-none}" "$(date '+%Y-%m-%d %H:%M:%S')" "$SIF" > $NEW/BUILT_FROM
mv $NEW $SITE || { echo "could not move $NEW to $SITE"; exit 1; }
echo "DONE: $SITE built from $SHA (flux-scheduler tree $TREE); run the jobs with RR_SITE=$SITE"
