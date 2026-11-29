#!/bin/bash
# prepare.sh <short sha>: the checkout a commit's jobs run from, $FLUX_EXP_ROOT/code/<sha>/FluxServe (a detached git
# worktree of this repo), and its COMMIT file, which every run directory copies. Jobs never run the working tree, so
# a job's code cannot change under it. Run it once per commit, then build that commit's native scheduler
# (build_site.sbatch). flux-kernel's CUDA ops (activation, MoE, RoPE) are built by the first GPU job on the checkout.
set -euo pipefail
SHA=${1:?the short sha of the commit to run, e.g. 472db54}
FS=${FLUX_EXP_ROOT:?source experiments/setup_env.sh first}
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
FULL=$(git -C $REPO rev-parse --verify --quiet "$SHA^{commit}") || { echo "$SHA is not a commit of $REPO"; exit 1; }
[ "$(git -C $REPO rev-parse --short $FULL)" = "$SHA" ] || { echo "give the short sha $(git -C $REPO rev-parse --short $FULL), which the lanes' checks compare"; exit 1; }
CODE=$FS/code/$SHA/FluxServe
mkdir -p $FS/code/$SHA $FS/logs $FS/pyenv $FS/cache $FS/data
if [ -e $CODE ]; then
  [ "$(git -C $CODE rev-parse HEAD)" = "$FULL" ] || { echo "$CODE exists and is not $SHA"; exit 1; }
  echo "$CODE exists"
else
  git -C $REPO worktree add --detach $CODE $FULL
fi
printf '%s %s %s\ncheckout of the repo commit for jobs (git worktree, detached; made %s by experiments/prepare.sh)\n' \
  "$SHA" "$FULL" "$(git -C $REPO log -1 --format=%s $FULL)" "$(date '+%Y-%m-%d %H:%M')" > $FS/code/$SHA/COMMIT
echo "checkout $CODE"
echo "next: NB_SHA=$SHA sbatch -t <limit> ${FLUX_SBATCH_ARGS:-} $FS/build_site.sbatch   (the native scheduler, in the image)"
