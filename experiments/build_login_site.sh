#!/bin/bash
# build_login_site.sh [<flux-scheduler source dir>]: the native scheduler for FLUX_PY, the login node's Python, into
# FLUX_LOGIN_SITE. The submit scripts run the server's own launch checks with it before a job is queued, and the CPU
# tests can run on it (PYTHONPATH=<repo>/python:<repo>/flux-kernel/python:$FLUX_LOGIN_SITE). It needs a C++20 compiler
# (CC / CXX), cmake, and scikit-build-core and nanobind in FLUX_PY. The jobs' own site is built in the image instead
# (build_site.sbatch).
set -euo pipefail
: "${FLUX_PY:?source experiments/setup_env.sh first}" "${FLUX_LOGIN_SITE:?FLUX_LOGIN_SITE}"
SRC=${1:-$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)/flux-scheduler}
WORK=$(mktemp -d); trap 'rm -rf $WORK' EXIT
CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4} $FLUX_PY -m pip install --no-build-isolation --no-deps \
  --target $WORK/site -C build-dir=$WORK/cmake $SRC > $WORK/build.log 2>&1 || { tail -n 20 $WORK/build.log; exit 1; }
rm -rf $FLUX_LOGIN_SITE && mkdir -p $FLUX_LOGIN_SITE && cp -r $WORK/site/flux_scheduler $FLUX_LOGIN_SITE/
echo "built $FLUX_LOGIN_SITE from $SRC"
