#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
ulimit -c 0
mkdir -p runtime/nav_n3_b2/{logs,runs,replay,controlled,cache}
export PYTHONPATH="$PWD/scripts/nav_n3_b2:$PWD/scripts/nav_n3:$PWD/scripts/nav_backend:$PWD:$PWD/scripts:$PWD/scripts/search_v2" PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR=$PWD/runtime/nav_n3_b2/numba MPLBACKEND=Agg MPLCONFIGDIR=$PWD/runtime/matplotlib CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet PYTHONFAULTHANDLER=1
name=$1;shift
exec /home/carl/miniforge3/envs/vlfm/bin/python -u scripts/nav_n3_b2/"$name".py "$@"
