#!/bin/bash
set -eu
ulimit -c 0
export PYTHONFAULTHANDLER=1
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/scripts/lidar_v22b:$PWD:$PWD/scripts:$PWD/scripts/search_v2:$PWD/scripts/search_v21:$PWD/scripts/lidar_v22a${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=$PWD/runtime/matplotlib MPLBACKEND=Agg NUMBA_CACHE_DIR=$PWD/runtime/lidar_v22b/numba CUDA_VISIBLE_DEVICES=0 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export GROUNDING_DINO_PORT=12181 BLIP2ITM_PORT=12182 SAM_PORT=12183 YOLOV7_PORT=12184 BAMOS_SEED=100 BAMOS_MODE=baseline BAMOS_MISS_RATE=0 OBJECT_ERROR_CONDITION=normal OBJECT_BAYES_MODE=baseline OBJECT_BAYES_CONFIG=$PWD/config/object_bayes/baseline.json
py=/home/carl/miniforge3/envs/vlfm/bin/python
name=$1; shift
exec "$py" -u scripts/lidar_v22b/"$name".py "$@"
