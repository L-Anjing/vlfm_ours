#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/scripts/nav_n3_b2:$PWD/scripts/nav_n3:$PWD/scripts/nav_backend:$PWD:$PWD/scripts:$PWD/scripts/search_v2:$PWD/scripts/search_v21:$PWD/scripts/lidar_v22b"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet MPLCONFIGDIR="$PWD/runtime/matplotlib"
exec /home/carl/miniforge3/envs/vlfm/bin/python -u scripts/predictive_v23/"$@"
