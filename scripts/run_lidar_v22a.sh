#!/usr/bin/env bash
# Explicit opt-in. Fresh data collection and archival re-analysis are separate.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/search_v2:$PWD/scripts/search_v21:$PWD/scripts/lidar_v22a${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/runtime/matplotlib" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
py="${VLFM_PYTHON:-/home/carl/miniforge3/envs/vlfm/bin/python}"
dir=runtime/lidar_v22a
mkdir -p "$dir" results/lidar_v22a
g++ -std=c++17 -O3 -fPIC -shared vlfm/lidar/grid.cpp -o "$dir/grid.so"
case "${1:-test}" in
  test) "$py" -m unittest discover -s test/lidar ;;
  smoke)
    "$py" scripts/lidar_v22a/capture.py smoke
    "$py" scripts/lidar_v22a/evaluate.py smoke ;;
  collect)
    "$py" scripts/lidar_v22a/capture.py
    for i in 0 15; do for s in 0 1; do "$py" scripts/lidar_v22a/profile_sensor.py "$i" "$s"; done; done
    "$py" scripts/lidar_v22a/evaluate.py ;;
  shadow) "$py" scripts/lidar_v22a/shadow.py ;;
  summarize)
    "$py" scripts/lidar_v22a/summary.py
    "$py" scripts/lidar_v22a/validation.py context supplemental speed
    "$py" scripts/lidar_v22a/plots.py ;;
  videos) "$py" scripts/lidar_v22a/films.py ;;
  *) echo 'Choose test, smoke, collect, shadow, summarize or videos' >&2;exit 2 ;;
esac
