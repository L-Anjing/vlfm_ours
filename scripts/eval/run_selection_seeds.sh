#!/usr/bin/env bash
# Use the same method function and all Hydra settings as the primary matched trial.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec 8>runtime/lockfiles/effective_memory.lock
flock 8
source <(sed -n '/^run_method() {$/,/^}$/p' scripts/eval/run_effective_memory.sh)
group=effective_memory_2026-12-28
py=/home/carl/miniforge3/envs/vlfm/bin/python
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
for seed in 101 102; do
    run_method random_reobs "$seed" "random_reobs_seed_$seed"
done
