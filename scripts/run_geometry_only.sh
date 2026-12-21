#!/usr/bin/env bash
# V1.1: identical fixture, fixed prefix of two, same active goal selector.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OBJECT_BAYES_CONFIG="$root/config/object_bayes/geometry_only.json"
export OBJECT_ERROR_CONDITION=normal BAMOS_MISS_RATE=0.0 BAMOS_SEED=100
export BAMOS_OUTPUT="${BAMOS_OUTPUT:-$root/runtime/v11_geometry_$(date +%Y%m%d_%H%M%S)}"
exec "$root/scripts/run_object_bayes_active.sh" "habitat.dataset.data_path=$root/results/fixtures/hm3d_24.json.gz" habitat_baselines.test_episode_count=2
