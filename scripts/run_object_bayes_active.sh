#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OBJECT_BAYES_MODE=bayes_active
export OBJECT_BAYES_CONFIG="${OBJECT_BAYES_CONFIG:-$root/config/object_bayes/bayes_active.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OBJECT_BAYES_PORT_PROFILE=1
export GROUNDING_DINO_PORT=12381 BLIP2ITM_PORT=12382 SAM_PORT=12383 YOLOV7_PORT=12384
export BAMOS_MODE=baseline
unset BAMOS_CONFIG
export BAMOS_OUTPUT="${BAMOS_OUTPUT:-$root/results/bayesian_object_map/regression/active_$(date +%Y%m%d_%H%M%S)}"
exec "$root/scripts/run_baseline.sh" habitat.dataset.data_path="$root/results/fixtures/hm3d_five.json.gz" habitat_baselines.test_episode_count=5 "$@"
