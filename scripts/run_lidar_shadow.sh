#!/usr/bin/env bash
set -euo pipefail
# Parse the entire launch body before starting the long evaluation.
main() {
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export VLFM_PYTHON="${VLFM_PYTHON:-/home/carl/miniforge3/envs/vlfm/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MPLCONFIGDIR="$root/runtime/matplotlib"
if [[ "${SEARCH_V2_REUSE_PORTS:-0}" == 1 ]]; then
  # Caller explicitly supplies an existing independent model-service profile.
  export GROUNDING_DINO_PORT="${GROUNDING_DINO_PORT:-12181}"
  export BLIP2ITM_PORT="${BLIP2ITM_PORT:-12182}"
  export SAM_PORT="${SAM_PORT:-12183}"
  export YOLOV7_PORT="${YOLOV7_PORT:-12184}"
elif [[ "${OBJECT_BAYES_PORT_PROFILE:-0}" == 1 ]]; then
  export GROUNDING_DINO_PORT=12381 BLIP2ITM_PORT=12382 SAM_PORT=12383 YOLOV7_PORT=12384
else
  export GROUNDING_DINO_PORT=12281 BLIP2ITM_PORT=12282 SAM_PORT=12283 YOLOV7_PORT=12284
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BAMOS_MODE="${BAMOS_MODE:-baseline}"
if [[ -z "${BAMOS_SEED+x}" ]]; then
  BAMOS_SEED="$("$VLFM_PYTHON" -c 'from vlfm.bamos.config import BamosConfig; print(BamosConfig.from_env().random_seed)')"
fi
export BAMOS_SEED
: "${V22_TASK:?Use scripts/lidar_v22a/shadow.py to select a diagnostic group}"
: "${BAMOS_OUTPUT:?Use scripts/lidar_v22a/shadow.py to set the output directory}"
"$VLFM_PYTHON" - "$root" "$BAMOS_OUTPUT" <<'PYGUARD'
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.relative_to(root)
if (out/'console.log').exists() or (out/'episodes.jsonl').exists():
    raise SystemExit('Existing run directory; choose a new BAMOS_OUTPUT')
PYGUARD
mkdir -p "$BAMOS_OUTPUT"
export ZSOS_LOG_DIR="$BAMOS_OUTPUT/legacy"
"$VLFM_PYTHON" -u scripts/lidar_v22a/shadow.py \
  habitat.seed="$BAMOS_SEED" habitat_baselines.num_environments=1 \
  habitat.dataset.data_path="$root/results/fixtures/hm3d_three.json.gz" \
  habitat.environment.iterator_options.shuffle=False \
  habitat_baselines.test_episode_count=3 \
  habitat_baselines.eval.video_option='[]' \
  habitat_baselines.tensorboard_dir="$BAMOS_OUTPUT/tb" \
  habitat_baselines.video_dir="$BAMOS_OUTPUT/video" \
  habitat_baselines.checkpoint_folder="$BAMOS_OUTPUT/checkpoints" \
  habitat_baselines.log_file="$BAMOS_OUTPUT/habitat.log" \
  hydra.run.dir="$BAMOS_OUTPUT/hydra" "$@" 2>&1 | tee "$BAMOS_OUTPUT/console.log"

test -f "$BAMOS_OUTPUT/COMPLETED.json" || { echo "Evaluation did not complete; inspect console.log" >&2; exit 1; }

}
main "$@"; exit $?
