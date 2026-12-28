#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
group="$PWD/results/active/effective_memory_2026-12-28"
py=/home/carl/miniforge3/envs/vlfm/bin/python
exec 9>runtime/lockfiles/effective_memory.lock
flock 9
for method in random_reobs geometry_only_reobs; do
    test -s "$group/$method/episodes.csv" || { echo "Blocked by incomplete $method"; exit 1; }
done
"$py" scripts/audit/effective_memory_results.py
for method in region_shadow geometry_peek semantic_peek shuffled_semantic_peek semantic_without_peek; do
    out="$group/$method"
    if [[ ! -e "$out/COMPLETED.json" ]]; then
        if [[ -s "$out/episodes_summary.jsonl" ]]; then echo "Incomplete, preserving $out"; exit 1; fi
        "$py" scripts/audit/pilot_results.py "$method"
        "$py" -u scripts/eval/run_nbv_eval.py --nbv-output "$out" --exploration-mode marginal_search \
          --sv-variant expected_area_uniform --entrance-inspection "$method" --global-nav pointnav --multitarget-no-stop habitat.seed=100 \
          habitat_baselines.num_environments=1 habitat.dataset.data_path="$PWD/runtime/cache/effective_memory/six_scenes.json.gz" \
          habitat.environment.iterator_options.shuffle=False habitat_baselines.test_episode_count=6 \
          'habitat_baselines.eval.video_option=[]' habitat_baselines.tensorboard_dir="$out/tb" \
          habitat_baselines.video_dir="$out/video" habitat_baselines.checkpoint_folder="$out/checkpoints" \
          habitat_baselines.log_file="$out/habitat.log" hydra.run.dir="$out/hydra"
    fi
    "$py" - "$out" <<'PY'
from scripts.eval.post_eval_method import run_post_eval,verify_diagnostic_video_convention
from pathlib import Path
import sys
out=Path(sys.argv[1])
assert len((out/'episodes_summary.jsonl').read_text().splitlines())==6
if not (out/'summary.json').exists() or len(list((out/'videos').glob('*.mp4')))<2:
    run_post_eval(out,render_videos=True)
videos=list((out/'videos').glob('*.mp4'))
assert len(videos)==2 and all(verify_diagnostic_video_convention(p)[0] for p in videos)
PY
    "$py" scripts/audit/pilot_results.py
done
