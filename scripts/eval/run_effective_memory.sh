#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
group=effective_memory_2026-12-28
py=/home/carl/miniforge3/envs/vlfm/bin/python
exec 9>runtime/lockfiles/effective_memory.lock
flock -n 9
run_method() {
  local variant=$1 seed=$2 folder=$3
  local out="$PWD/results/active/$group/$folder"
  if [[ ! -e "$out/COMPLETED.json" ]]; then
    if [[ -s "$out/episodes_summary.jsonl" ]]; then echo "Incomplete, preserving $out"; return 1; fi
    mkdir -p "$out"
    export LOCAL_SELECTION_SEED=$seed
    "$py" - "$out" "$variant" <<'PY'
from vlfm.nbv.search_verify_nbv import SearchVerifyConfig
from pathlib import Path
import os,sys,hashlib,json,dataclasses,subprocess
cfg=SearchVerifyConfig.from_variant(sys.argv[2])
assert (cfg.lambda_cost,cfg.alpha_0,cfg.alpha_1,cfg.local_max_actions)==(.025,1.,0.,6)
assert not (cfg.use_verify or cfg.use_trajectory_gain or cfg.use_counterfactual_decision or cfg.fresh_semantic_mode)
info=dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['results/fixtures/hm3d_24.json.gz','scripts/eval/run_nbv_eval.py','vlfm/nbv/search_verify_nbv.py','vlfm/nbv/local_selection.py']},
   primary='MT-17 MT-AUC',secondary='Additional discovery AUC',seed=100,budget=500,episodes=24,
   gpu=os.environ['CUDA_VISIBLE_DEVICES'],selection_seed=int(os.environ['LOCAL_SELECTION_SEED']),config=dataclasses.asdict(cfg))
print(info,flush=True)
(Path(sys.argv[1])/'manifest.json').write_text(json.dumps(info,indent=2,default=str))
PY
    "$py" -u scripts/eval/run_nbv_eval.py --nbv-output "$out" --exploration-mode marginal_search \
      --sv-variant "$variant" --global-nav pointnav --multitarget-no-stop habitat.seed=100 \
      habitat_baselines.num_environments=1 habitat.dataset.data_path="$PWD/results/fixtures/hm3d_24.json.gz" \
      habitat.environment.iterator_options.shuffle=False habitat_baselines.test_episode_count=24 \
      'habitat_baselines.eval.video_option=[]' habitat_baselines.tensorboard_dir="$out/tb" \
      habitat_baselines.video_dir="$out/video" habitat_baselines.checkpoint_folder="$out/checkpoints" \
      habitat_baselines.log_file="$out/habitat.log" hydra.run.dir="$out/hydra"
  fi
  "$py" - "$out" <<'PY'
from scripts.eval.post_eval_method import run_post_eval,verify_diagnostic_video_convention
from pathlib import Path
import sys,json
out=Path(sys.argv[1])
assert len((out/'episodes_summary.jsonl').read_text().splitlines())==24
if not (out/'summary.json').exists() or len(list((out/'videos').glob('*.mp4')))<2:
    run_post_eval(out,render_videos=True)
videos=list((out/'videos').glob('*.mp4'))
assert len(videos)==2 and all(verify_diagnostic_video_convention(p)[0] for p in videos)
print('Verified',videos)
PY
  if [[ -f scripts/audit/effective_memory_results.py ]]; then "$py" scripts/audit/effective_memory_results.py || echo 'Analysis needs retry'; fi
}
run_method random_reobs 100 random_reobs
run_method geometry_only_reobs 100 geometry_only_reobs
