# VLFM · Continuous Multi-Target Search

An RGB-D research framework for finding **as many distinct instances of a target category as possible** within a fixed action budget. The robot knows the category but does not know how many instances exist. Finding one chair, for example, leaves the search active for other chairs.

Built on [VLFM](https://github.com/bdaiinstitute/vlfm) and evaluated in Habitat on HM3D.

[Method](#method) · [Results](#development-benchmark) · [Run evaluation](#run-evaluation) · [Offline audits](#offline-audits) · [Method history](docs/UPDATE.md)

## Method

A depth camera can reveal the layout of a room from its doorway while providing poor views of individual objects. **Uniform Residual Re-observation** tracks how well each location has been observed and estimates how much a new viewpoint could improve that observation.

1. **Map geometry.** RGB-D observations update the obstacle and explored-area maps. Geometric frontiers supply global exploration candidates.
2. **Remember observation quality.** For each visible cell, retain the best Gaussian observation quality recorded so far. This is a geometric proxy for useful observation, not a calibrated detection probability.
3. **Estimate marginal gain.** Raycast from candidate viewpoints. ExpectedArea weights improvements by visibility and cell area, including discounted contributions beyond known boundaries. Predictions never update the historical memory.
4. **Choose an action.** PointNav follows a stable global frontier anchor. A safe local maneuver can interrupt navigation for up to six actions when its remaining gain justifies the cost. The planner rechecks the saved goal before resuming.
5. **Register instances.** Target detections and MobileSAM masks produce RGB-D point clouds. The online baseline associates accepted clouds sequentially and continues searching after registration.

For cell $q$ and candidate viewpoint $v$, the memory and predicted improvement are

$$
M_t(q)=\max_{\tau\le t}Q(q\mid v_\tau),\qquad
\Delta Q_t(q,v)=\max(0,\widehat Q(q\mid v)-M_t(q)).
$$

The reference preset uses uniform semantic weights ($\alpha_0=1$, $\alpha_1=0$), a global distance coefficient of 0.025, and no active instance verification. **Uniform** refers to semantic weighting. Viewpoints still differ in visibility, expected improvement and travel cost.

### Source map

| Component | Implementation |
|---|---|
| Geometry and frontier generation | [Obstacle map](vlfm/mapping/obstacle_map.py) |
| Historical observation quality | [Spatial belief](vlfm/nbv/refbelief_lite.py) |
| Visibility and spatial gain | [Trajectory search](vlfm/nbv/trajectory_search.py) |
| Global goals and local maneuvers | [NBV planner](vlfm/nbv/search_verify_nbv.py) · [Local selection](vlfm/nbv/local_selection.py) |
| Detection and RGB-D projection | [ObjectNav policy](vlfm/policy/base_objectnav_policy.py) · [Object point clouds](vlfm/mapping/object_point_cloud_map.py) |
| Online registration and legacy evaluation | [Multi-target search](vlfm/nbv/multitarget.py) |

Other exploration modes include `vlfm`, `geo_nbv`, `spatialnav_style` and `search_verify_full`. The reference run below uses `marginal_search` with an explicit preset.

## Development benchmark

The [frozen episode fixture](results/fixtures/hm3d_24.json.gz) covers six scenes, 24 episodes and 94 target instances. Each episode uses seed 100 and a budget of 500 environment actions. The primary **MT-17** subset contains the 17 episodes with at least two targets, totaling 88 instances. **Valid-23** adds six single-target episodes. **All-24** also includes one target-free episode for false-positive accounting.

MT-AUC averages the fraction of targets discovered over the 500 actions, then averages episodes equally. A discovery first recorded at zero-based step $d$ contributes $(500-d)/(500N)$ in an episode with $N>0$ targets. Recall at a budget is also episode-averaged. Pooled recall divides total true positives by total ground-truth instances.

### Navigation comparison · Legacy evaluation

| Search method | MT-AUC | First discovery | Additional discoveries |
|---|---:|---:|---:|
| Uniform without local re-observation | 0.4029 | 0.2055 | 0.1975 |
| Uniform Residual Re-observation | **0.4675** | **0.2217** | **0.2459** |

The residual baseline reached 57.00% macro recall at 250 actions and 73.74% at 500. Pooled recall was 53/88 (60.23%). First and additional contributions are rounded independently.

### Instance association · Frozen Uniform Residual trajectory

The same 12,000 recorded frames were rescored offline. Legacy evaluation uses final one-to-one Hungarian matching within 1 m of a GT bounding box. **Strict-ID** binds a track to its first directly supported identity and credits it only once the localization requirement is satisfied. Unsupported tracks count as operational false positives under this convention. Their true identities may remain unknown.

| Association | Evaluation | MT-AUC | TP / 88 | FP | Precision |
|---|---|---:|---:|---:|---:|
| Original sequential | Legacy | 0.4675 | 53 | 22 | 70.67% |
| Original sequential | Strict-ID | 0.4765 | 48 | 27 | 64.00% |
| Frame-wise one-to-one | Legacy | 0.4962 | 59 | 25 | 70.24% |
| Frame-wise one-to-one | Strict-ID | 0.5011 | 54 | 30 | 64.29% |

Of 88 targets, 56 had direct detection evidence before association. Frame-wise assignment retained 54 of those identities, compared with 48 under sequential registration. All six recoveries were chairs. Four episodes improved and 13 tied. The paired Strict-ID MT-AUC difference was +0.0246 (95% episode bootstrap interval +0.0039 to +0.0497).

**Scope.** Frame-wise assignment is an offline experiment. The online policy still uses sequential registration. The navigation comparison above has no matched Strict-ID re-evaluation of the no-re-observation baseline. These development results do not establish transfer to other scenes or sensors.

## Run evaluation

Run commands from the repository root in a provisioned VLFM environment. The examples assume Bash, Habitat-Lab and Habitat-Sim, CUDA, Open3D, the project dependencies and locally provisioned HM3D assets, model weights and PointNav checkpoint. Dataset and weight directories may be local symlinks. The fixture contains episode definitions only.

### Check local dependencies

```bash
conda activate vlfm
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import habitat, habitat_sim, open3d, torch, vlfm'
test -r results/fixtures/hm3d_24.json.gz
ls -d data/scene_datasets/hm3d weights/{vlfm,mobile_sam,yolov7,grounding_dino}
```

Reuse existing model services on shared machines. The default ports are GroundingDINO 12181, BLIP-2 ITM 12182, MobileSAM 12183 and YOLOv7 12184. Check availability before launching any services.

```bash
python - <<'PY'
import socket
for port in range(12181, 12185):
    with socket.socket() as client:
        client.settimeout(1)
        print(port, "listening" if client.connect_ex(("127.0.0.1", port)) == 0 else "unavailable")
PY
```

A listening port confirms connectivity only. For a new installation, review the [service launcher](scripts/servers/launch_vlm_servers.sh) and its working directory, weight paths and GPU settings before use.

### Run the 24-episode reference preset

This command starts a **real closed-loop evaluation**. Choose an available GPU using your environment's CUDA settings. The command creates a fresh run directory and refuses to reuse an existing one.

```bash
(
  set -euo pipefail
  group="$PWD/results/active/uniform_search_$(date +%F)"
  out="$group/expected_area_reobs_uniform"
  mkdir -p "$group" runtime/logs
  mkdir "$out"
  python -u scripts/eval/run_nbv_eval.py \
    --nbv-output "$out" \
    --exploration-mode marginal_search \
    --sv-variant expected_area_uniform \
    --global-nav pointnav --multitarget-no-stop \
    habitat.seed=100 habitat_baselines.num_environments=1 \
    habitat.dataset.data_path="$PWD/results/fixtures/hm3d_24.json.gz" \
    habitat.environment.iterator_options.shuffle=False \
    habitat_baselines.test_episode_count=24 \
    'habitat_baselines.eval.video_option=[]' \
    habitat_baselines.tensorboard_dir="$out/tb" \
    habitat_baselines.video_dir="$out/video" \
    habitat_baselines.checkpoint_folder="$out/checkpoints" \
    habitat_baselines.log_file="$PWD/runtime/logs/uniform_search_$(date +%F).log" \
    hydra.run.dir="$out/hydra"
)
```

Online video recording is disabled. After evaluation, [post-processing](scripts/eval/post_eval_method.py) computes independent GT metrics and renders the method's own worst and best valid episodes using the 1728 × 576 three-panel layout. Use `--no-videos` to retain offline scoring without rendering, or `--no-post-eval` to skip both.

### Find the results

Runs follow `results/active/<experiment>_<YYYY-MM-DD>/<method>/`. Open `summary.json` for aggregates, `episodes.csv` for paired tasks, `recall_curves.csv` for discovery timing and `videos/` for verified replays. Runtime logs belong in `runtime/logs/`.

To resume post-processing for an existing completed run, set `RUN_DIR` to its method directory and run the following command.

```bash
python scripts/eval/post_eval_method.py --run-dir "${RUN_DIR:?Set RUN_DIR to the completed method directory}"
```

## Offline audits

These tools use local research artifacts that may be absent from a fresh checkout. They do not execute navigation actions.

| Research question | Audit |
|---|---|
| Which observations could improve before leaving a region? | [Pre-exit opportunities](scripts/audit/pre_exit_audit.py) |
| Where do detections disappear between segmentation and matching? | [Perceptual funnel](scripts/audit/perceptual_merge_funnel.py) |
| Which detected targets survive association with the correct identity? | [Identity association](scripts/audit/identity_association.py) |

The identity audit reads the original Uniform Residual traces, per-frame RGB-D cache, GT annotations and previous funnel summary. Its `--restore` option rebuilds derived evidence with MobileSAM and fixed-pose semantic rendering. It requires the local model service and Habitat assets. The audit refuses to overwrite an existing summary.

On the research server, the completed audit is under `results/active/effective_memory_2026-12-28/identity_association_audit/`. Use `manifest.json` for provenance, `summary.json` for split metrics and paired intervals, `episodes.csv` for per-run results, `instance_attribution.csv` for observations and `association_failures.csv` for track histories.

## Tests and project conventions

```bash
python -m pytest -q -p no:cacheprovider tests/test_identity_association.py \
  tests/test_perceptual_merge_funnel.py tests/test_search_verify_regression.py \
  tests/test_repo_layout.py
```

See [workspace rules](AGENTS.md) for repository layout and experiment conventions, and [method history](docs/UPDATE.md) for research changes.

## License

Based on [VLFM](https://github.com/bdaiinstitute/vlfm) by the Boston Dynamics AI Institute. See the [MIT license](LICENSE) for attribution and terms.
