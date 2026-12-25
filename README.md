# `vlfm_ours` — RGB Multi-Target Continuous Exploration & Verification

An RGB-D **Multi-Target Continuous Exploration & Verification** framework built on **VLFM (Vision-Language Frontier Maps)**. The system optimizes faster discovery of an unknown number of target instances (`MT-AUC`) with lower false positives (`FP/ep`) under imperfect perception.

---

## Algorithm Logic

```text
RGB-D Observation (t)
  ├──► ObstacleMap (2D BEV occupied/explored) ──► SafeGrid (4-connected) + Frontiers
  ├──► SpatialBeliefMap: Q_t^best(q) = max_{i<=t} Q_i(q)   [strictly observation-updated; never zeroed]
  ├──► ValueMap (BLIP-2 ITM): V_sem(q)                     [optional semantic prior with floor alpha_0]
  └──► Detector + MobileSAM ──► VerificationManager M_t    [SUSPECTED / CONFIRMED / REJECTED]
                                        │
          ┌─────────────────────────────┴──────────────────────────────┐
          ▼                                                            ▼
  Reachable Viewpoint Pool V_t                               Unified Goal Lifecycle
  • frontier_probes (1.0–2.2 m safe annulus)                 • Stable frontier anchor_xy (never receding probe)
  • local re-obs / verify (<=6 discrete actions, <=3.0 m)    • Single-source hysteresis (delta_switch, match=0.85 m)
  • remote_verify (>3.0 m, >=0.55 m clearance)               • Stash & resume global goal across local maneuvers
          │                                                  • Stall-safe fallback + bounded escape scan
          ▼                                                            │
  Decoupled Objective:  J(v) = G_s(v) + lambda_v * G_v(v) - lambda_c * C(v)
          │
          ├──► Bounded local maneuver (<=6 steps): astar_lookahead + 20-deg hysteresis align_heading
          │    (immediate abort on hypothesis resolution or MOVE_FORWARD collision <0.05 m)
          └──► Global transit: PointNav (default) with one-shot RNN reset on stashed-goal resume
```

### Core Components
- **Decoupled Maps & Instance Memory**: `ObstacleMap` provides 2D geometry; `SpatialBeliefMap` tracks historical best single-view observation quality $Q_t^{\text{best}}(q) \in [0, 1]$ (never spatially zeroed around discovered targets so closely spaced instances are preserved); `ValueMap` provides semantic relevance $V_{\text{sem}}(q)$ with geometric floor $\alpha_0$; `VerificationManager` maintains instance-level hypotheses $\mathcal{M}_t$ (`SUSPECTED` / `CONFIRMED` / `REJECTED`).
- **Scalar Marginal Search Gain ($G_s$)**: Evaluates 2D ray-cast marginal quality gain $[\hat{Q}(q \mid v) - Q_t^{\text{best}}(q)]_+$ weighted by $\kappa_w(q) (\alpha_0 + \alpha_1 V_{\text{sem}}(q))$ minus exact 2D A* path length cost $\lambda_c C(v)$.
- **Continuous Parallax Verification ($G_v$ & $E_h^\pm$)**: Replaces hard discrete sectors with a continuous viewpoint correlation kernel $\rho(v_{\text{new}}, \mathcal{V}_h)$ combining camera translation baseline and target-centered azimuth Gaussian $K(\phi_v, \phi_i) = \exp(-d_{\text{ang}}(\phi_v, \phi_i)^2 / (2\sigma_\phi^2))$ ($\sigma_\phi = 30^\circ$). Novelty discounting $D_i(h) = 1 - \max_j \rho(v_i, v_j)$ is applied to **both** positive confirmation and negative exclusion evidence $E_h^- = \sum Q_i(h) D_i(h)\mathbb{I}[z_i = \text{NO\_DET}]$, preventing stationary frames from confirming or rejecting hypotheses.
- **Unified Goal Lifecycle & Local Execution**: Anchors global navigation on stable frontier identity (`goal_match_radius_m = 0.85 m`, `frontier_arrival_tol_m = 0.65 m`), stashes and resumes the active frontier across `<= 6`-step local maneuvers (`astar_lookahead` + `20°`-hysteresis `align_heading`), aborts local queues immediately on confirmation or collision (`< 0.05 m`), and excludes suppressed frontiers in stall fallback.

### Public Exploration Modes

| Mode (`ExplorationMode`) | Planner Class | Semantics ($V_{\text{sem}}$) | Space Gain | Local Re-obs (`<=6` st) | Verification (`VerificationManager`) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `vlfm` | Original VLFM (`None`) | BLIP-2 ValueMap | Frontier value | No | No |
| `geo_nbv` | `RefBeliefLitePlanner` | No | $U_{\text{sp}}$ raycast | No | No |
| `spatialnav_style` | `SearchVerifyNBVPlanner` | No | Diminishing-return $R_t(q)$ | Yes | No |
| `marginal_search` (`D1`) | `SearchVerifyNBVPlanner` | Yes ($\alpha_0 + \alpha_1 V_{\text{sem}}$) | Scalar $[\hat{Q} - Q_t^{\text{best}}]_+$ | Yes | No |
| `search_verify_full` (`D2`) | `SearchVerifyNBVPlanner` | Yes ($\alpha_0 + \alpha_1 V_{\text{sem}}$) | Scalar $[\hat{Q} - Q_t^{\text{best}}]_+$ | Yes | Yes (continuous parallax + local/remote) |

---

## Interfaces & Output Format

- **Public Python API (`vlfm.nbv`)**:
  - `ExplorationMode`, `PUBLIC_EXPLORATION_MODES`, `create_exploration_planner`
  - `GoalLifecycleConfig`, `SearchVerifyConfig`, `SearchVerifyNBVPlanner`, `VerificationManager`
  - `RefBeliefLiteConfig`, `RefBeliefLitePlanner`, `SensorFOVParams`, `MultiTargetSearchWrapper`
- **Unified Evaluation CLI (`scripts/eval/run_nbv_eval.py`)**:
  - `--nbv-output <DIR>` — target output directory (e.g., `results/active/<exp_name>`)
  - `--exploration-mode {vlfm,geo_nbv,spatialnav_style,marginal_search,search_verify_full}`
  - `--global-nav {pointnav,astar_lookahead}` (default: `pointnav`)
  - `--multitarget-no-stop` — enable 500-step continuous multi-target protocol
  - `--save-debug` — optional raw per-step debug traces (default: `False`)
  - `--no-post-eval` — opt out of automatic per-method offline GT evaluation & Best/Worst MP4 generation (enabled by default)
  - `--no-videos` — opt out of automatic Best/Worst MP4 rendering while keeping offline GT evaluation
- **Incremental Evaluation & Visualization Standard**:
  Every closed-loop method run automatically triggers `scripts/eval/post_eval_method.py` upon completion: independent offline GT evaluation (`summary.json`, `episodes.csv`, `recall_curves.csv`), immediate metric reporting, automatic within-method Best/Worst **compact 3-panel + HUD + legend diagnostic MP4** generation (`scripts/eval/diagnostic_video_renderer.py`, convention `compact-3panel-hud-legend-v2`, 1728x576: Left=RGB+GT/detections, Center=white-background causal BEV exploration/navigation map, Right=dense causal spatial-memory/marginal-gain heatmap with fixed `[0, 1]` colorbar, Bottom=two-row decision/gain/stats HUD plus mandatory fully-visible symbol legend), integrity verification, and absolute MP4 path reporting. Standalone recovery/re-rendering:
  ```bash
  PYTHONPATH="$PWD" /home/carl/miniforge3/envs/vlfm/bin/python scripts/eval/post_eval_method.py --run-dir <METHOD_RUN_DIR>
  ```

---

## Deployment & Usage

### 1. Launch VLM & Detector Model Servers (Ports `12181–12184`)
```bash
bash scripts/servers/launch_vlm_servers.sh
```
Default ports: GroundingDINO (`12181`), BLIP-2 ITM (`12182`), MobileSAM (`12183`), YOLOv7 (`12184`).

### 2. Run Active Tests (Unit, Regression & Layout Guard)
```bash
PYTHONPATH="$PWD:$PWD/tests" /home/carl/miniforge3/envs/vlfm/bin/python -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH="$PWD" /home/carl/miniforge3/envs/vlfm/bin/python tests/test_search_verify_regression.py
```

### 3. Run Paired Multi-Target Evaluation
```bash
PYTHONPATH="$PWD" /home/carl/miniforge3/envs/vlfm/bin/python scripts/eval/run_nbv_eval.py \
  --nbv-output results/active/rgb_multitarget_d1 \
  --exploration-mode marginal_search \
  --global-nav pointnav \
  --multitarget-no-stop \
  habitat.seed=100 \
  habitat_baselines.num_environments=1 \
  habitat.dataset.data_path="$PWD/results/fixtures/hm3d_24.json.gz" \
  habitat.environment.iterator_options.shuffle=False \
  habitat_baselines.test_episode_count=24 \
  habitat_baselines.eval.video_option=[]
```

### 4. Run Single-Source Offline GT Evaluation & Read-Only Audit
```bash
PYTHONPATH="$PWD" python3 scripts/eval/eval_multitarget_unified.py \
  --gt-reference results/active/rgb_multitarget/summary.json \
  --arms D1=results/active/rgb_multitarget_d1 \
  --out-json results/active/rgb_multitarget_d1/summary.json

PYTHONPATH="$PWD" /home/carl/miniforge3/envs/vlfm/bin/python scripts/audit/audit_detour_and_collisions.py
```

---

## Changelog & License

- **Changelog**: See [docs/UPDATE.md](docs/UPDATE.md) and [docs/historical_baselines.md](docs/historical_baselines.md).
- **License**: Built on upstream [VLFM](https://github.com/bdaiinstitute/vlfm) and distributed under the **MIT License** (`Copyright (c) 2023-2024 Boston Dynamics AI Institute LLC`). See [LICENSE](LICENSE) for full details.
