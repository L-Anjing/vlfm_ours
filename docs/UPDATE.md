# Research & Engineering Changelog

- **2026-12-10 – 2026-12-19 | VLFM Baseline Reproduction, BAMOS Probabilistic Map & Evidence Persistence**
  Reproduced the Original VLFM ObjectNav baseline on HM3D and implemented BAMOS-inspired Bayesian search evidence and target evidence persistence (`vlfm/bamos/`, `vlfm/search_v2/`). Paired evaluations showed that Bayesian evidence updates rarely altered online frontier selection or improved ObjectNav SR/SPL.

- **2026-12-20 – 2026-12-21 | Navigation Backend Ablation (`N1c`, `N2`, `N3-B`) & LiDAR Geometric Lookahead**
  Implemented and benchmarked alternative local navigation backends including `N1c` (2D A* + Lookahead in `vlfm/navigation/astar_lookahead.py`), `N2` (SCAN-Planner), `N3-B`, and LiDAR-enhanced exploration. Controlled runs confirmed that replacing PointNav reduced collisions but did not reliably outperform PointNav on ObjectNav SR/SPL.

- **2026-12-22 | VLFM V0-Diagnostic & Pivot to RefBelief-Lite / Multi-Target NBV**
  Completed a 108-episode GT-observability and counterfactual re-observation diagnostic (`results/vlfm_diagnostic/`), exposing a `98.07%` frontier-vs-evidence spatial mismatch and `0.098%` persistence lock-in that explained BAMOS's negligible online effect. Pivoted to viewpoint-level 2D raycast NBV (`vlfm/nbv/refbelief_lite.py`) with `frontier_probes`, decoupled `SensorFOVParams`, and bounded `<=6`-step `align_heading` local re-observation.

- **2026-12-23 | Stage-1 Multi-Target Continuous Exploration (No-STOP) 11-Arm Ablation**
  Established the shared 500-step Multi-Target No-STOP protocol (`MT-AUC`, 1-to-1 Hungarian GT matching) across 24 frozen HM3D dev episodes and evaluated 11 arms (`M-G0`–`M-G5m`, `M-SN`, `M-D1`, `M-D2`). Demonstrated strong gains from scalar marginal-gain search (`M-D1`) and decoupled verification (`M-D2` on `Ep 19`), while identifying `Ep 12` verify collision lockup and `~41%` post-reobs global switching.

- **2026-12-24 | Deep Logic Audit, 6 Core Bug Fixes, Workspace Purification & Clean Baseline Freeze**
  Completed a read-only forensic depth-replay audit and fixed 6 verified state-machine and telemetry bugs across Subsystems A–C (unified goal lifecycle & stash-resume, stall escape, collision/resolution queue abort, continuous parallax `VerificationManager`, and single-source offline evaluator). Purified the workspace (`scripts/eval/`, `scripts/audit/`, `legacy/`), added 9 permanent regression tests (`28/28` passing), and froze clean Stage-1 baselines (`D1-Clean`, `D2-Clean`).

- **2026-12-24 | Strict Repository Restructuring & Permanent Anti-Clutter Guardrails**
  Consolidated `test/` into `tests/`, reorganized `scripts/{servers,eval,audit}/`, moved historical results to `results/archive/`, renamed `code/` to `thermal_sim/`, purged `runtime/` and `tb/` clutter, and archived superseded modules/docs/backups under `legacy/`. Installed `AGENTS.md` (`CLAUDE.md` symlink), tightened `.gitignore`, and added automated `tests/test_repo_layout.py` enforcement.

- **2026-12-24 | Minimal RGB-Only Detect & Explore Finalization**
  Decoupled and removed legacy `bamos`/`search_v2` hooks and intermediate mode files from `vlfm/`, unified the 5 public RGB modes in `vlfm.nbv.modes.ExplorationMode`, and standardized the lean output contract (`--save-debug` default `False`). Purged `~4.3 GB` of historical archives (`results/archive/`, `legacy/`, `runtime/cache/`), consolidated lean results + 9 representative MP4s into `results/active/rgb_multitarget/`, and rewrote `README.md` with algorithm logic and clean APIs.

- **2026-12-24 | `boundary_gain_no_reobs`（`rgb_multitarget_clean/d0_global_only`）**
  改动：仅保留全局边界边际增益、关闭局部重观测，建立清洁基线并用于离线假阴性归因。
  结果：MT-17 AUC 0.3914 / R@250 0.4769 / R@500 0.6580，TP 48/88，Precision 0.7500，碰撞/100fwd 2.15；All-24 AUC 0.4056。

- **2026-12-25 | `boundary_gain_reobs`（`rgb_multitarget_clean/d1_clean`）**
  改动：在边界边际增益上启用局部重观测（`marginal_search`），检验重观测对多目标搜索的影响。
  结果：MT-17 AUC 0.3833 / R@250 0.4316 / R@500 0.6311，TP 47/88，Precision 0.7015，碰撞/100fwd 3.77，reobs 动作占比 12.28%；All-24 AUC 0.3584。

- **2026-12-25 | `boundary_verify_raw_vis`（`rgb_multitarget_clean/d2_clean`）**
  改动：启用完整边界核验（原始可见性，`search_verify_full`），检查核验动作对搜索指标的影响。
  结果：MT-17 AUC 0.1862 / R@250 0.2303 / R@500 0.3724，TP 30/88，Precision 0.7500，碰撞/100fwd 2.55，verify 动作占比 4.05%，TrueVerRec 30；All-24 AUC 0.2399。

- **2026-12-25 | `phase0_offline_attribution`（`rgb_multitarget_clean/failure_attribution.csv`）**
  改动：新增离线评测与假阴性归因，统一多目标指标并区分未探索、低质量、检测漏检与错误合并。
  结果：`boundary_gain_no_reobs` 在 All-24 的漏检归因为未探索 10 / 低质量 1 / 检测漏检 7 / 错误合并 24；密集目标（≤1m）召回 0.4074。

- **2026-12-25 | `compact_3panel_hud_legend_v2`（`scripts/eval/diagnostic_video_renderer.py`）**
  改动：统一诊断视频为紧凑三面板 + 双行 HUD + 17 项符号图例（1728×576），并接入增量 post-eval 自动校验与重生成。
  结果：已有 Best/Worst 视频按新规范重生成，帧尺寸、图例与指标一致性校验通过；后续方法 MP4 默认沿用该规范。

- **2026-12-26 | `boundary_verify_target_vis`（`rgb_multitarget_phase12/d2_visfix`）**
  改动：将 BoundaryVerify 的核验可见性改为目标感知可见性，检验核验触发口径变化的影响。
  结果：MT-17 AUC 0.2896 / R@250 0.3054 / R@500 0.5128，TP 37/88，Precision 0.7255，碰撞/100fwd 2.94，verify 动作占比 5.19%，TrueVerRec 39；All-24 AUC 0.3398。

- **2026-12-26 | `expected_area_no_reobs`（`rgb_multitarget_phase12/e0_off`）**
  改动：切换为 expected-area 空间增益并关闭局部重观测，隔离空间期望面积项的单独作用。
  结果：MT-17 AUC 0.3655 / R@250 0.4063 / R@500 0.5403，TP 44/88，Precision 0.6984，碰撞/100fwd 2.50；All-24 AUC 0.4048。

- **2026-12-26 | `expected_area_reobs`（`rgb_multitarget_phase12/e0_on`）**
  改动：expected-area 空间增益叠加局部重观测（默认语义权重），作为后续动作代价与轨迹增益消融的基础配置。
  结果：MT-17 AUC 0.4201 / R@250 0.4212 / R@500 0.7078，TP 48/88，Precision 0.6957，碰撞/100fwd 3.69，reobs 动作占比 10.83%；All-24 AUC 0.4042。

- **2026-12-26 | `expected_area_action_cost`（`rgb_multitarget_phase12/e1`）**
  改动：在 expected-area + 重观测基础配置上加入离散动作代价，检验路径与转向成本对候选排序的影响。
  结果：MT-17 AUC 0.3859 / R@250 0.4685 / R@500 0.5891，TP 44/88，Precision 0.7857，碰撞/100fwd 3.58；All-24 AUC 0.4209。

- **2026-12-26 | `expected_area_traj_gain`（`rgb_multitarget_phase12/e2`）**
  改动：在动作代价基础上加入轨迹增益评估（`use_trajectory_gain`），比较执行轨迹后的期望收益。
  结果：MT-17 AUC 0.4027 / R@250 0.4220 / R@500 0.6666，TP 49/88，Precision 0.6712，碰撞/100fwd 5.28，reobs 动作占比 21.07%；All-24 AUC 0.4171。

- **2026-12-26 | `counterfactual_spatial_search`（`rgb_multitarget_phase12/e3`）**
  改动：在轨迹增益基础上启用 progress-aligned counterfactual 局部/全局候选比较，基于重汇合轨迹评估净收益。
  结果：MT-17 AUC 0.3698 / R@250 0.3907 / R@500 0.6308，TP 47/88，Precision 0.6620，碰撞/100fwd 5.20，reobs 动作占比 21.36%，CF 接受率 98.8%；All-24 AUC 0.4405。

- **2026-12-26 | `cf_search_passive_memory`（`rgb_multitarget_phase12/f1`）**
  改动：在 counterfactual 搜索上启用目标感知可见性与被动多视角实例记忆（`passive_instance_memory`），检验被动记忆的影响。
  结果：MT-17 AUC 0.2401 / R@250 0.2244 / R@500 0.4880，TP 35/88，Precision 0.7143，碰撞/100fwd 5.20，TrueVerRec 40；All-24 AUC 0.3128。

- **2026-12-26 | `cf_search_preemptive_verify`（`rgb_multitarget_phase12/f2`）**
  改动：在 counterfactual 搜索上启用抢占式核验（`search_verify_full` + quality marginal 核验增益），检验核验抢占的影响。
  结果：MT-17 AUC 0.2963 / R@250 0.3064 / R@500 0.5721，TP 39/88，Precision 0.7222，碰撞/100fwd 3.36，verify 动作占比 3.35%，TrueVerRec 41；All-24 AUC 0.3246。

- **2026-12-26 | `joint_cf_search_verify`（`rgb_multitarget_phase12/f3`）**
  改动：将核验候选与 counterfactual 搜索候选统一联合排序（`unified_counterfactual_verify`），检验联合决策的影响。
  结果：MT-17 AUC 0.3158 / R@250 0.3078 / R@500 0.5956，TP 41/88，Precision 0.7455，碰撞/100fwd 2.75，verify 动作占比 4.11%，TrueVerRec 44；All-24 AUC 0.3269。

- **2026-12-26 | `baseline_vlfm`**
  改动：运行原始 VLFM 策略作为多目标连续搜索外部基线（PointNav，500 步 No-STOP）。
  结果：MT-17 AUC 0.3514 / R@250 0.4167 / R@500 0.5263，TP 42/88，Precision 0.6364，碰撞/100fwd 3.94；All-24 AUC 0.3376。

- **2026-12-26 | `baseline_geo_nbv`**
  改动：运行纯几何 Geo-NBV 外部基线，提供无目标语义与无核验的几何 NBV 对照。
  结果：MT-17 AUC 0.3419 / R@250 0.3850 / R@500 0.5720，TP 40/88，Precision 0.6667，碰撞/100fwd 2.47；All-24 AUC 0.3605。

- **2026-12-26 | `baseline_spatialnav_style`**
  改动：运行 SpatialNav-Style 外部基线，提供空间搜索范式对照。
  结果：MT-17 AUC 0.3721 / R@250 0.4278 / R@500 0.6885，TP 49/88，Precision 0.6806，碰撞/100fwd 4.19；All-24 AUC 0.3692。

- **2026-12-26 | `expected_area_reobs_nosem`**
  改动：ExpectedArea + Re-obs 关闭语义先验（`alpha_0=0.50, alpha_1=0`），作为无语义权重消融对照。
  结果：MT-17 AUC 0.4210 / R@250 0.5055 / R@500 0.6544，TP 41/88，Precision 0.6406，碰撞/100fwd 1.74，reobs 动作占比 1.39%；All-24 AUC 0.3997。

- **2026-12-26 | `expected_area_reobs_uniform`**
  改动：ExpectedArea + Re-obs 采用均匀权重（`alpha_0=1.00, alpha_1=0`），作为均匀权重基线。
  结果：MT-17 AUC 0.4675 / R@250 0.5700 / R@500 0.7374，TP 53/88，Precision 0.7067，碰撞/100fwd 3.26，reobs 动作占比 10.62%；All-24 AUC 0.4628。

- **2026-12-26 | `semantic_calibration_freeze`（`config/semantic_calibration.json`）**
  改动：在固定开发集旋转视角探针上标定语义权重并冻结配置，不读取评估结果，以隔离评估集反馈。
  结果：冻结 `beta_obs=0.1467`、`unsupported_fraction=0.1800`；后续 6 组语义权重消融共用该配置。

- **2026-12-26 | `global_legacy_sem_uniform_reobs`**
  改动：仅在全局 frontier 排序接入 legacy 语义先验，局部重观测保持均匀，检验语义权重作用域。
  结果：MT-17 AUC 0.4204 / R@250 0.3859 / R@500 0.6596，TP 48/88，Precision 0.6575，碰撞/100fwd 3.16；All-24 AUC 0.3719。

- **2026-12-26 | `uniform_global_local_legacy_sem`**
  改动：全局排序保持均匀、仅在局部重观测/候选端使用 legacy 语义先验，与全局语义方案形成作用域对照。
  结果：MT-17 AUC 0.4548 / R@250 0.4935 / R@500 0.6913，TP 45/88，Precision 0.7031，碰撞/100fwd 3.01；All-24 AUC 0.4468。

- **2026-12-27 | `global_legacy_neutral_unseen_uniform_reobs`**
  改动：全局 legacy 语义下将未见区域先验改为中性（neutral unseen），重观测保持均匀。
  结果：MT-17 AUC 0.4334 / R@250 0.4398 / R@500 0.6596，TP 48/88，Precision 0.6667，碰撞/100fwd 3.48；All-24 AUC 0.4339。

- **2026-12-27 | `global_centered_relevance_uniform_reobs`**
  改动：全局语义权重改为以开发集标定均值为中心的相关性修正（centered relevance），重观测保持均匀。
  结果：MT-17 AUC 0.4112 / R@250 0.4952 / R@500 0.6719，TP 46/88，Precision 0.6571，碰撞/100fwd 5.60；All-24 AUC 0.4006。

- **2026-12-27 | `global_target_attenuation_uniform_reobs`**
  改动：对全局目标相关区域施加衰减权重（target attenuation），重观测保持均匀。
  结果：MT-17 AUC 0.4156 / R@250 0.4878 / R@500 0.6131，TP 44/88，Precision 0.7097，碰撞/100fwd 3.15；All-24 AUC 0.4245。

- **2026-12-27 | `global_obs_attenuation_uniform_reobs`**
  改动：仅按观测支持度对全局候选施加衰减（obs-only attenuation），重观测保持均匀。
  结果：MT-17 AUC 0.4095 / R@250 0.5007 / R@500 0.6447，TP 45/88，Precision 0.6618，碰撞/100fwd 3.02；All-24 AUC 0.3859。

- **2026-12-27 | `gaussian_obs_frontier`（`observability_frontiers/gaussian_obs_frontier`）**
  改动：在 Uniform Gaussian 基线上启用 observability frontiers（Gaussian 观测质量 0.5–3.0m，无额外核验/语义），检验显式观测前沿候选的影响。
  结果：MT-17 AUC 0.3512 / R@250 0.3835 / R@500 0.5752，TP 42/88，Precision 0.6364，碰撞/100fwd 6.25，obs(transit+alignment) 动作占比 56.2%；All-24 AUC 0.3630。

- **2026-12-27 | `imaging_geo_only`（`observability_frontiers/imaging_geo_only`）**
  改动：采用 imaging 观测几何质量（0.5–4.2m，饱和 2.0m）并关闭 observability frontiers，检验成像几何建模的影响。
  结果：MT-17 AUC 0.4300 / R@250 0.5449 / R@500 0.6635，TP 49/88，Precision 0.7313，碰撞/100fwd 3.35；All-24 AUC 0.4556。

- **2026-12-27 | `imaging_obs_frontier`（`observability_frontiers/imaging_obs_frontier`）**
  改动：联合 imaging 观测几何质量与 observability frontiers（Marginal Observability NBV），检验边际可观测性 NBV 的影响。
  结果：MT-17 AUC 0.4277 / R@250 0.4961 / R@500 0.7381，TP 54/88，Precision 0.6667，碰撞/100fwd 4.53，obs(transit+alignment) 动作占比 47.8%；All-24 AUC 0.4191。

- **2026-12-27 | `semantic_offline_eval`**
  在冻结 Uniform 轨迹上离线比较 BLIP-2 零样本查询、分支语义池化与未知空间外推，按 episode 配对估计决策效用。

- **2026-12-28 | `semantic_offline_eval`（已有汇总增量）**
  复用冻结决策快照，对照已知区域增益匹配与未知空间外推，按原目标单步检验滞回，并统计三类决策切片和漏检空间重叠。
  MT-17 共 2,061 个决策。Abstract Context 下区域外推相对增益匹配对照的效用差，静态为 +0.00344，单步滞回为 −0.00059。全局平均绝对增益匹配系数为 2.47117。
