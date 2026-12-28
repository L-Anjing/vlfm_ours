# 研究方法与算法更新

## 2026-12-28

### 均匀权重关闭局部补观对照 · `uniform_reobs_ablation_2026-12-28/expected_area_uniform_no_reobs`

保持与 `expected_area_reobs_uniform` 完全一致的均匀权重（`alpha_0=1.00, alpha_1=0.0, lambda_cost=0.025`），仅关闭局部重观测（`local_min_step=999999`），用于隔离局部补观的闭环因果收益并分解多目标持续搜索机会。

**结果**　MT-17 AUC 0.4029（First 0.2055 + Add 0.1975）/ R@250 0.4369 / R@500 0.7230，TP 51/88，Precision 0.6986，F1 0.6335，碰撞/100fwd 2.71，逆向折返 38.70 m。相对开启局部补观的 `expected_area_reobs_uniform`（MT-17 AUC 0.4675，TP 53/88），配对差为 +0.0646（95% CI [+0.0051, +0.1318]，10W/1T/6L），其中 74.9% 来自 `AUC_additional`（+0.0484）。Valid-23 AUC 0.4461（对比 Re-obs 0.4830）。

### 目标出现前的语义支持度分解 · `semantic_offline_eval_2026-12-28/anticipation_support_diagnosis`

沿冻结轨迹划分目标出现前的决策，分解语义置信度和未知空间穿越门控对分支效用的影响。

**结果**　MT-17（2,061 决策）中 Oracle 支持度损失主要来自 `0<C<1` 置信度衰减（Stateful +0.09566 / +0.12402），局部穿越门控主效应为 +0.00000（`unk/full_unk=82.7%`）。真实语义在 Pre-Target Visibility（158 决策）下 Stateful ΔV 为 0.00000（Direct）至 −0.34875（Explicit），放宽至 `sqrt(C)` 后 Direct Target Stateful ΔV 由 +0.00284 变为 −0.00019（相对 Gain-Matched 为 −0.00239）。

### 增益匹配与单步滞回 · `semantic_offline_eval_2026-12-27/frozen_uniform`

复用冻结决策快照，对照已知区域增益匹配与未知空间外推，按原目标单步检验滞回，并统计三类决策切片和漏检空间重叠。

**结果**　MT-17 共 2,061 个决策。Abstract Context 下区域外推相对增益匹配对照的效用差，静态为 +0.00344，单步滞回为 -0.00059。全局平均绝对增益匹配系数为 2.47117。

## 2026-12-27

### 冻结轨迹上的语义预测与空间外推 · `semantic_offline_eval_2026-12-27/frozen_uniform`

在冻结 Uniform 轨迹上离线比较 BLIP-2 零样本查询、分支语义池化与未知空间外推，按 episode 配对估计决策效用。

**结果**　24 条轨迹共 2,712 个决策，MT-17 有 2,061 个决策。纯上下文中可比较的 546 个决策，分支效用 PairAcc 为 Direct Target 48.80%、Abstract Context 54.82%。

### 成像几何与可观测性前沿 · `observability_frontiers/imaging_obs_frontier`

联合 imaging 观测几何质量与 observability frontiers（Marginal Observability NBV），检验边际可观测性 NBV 的影响。

**结果**　MT-17 AUC 0.4277 / R@250 0.4961 / R@500 0.7381，TP 54/88，Precision 0.6667，碰撞/100fwd 4.53，obs(transit+alignment) 动作占比 47.8%。All-24 AUC 0.4191。

### 成像几何观测质量 · `observability_frontiers/imaging_geo_only`

采用 imaging 观测几何质量（0.5–4.2m，饱和 2.0m）并关闭 observability frontiers，检验成像几何建模的影响。

**结果**　MT-17 AUC 0.4300 / R@250 0.5449 / R@500 0.6635，TP 49/88，Precision 0.7313，碰撞/100fwd 3.35。All-24 AUC 0.4556。

### 高斯观测质量与可观测性前沿 · `observability_frontiers/gaussian_obs_frontier`

在 Uniform Gaussian 基线上启用 observability frontiers（Gaussian 观测质量 0.5–3.0m，无额外核验/语义），检验显式观测前沿候选的影响。

**结果**　MT-17 AUC 0.3512 / R@250 0.3835 / R@500 0.5752，TP 42/88，Precision 0.6364，碰撞/100fwd 6.25，obs(transit+alignment) 动作占比 56.2%。All-24 AUC 0.3630。

### 观测支持度衰减 · `semantic_weighting_ablation_2026-12-27/global_obs_attenuation_uniform_reobs`

仅按观测支持度对全局候选施加衰减（obs-only attenuation），重观测保持均匀。

**结果**　MT-17 AUC 0.4095 / R@250 0.5007 / R@500 0.6447，TP 45/88，Precision 0.6618，碰撞/100fwd 3.02。All-24 AUC 0.3859。

### 目标相关性衰减 · `semantic_weighting_ablation_2026-12-27/global_target_attenuation_uniform_reobs`

对全局目标相关区域施加衰减权重（target attenuation），重观测保持均匀。

**结果**　MT-17 AUC 0.4156 / R@250 0.4878 / R@500 0.6131，TP 44/88，Precision 0.7097，碰撞/100fwd 3.15。All-24 AUC 0.4245。

### 中心化目标相关性 · `semantic_weighting_ablation_2026-12-27/global_centered_relevance_uniform_reobs`

全局语义权重改为以开发集标定均值为中心的相关性修正（centered relevance），重观测保持均匀。

**结果**　MT-17 AUC 0.4112 / R@250 0.4952 / R@500 0.6719，TP 46/88，Precision 0.6571，碰撞/100fwd 5.60。All-24 AUC 0.4006。

### 未观测区域的中性先验 · `semantic_weighting_ablation_2026-12-27/global_legacy_neutral_unseen_uniform_reobs`

全局 legacy 语义下将未见区域先验改为中性（neutral unseen），重观测保持均匀。

**结果**　MT-17 AUC 0.4334 / R@250 0.4398 / R@500 0.6596，TP 48/88，Precision 0.6667，碰撞/100fwd 3.48。All-24 AUC 0.4339。

## 2026-12-26

### 仅局部使用语义权重 · `semantic_weighting_ablation_2026-12-27/uniform_global_local_legacy_sem`

全局排序保持均匀、仅在局部重观测/候选端使用 legacy 语义先验，与全局语义方案形成作用域对照。

**结果**　MT-17 AUC 0.4548 / R@250 0.4935 / R@500 0.6913，TP 45/88，Precision 0.7031，碰撞/100fwd 3.01。All-24 AUC 0.4468。

### 仅全局使用语义权重 · `semantic_weighting_ablation_2026-12-27/global_legacy_sem_uniform_reobs`

仅在全局 frontier 排序接入 legacy 语义先验，局部重观测保持均匀，检验语义权重作用域。

**结果**　MT-17 AUC 0.4204 / R@250 0.3859 / R@500 0.6596，TP 48/88，Precision 0.6575，碰撞/100fwd 3.16。All-24 AUC 0.3719。

### 语义权重标定 · `semantic_calibration_freeze`

在固定开发集旋转视角探针上标定语义权重并冻结配置，不读取评估结果，以隔离评估集反馈。

**结果**　冻结 `beta_obs=0.1467`、`unsupported_fraction=0.1800`。后续 6 组语义权重消融共用该配置。

### 均匀权重基线 · `baselines_and_semantic_ablation_2026-12-26/expected_area_reobs_uniform`

ExpectedArea + Re-obs 采用均匀权重（`alpha_0=1.00, alpha_1=0`），作为均匀权重基线。

**结果**　MT-17 AUC 0.4675 / R@250 0.5700 / R@500 0.7374，TP 53/88，Precision 0.7067，碰撞/100fwd 3.26，reobs 动作占比 10.62%。All-24 AUC 0.4628。

### 关闭语义先验 · `baselines_and_semantic_ablation_2026-12-26/expected_area_reobs_nosem`

ExpectedArea + Re-obs 关闭语义先验（`alpha_0=0.50, alpha_1=0`），作为无语义权重消融对照。

**结果**　MT-17 AUC 0.4210 / R@250 0.5055 / R@500 0.6544，TP 41/88，Precision 0.6406，碰撞/100fwd 1.74，reobs 动作占比 1.39%。All-24 AUC 0.3997。

### SpatialNav-Style 基线 · `baselines_and_semantic_ablation_2026-12-26/baseline_spatialnav_style`

运行 SpatialNav-Style 外部基线，提供空间搜索范式对照。

**结果**　MT-17 AUC 0.3721 / R@250 0.4278 / R@500 0.6885，TP 49/88，Precision 0.6806，碰撞/100fwd 4.19。All-24 AUC 0.3692。

### Geo-NBV 基线 · `baselines_and_semantic_ablation_2026-12-26/baseline_geo_nbv`

运行纯几何 Geo-NBV 外部基线，提供无目标语义与无核验的几何 NBV 对照。

**结果**　MT-17 AUC 0.3419 / R@250 0.3850 / R@500 0.5720，TP 40/88，Precision 0.6667，碰撞/100fwd 2.47。All-24 AUC 0.3605。

### VLFM 基线 · `baselines_and_semantic_ablation_2026-12-26/baseline_vlfm`

运行原始 VLFM 策略作为多目标连续搜索外部基线（PointNav，500 步 No-STOP）。

**结果**　MT-17 AUC 0.3514 / R@250 0.4167 / R@500 0.5263，TP 42/88，Precision 0.6364，碰撞/100fwd 3.94。All-24 AUC 0.3376。

### 搜索与核验联合排序 · `joint_cf_search_verify`

将核验候选与 counterfactual 搜索候选统一联合排序（`unified_counterfactual_verify`），检验联合决策的影响。

**结果**　MT-17 AUC 0.3158 / R@250 0.3078 / R@500 0.5956，TP 41/88，Precision 0.7455，碰撞/100fwd 2.75，verify 动作占比 4.11%，TrueVerRec 44。All-24 AUC 0.3269。

### 抢占式目标核验 · `cf_search_preemptive_verify`

在 counterfactual 搜索上启用抢占式核验（`search_verify_full` + quality marginal 核验增益），检验核验抢占的影响。

**结果**　MT-17 AUC 0.2963 / R@250 0.3064 / R@500 0.5721，TP 39/88，Precision 0.7222，碰撞/100fwd 3.36，verify 动作占比 3.35%，TrueVerRec 41。All-24 AUC 0.3246。

### 被动多视角记忆 · `cf_search_passive_memory`

在 counterfactual 搜索上启用目标感知可见性与被动多视角实例记忆（`passive_instance_memory`），检验被动记忆的影响。

**结果**　MT-17 AUC 0.2401 / R@250 0.2244 / R@500 0.4880，TP 35/88，Precision 0.7143，碰撞/100fwd 5.20，TrueVerRec 40。All-24 AUC 0.3128。

### 反事实轨迹比较 · `counterfactual_spatial_search`

在轨迹增益基础上启用 progress-aligned counterfactual 局部/全局候选比较，基于重汇合轨迹评估净收益。

**结果**　MT-17 AUC 0.3698 / R@250 0.3907 / R@500 0.6308，TP 47/88，Precision 0.6620，碰撞/100fwd 5.20，reobs 动作占比 21.36%，CF 接受率 98.8%。All-24 AUC 0.4405。

### 沿途观测增益 · `expected_area_traj_gain`

在动作代价基础上加入轨迹增益评估（`use_trajectory_gain`），比较执行轨迹后的期望收益。

**结果**　MT-17 AUC 0.4027 / R@250 0.4220 / R@500 0.6666，TP 49/88，Precision 0.6712，碰撞/100fwd 5.28，reobs 动作占比 21.07%。All-24 AUC 0.4171。

### 离散动作代价 · `expected_area_action_cost`

在 expected-area + 重观测基础配置上加入离散动作代价，检验路径与转向成本对候选排序的影响。

**结果**　MT-17 AUC 0.3859 / R@250 0.4685 / R@500 0.5891，TP 44/88，Precision 0.7857，碰撞/100fwd 3.58。All-24 AUC 0.4209。

### 期望面积与局部重观测 · `expected_area_reobs`

expected-area 空间增益叠加局部重观测（默认语义权重），作为后续动作代价与轨迹增益消融的基础配置。

**结果**　MT-17 AUC 0.4201 / R@250 0.4212 / R@500 0.7078，TP 48/88，Precision 0.6957，碰撞/100fwd 3.69，reobs 动作占比 10.83%。All-24 AUC 0.4042。

### 期望面积与全局搜索 · `expected_area_no_reobs`

切换为 expected-area 空间增益并关闭局部重观测，隔离空间期望面积项的单独作用。

**结果**　MT-17 AUC 0.3655 / R@250 0.4063 / R@500 0.5403，TP 44/88，Precision 0.6984，碰撞/100fwd 2.50。All-24 AUC 0.4048。

### 目标感知可见性核验 · `boundary_verify_target_vis`

将 BoundaryVerify 的核验可见性改为目标感知可见性，检验核验触发口径变化的影响。

**结果**　MT-17 AUC 0.2896 / R@250 0.3054 / R@500 0.5128，TP 37/88，Precision 0.7255，碰撞/100fwd 2.94，verify 动作占比 5.19%，TrueVerRec 39。All-24 AUC 0.3398。

## 2026-12-25

### 假阴性归因 · `phase0_offline_attribution`

新增离线评测与假阴性归因，统一多目标指标并区分未探索、低质量、检测漏检与错误合并。

**结果**　`boundary_gain_no_reobs` 在 All-24 的漏检归因为未探索 10 / 低质量 1 / 检测漏检 7 / 错误合并 24。密集目标（≤1m）召回 0.4074。

### 原始可见性核验 · `boundary_verify_raw_vis`

启用完整边界核验（原始可见性，`search_verify_full`），检查核验动作对搜索指标的影响。

**结果**　MT-17 AUC 0.1862 / R@250 0.2303 / R@500 0.3724，TP 30/88，Precision 0.7500，碰撞/100fwd 2.55，verify 动作占比 4.05%，TrueVerRec 30。All-24 AUC 0.2399。

### 边界增益与局部重观测 · `boundary_gain_reobs`

在边界边际增益上启用局部重观测（`marginal_search`），检验重观测对多目标搜索的影响。

**结果**　MT-17 AUC 0.3833 / R@250 0.4316 / R@500 0.6311，TP 47/88，Precision 0.7015，碰撞/100fwd 3.77，reobs 动作占比 12.28%。All-24 AUC 0.3584。

## 2026-12-24

### 边界增益与全局搜索 · `boundary_gain_no_reobs`

仅保留全局边界边际增益、关闭局部重观测，建立清洁基线并用于离线假阴性归因。

**结果**　MT-17 AUC 0.3914 / R@250 0.4769 / R@500 0.6580，TP 48/88，Precision 0.7500，碰撞/100fwd 2.15。All-24 AUC 0.4056。

### 独立 RGB 多目标搜索模式

移除旧版贝叶斯地图和多实例搜索的策略接口，将 5 种 RGB 探索模式统一到 ExplorationMode。

### 目标生命周期与多视角核验

统一目标暂存和恢复逻辑，处理停滞、碰撞及队列中断，按连续视差核验目标并统一离线评价口径。

## 2026-12-23

### 多目标持续搜索与一对一匹配

在 24 条固定 HM3D 任务上比较 11 种方法，统一使用 500 步持续搜索、MT-AUC 和匈牙利一对一匹配。

**结果**　局部重观测后约 41% 的决策切换了全局目标，任务 12 出现核验碰撞停滞。

## 2026-12-22

### 从前沿评分转向视点边际增益

基于二维射线投射生成前沿探测视点，独立配置传感器视场，将局部朝向调整限制在 6 步以内。

**结果**　108 个诊断任务中，前沿与证据的空间错配率为 98.07%，证据保持锁定率为 0.098%。

## 2026-12-21

### 导航后端与激光几何前瞻

12 月 20 日至 21 日，对比 PointNav、二维 A* 前瞻、SCAN 和离散动作规划，并评估 LiDAR 几何前瞻。

**结果**　替换 PointNav 后碰撞减少，ObjectNav 成功率和 SPL 未见稳定提升。

## 2026-12-19

### VLFM 基线与 BAMOS 搜索证据

12 月 10 日至 19 日，在 HM3D 上复现 VLFM ObjectNav，并引入贝叶斯搜索证据和目标证据保持。

**结果**　配对实验中，证据更新很少改变在线前沿选择，ObjectNav 成功率和 SPL 未见稳定提升。
