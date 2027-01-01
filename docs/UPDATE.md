# 研究方法与算法更新

## 2027-01-01

### 残差去距离折扣 · `pointnav_representation_2027-01-01/expected_area_residual_no_distance_decay`

仅在已知和未知候选评分中移除外乘距离折扣，保留高斯、未知延伸、路径与动作代价和原门控。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.384995，较连续残差 -0.109444，按集配对 95% 区间 [-0.18976, -0.03669]。38 TP、25 FP，252 次补观共 1,158 步。

### SESM 记忆移植 · `pointnav_representation_2027-01-01/expected_area_sesm_memory`

将 SpatialNav 的真实视场置信度、全图 MobileSAM 支持及对数计数移植到共同可见域，归一化剩余需求乘 ExpectedArea 的预测质量。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.363588，较最大值乘法 -0.056541，按集配对 95% 区间 [-0.10978, -0.00601]。39 TP、26 FP，346 次补观共 1,120 步。

### 有界累计乘法 · `pointnav_representation_2027-01-01/expected_area_cumulative_multiplicative`

候选乘法不变，每帧仅在真实可见格累加剩余量乘本帧质量，比较有界累计与最大值历史。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.456480，较最大值乘法 +0.036351，按集配对 95% 区间 [-0.02317, 0.09817]。43 TP、28 FP，194 次补观共 857 步。

### 最大值乘法 · `pointnav_representation_2027-01-01/expected_area_max_multiplicative_full`

保持实际观测的逐格最大质量，所有候选由正残差改为预测质量乘剩余量，比较读出规则。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.420129，较连续残差 -0.074310，按集配对 95% 区间 [-0.12573, -0.02346]。44 TP、23 FP，228 次补观共 924 步。

### 等步数时间积分 · `pointnav_equal_horizon_2027-01-01/equal_horizon_latency`

对同一组最长 12 步的完整预测路径累加逐步覆盖面积，只有局部路径的积分严格超过正常导航时才启动补观。仅执行至多 6 步的局部段。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.398208，较等步数终局覆盖 −0.000260，按集配对 95% 区间 [−0.064735, +0.062708]。36 TP、31 FP，233 次补观共 1,107 步。

### 等步数终局覆盖 · `pointnav_equal_horizon_2027-01-01/equal_horizon_coverage`

冻结起始地图和记忆，在最多 12 步内对逐格质量与折扣矩形求并集，以窗末覆盖面积比较正常导航和补观后继续导航。保留原全局选择、局部采样和冷却。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.398469，较连续残差 −0.095971。36 TP、23 FP，237 次补观共 1,170 步。

## 2026-12-31

### 对称二值覆盖增益 · `pointnav_counterfactual_2026-12-31/expected_area_matched_binary050`

全局前沿探测与局部补观统一在 0.50 处二值化预测质量和历史质量，仅对预测达标、历史未达标的格子计分。未知空间使用相同判据与原有可见性折扣，保留原代价、触发门限与冷却。

**结果**　共同 16 集、78 GT 顺序 Strict-ID MT-AUC 0.402861，较连续残差 −0.091579，较仅将历史二值化 −0.067423。39 TP、21 FP，202 次补观共 892 步。

### 独立实例发现时间与观测重叠 · `p1_pointnav_2026-12-31/analysis`

按首次身份支持与定位达标时间归因到产生该帧的动作。冻结补观前质量记忆，分别以实际后续导航和 1.5 m 几何预测计算逐格增量重叠。

**结果**　共同 16 集、78 GT 的顺序 Strict-ID AUC 配对差 +0.06656，共同发现 41 个贡献 +0.06745，新增 4 个贡献 +0.01783，丢失 5 个贡献 −0.01873。MT-17 的 210 段可测补观平均实测重叠 62.53%，预测 29.55%。

### 实际导航目标作为相对门限参照 · `p1_pointnav_2026-12-31/expected_area_active_goal_reference`

在决策前副本中跳过本次局部选择，以生命周期实际将执行的候选当前分数替代全局最高分。无可比目标时沿用原参照。

**结果**　共同 16 集、78 GT 的顺序 Strict-ID AUC 0.4375，较连续记忆原参照 −0.05693，4 胜 6 平 6 负。补观 201 次、877 步，当场新增 7 个实例。

### 全局与局部共用二值观测历史 · `p1_pointnav_2026-12-31/expected_area_binary050_full`

对所有决策中的历史最大观测质量取 ≥0.50 指示值，保留连续预测质量、未知空间模型与原代价。

**结果**　共同 16 集、78 GT 的顺序 Strict-ID AUC 0.4703，较连续记忆 −0.02416，7 胜 1 平 8 负。补观 215 次、915 步，当场新增 9 个实例。

### 最短安全探测距离排序与补观 · `p1_pointnav_2026-12-31/closest_frontier_residual`

按最短安全探测距离排序前沿，仍以全池最高 ExpectedArea 净分作为局部第一名的相对门限参照。

**结果**　共同 16 集、78 GT 的顺序 Strict-ID AUC 0.4223，较同排序关闭补观 +0.05959（按集 95% CI [+0.0029, +0.1258]，9 胜 2 平 5 负）。ExpectedArea 与距离排序的补观增量之差 +0.00697（按集 95% CI [−0.0679, +0.0836]）。

### 最短安全探测距离排序且关闭补观 · `p1_pointnav_2026-12-31/closest_frontier_no_reobs`

按到前沿安全探测位姿的 SafeGrid 路长稳定排序，保留原面积得分、前沿锚点和 PointNav 目标管理，关闭局部补观。

**结果**　共同 16 集、78 GT 的顺序 Strict-ID AUC 0.3628，TP 36，FP 24。关闭补观时 ExpectedArea 相对距离排序 +0.06512，开启补观时 +0.07209。

## 2026-12-29

### 离区前观测机会与预算归因 · `effective_memory_2026-12-28/pre_exit_audit`

按半开访问区间扣除当次发现，以首次未完成离区对实例去重。离区前六步的安全候选用标注网格首个可见表面评价，区分实际离区覆盖、冻结地图 A* 预测和事后重叠。

**结果**　MT-17 均匀剩余增益补观有 25/260 次离区仍有目标，涉及 42 个不同实例，按首次未完成离区统计，8 个返回后发现，5 个未返回即发现，29 个最终未发现。关闭补观为 28/295 次、44 个不同实例。

### 乘法剩余不确定度补观 · `effective_memory_2026-12-28/multiplicative_reobs`

保持均匀剩余增益触发、连续观测记忆与候选池不变，仅在触发后改用乘法剩余增益 $Q(q\mid v)(1-M_t(q))$ 排序局部补观候选，与正向质量提升 $\max(Q-M_t, 0)$ 对照。

**结果**　MT-17 AUC 0.4638（首目标 0.2370 + 后续目标 0.2268），R@250 0.571 / R@500 0.689，TP 49/88，FP 22，Precision 0.690，F1 0.616，TTFD 126.5；相对 Uniform Residual 配对差为 −0.0038（按集 95% CI [−0.0564, +0.0429]，按场景 [−0.0317, +0.0241]，4W/8T/5L）。Valid-23 AUC 0.4843，All-24 AUC 0.4641。

### 二值覆盖补观 · `effective_memory_2026-12-28/binary_coverage_reobs`

保持均匀剩余增益触发与候选池不变，仅在触发后将连续记忆二值化为 $B_t(q)=\mathbf{1}[M_t(q)>0]$ 计算 $Q(q\mid v)(1-B_t(q))$ 排序局部补观候选，检验连续质量记忆相对二值覆盖的独立收益。

**结果**　MT-17 AUC 0.4415（首目标 0.2190 + 后续目标 0.2225），R@250 0.478 / R@500 0.725，TP 51/88，FP 19，Precision 0.729，F1 0.646，TTFD 143.3；相对 Uniform Residual 配对差为 −0.0261（按集 95% CI [−0.0665, +0.0129]，按场景 [−0.0523, −0.0091]，5W/2T/10L）。All-24 AUC 0.4517。

## 2026-12-28

### 无额外观察的入口语义 · `effective_memory_2026-12-28/semantic_without_peek`

满足同一入口候选条件时仅用当前视角判断是否暂缓深入，不追加观察动作。

**结果**　六场景配对 MT-AUC 0.2399，TP 21，FP 5，触发 35，额外观察 0 步，暂缓 7 次，与原轨迹动作完全一致 2/6。

### 入口语义空间打乱 · `effective_memory_2026-12-28/shuffled_semantic_peek`

在同一触发和动作规则下，独立随机打乱当前三个图像窗口的证据，检验方向归属。

**结果**　六场景配对 MT-AUC 0.2621，TP 21，FP 5，触发 33，额外观察 55 步，暂缓 7 次，与原轨迹动作完全一致 0/6。

### 入口观察后语义暂缓 · `effective_memory_2026-12-28/semantic_peek`

观察后比较当前三窗的简短目标与场景线索余弦均值。入口方向低于中位数且存在其他有效分支时仅改变本次选择，不写入区域完成状态。

**结果**　六场景配对 MT-AUC 0.2649，TP 22，FP 5，触发 33，额外观察 54 步，暂缓 8 次，与原轨迹动作完全一致 0/6。

### 有界几何入口观察 · `effective_memory_2026-12-28/geometry_peek`

普通补观未触发且有替代分支时，在首次可行接近中重用安全 BFS 的 1～3 步正收益动作。入口按 1 m 去重，每集至多六次，计入原预算。

**结果**　六场景配对 MT-AUC 0.2436，TP 21，FP 5，触发 35，额外观察 56 步，暂缓 0 次，与原轨迹动作完全一致 0/6。

### 入口只读对照 · `effective_memory_2026-12-28/region_shadow`

评估开口与短动作的可用性，保持原始选点和执行，按同起点逐步比对。

**结果**　六场景配对 MT-AUC 0.2587，TP 23，FP 5，触发 35，额外观察 0 步，暂缓 0 次，与原轨迹动作完全一致 6/6。

### 入口事件证据评估 · `effective_memory_2026-12-28/entrance_semantics`

区分事后参考入口与仅历史可得的几何入口。对视野内的接近事件去重，按集评价剩余目标、未注册可见线索、进入成本和实际后续发现。

**结果**　MT-17 几何入口接近 719 次，196 次可关联参考区域。13 集同时具有正负样本，剩余目标 AUROC 为几何 0.680、简短目标与显式语境融合 0.598、Places365 与物体共现 0.572。

### 区域保持与提前观测 · `effective_memory_2026-12-28/entrance_shadow`

原始占据优先、全块已知才判自由，按 0.20 m 栅格接入 ROSE² 与持久化区域。以独立楼面标签接缝的实际穿越为分母，比较稳定物理入口和局部墙体开口。

**结果**　MT-17 共 249 次穿越，稳定入口提前至少一步 0 次，局部开口在此前 25 步内检出 214 次。去重后 629 个开口匹配到 113 个不同参考接缝。

### 区域访问与发现归因 · `effective_memory_2026-12-28/regional_opportunity`

在同层可达楼面上对齐场景区域标签，按目标所属区域拆分后续发现。冻结轨迹上的往返压缩与生产性访问重排均计入位置和转向接续成本。

**结果**　MT-17 原始均匀补观的首次、同区后续、异区后续贡献为 0.2217、0.0965、0.1493。严格接续共释放 2 步，放宽空支路估计平均每集 73.3 步。

### 发现时刻配对分解 · `effective_memory_2026-12-28/paired_analysis`

按同一集、同一目标身份将 AUC 变化拆为新增、失去和共同实例时间差，分别重采样 episode 与场景。

**结果**　均匀剩余增益补观相对关闭补观的 MT-17 AUC 差为 +0.0646，按集 95% 区间 [0.0061, 0.1306]，按场景 [0.0012, 0.1274]。

### 几何质量补观 · `effective_memory_2026-12-28/geometry_only_reobs`

沿用均匀权重剩余增益触发和安全动作候选，仅在触发后按当前可见质量减动作成本排序，检验历史最佳观测对局部选点的贡献。

**结果**　MT-17 AUC 0.3784，首目标 0.1996，后续目标 0.1789，TP 41/88，FP 23，补观 217 次、702 步。

### 随机补观 · `effective_memory_2026-12-28/random_reobs`

同一触发规则下从安全非空动作序列中均匀抽样，独立选择种子 100，检验补观动作本身与选点质量的区别。

**结果**　MT-17 AUC 0.3778，首目标 0.1847，后续目标 0.1930，TP 44/88，FP 23，补观 206 次、1027 步。 同一环境下 `effective_memory_2026-12-28/random_reobs_seed_101` 的 AUC 为 0.3564、TP 43/88。 同一环境下 `effective_memory_2026-12-28/random_reobs_seed_102` 的 AUC 为 0.3794、TP 44/88。

### 分支级有界语义奖励 · `branch_semantic_ablation_2026-12-28/fresh_semantic_bounded_bonus`

在均匀权重基线（`expected_area_reobs_uniform`）上保持空间收益、局部补观和持有锚点不变，仅在 Fresh Global Selection（`commit_switch`）按原始 VLFM 0.5m 中位数语义值叠加零中心有界奖励（`beta=0.25, std_floor=0.015`），并在锚点状态记录初始几何亏空以避免 4 步后被迟滞立即打断。

**结果**　MT-17 AUC 0.4194（First 0.2091 + Add 0.2102，相对 Uniform Re-obs −0.0482，95% CI [−0.1439, +0.0676]，7W/1T/9L）/ R@250 0.4210 / R@500 0.6874，TP 49/88，Precision 0.7101，F1 0.6242，碰撞/100fwd 3.22，Fresh 翻转率 22.6%（204/903，均值 geo_gap 0.128）。Valid-23 AUC 0.4473（TP 53/94）。Ep 01 首目标由 450 步提前至 124 步（AUC 0.096→0.713），但 Ep 07/14/16 回落。

### 分支级直接语义排序 · `branch_semantic_ablation_2026-12-28/fresh_semantic_ranking`

在均匀权重基线上仅在 Fresh Global Selection 时对有效增益前沿（`j_unc >= 0.12`）直接按原始 VLFM 0.5m 中位数语义值排序，验证语义获得完整分支选择权时的闭环表现。

**结果**　MT-17 AUC 0.3399（First 0.2167 + Add 0.1232，相对 Uniform Re-obs −0.1277，95% CI [−0.2635, +0.0182]，4W/1T/12L）/ R@250 0.3369 / R@500 0.5975，TP 41/88，Precision 0.6949，F1 0.5578，碰撞/100fwd 2.03，Fresh 翻转率 87.7%（1293/1475，均值 geo_gap 0.304）。Valid-23 AUC 0.3223（TP 43/94）。在 Ep 01/16/19/20 上显著提前首目标（Ep 01 450→103，AUC 0.755），但 `AUC_additional` 降至 0.1232（与原始 VLFM 0.1158 接近）。

### 分支级语义平局打破 · `branch_semantic_ablation_2026-12-28/fresh_semantic_tiebreak`

在均匀权重基线上仅在 Fresh Global Selection 且几何竞争候选（`J_geo >= J_best - 0.08`）内按原始 VLFM 0.5m 中位数语义值打破平局，其余规划、补观与锚点保持完全不变。

**结果**　MT-17 AUC 0.4168（First 0.2030 + Add 0.2137，相对 Uniform Re-obs −0.0508，95% CI [−0.1196, +0.0211]，3W/1T/13L）/ R@250 0.5243 / R@500 0.6829，TP 48/88，Precision 0.6957，F1 0.6115，碰撞/100fwd 2.35，Fresh 翻转率 11.6%（125/1073，均值 geo_gap 0.043）。Valid-23 AUC 0.4600（TP 53/94）。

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
