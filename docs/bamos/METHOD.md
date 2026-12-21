# 方法来源与适配边界

参考仓库： https://github.com/gokyeongryeol/BAMOS ，完整 checkout 在 `references/BAMOS/`。
固定 commit：`685a0deba66a66ca39b2dcf1775ebba272ffe3bc`。
论文：https://arxiv.org/html/2611.15689v1 。VLFM：https://arxiv.org/abs/2312.03275 。

| 官方定义 | 已阅读的源码与函数 | 本工程处理 |
|---|---|---|
| Occupancy belief，公式 (1)，logit(p0)+n_hit log(q_occ/q_free)+n_pass log((1-q_occ)/(1-q_free)) | `src/bamos/belief/voxel_belief.py:VoxelBelief.update_subsampled` | 不移植三维概率占据；保留 VLFM Occupancy Map。 |
| r=eta_f+(1-eta_f) eta_t T h(phi a)，公式 (2) | `observation/likelihood.py:DetectionLikelihood`、`planning/scorer.py:Scorer.detection_likelihood_at` | `vlfm/bamos/detection_model.py`，常数检测率，使用二维几何可见性，不含尺寸/投影面积标定。 |
| pi_new ∝ pi_old f(o|x)，公式 (3) | `belief/location_belief.py:LocationBelief.update` / `update_with_log_likelihood` | `target_belief.py:TargetBelief.update`，NumPy float64 对数归一化；零证据保留旧信念并记录 inconsistency。 |
| no_det likelihood=1-r | `planning/runner.py:EpisodeRunner.integrate` | `negative_likelihood` 除以公共 (1-eta_f)，使不可见/外部假设的似然恰为 1；归一化后与公式 (3) 等价。 |
| 正检测 mask 位置似然，附录 A.3 | `planning/runner.py:EpisodeRunner.mask_centroid_likelihood`、`_centroid_loglik`、`integrate` | 将现有 SAM mask 和原始有效深度反投影，以 eta_f/A+(r-eta_f)N_2(c;xy,sigma²I) 更新；固定二维方差、各实例等权。未实现尺寸分布和表面偏移 beta*s。无可靠质心时记录并跳过正更新。 |
| 可见性 T、细胞平均、部分遮挡 | `visibility/engine.py:VisibilityEngine.transmittance`、`candidate_coverage`，`dda_triton.py` | 不引入 Triton / 3D voxel 环境依赖；实际观测使用原始深度 3x3 有效像素和 FOV，未来预测使用 VLFM 已观测占据栅格射线。未知空间阻断预测。 |
| IG=H_b(sum pi*r)-sum pi*H_b(r)，公式 (4)，附录 A.4 | `planning/utility.py:binary_entropy_t`、`ig_loc`；`planning/hssd_scorer.py:HssdScorer.score` 中范围外概率质量项 | Phase 2 采用 NumPy 同公式，单位 nats；外部未知假设的 r=eta_f 也参加两项熵。不是可见面积。 |
| view argmax IG | `planning/policies.py:Policy.utility`、`select` | 仅重排 VLFM 已生成的 Frontier。语义/IG 融合及其归一化是本工程新增机制，不是原 BAMOS 的策略。 |
| 确认/停止，附录 A.4 | `planning/stopping.py:evaluate_stop`、`success_probability`；`planning/runner.py:EpisodeRunner._stop_step` | 不实现，保留原 VLFM 目标导航与停止条件。 |

本工程没有直接 import / 安装官方 `bamos` 包。上述公式和 log-space 更新实现进行了轻量适配，没有整段直接复制官方算法模块。官方源码及 MIT License 保持原样；适配部分同时保留 `vlfm/bamos/LICENSE.BAMOS`。Python package 仍叫 `vlfm`。

## 概率解释

只表示“任意一个目标的代表性位置”，不是多实例独立存在概率。地图中的 Free、Occupied 和 Unknown 均允许目标位置；从不将所有非 Free 位置清零。初始使用 VLFM 相同 50m×50m 物理范围、较粗栅格，原点为 episode 起点；二维高斯空间先验以栅格面积积分，网格外概率作为单独 exterior 假设。网格内未探索质量也完整保留。`expand()` 只将 exterior 后验按条件先验分配给新增栅格，不稀释旧后验。当前 VLFM 地图大小固定，实际运行不需要扩展。

实际可见性假设目标质心在配置的固定高度平面（默认 0.8m）。它不能完整表达床/电视等不同高度物体的可检测性，更不等同于原 BAMOS 的三维体积可见性。深度 0、1（无返回/饱和）和 NaN 均不产生可见证据。检测率 0.2/0.5/0.8 等是受控假设，没有用本机检测数据标定。负检测会相对抬高未知区域概率；这不意味着未知区域被实际观察过。

mask 质心、原始 RGB-D、位姿、相机内参由实际策略观测适配；不重复调用检测器。去重以 episode/frame 和位置/角度为准，默认 0.25m/15°；同一位置相近方向的重复正/负观测均受抑制，跨 episode reset。失败的模型调用记录 INVALID_OBSERVATION 并保留原错误传播，不静默伪造未检出。

未来候选 heading 是机器人当前位置指向该 Frontier 的预期到达方向，仅作预测。PointNav 的真实到达朝向可能不同；记录 predicted heading 和实际观测朝向，不进行 teleport、额外 yaw 执行或最佳 yaw 假设。仅已知空间可贡献保守预测，预测退化为零时回退原排序并报告原因。

原始 `VoxelBelief.update_subsampled` 在其传感器约定下可将无有效返回的射线解释为到 far 的通过证据；本适配遵照当前任务要求，不将无效 Habitat 深度作为目标可见或可靠负检测证据。这一行为也没有作为原 BAMOS 占据更新直接移植。
