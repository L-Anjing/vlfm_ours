# Bayesian Object Map 方法

本轮仅增强目标感知与目标选择，历史二维信念/Frontier IG 方法保存在 [docs/bamos/METHOD.md](docs/bamos/METHOD.md)，旧入口仍保留。本轮入口强制旧 BAMOS disabled/baseline，Frontier 排序、Value Map、PointNav、初始化十二次左转、0.9m 停止距离和原导航预算不变。

实际源码调用链、原有启发式及接入位置见 [SOURCE_ANALYSIS.md](SOURCE_ANALYSIS.md)。每个成功通过原 VLFM 点云构建、DBSCAN 和近距过滤的检测返回其**同一次构建的世界坐标点云**；概率后端不再次调用检测器、SAM 或点云随机采样。不可靠/无效原始深度不能创建概率假设。baseline 继续原 has_object/get_best_object 路径。

## 信念与来源

每个假设是独立 Bernoulli：b_i=P(E_i=1|history)，各假设概率不相加归一化。位置/方差仅是保留点云的均值与经验方差，不是新三维滤波器。相机坐标 forward+x,left+y,up+z，与部署 VLFM 相同。

BAMOS 固定参考 commit `685a0deba66a66ca39b2dcf1775ebba272ffe3bc`，保留 MIT License 和 `vlfm/bamos/LICENSE.BAMOS`：

| 来源 | 当前适配 |
|---|---|
| `observation/likelihood.py:DetectionLikelihood` 的检测概率思想 | 用 PD=P(关联检测|真实存在,q)，PF=P(关联误报|不存在,q)，与 detector confidence 和整图误报率区分 |
| `belief/location_belief.py:LocationBelief.update` 正 r / 负 (1-r) 与 log-space 更新 | 独立存在/不存在二状态似然比；不直接复用原 joint location/size 正则化分布 |
| `planning/runner.py:integrate` 的负检测证据 | 只有通过当前三维深度可见性和检测/关联有效性检查的假设可获负证据 |

对先验 odds：正检测 L+=log(PD/PF)，负检测 L+=log((1-PD)/(1-PF))。L 截断 [-8,8]；不可见/无效/相关观测不更新。新假设先以先验 .3 初始化，再仅消费一次当前正检测；默认全可见时第一次后验 .872727。没有把 confidence 当似然。**独立 Bernoulli 存在建模、空间关联及双阈值是本项目适配，不是原 BAMOS 的完整模型或确认策略。**

## 几何、关联与去重

- 复用 `ObjectPointCloudMap.update_map` 返回的 Nx4 世界点云；该额外返回值不改变原点云处理或 RNG。根据原始未补洞深度再次过滤无效/遮挡点。
- 从每个点云均匀确定性取最多 128 点，3D 均值距离<=1m，采样点最近邻 .25m 内重叠比例>=.15 才关联。两个以上候选匹配时不任意合并，也不更新这些目标。无效/不明确检测几何保守阻断本帧负更新。简单部分表面关联仍可能分裂一个大物体，不能宣称完整实例跟踪。
- 同一帧同一假设只更新一次。每个假设使用现有 ObservationDeduplicator（位置 .25m/角度15°）；重复/高度相关帧不当作独立证据。几何可继续积累，概率不重复累积。存储超过 20000 点时确定性均匀保留；不消费策略随机数。同一 episode 内已经采纳过的相近位置/方向会持续受到去重，重新激活需要足够新视位的证据；这可能延迟完全重复路线上的恢复。没有永久屏蔽空间区域。
- 当前保留三维表面点投影至**真实当前** RGB-D 内参/位姿，要求图像内有效3x3深度、有效范围 .2m至 .95*max_depth、视线在最近深度+8cm以内。遮挡物会阻断视线，无效/饱和深度不能说明可见；不用二维占据栅格或 GT 可见性。
- visibility 是采样表面中可见比例；PD=.8*visibility，PF=.05*visibility；visibility>=.25 方可提供观测更新。它是简化可检测性模型，未考虑尺寸积分/光照/遮挡相关检测误差，PD/PF 均未经标定。

## 目标决策

tau_accept=.7，tau_reject=.2。tentative/rejected 在达到接受阈值时 accepted；accepted 仅在后验<=撤销阈值时 rejected，中间区域保持原状态。默认允许首次有效检测后导航；偶发漏检/遮挡不直接撤销。被拒绝的目标、位置及证据保留；可靠新证据可以重新激活。

baseline/shadow 仍维护并执行原点云地图/目标缓存。active 也执行原点云构建（复用几何），但目标存在性只认概率假设；原 `update_explored` 的二维临时点删除不会删除独立概率几何。仅已接受候选使用原 tag-1 优先、近点选取和 .1m/.5m 位置保持规则，每个实例独立缓存，防止拒绝或切换后返回旧目标。无已接受目标时 `_get_target_object_location` 返回 None，原探索路径自然接管；没有新增动作、导航状态或 Bayesian stop。

## 实验与参数

所有参数见 `ObjectBayesConfig`，上述默认值是预设的测试假设，不是优化或真实标定结果。回归任务没有被用来搜索参数。24 任务在比较前按排序 shard 中前四个不同类别 episode 固定，六个场景，排除旧回归场景，manifest/hash 保存于 `results/bayesian_object_map/source_analysis/expanded_fixture/`。

Normal 使用原检测；False Negative 额外随机丢弃率 .2，沿用原 stateless should_drop；Transient FP 在帧12..16从同次原检测输出中选择一个置信度达原阈值的非目标类别框，重标目标，继续走原 SAM/深度；Mixed 同时启用。优先排序原 source class/box，完全不使用GT、不新增模型调用，不向后端暴露 source class 或注入标识。没有候选则不注入，不伪造框/掩码/点云。注入源是检测器报告的其他类别，未经独立 GT 核验，因此不能据此声称真实误报数量。

永久系统性误检、重复误报的统计依赖无法仅靠本模型解决；去重和 log-odds 上限也不能保证解决错误概率标定。真实实例核验缺失时 First True Detection、真实/错误接受或撤销率、Brier/可靠性、误目标导航时间均 NOT AVAILABLE。Habitat success=0且已调用目标停止能证明一次不成功目标停止；不能由此反推检测错误还是定位错误。

受控 A/B/C/D 为显式合成似然序列，仅验证更新。B 的原要求两次高PD负观测会降低到约.234，第三次才越过拒绝阈值；图中额外显示第三次以说明双阈值作用，不伪造两次即可拒绝。真实案例只从真实日志绘制，不能用合成曲线代替。

## 近距离证据修复与版本区分

首轮 object_v1 在目标最近点距离小于 1 m 时沿用原点云拒绝追加规则，概率模块也失去了这次正检测，产生正负证据不对称。known_near_v2 在原过滤前只读保留同一次构建的世界点云。仅当深度、关联和可见性有效，且匹配已有假设时，允许近距离正更新。此路径不建新实例、不追加几何，不改变原地图距离过滤。日志标记 matched_near_geometry_retained。两版使用相同参数，结果分别保存。旧版不能证明修复后性能。

## 独立评估

离线脚本 verify_object_bayes_semantics.py 使用 episode 的场景配置与记录位姿渲染语义实例。RGB 样本平均误差不超过 6，且至少 75% 样本的最大通道误差不超过 12，方可使用对应标签。检测框与真实目标实例框 IoU 至少 .5 记为真，与目标至多 .1 且与非目标至少 .5 记为假。其余未知。假设标签另需至少 80% 点云样本深度一致，其中目标比例至少 .8 或至多 .05，跨帧已知标签冲突也记未知。GT 不进入策略。批次覆盖程度、首次真实报告及假设级标签见对应 metrics.json。已核验的错误导航帧数无法代替完整误导航时长。首次报告之前有无法核验的检测时，首次真实检出保持未知。

## 本轮只读可行性检查

正在执行的 ObjectNav 仍寻找任意一个合格实例。ObjectHypothesis 独立保存 log-odds、点云、位置缓存、去重历史和生命周期。match_cloud 的同类别筛选后还有距离与表面重叠检查，存在多个可匹配实例时跳过证据。多个实例可同时通过接受门限，不做全局归一化。一个大物体不同表面仍可能分裂，相邻实例也可能误合并，当前 ID 不能直接当作物理实例 ID。

检查本机 HM3D val 全部 20 个 shard、semantic.txt、semantic.glb、basis.navmesh。场景内语义标注 ID 共 11185 个，含墙、家具等。ObjectNav 的 goals_by_category 合计 432 个不同的场景与 object_id 组合，全部能查到对应语义 ID。任务口径 chair 220，bed 68，sofa/couch 48，tv_monitor/tv 28，toilet 40，plant 28。原始类别名有别名和少量不一致，例如 toilet 映射到 towel，不能只按字符串归类。扩展六场景的任务实例名称与目标类别或常用别名一致。

432 个任务实例均提供 view_points。使用本地 Habitat-Sim PathFinder 加载已有导航网格，430 个至少有一个 is_navigable 标注点。以六场景各四个固定起点、其余场景各自第一个起点调用 MultiGoalShortestPath，411 个至少从一个抽查起点有有限路径。六场景全部 110 个任务实例通过该检查。这不保证从任意起点可达，标注点也不保证实际检测成功。

已安装 Habitat-Lab 的 sims/habitat_simulator/habitat_simulator.py 提供 semantic_annotations、is_navigable、geodesic_distance。tasks/nav/nav.py 的 StopAction 设置 is_stop_called，NavigationTask._check_episode_is_active 在 STOP 后返回假，core/env.py 禁止对结束的 episode 再 step。看到目标本身不结束环境。未来若要评价多个实例，最小改动为分离实例报告和最终 STOP，独立评价端按 scene_id 与 instance_id 匹配可达实例、定位和重复报告。语义帧与 GT 名单留在独立评价端。本轮没有实现该任务。

## 指标口径

每条件固定 24 个任务，seed 100，同一批任务在不同错误条件下重复使用。实际选择与同帧原地图输出相比，目标有无不同或坐标相差超过 10 cm 的连续帧合为一次差异段。它包含几何与缓存影响。direct_negative_revocations 只统计当步负更新直接使上一目标从 accepted 变 rejected 且被撤销的次数，切换到其他目标也计入。Shadow 只记录假设决策。actual_goal_retained_frames 是连续两帧目标可用，可能有目标切换。goal_retention_count 要求假设 ID 不变。首个正确检测步从 0 开始，仅在此前没有未知框时纳入均值，未检出与不可验证分开。误目标接受按目标出现或位移超过 0.5 m 统计。误导航帧依据当前与既往已核验三维样本在目标点 10 cm 内的标签，混合或无证据记未知。False STOP 为实际最后动作 STOP 且 Habitat success=0，分母是发出 STOP 的任务数，不能直接等同于误检测。

## V1.1 单目标机制消融

固定 Normal、seed 100、原 24 任务。见 [逐任务表](results/v1.1/paired.csv)。所有差异列以 Positive-only 为参照，从 0 计步，空值表示没有差异。geometry_source=Habitat 仅有 0、1 两条，其余 equivalence_only 是同输入等价推断。原版沿用禁用概率模块的旧基线，其元数据早于 known_near_v2，近距旁路只给概率后端提供证据。复核了原版与修复版 Shadow 的逐步动作、轨迹、目标以及相同任务和配置。Positive-only 和 Full 均为 known_near_v2。复用的三组实测 SR、SPL 分别为原版 15/24、.36986，Positive-only 17/24、.39539，Full 16/24、.35023。

object_observation_model.observation_likelihood 同时把 PD 与 PF 乘以可见比例。BayesianObjectMap.observe 在可见比例至少 .25、关联与去重通过后才调用证据处理。正更新对数增量恒为 ln(16)，截断到 ±8。先验 .3 的首次后验为 48/55，超过 .7。Positive-only 在去重前跳过负更新，之后只有单调不减的正更新。新实例若同帧又涉及歧义则暂不接受，两种模式都会等到第一次有效正证据。Geometry-only 同一位置直接置 accepted，保留正证据计数，未计算后验，日志概率为 null。两者从相同空地图开始，逐帧具有相同的几何、关联、去重历史和可选集合。

match_cloud 只看类别、距离、重叠。observe 在信念处理前追加或保留几何，20,000 点上限与概率无关。get_best_object 仅用状态筛选，再按可靠标记、距离和实例位置缓存选点。decide 的切换由选择 ID 决定。BaseObjectNavPolicy.act 只消费可用位置，初始化、探索、PointNav 和 STOP 无后验读取。故 Positive-only 中概率数值相对直接接受的独立动作贡献为零，包括 22 帧多个实例同时被接受的情形。Full 中负证据可以使实例撤销，后续正证据可能使其重新越过接受门限；这时只有可选集合改变且影响选点，才可能改变动作。

归档回放覆盖 331 条门控后事件、25 个实例、125 次正更新与 3959 个决策帧。它只重算接受状态，未重新构建每帧点云。固定前两任务 Habitat 仿真共 279 步，动作、精确坐标、目标 ID、关联与状态逐项相同，Geometry-only 两次均成功。其余任务不重复运行。等价结论要求相同输入、参数和随机状态。

原版与 Positive-only 有 9 个任务存在坐标或目标有无差异，其中 5 个改变动作。0、19、21 首次目标差异分别在 65、15、35 帧，存档中检测点云抽样均在 5 m 量程上限，新后端排除，首次动作差异为 68、21、35。1、11 的边缘框在 77、163 帧产生实例目标而同帧原地图为空，符合原 update_explored 清理临时组的逻辑，动作当帧改变。日志未保存完整原始点云组标签，不能独立分解每项几何规则的因果效应。仅 0、1 由失败转成功。2、13、15、23 仅坐标不同。

Full 与 Positive-only 有 11 个任务精确坐标或可用性不同，只有 0、12、19、20 的动作改变。首次撤销分别为 197、43、32、35 帧，首次动作分歧为 197、50、33、37 帧。另有一次撤销发生在已分岔轨迹上，不另计独立因果事件。仅 0 退化，后验从 .241 降至 .104，该假设的语义标签未知。部分可见、漏检、关联分裂或去重后的相关观测都可能使负证据偏强。不同运行中的微小坐标变化不能据此归因于后验。

复核命令在工程根目录执行。两条闭环证据压缩在 geometry_smoke.zip。启动新仿真需先按 README 准备独立模型服务。
```bash
PYTHONPATH="$PWD" /home/carl/miniforge3/envs/vlfm/bin/python -B scripts/geometry_ablation.py --run results/v1.1/geometry_smoke.zip
# 仅在需要重新实测前两任务时运行
CUDA_VISIBLE_DEVICES=0 ./scripts/run_geometry_only.sh
```
