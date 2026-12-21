# V1.2 与 V1.3 实验定义

[VLFM](https://arxiv.org/html/2312.03275v1) 的深度前沿与视觉语言价值分工沿用部署版本。[RefBeliefNav](https://arxiv.org/html/2610.15375v1) 区别位置偏好、空间与语义证据的不确定性，利用单次不确定性及窗口内分歧；信息收益区分空间支撑不足和有空间支撑的语义歧义，代价取 A* 长度。本实验仅借鉴区分语义与观测支撑，不引入历史航点、主动确认或新代价。[BAMOS](https://arxiv.org/html/2611.15689v1) 的位置尺寸似然结合遮挡、投影与检测误差，参考 checkout 685a0de，src/bamos/belief/location_belief.py 的 update 对未检出用 1-r。本实验累计机会，不更新存在信念，也不声称复现上述两种算法。

## 部署审查与边界

Hydra 实际 policy.name 为 HabitatITMPolicyV2，单文本通道，use_max_confidence=false。HabitatMixin 缓存滤波前深度，ObstacleMap 按高度筛选、膨胀及 fog of war 生成 explored_area，再由 frontier_exploration.detect_frontier_waypoints 提取前沿。ITMPolicyV2 更新 ValueMap，投影取每列最大深度，中心高边缘低的余弦平方置信度在 [.25,1]，弱观测低于 .35 且弱于旧值时忽略，否则按新旧置信度加权融合语义及置信度。排序只读原语义图，调 pixel_value_within_radius，半径 .5 m、正像素中位数、空支持 -1。原地图、置信度、障碍图、目标云、初始化、动作空间、PointNav、预算和停止条件不变。旧 IG、概率对象后端均关闭。GT 仅在 scripts/search_truth.py 离线读取。

## 观测机会

BaseObjectNavPolicy._update_object_map 在原检测器完成筛选和统一 stateless 丢弃后调用 SearchController，检测器异常记失败后按原策略抛出。有效检出和有效未检出均记录机会，不把任一事件解释为整帧无目标。图像、位姿、深度有效性复用 make_observation。只在指定 SEARCH_SETTINGS 时安装模块。A 组 off 为只读评价观察器，不构建排序，普通无配置启动不会创建地图。每个 episode 清空地图、位姿组、去重键、轨迹。

BaseMap 1000×1000、20 px/m。episodic x=GPS[0]，y=-GPS[1]。像素列 500-round(20y)，行 500+round(20x)。语义聚合严格沿用 ValueMap 的 int 截断中心。相机 +x 向前，+y 向左，+z 向上，平视 yaw 取 compass，光心高 .88 m，640×480，HFOV 79°，fx=fy=320/tan(39.5°)。原始深度 z=0.5+4.5d m，要求 0<d<1。未使用语义最大列深度、补洞、GT 或固定目标尺寸。

只对当前 explored_area 或已测障碍栅格更新，在图像中央 35% 至 65% 高度间等距取 7 行、每列左右各一像素，任一无效则该方向不提供证据，用最近表面限制相机前向深度。代理描述中间视带的二维投影，不保证立柱全高可见。细遮挡、上下层、无返回方向会引起误差。未知由当前几何掩码识别，已知无有效观测为 known & ~observed_mask，未知不计作已搜索。历史 E 随已观测单元保留。

Q = I(可见且检测有效) × clip((.95×5−水平距离)/(.95×5−.5),0,1) × cos²(πθ/(2×39.5°))。留出 5% 远端量程，角度按同一单位计算。采用既有去重的 .25 m 和 15° 阈值，按首个满足两条件的历史锚点分组，每格每组仅保留最高 q。重复帧不更新。同组提升用 (1-E)(q_new-q_old)/(1-q_old) 增量替换旧因子，q_old=1 时为零。不同组独立累加。Binary=有过有效机会，Maximum=max q，Accumulated=1-∏(1-q_group)，R=1-E。以上量均未标定。

## 排序

BaseITMPolicy._get_best_frontier 在原排序之后、保持之前调用 ranking.rank。B/C/D 用 binary/maximum/accumulated 逐像素乘 (1-E)，支持集固定为原语义>0，抑制后的零仍参与中位数。多通道逐通道处理后交给原 reduce 函数。E/F 用 maximum/accumulated 预测增量。无可用执行路径，取沿机器人至前沿直线、位于前沿后方 0 至 1.5 m 内最接近 1 m 回退距离的已探索可行走点。仅局部可行走，不保证连通或实际到达。yaw 为接近方向，无额外转向。半格步长射线遇障碍或首个未知格即停，已知去重格用同一距离与角度质量近似。G 为格面积乘 Σ max(0,Qpred−E) 或 Σ (1−E)Qpred，二值时为新增格面积。U 为去重的首层未知边界格数乘 .05 m，不将门后未知当可见。T=(G+1 m×U)/1 m²。score=semantic+.01 T/(1+T)。一平方米等效机会获得半个奖励上限；.01 来自原保持容差，保证语义差超过该尺度时不翻转。非候选无额外观测，预测无效奖励零。B/C/D 不另加未知奖励，作为直接抑制对照。

只改变次序，保持判断始终读取原始语义值及原阈值，循环检查使用原 semantic top two。先只读预演两个次序，再核对实际出口。部署 AcyclicEnforcer.StateAction 定义哈希而未定义值相等，历史对象可能不命中；全循环回退实现用原序列距离最大值索引排序列表。均保持部署行为。日志记录逐候选原值、评分、增益/抑制、原/拟/实际索引、保持和跳过次数。仅实际出口变化能说明选点改变。

## 评价

同任务固定 seed 100。scripts/run_search.py 先跑 2 任务门控，再跑 24 个任务，A/S 一致后运行 Active。预先固定 Normal 至少 6 条动作序列变化且发生过后处理选点变化的组进入额外漏检 .2/.4。补充场景取排除 24 任务及早期回归场景后按文件名排序的三个 shard 的首任务。各条件同一 stateless 机制，不改变检测阈值或预算。

离线重放记录位姿和 episode 配置，均匀采样 RGB 一致性检查。原 verify_report 另核验 SAM 区域 RGB，目标实例框至少 25 像素，与检测框 IoU≥.5 才判真；未知不能作假。首次已核验检出取首个通过的步（0 起），此前有未知检测时另将 first_certain_step 留空。距离为匹配实例可见表面采样点至光心的中位欧氏距离。移动距离为 GPS 折线；正式 path_m 用 Habitat 累计路径。固定预算检出率分母包括 STOP、未检出和失败任务，未核验不等于目标从未可见。累计增量计算至首次已核验帧之前，未检出则截至终局；跨模式另用相同 accumulated 地图比较。重复率为相关组已有支持格次/全部有效格次，新增率是从未被任何组覆盖的格次比例，两者不互补。已知未搜索面积取最后一个记录点。P50/P95 计地图和评分内部耗时，排除压缩、视频、外部模型请求；off 的同构观测器耗时单列。动作变化率仅统计相同索引重叠步数，序列变化另计长度。假停止分母为实际 STOP。

评价端将可见目标表面投回实际记录的 5 cm Q 与更新前公共累计 E（8 位量化）。至少 25 像素的实例才计入，命中取匹配实例，未命中取最高平均 Q 的实例。统计首次命中前含命中帧的分箱命中比例，排除未知框。仅描述观测相关性，受目标难度、暴露时间和选择偏差影响，不是检测标定。失败标签基于终点错误目标、已检出但失败、无法验证、没有足够可见像素、最高平均 Q≥.5 或较低 Q。它们是观测现象，非唯一因果解释。

## 复现与核验

在工程根目录使用已配置环境，保留 results/search/manifest.json 和两个任务集文件。以下闭环命令仅在独立端口空闲、GPU 0 和 1 显存充足时运行。已有 12382–12384 实验服务则跳过启动，等待模型就绪。脚本跳过完成且配置相同的任务组，拒绝覆盖残缺记录。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts" MPLCONFIGDIR="$PWD/runtime/matplotlib" MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=0 OBJECT_HM3D_SPLIT=1
py=/home/carl/miniforge3/envs/vlfm/bin/python
"$py" -m unittest discover -s test/search
bash scripts/start_object_bayes_services.sh
"$py" -u scripts/run_search.py
"$py" -u scripts/search_truth.py
"$py" scripts/search_summary.py
"$py" scripts/search_visuals.py
```

只复核统计时，在空的 runtime/search 下还原 archives/search_v13.zip 到工程根目录，直接调用 search_summary.py。汇总和视频脚本拒绝覆盖已有 CSV、MP4，重算前将既有结果移到独立位置。archive 保留验证标签和逐帧决策，eval.bin 为量化的共用地图窗口与 RGB 抽样。服务与 evaluation 分进程，仅离线评估读取场景实例。二维 GPS 无高度记录，初次重放不对齐时只允许将高度调整至最近导航网格表面（水平偏差≤3 cm，高度差≤50 cm），保持原 XY 和 yaw，重新执行同一 RGB 检查。仍失败记作 UNKNOWN，视频相应位置留空。视频显示共同的更新前累计地图，静态图为该方案当前时刻的实际地图。按帧统计的重复格次与首次发现指标均会受到提前停止的影响。

top_needs_gain 和 top_needs_boundary 为同历史、去掉对应项会改变已翻转首位的次数。choice_needs_* 限于实际选点变化且没有保持或循环跳过的帧，检验去掉该项是否改变新首位。离线局部反事实不等于独立闭环消融。diverged_without_local_change 为第一次动作分歧之前（含当步）未出现本地选点变化的序列数。off 不调用重排，故其决策日志为空，Normal 的原版候选依据逐步相同的 S 组读取。
