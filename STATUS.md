# 当前轮：Bayesian Object Map

开发分支 `research/bayesian-object-map-20261212`。本轮来源、调用链及修改接口见 [SOURCE_ANALYSIS.md](SOURCE_ANALYSIS.md)，公式/参数及适配边界见 [METHOD.md](METHOD.md)。旧阶段状态保留在下方；其中“当前”等措辞仅指该历史阶段。

## IMPLEMENTED

独立实例 Bernoulli 信念、三维点云关联、当前 raw depth 可见性、正负 log-odds 更新、观测相关性抑制、接受/撤销双阈值、保留被拒绝假设及重新激活、独立实例目标缓存、三种模式、新启动脚本、统一物理框误检/漏检注入、完整对象/目标日志、逐帧 MP4 记录与结果保留工具。仅概率目标接口影响 active 导航，旧 Frontier IG 在本轮全部关闭。参数均为预设测试假设，未经标定。

## TESTED

- [最终结果与回放](results/README.md)。对象单测 18 项、旧测试 24 项均通过。原五任务三种模式 5/5，SPL .68724，动作逐步一致。24 个固定任务四种错误条件全部完成，96 对 Shadow 均与原版动作相同。扩展实验沿用首版关闭后端的基线，修复版新跑 Shadow、Active 及正常组正更新消融，未调整参数。
- 修复版 29 次负更新直接撤销当前目标。四组 SPL 均下降。正常组仅正更新 17/24，完整更新 16/24，原版 15/24。不能宣称负更新有益。真实实例验证只在独立评价端执行。
- [HM3D 只读检查](METHOD.md) 覆盖 20 个场景，未开发多目标任务。原工程 3008 文件及 Git 状态复查一致。专用服务已关闭，原服务仍监听。代码清单、原始输出和测试日志见 archives/object_v2.zip 下 results/bayesian_object_map/，首版与合成曲线在 archives/object_v1.zip。

## NOT RUN

持续性误检补充压力测试、多目标任务及其他阶段外内容未执行。

## FAILED

- 首版正常 Shadow 外层 shell 在运行时被编辑，结束时退出 127。保留了失败记录。模拟器已完整写出 24 条和完成标志，重新核对动作后复用了这些记录。后续启动体改为一次解析。
- 首次语义探针加载默认数据集，语义全零，未发布标签。改用 episode 自带配置后，RGB 平均误差 0.0048、深度中位误差 0 m、11 个语义 ID，通过核验。
- 原工程相对旧阶段快照有一处差异 code/human_insertion/human_placement_editor.py，本轮未写入或恢复它。以本轮记录为参照复查 3008 个文件无变化，原 Git 状态一致。详见 source_analysis/recheck.json。

## BLOCKED

未记录逐步墙钟间隔，误目标导航总时长不可用。部分实例、首次真检测与失败根因无法可靠确认，标记 NOT AVAILABLE。不能把不成功 STOP 直接归因为误检。

---

# BAMOS-VLFM 执行状态

更新：2026-12-12（Asia/Shanghai）。本文件以磁盘上的真实实验记录为证据；`IMPLEMENTED` 不代表已取得性能提升。

## IMPLEMENTED

- 独立工程 `/media/user/data1/carl/workspace3/bamos_vlfm`；内部 package 保持 `vlfm`。源码与 Git 工作区独立，push URL 禁用。复制版本为部署 commit `584ed56008754fde7997d904983607def8328322` 加复制时本地修改。
- Phase 1：二维代表性目标位置信念、网格外未知假设、log-space Bayes 更新、有效/未检出/无效观测分类、原始 RGB-D 可见性、简化 mask-depth 正检测空间似然、位置/角度/帧去重、episode reset。原 Occupancy/Value Map 独立保留。
- Phase 2：仅使用已有 Frontier；已知可达接近位姿和预期到达方向预测，未知空间阻断射线；含未知假设的 binary mutual information；逐决策 min-max 融合，lambda=0.3。恒定/无效 IG 或 lambda=0 回退原排序。
- baseline/shadow/active 独立启动配置；共享同一检测器、PointNav 和仿真配置。保持原始 Frontier 历史阈值及循环检测的语义评分尺度。预测朝向不作为已执行命令。
- 三模式一致的、按 seed/scene/episode/frame/instance 哈希的额外漏检注入，BAMOS 无法读取丢弃前检测结果；GT 不进入搜索模块。
- 独立输出、实际 import 栈检查、动作序列、观测、排名、地图快照、距离及延迟采集；比较脚本拒绝未完成运行、episode 数不足、配置或检测服务不同的配对。

## TESTED

| 项目 | 真实证据与结果 |
|---|---|
| 原工程隔离 | `results/phase0_baseline/final_source_audit.json`：3008 文件无变化、Git 状态不变、Python inode 独立、无 Git alternates、原 remote 配置未改。原工程原有未提交修改保留。 |
| Phase 0 原始三 episode | `results/phase0_baseline/raw_three_v5/`、`phase0_episode_summary.json`；episode 0/1/2，目标 bed，seed=100；Success 均 1；SPL 0.549443/0.893874/0.254819；步数 82/36/167；首次报告检测帧 71/26/92。早期距离来自水平 GPS，不与最终完整三维距离混算。 |
| Phase 1 验收 | `results/phase1_belief/gate.json`：三 episode 动作逐步等同原始 VLFM；285 观测、2 无效、202 更新。 |
| Phase 2 Shadow 验收 | `results/phase2_shadow/gate.json`：五 episode、276 次决策、32 个非零 IG 候选；联合首位变化 2 次，经原策略后处理的选点变化 0；所有评分有限。 |
| 单元与策略路径回放 | `results/comparison/resume_tests_20261212.log`：24 tests，OK；覆盖检测率、遮挡/无效深度、归一化/未知质量、reset、禁用与 shadow 动作一致、服务异常、坐标/可视化方向、IG 与实际策略保持逻辑，以及不完整/混淆实验拒绝。回放不替代 Habitat。 |
| 正常检测与额外漏检 0.2 配对 | `results/comparison/final/miss0.0/`、`miss0.2/`：各三模式×五固定 episode；严格配置核验通过；所有 shadow 动作等同 baseline，active 动作也相同。 |
| 额外漏检 0.4 配对 | `results/comparison/final/miss0.4/`：复用已完成 baseline/shadow，2026-12-12 补跑 active 五 episode 正常退出；三模式配置核验通过，shadow/active 动作等同 baseline。 |

| 额外漏检率 | 每模式 episode 数 | 三模式 Success | 三模式平均 SPL | 三模式平均步数 | Active 实际选点变化 |
|---|---:|---:|---:|---:|---:|
| 0.0 | 5 | 100% | 0.687240 | 76.6 | 0 |
| 0.2 | 5 | 100% | 0.687240 | 76.6 | 0 |
| 0.4 | 5 | 100% | 0.687240 | 77.0 | 0 |

这是 45 个 episode 执行记录、5 个独立固定起始任务；不将重复模式/漏检条件计算成 45 个独立测试任务。`results/comparison/final/overview.json` 保留距离、首次报告检测、观测计数、IG、延迟及显存。早期运行未采集的完整策略计时保持 null；检测/排序段计时不冒充完整策略延迟。

最终配对结果见 `results/comparison/final/` 的 `summary.json`、`paired.json`、`paired.csv` 与 `inputs.json`。旧的 `paired_v1` 为历史记录；最终汇总使用带统一观测计数的 baseline 重测，避免将缺少遥测误记成零。

## 环境、数据和加载路径

- Python：`/home/carl/miniforge3/envs/vlfm/bin/python`，3.9.23；PyTorch 1.12.1+cu113，CUDA build 11.3；Habitat-Sim 0.2.4，Habitat-Lab/Baselines 0.2.420230405。
- 已部署视觉依赖：GroundingDINO 0.1.0、salesforce-lavis 1.0.2、mobile_sam 1.0、已有 YOLOv7 checkout；没有升级/重新安装共享环境。
- 实际策略 **HabitatITMPolicyV2**。`vlfm`、policy、mapping、run 必须加载自本工程；路径记录见 `results/phase0_baseline/actual_import_check.json` 和每次运行的 `actual_imports.json`。评估还检查实际执行调用栈中的 `vlfm/run.py`。
- 固定 HM3D val 场景 `00877-4ok3usBNeis` 的前五 episode，类别 bed/bed/bed/toilet/chair，seed=100。fixture 与来源见 `results/fixtures/manifest.json`；原始 shard ID 与 Habitat 运行重编号已区分。
- `data/scene_datasets`、`data/datasets`、`weights` 为已有资源链接，只作读取；这些链接本身不构成操作系统只读挂载。运行缓存、日志、checkpoint、视频只写本工程，YOLO traced cache 位于 `runtime/yolov7`。
- PointNav：`weights/vlfm/pointnav_weights.pth`，SHA256 `ecb6f217fad7abed04dea5db36f1a88cf1d49e58943be4d283ba3de64c2ac2c2`。其余权重路径/大小/hash：`results/phase0_baseline/model_resources.json`；包清单：`pip_list.txt`。
- 串行运行 GPU 0。专属模型服务 tmux `bamos_vlfm_models`，GroundingDINO/BLIP2ITM/SAM/YOLOv7 端口 12281/12282/12283/12284；无须停止他人服务或进程。服务保持可复用状态，启动前检查同名 session 和端口冲突。

## 方法来源与限制

参考 BAMOS checkout 固定 commit `685a0deba66a66ca39b2dcf1775ebba272ffe3bc`。公式、文件和函数的逐项对应见 [METHOD.md](docs/bamos/METHOD.md)。官方仓库和 MIT License 保留；适配代码另附 `vlfm/bamos/LICENSE.BAMOS`。

- **直接复用**：保留官方完整参考 checkout 与许可证；运行工程没有直接导入官方 BAMOS 算法模块，没有安装其环境或服务。
- **按原公式适配**：常数检测率观测模型、负检测似然、log-space 目标信念更新和 mutual information；正检测采用明确标注的二维 mask-depth 高斯混合空间似然。
- **本项目新增融合**：二维高斯位置先验及外部未知质量、VLFM 几何适配/去重、Frontier 接近位姿预测、语义与 IG 归一化线性融合、保持原始后处理分数尺度、遥测及统一漏检注入。
- **未实现的原 BAMOS 功能**：完整三维 occupancy/size belief、投影面积标定、三维软透射/尺寸积分、表面偏移模型、主动确认及停止策略。第一版按任务要求沿用 VLFM 确认/停止；不是完整 BAMOS 移植，也不是多实例独立存在概率模型。
- eta_t=0.5、eta_f=0.01、固定目标高度 0.8m、空间似然 sigma=0.75m 都是测试假设，未经检测数据标定。
- IG 稀疏的主要原因：Frontier 附近常缺少已知可达接近位姿；未知栅格保守阻断射线。正常检测 276 决策中 244 次因 IG 相同回退；平均候选 IG 约 5.42e-6 nats。两次首位重排未突破原目标保持规则。
- 预测视角与执行存在差异：Shadow 验收中 31 个已选目标有预测接近位姿，24 次之后出现 0.5m 内观测，仅 5 次在 15° 内；平均 yaw 误差约 23.78°。未声称最佳预测 yaw 已执行。
- **实际探索行为变化：当前已完成配对中没有。可验证性能收益：没有。** 五个 episode 来自同一场景，不能推断泛化或统计显著性；不为获得收益改动原导航保持机制。

## NOT RUN

- First True Detection Step：未进行真实实例核验，保持 null；只报告 detector 首次检测帧。
- 跨场景泛化、统计显著性实验、检测率标定和大规模参数搜索未运行；均不属于本次最小验证要求。
- 所有执行边界外扩展（Thermal、LiDAR、Isaac Sim、多目标、返航、新网络、PointNav 训练）未开展。

## FAILED

- 历史 `paired_v1/active_miss0.4.log`：Habitat 五 episode 已结束，但 shell 收尾遇到引号 EOF，顶层 exit_code=2；不将其作为正常完成的配对交付。
- `resume_20261211` 的 active 在暂停/会话中断时未完成，原目录保留；baseline/shadow 均 exit_code=0。补跑 active 使用新目录 `results/phase2_active/resume_20261212_miss0.4`，不覆盖中断记录。

## BLOCKED

当前无已确认的持续环境阻塞。运行状态以各目录的 `COMPLETED.json` 和 console 日志为准；脚本运行成功不代表取得算法收益。

## 启动与证据入口

```bash
cd /media/user/data1/carl/workspace3/bamos_vlfm
# 专属 session 已运行时跳过启动服务
./scripts/start_bamos_services.sh
./scripts/run_baseline.sh
./scripts/run_bamos_shadow.sh
./scripts/run_bamos_active.sh
```

完整命令、配置和可视化脚本见 [README.md](README.md)。新增/修改文件清单：`results/comparison/delivery_files.json`。最新地图和评分图：`results/comparison/final/figures/`，来自 miss=0.4 的 active 补跑；原始 RGB、深度、占据/语义/信念、可见性、轨迹与检测事件保存在相应运行的 `maps/`、`observations.jsonl` 和 `rankings.jsonl`。`inputs.json` 明确每组实际采用的源目录；未改写历史 suite 的失败/中断状态。
