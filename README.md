# 当前研究：Bayesian Object Map

本轮使用独立对象存在概率增强目标记忆和目标选择；**不启用旧 Frontier IG**。调用链见 [SOURCE_ANALYSIS.md](SOURCE_ANALYSIS.md)，新方法与参数见 [METHOD.md](METHOD.md)。旧阶段内容和运行入口保留在下文。

```bash
cd /media/user/data1/carl/workspace3/bamos_vlfm
# 先检查 nvidia-smi 和 tmux ls。默认单卡 GPU 1、端口 12381–12384。
# object_bayes_models 已存在时跳过启动；不停止任何原有服务。
./scripts/start_object_bayes_services.sh
./scripts/run_object_bayes_baseline.sh
./scripts/run_object_bayes_shadow.sh
./scripts/run_object_bayes_active.sh

# 对象模块与受控验证
PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/runtime/matplotlib" \
  /home/carl/miniforge3/envs/vlfm/bin/python -m unittest discover -s test/object_bayes -v
PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/runtime/matplotlib" \
  /home/carl/miniforge3/envs/vlfm/bin/python scripts/object_bayes_controlled.py

# 使用已冻结24任务的串行完整实验（label 必须新建）
/home/carl/miniforge3/envs/vlfm/bin/python scripts/run_object_bayes_suite.py --label reproduction_object

# 每模式输出目录可由 BAMOS_OUTPUT 覆盖；OBJECT_BAYES_CONFIG 覆盖对象参数。
# 误检条件：normal / false_positive / false_negative / mixed_error。
# 漏检条件还需设置统一 BAMOS_MISS_RATE=.2；完整实验脚本自动设置。
OBJECT_ERROR_CONDITION=false_positive ./scripts/run_object_bayes_active.sh
```

本轮 HM3D 六类目标均由 YOLO 处理。分卡复现时先检查两卡空闲显存。仅在没有同名独立服务时启动下面的服务，BLIP-2 在 GPU 1，SAM、YOLO 与 Habitat 在 GPU 0。该配置不支持需要 GroundingDINO 的任务。

```bash
export CUDA_VISIBLE_DEVICES=0
OBJECT_HM3D_SPLIT=1 ./scripts/start_object_bayes_services.sh
# 端口 12382–12384 就绪后，用逗号分隔的 episode ID 指定少量录像。
OBJECT_VIDEO_EPISODES=0 ./scripts/run_object_bayes_active.sh
# 新标签全套复现，含全新 baseline。消融与离线汇总在配对完成后执行。
/home/carl/miniforge3/envs/vlfm/bin/python scripts/run_object_bayes_suite.py --label fresh_near
/home/carl/miniforge3/envs/vlfm/bin/python scripts/run_object_bayes_ablation.py --label fresh_near --condition normal
/home/carl/miniforge3/envs/vlfm/bin/python scripts/finish_object_bayes_suite.py --label fresh_near
```

[最终结果与 MP4](results/README.md) · [统一指标表](results/object_v2/metrics.csv) · [实例核验](results/object_v2/verified_cases.png)。默认不录像，可指定 OBJECT_VIDEO_EPISODES。每次运行最多保留三份几何快照。回放每秒 10 帧，每步一帧，编码不进入策略计时。

原始记录保留在 archives/object_v2.zip。首版、旧基线与旧 Frontier 阶段分存 object_v1.zip、phase0.zip、previous_frontier.zip。历史文档中的 results 路径对应归档内相对路径。使用 unzip -n archives/object_v2.zip 可在工程根目录恢复原始记录，不覆盖新文件。运行新实验无需解压。只在恢复首版对照记录后使用 --reuse-baselines object_v1。

配置位于 `config/object_bayes/`，模式是 baseline/bayes_shadow/bayes_active；这与历史 BAMOS_MODE 区分。三个新入口强制旧 BAMOS_MODE=baseline、清除旧 BAMOS_CONFIG。参数是未标定实验假设，默认 prior=.3、PD=.8×visibility、PF=.05×visibility、接受/撤销=.7/.2。对象点云和原来的目标位置保持规则被复用，active 目标存在性由独立概率后端决定。

结果位于 `results/bayesian_object_map/`，合成曲线位于 `controlled_sequences/`，真实轨迹、对象事件与目标决策在各运行目录。`object_observations.jsonl`、`object_goals.jsonl`、`object_snapshots/` 可用 `scripts/visualize_object_bayes.py <运行目录> --output <图目录>` 绘图。实例真值无法可靠核验时，相关指标保持 NOT AVAILABLE，不能将 detector 首次报告当作真实检出。

---

# BAMOS-VLFM

独立于 `../vlfm/vlfm` 的研究工程，保留内部 package 名 `vlfm`。不安装新网络、不修改共享 Conda 环境、不向原项目 remote 推送。完整继承原部署 commit `584ed56008754fde7997d904983607def8328322` 及复制时的本地修改。

已实现三个模式：`baseline` 执行原 VLFM；`shadow` 维护代表性目标位置的二维概率信念、计算互信息及联合排序，但执行原策略；`active` 仅将联合排序用于原有 Frontier 选择。原始目标导航、初始化扫描、检测器、建图及 PointNav 保持原逻辑。当前实际策略是 **HabitatITMPolicyV2**；融合接口针对该部署版本，未声称覆盖 ITMPolicy/V3。

当前实现是 **BAMOS-inspired 二维适配**，不是原 BAMOS 的完整移植。固定目标高度、常数检测率、空间先验、mask 位置似然简化及原始算法对应关系见 [METHOD.md](docs/bamos/METHOD.md)。实验结论、验证证据及未执行项见 [STATUS.md](STATUS.md)。

2026-12-12 验证：24 项单元/策略回放测试通过；正常检测及额外漏检率 0.2/0.4 均完成三模式各五个固定 Habitat episode，汇总位于 [results/comparison/final](results/comparison/final/overview.json)。三模式 Success=100%、平均 SPL≈0.68724，动作序列相同，**尚未取得实际选点变化或性能收益**。所有 episode 来自一个场景，结果仅作最小闭环验证。新增配对检查拒绝未完成、数量不足或配置不一致的实验。最新 [地图](results/comparison/final/figures/belief_visibility.png) 和 [候选评分](results/comparison/final/figures/frontier_scores.png) 来自真实 active 运行。

## 本机运行

所有命令从本工程根目录执行。无需 `pip install -e .`，不依赖默认 shell 的 `/usr/bin/python`。脚本默认使用 `/home/carl/miniforge3/envs/vlfm/bin/python`，可通过 `VLFM_PYTHON` 覆盖；以进程级 `PYTHONPATH` 确保 policy、mapping、run 均来自本工程，并输出 `imports.json`。

```bash
cd /media/user/data1/carl/workspace3/bamos_vlfm

# 首次且仅在专属服务未运行时启动；独立端口 12281–12284。
./scripts/start_bamos_services.sh
# 查看服务加载情况：
tmux list-windows -t bamos_vlfm_models

# 每次自动创建新输出目录，拒绝覆盖已有运行。
./scripts/run_baseline.sh
./scripts/run_bamos_shadow.sh
./scripts/run_bamos_active.sh

# Phase 1 复现：信念观察器开启，信息增益关闭。
BAMOS_CONFIG="$PWD/config/bamos/phase1.json" \
  BAMOS_OUTPUT="$PWD/results/phase1_belief/reproduction" \
  ./scripts/run_bamos_shadow.sh

# 已通过 Shadow 验收后的三模式、三个额外漏检率的串行五 episode 配对实验。
/home/carl/miniforge3/envs/vlfm/bin/python scripts/run_paired_experiments.py \
  --label reproduction --miss-rates 0.0 0.2 0.4

# 数值与原策略路径集成回放测试；仿真证据另见 results/，这些测试不替代 Habitat。
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
  /home/carl/miniforge3/envs/vlfm/bin/python -m unittest discover -s test/bamos -v
python scripts/audit_bamos_isolation.py
```

服务启动脚本在端口或同名 tmux session 已占用时拒绝启动；不停止其他进程。所有评估串行使用 GPU 0。数据集、模型权重通过链接读取；源码、Git 对象、运行锁、YOLO traced cache、日志、视频、checkpoint 目录均独立。原环境中的第三方依赖可继续从原有安装位置读取，`vlfm` 的全部实际模块必须属于本工程。

脚本默认 3 个固定 HM3D val episode；五 episode 使用：

```bash
./scripts/run_bamos_active.sh \
  habitat.dataset.data_path="$PWD/results/fixtures/hm3d_five.json.gz" \
  habitat_baselines.test_episode_count=5
```

固定切片取自 `4ok3usBNeis` 官方 val shard 的前五项。当前 Habitat loader 按 shard 内顺序重编号为 0–4，原始 JSON 中的 episode_id 多为 0；实际编号、类别与来源索引保存在 `results/fixtures/manifest.json`。没有按算法结果筛选 episode，样本仅来自一个场景，不能用来论证泛化或统计显著提升。

## 配置与输出

`config/bamos/phase1.json`、`shadow.json`、`active.json` 为独立配置。`BAMOS_CONFIG` 指定文件；`BAMOS_MODE`、`BAMOS_SEED`、`BAMOS_MISS_RATE` 可作进程级覆盖。配置支持 enabled、mode、detection_probability、false_positive_probability、belief_resolution、observation_deduplication、information_gain_enabled、fusion_lambda、miss_injection_rate、random_seed；其余几何与去重参数见 `vlfm/bamos/config.py`。

默认假设 eta_t=0.5、eta_f=0.01、分辨率 0.5m、lambda=0.3。这些是测试假设，未标定。漏检注入按 seed/scene/episode/frame/instance 的哈希在原检测结果进入策略前丢弃检测；三个模式使用相同机制，BAMOS 无法获得丢弃前的信息。额外漏检率不等于检测器总漏检率。

每次运行保存配置、实际 import 路径、动作序列、Success/SPL、步数、路径长度、首次报告检测、GPU 内存采样峰值。最终评估从 Habitat SPL 已累积的距离计数器读取完整三维路径（含末步）；早期 Phase 0/1 记录使用水平 GPS 样本距离。GT 不进入搜索算法，`first_true_detection_step` 没有真实实例核验时保持 null。完整策略计时与检测/排序段计时分别记录，GPU 数值包括同 GPU 上的专属服务。

Shadow/Active 另保存 `observations.jsonl`、`rankings.jsonl` 和 `maps/*.npz`；每 25 帧及正检测时存 RGB-D、原 Occupancy/Value Map、信念、实际可见性、轨迹。视频开启时也将两张新增地图接入原 Habitat 可视化：

```bash
./scripts/run_bamos_active.sh habitat_baselines.eval.video_option='["disk"]'

MPLCONFIGDIR="$PWD/runtime/matplotlib" /home/carl/miniforge3/envs/vlfm/bin/python \
  scripts/visualize_bamos_results.py <运行目录> --output <图表目录>
python scripts/analyze_bamos_views.py <运行目录>
python scripts/compare_bamos_results.py \
  --baseline <baseline目录> --shadow <shadow目录> --active <active目录> \
  --output results/comparison/custom
```

排序逐决策 min-max 归一化，常数映射为 0；IG 恒定/不可用或 lambda=0 时保持原排序。只重排点，返回给原 Frontier 保持阈值和历史判断的仍是原始语义值。日志区分原始/联合首位、经过当前历史保持逻辑的反事实选择和真实选择；反事实不是另一条独立轨迹。预测 yaw 是几何到达方向，未当作实际执行指令；后续观测与预测的差异可由 `view_execution_diagnostics.json` 检查。


原部署 README 作为来源记录保存在 [VLFM_DEPLOYED_README.md](docs/bamos/VLFM_DEPLOYED_README.md)；本工程运行使用上面的隔离启动方式。
