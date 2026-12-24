# VLFM × Predictive Visual Exploration

### 语义引导 · 离散动作导航 · LiDAR 几何前瞻 · 历史搜索记忆

Habitat HM3D · RGB-D · MID-360-like simulated LiDAR · N3-B2 · BAMOS-inspired Evidence

[系统架构](#系统架构) · [快速开始](#快速开始) · [方法与边界](#方法与边界) · [代码布局](#代码布局) · [研究状态](#研究状态)

本项目基于 VLFM，研究未知室内环境中的目标导航与同类别多实例持续搜索。通过 RGB-D 维持导航地图和语义价值，通过独立模拟 LiDAR 获取相机尚未覆盖的几何结构，再沿离散动作规划器预测的相机轨迹评价未来视觉收益。

当前为研究实现。性能结论需要固定任务、相同预算和独立 GT 核验支持，不能将模块接入或单个成功回放解释为稳定性能提升。

## 系统架构

```mermaid
flowchart LR
    RGBD[真实 RGB-D] --> Map[原始 VLFM 导航地图]
    RGBD --> Value[BLIP-2 语义 Value Map]
    Map --> Frontier[原始 Frontier 候选]
    Frontier --> Planner[N3-B2 离散动作候选规划]
    LiDAR[MID-360-like 模拟 LiDAR] --> Geometry[独立 LiDAR BEV]
    Planner --> Prediction[未来相机沿途可见范围]
    Geometry --> Prediction
    RGBD --> Memory[相机覆盖与历史观测质量]
    Prediction --> Gain[去重后的剩余视觉收益]
    Memory --> Gain
    Value --> Selection[语义排序与有界几何辅助]
    Gain --> Selection
    Selection --> Execution[N3-B2 实际执行]
```

LiDAR 几何地图与 RGB-D 导航地图独立。LiDAR 不生成正式 Frontier，不为导航器提供额外可通行空间。在线规划不读取 GT、NavMesh、真实未来位姿或未来深度。

## 快速开始

### 1. 准备环境

沿用原始 VLFM 的 Habitat、HM3D、模型权重和依赖安装流程，参见 [VLFM](https://github.com/bdaiinstitute/vlfm)。数据集、权重、历史运行配置和模型服务需要在本地准备，这些资产不随仓库分发。

当前实验脚本沿用工作站 Conda 环境。迁移时先检查 `scripts/run_predictive_v23.sh` 中 Python 路径、CUDA 设备、PYTHONPATH，以及历史配置和任务文件位置。此入口依赖本地历史实验资产，尚非全新克隆后的一键复现包。

复用已有模型服务的端口为 12181–12184。执行前确认服务与 GPU 可用，脚本不应启动或终止他人的模型服务。

### 2. 小规模真实闭环验证

在工程根目录执行，输出目录必须为新目录。

```bash
bash scripts/run_predictive_v23.sh run.py \
  single E 7 runtime/predictive_v23/manual_smoke 35
```

`single` 为单目标任务，`E` 为沿途 Binary 几何辅助，`7` 为冻结任务索引，最后一个参数为动作预算。

### 3. 后台批量实验

先核对 `scripts/predictive_v23/pipeline.py` 中的任务、输出目录和恢复逻辑。仅在没有同一批次运行时启动。

```bash
tmux new-session -d -s predictive_v23 \
  'bash scripts/run_predictive_v23.sh pipeline.py > results/predictive_v23/pipeline.log 2>&1'

bash scripts/predictive_v23/status.sh
tmux attach -t predictive_v23
```

结果完整性以逐任务记录及后处理错误清单为准。`FINAL_STATUS.json` 表示流水线退出，不能单独证明所有实验、评价和视频均成功。

## 方法与边界

| 组件 | 作用 | 主要实现 |
|---|---|---|
| VLFM | 原始语义价值、地图融合、Frontier | `vlfm/policy/`、`vlfm/mapping/` |
| N3-B2 | 已知 RGB-D 安全区域上的离散动作规划 | `vlfm/navigation/discrete_b2.py` |
| LiDAR | 五方向深度渲染生成独立模拟回波 | `vlfm/lidar/sensor.py` |
| 几何预测 | 当前地图上的未来相机可见性查询 | `vlfm/lidar/`、`vlfm/lidar_b/` |
| 候选评价 | 无副作用规划、覆盖去重、语义融合 | `vlfm/predictive_exploration/` |
| 实例搜索 | 实例记忆、独立报告和持续探索 | `vlfm/search_v2/` |

首轮候选评价使用前 5 个有效语义候选及最多 10 个预测动作。语义 Tie-break 的竞争范围为 0.01，有界奖励采用 `V + 0.015 G / (G + 5)`，面积单位为平方米。参数属于固定实验假设。

模拟 LiDAR 使用 360° 水平视场、约 −7° 至 +52° 垂直视场及 20 m 建图量程。它是 MID-360-like 几何近似，未复现真实设备扫描物理与反射率模型。

当前 V2.3 累计记忆采用 BEV 相机覆盖上的距离、角度质量代理与位姿分组去重，尚非历史分高度 Surface Evidence 的原样接入。Q 未标定为检测概率，E 不是目标存在后验。Binary 与 Accumulated 的收益差异仍需实际动作和配对结果验证。

## 研究状态

V2.3 已执行真实 Habitat 单目标及多实例实验。初始批次出现多实例任务索引和视频工具路径问题，相关失败必须保留并核验，不能将运行完成数直接视为有效评测规模。README 不据不完整配对结果宣称算法优于基线。

GT 仅在独立离线评价端用于目标核验。多实例报告与最终 STOP 分离，机器人不知道真实目标总数。历史算法、诊断工具与其他实验性模块保留，具体研究入口通过独立脚本启用。

## 代码布局

```text
vlfm/
├── policy/                   # VLFM 策略与实验接入
├── mapping/                  # 原始导航与语义地图
├── navigation/               # PointNav 辅助及离散动作规划
├── lidar/                    # 模拟传感器、几何地图、可见性预测
├── lidar_b/                  # 独立 BEV 前瞻
├── predictive_exploration/   # V2.3 候选轨迹与收益融合
├── search_v2/                # 表面证据与多实例记忆
└── bamos/                    # 历史概率建模与评价支持
scripts/predictive_v23/       # 实验、恢复、评价与视频入口
```

数据集、模型权重、runtime、results、archives 与 MP4 不纳入本次代码发布。保留上游许可证和版权说明。README 组织参考 [FAST-LIO × TerrainMinco](https://github.com/L-Anjing/fastlio_minco)。
