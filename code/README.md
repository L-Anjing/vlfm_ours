# 实验代码

从仓库根目录执行以下命令。原有实验输出位置保持不变，已有结果不迁移。

| 原入口 | 当前入口 |
| --- | --- |
| `scripts/test_human_insertion.py` | `code/human_insertion/insertion.py` |
| `scripts/human_placement_editor.py` | `code/human_insertion/human_placement_editor.py` |
| `scripts/test_thermal_mobilesam.py` | `code/thermal/thermal_mobilesam.py` |
| `scripts/test_thervideo_yolo26.py` | `code/thermal/thervideo_yolo.py` |
| `scripts/test_thervideo_mobilesam.py` | `code/thermal/thervideo_mobilesam.py` |

`code/` 按实验项目分类；仓库的 `test/` 平铺自动化测试；`scripts/` 保留原版 VLFM 启动、评估和结果统计工具。直接执行 Python 文件，不将 `code` 当成 Python 包，以免与标准库的 `code` 模块冲突。

## 人物插入

本机安装了 Habitat 的环境名为 `vlfm`。

```bash
conda activate vlfm
python code/human_insertion/insertion.py --help
python code/human_insertion/insertion.py render --pose standing --frames 33 --output /tmp/vlfm-human-check
python code/human_insertion/human_placement_editor.py --help
python code/human_insertion/human_placement_editor.py
```

编辑器需要图形桌面。渲染脚本默认使用 `data/humans/selected/` 中的人物和 `data/scene_datasets/hm3d/` 中的场景。已有非空结果目录会被拒绝覆盖；重复验证时选择新的 `--output`。

## 热成像

保留现有的分环境运行方式：TherVideo 的生成步骤在 TherVideo 环境执行，YOLO26 的检测步骤在原 YOLO 环境执行，MobileSAM 在 `vlfm` 环境执行。此次整理没有合并环境或更改实验逻辑。

```bash
python code/thermal/thervideo_yolo.py generate --help
python code/thermal/thervideo_yolo.py detect --help
python code/thermal/thervideo_mobilesam.py --help
python code/thermal/thermal_mobilesam.py --help
```

## 资产与运行文件

- `weights/`：按模型分目录，原 `data/weights/yolo26m/` 在 `weights/yolo26/yolo26m/`。
- `third_party/`：外部项目源码；保留各项目内部目录和安装产物。
- `backups/`：旧 `.bak`、`.before_*` 文件，按原相对路径保存；`backups/archives/eigen.zip` 是 Eigen 源码压缩包。
- `runtime/lockfiles/`：模型服务请求锁；`runtime/yolov7/`：YOLOv7 生成的 traced model。
- `data/versioned_data/`：实际 HM3D 数据；`data/scene_datasets/hm3d` 是指向它的链接。
- `tb/`：原 TensorBoard 日志，本次与 `outputs/` 一样保留原位。

全部迁移映射见 `docs/layout-migration.json`。其中哈希记录文件刚移动、尚未修改路径时的内容。第三方 YOLOv7 的 `TracedModel` 增加了可选 `trace_path` 参数，由 VLFM 指定运行缓存位置，避免重新在根目录生成 `traced_model.pt`。

本机已经应用此修改。重新克隆 YOLOv7 后，在仓库根目录执行 `git apply --directory=third_party/yolov7 docs/patches/yolov7-runtime-cache.patch` 恢复它；补丁随本项目保存。

## VLFM

```bash
conda activate vlfm
pip install -e . --no-deps --no-build-isolation
./scripts/launch_vlm_servers.sh
python -m vlfm.run
```

先等待模型服务加载完成，再运行评估。项目根目录和数据集位置未变；权重路径已同步修改到 `weights/`。启动脚本支持 `MOBILE_SAM_CHECKPOINT`、`GROUNDING_DINO_CONFIG`、`GROUNDING_DINO_WEIGHTS`、`YOLOV7_WEIGHTS` 环境变量覆盖。
