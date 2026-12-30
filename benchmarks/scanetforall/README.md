# ScanNet-1500 多模型评估

本目录扩展项目已有的 `benchmarks/scannet/evaluate_posa.py`。支持 `disk`、`superpoint`、`aliked`、`rdd`、`ripe`、`ripepp`、`traqpoint`、`dedodev2`、`upal`，也支持 `ours`/`posa` 和 `xfeat`。每次启动一个模型进程。

## 数据、环境和权重

默认数据位置为 `//shr_filer/filer/projects/ARCAD/Data/FanWU/scanet/ScanNet1500`，其中 `test.npz` 和 `scannet_test_1500` 与现有测试脚本共用。其他机器可以用 `--data-root` 和 `--gt-path` 指定位置；Linux 上需使用已挂载的对应目录，不能直接使用 Windows 的 UNC 地址。

使用安装了 PyTorch、CUDA、PoseLib 和项目依赖的 Python 3.10+ 环境。多模型依赖参考 `benchmarks/mega1500forall/requirements.txt`；还需单独安装可用的 PoseLib。请在运行前测试 `python -c "import torch, poselib; print(torch.cuda.is_available())"`：显示已安装并不一定表示 PoseLib 的 C++ 后端可正常加载。

```bash
pip install -r benchmarks/mega1500forall/requirements.txt
pip install poselib
```

本机检查时，`sdr310` 中的 `poselib` 目录只包含 `cp39` 的 Windows 扩展，无法由 Python 3.10 导入；`sdr` 的 Python 3.9 可以导入，但 RIPE++、TraqPoint 和 UPAL 需要 Python 3.10+。在 `sdr310` 中安装与 Python 3.10 匹配的二进制版本后再验证，例如：

```powershell
conda activate sdr310
python -m pip install --force-reinstall --no-deps --only-binary=:all: poselib
python -c "import sys, poselib; print(sys.version); print(poselib.__file__)"
```

如果没有匹配当前 Python 和系统的二进制包，上述安装会报错，需要按 PoseLib 的安装说明构建；不要将其他 Python 版本的 `.pyd` 复制过来。

本目录复用 `benchmarks/mega1500forall` 的模型源码、权重默认路径及接口，不下载权重。缺失时用 `--weights` 指定对应文件。DeDoDe 使用 v2 L 检测器和 B 描述子：`--weights` 指定检测器，`--descriptor-weights` 指定描述子。TraqPoint 还需要已有的 DINOv3 权重；UPAL 只使用点特征。各模型的默认路径见 `benchmarks/mega1500forall/README.md`。PyTorch Hub 缓存依赖当前用户，换机器需要复制权重或显式指定。

## 运行

先用两对图像确认路径与依赖。短测试并非正式 AUC：

```powershell
python -m benchmarks.scanetforall.run --model disk --data-root "//shr_filer/filer/projects/ARCAD/Data/FanWU/scanet/ScanNet1500" --device cuda --max-pairs 2 --ransac-thresholds 1.0 --output-dir results/scanetforall/disk_smoke
```

完整测试例如：

```powershell
python -m benchmarks.scanetforall.run --model disk --data-root "//shr_filer/filer/projects/ARCAD/Data/FanWU/scanet/ScanNet1500" --matcher dual-softmax --device cuda --eval-seed 0 --output-dir results/scanetforall/disk_full
```

把 `disk` 分别改为其他模型名，并为每次运行选择不存在的输出目录。自己的模型请明确指定同一个 detector checkpoint，确保与先前实验一致：

```powershell
python -m benchmarks.scanetforall.run --model ours --weights checkpoints/your_detector.ckpt --data-root "//shr_filer/filer/projects/ARCAD/Data/FanWU/scanet/ScanNet1500" --matcher dual-softmax --device cuda --eval-seed 0 --output-dir results/scanetforall/ours_full
```

如果 checkpoint 未嵌入模型配置，可添加 `--config configs/your_config.yaml`。如需另一种匹配规则，所有模型统一设置 `--matcher mnn --mnn-threshold 0.0`；该结果与 Dual-Softmax 结果分开报告。

## 评估协议

- 读取与原脚本相同的图像对、姿态和内参；原始图像默认 resize 为 **640×480**，内参同步缩放。不会额外按 MegaDepth 的长边 1600 缩放。`--no-resize` 保留原图；某些模型要求尺寸满足自身限制。
- 默认最多 4096 个关键点，Dual-Softmax 逆温度 20、匹配阈值 0.01。部分模型可能因为自身检测规则返回更少的点。外部模型描述子匹配前 L2 归一化；PosA 和 RDD 使用模型原生描述子。PosA/RDD 保持既有 BGR 输入，其余模型使用 RGB。
- 默认 PoseLib，使用原脚本的 0.5 到 6.0 像素阈值扫描，报告三项 AUC 均值最高的结果；每个阈值的完整结果也保留。**在测试集上选择最佳阈值会利用测试集信息**：如果要严格固定协议，所有模型都应提前选定同一个阈值，例如 `--ransac-thresholds 1.0`。
- 可使用 `--pose-estimator opencv` 做内部对比，但不能直接将其视为 PoseLib 协议的结果。`--eval-seed` 设置 PyTorch、NumPy 和逐对 OpenCV 种子；它不保证不同 GPU、库版本或 PoseLib 实现完全确定性。
- 输出目录顶层的 `summary.json` 是各阈值 AUC 和最佳结果，`manifest.json` 记录权重及测试索引 SHA-256、匹配器和其他参数。每个 `ransac_*px` 目录保存逐对 `pairs.csv/json`、匹配和内点统计、失败率、空间覆盖指标及汇总文件。

这是与项目一致的统一评估，并不自动等同各论文的官方测试协议。请记录图像尺寸、点数、匹配器、RANSAC 阈值和权重版本。
