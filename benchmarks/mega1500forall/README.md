# MegaDepth-1500 多模型评估

本目录的 `run.py` 调用项目的 `benchmarks/mega_1500.py` 中 `MegaDepthPoseMNNBenchmark`，复用图像对顺序、相机内参、GT 相对位姿、OpenCV 相对位姿估计、AUC@5/10/20 和逐对诊断。原评估脚本不受修改。

## 评估范围

`--scene all` 默认使用原脚本的五个索引文件，共 **1500 对**：0015 的两个 overlap 区间和 0022 的三个 overlap 区间，各 300 对。`--scene 0022` 只测试其中 900 对；`--scene 0015` 只测试 600 对。两者不应标为完整 MegaDepth-1500。

注意：如果你的模型训练使用过 0022，该场景的测试结果不能解释为未见场景泛化。进行论文对比时，应注明每个方法使用的训练数据，以及是否在验证或测试图像上选择过 checkpoint。

## 环境和权重

支持 `disk`、`xfeat`、`superpoint`、`aliked`、`rdd`、`ripe`、`ripepp`、`traqpoint`、`dedodev2`、`upal`，另可选 `posa`（`ours` 为兼容别名）。每次运行一个模型，避免官方代码中同名 `src` 模块冲突。

建议使用 Python 3.10 或更高版本的新环境。以下示例使用本机测试过的 PyTorch 2.6 / CUDA 12.4 组合；如果驱动或系统不同，请先按 [PyTorch 官方安装说明](https://docs.pytorch.org/get-started/previous-versions/)选择兼容版本：

```cmd
conda create -n mega1500 python=3.11 -y
conda activate mega1500
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r benchmarks/mega1500forall/requirements.txt
```

已有 `sdr` 环境是 Python 3.9：RIPE++、TraqPoint 的 DINOv3 及 UPAL 需要 Python 3.10+；DeDoDe 还需要 `einops`。也可在兼容环境里单独运行这些方法。UPAL 点特征评估不调用线段检测，因此不需要安装 `points-lsd`。

脚本默认查找以下本机权重，不会在推理过程中自动下载：

| 方法 | 权重 |
| --- | --- |
| DISK | PyTorch Hub 缓存 `checkpoints/depth-save.pth` |
| XFeat | `third_party/accelerated_features/accelerated_features/weights/xfeat.pt` |
| SuperPoint | PyTorch Hub 缓存 `checkpoints/superpoint_v1.pth` |
| ALIKED-N16 | PyTorch Hub 缓存 `checkpoints/aliked-n16.pth` |
| RDD、RIPE、RIPE++、TraqPoint | `third_party/weights/<method>/` 对应文件 |
| TraqPoint DINOv3 | `third_party/traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth` |
| DeDoDe-v2 | `third_party/weights/dedode/dedode_detector_L_v2.pth` 和 `dedode_descriptor_B.pth` |
| UPAL | `third_party/upal_official/weights/upal.tar` |
| PosA | `checkpoints/rdd-epoch=00-auc@10=0.589.ckpt` |

DeDoDe-v2 使用官方 **v2 L 检测器 + B 描述子**。UPAL 使用官方权重和点分支，不使用线段匹配。使用 `--weights` 可替换单个模型的主要权重，DeDoDe 描述子另用 `--descriptor-weights`。你的 checkpoint 若没有嵌入模型配置，需用 `--config` 指定训练配置。

新增源码与权重来源：

- [DeDoDe 官方源码](https://github.com/Parskatt/DeDoDe)，检出版本 `6d156183f4dc84cd704ae779eebc8350995c5b06`；[v2 检测器](https://github.com/Parskatt/DeDoDe/releases/download/v2/dedode_detector_L_v2.pth) SHA-256 `4113809dd9e0367af013a45fc2255a6b243ff241cd06520d17a65d9e231bdc17`；[B 描述子](https://github.com/Parskatt/DeDoDe/releases/download/dedode_pretrained_models/dedode_descriptor_B.pth) SHA-256 `8eccfc270ec990ced60cd54a434411a47c4c504de13586f596d042e005b3022b`。
- [UPAL 官方源码及仓库内权重](https://github.com/francois141/upal)，检出版本 `26f890e1f6f76e0c363f7862c087b78622196539`；`upal.tar` SHA-256 `a258cd44897b8c6d6ccc5a38c2c548ca64103c78e2e9faf6cf6d97a8facbd4c1`。

## 执行

先用两对图像验证安装和显存。这个命令不是正式的 MegaDepth-1500 结果：

```cmd
python -m benchmarks.mega1500forall.run --model xfeat --scene 0022 --max-pairs 2 --resize 320 --max-keypoints 128 --device cuda --output-dir results/mega1500forall/xfeat_smoke
```

完整测试，默认长边 1600、4096 点、OpenCV，包含全部 1500 对：

```cmd
python -m benchmarks.mega1500forall.run --model xfeat --scene all --device cuda --eval-seed 0 --output-dir results/mega1500forall/xfeat_full
```

把 `xfeat` 改为其他模型名，并为每个模型指定不同的新输出目录。在 Windows **cmd** 中，也可逐个顺序运行（先确认所有方法所需环境可用）：

```cmd
for %m in (disk xfeat superpoint aliked rdd ripe ripepp traqpoint dedodev2 upal) do python -m benchmarks.mega1500forall.run --model %m --scene all --device cuda --eval-seed 0 --output-dir results/mega1500forall/%m
```

在 `.bat` 文件中，将 `%m` 改成 `%%m`。如需只测试 0022，替换为 `--scene 0022`。选择自己的权重示例：

```cmd
python -m benchmarks.mega1500forall.run --model ours --weights "checkpoints/rdd-200scenes-iter16-epoch=00-auc@10=0.598.ckpt" --scene 0022 --device cuda --eval-seed 0 --output-dir results/mega1500forall/ours_0022
```

输出目录必须不存在；不会覆盖已有结果。如果某次执行失败而留下不完整目录，请换一个新目录。`pairs.csv/json` 为逐对结果，`summary.json/csv` 为整体和 overlap 分组 AUC 及匹配、内点统计，`scene_auc.json` 汇总 0015 和 0022 各自的 AUC；`manifest.json` 记录权重及索引 SHA-256、模型、参数、输入尺寸和匹配策略，`result.json` 包含 AUC 小数。AUC 显示为百分数时乘 100。

## 匹配与可比性

默认对所有模型采用统一的 Dual-Softmax：逆温度 20、阈值 0.01，和项目原来的 RDD 流程一致；非 RDD 描述子先做 L2 归一化。可以改用 `--matcher mnn --mnn-threshold 0.0` 做互相最近邻比较。两种匹配规则的结果不要混作同一组对比。

RDD/PosA 保持项目 `PosAHelper` 的 OpenCV **BGR** 输入顺序，其余模型使用 RGB，符合各自接口；输入大小同原代码将长边缩到 1600，再向下取整为 32 的倍数，匹配坐标映射回原图。固定 `--eval-seed 0` 可让每对图像的 OpenCV 随机种子一致。AUC 使用原项目的 0.5 像素阈值换算方法和置信度 0.99999；估计失败的图像对保留为失败，不从 AUC 分母剔除。

各论文可能使用不同分辨率、点数、匹配器、描述子版本和 RANSAC 设置。本目录输出是**统一的本项目协议**，不能直接当作论文官方数字。项目原脚本的 `scale_intrinsics` 不启用。

RDD、TraqPoint 的 Deformable Attention 若没有编译 CUDA 扩展会使用慢速回退；这会显著影响运行时间。大图、4096 点及 Dual-Softmax 可能耗尽本机显存，可以先减少 `--resize`/`--max-keypoints` 排错，但改变配置后的 AUC 不应与默认设置混合比较。
