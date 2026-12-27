# 单张图像关键点可视化

在项目根目录执行以下命令。输出图像保留输入图像的原始分辨率，默认使用红色圆点；不进行图像匹配、几何估计或位姿估计。若模型的官方接口同时计算描述子，本工具会调用该接口，但只绘制关键点。

`--method posa` 用于 PosA；旧命令 `--method ours` 仍然可用。

## 一次运行所有方法

```cmd
python -m benchmarks.visualize_only_keypoint.visualize --method all --image "D:/your_data/image.jpg" --device cuda --resize 1600 --max-keypoints 2048
```

每个模型都在单独的 Python 进程中运行，避免官方仓库中相同模块名互相冲突。某个模型失败时会继续处理其他模型，最后列出失败的方法。`all` 使用当前 Python 环境：RIPE++ 和 TraqPoint 的 DINOv3 需要 Python 3.10 或更高版本。当前项目的 `sdr` 是 Python 3.9，因此如使用 `sdr`，需要切换到具有相同推理依赖的 Python 3.10+ 环境单独运行这两种方法。

## 逐个模型运行

下列命令使用同一个输入图片。只需将路径替换为你的图片：

```cmd
python -m benchmarks.visualize_only_keypoint.visualize --method rdd --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method ripe --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method ripepp --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method traqpoint --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method ours --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method disk --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method xfeat --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method alike --image "D:/your_data/image.jpg" --device cuda
python -m benchmarks.visualize_only_keypoint.visualize --method superpoint --image "D:/your_data/image.jpg" --device cuda
```

## 权重和配置

默认路径：

| 方法 | 本机默认权重 |
| --- | --- |
| RDD | `third_party/weights/rdd/rdd.pth` |
| RIPE | `third_party/weights/ripe/ripe_weights.pth` |
| RIPE++ | `third_party/weights/ripepp/ripe++.ckpt` |
| TraqPoint | `third_party/weights/traqpoint/traqpoint_best.pth`；还需要 `third_party/traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth` |
| PosA | `checkpoints/rdd-epoch=00-auc@10=0.589.ckpt` |
| DISK | 本机 PyTorch Hub 缓存中的 `checkpoints/depth-save.pth` |
| XFeat | `third_party/accelerated_features/accelerated_features/weights/xfeat.pt` |
| ALIKE-N | `third_party/ALIKE/models/alike-n.pth` |
| SuperPoint | 本机 PyTorch Hub 缓存中的 `checkpoints/superpoint_v1.pth`；缓存不存在时使用项目中 SuperGlue 附带的同名权重 |

项目中已有多个你的 checkpoint，可以显式指定：

```cmd
python -m benchmarks.visualize_only_keypoint.visualize --method ours --image "D:/your_data/image.jpg" --ours-weights "checkpoints/rdd-200scenes-iter16-epoch=00-auc@10=0.598.ckpt" --device cuda
```

如果 checkpoint 未保存 `model_config`，加上训练所用的 YAML，例如 `--config configs/descriptor_g_u_pvgr_utility.yaml`。`--method all` 同样支持 `--ours-weights` 和 `--config`。对于任意单个方法，也可通过 `--weights PATH` 覆盖该方法的默认权重。

## 输出和可选参数

默认保存在 `results/visualize_only_keypoint/`，可用 `--output-dir` 更换。每个模型产生：

```text
image_ours.png   原图上绘制的关键点
image_ours.npz   keypoints_xy，原图坐标 (x, y)
image_ours.json  输入尺寸、推理尺寸、权重路径和关键点数量
```

再次使用相同图片名、方法名和输出目录时，会覆盖对应的三个文件。

常用参数：`--resize 1600` 控制推理图像长边（`0` 表示原始尺寸）；`--max-keypoints 2048` 设置最多关键点数；`--radius 3` 设置原图上圆点半径；`--color green` 或 `--color "#00ff00"` 可更换颜色；`--device cpu` 可使用 CPU。模型各自使用自己的检测阈值和 NMS，因此返回点数可能不同或少于上限；关键点坐标根据实际缩放比例映射回原图。

默认 ALIKE 使用 `alike-n`；可用 `--alike-variant alike-t`、`alike-s` 或 `alike-l` 选择项目已有的其他权重。比较模型时请保持同一个输入、`--resize` 和 `--max-keypoints`，并记录各模型的检测参数；本工具输出的是可视化，不是关键点正确率或匹配精度。
