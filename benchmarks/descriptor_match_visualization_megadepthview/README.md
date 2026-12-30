# MegaDepth-View 图像对匹配可视化

从 `hard_indices.npz` 选择一对图像，使用 `benchmarks/mega1500forall` 的模型和匹配器生成匹配图。此目录独立于原来的 `descriptor_match_visualization`，不改动训练或其他基准代码。

已识别本机数据位于 `datasets/megadepth_view/megadepth_view/`，脚本默认也接受外层的 `datasets/megadepth_view`，自动寻找内层 `images/` 和 `hard_indices.npz`。该索引目前有 1487 对；编号从 **0** 开始。脚本同时兼容索引中的 `intrisinic` 拼写和 `intrinsic` 拼写。

## 执行

在项目根目录执行，例如对第 0 对图像运行 RDD：

```cmd
python -m benchmarks.descriptor_match_visualization_megadepthview.visualize --model rdd --pair-index 0 --device cuda --resize 1600 --max-keypoints 4096
```

换成 `ripe`、`ripepp`、`traqpoint`、`dedodev2`、`upal`，或已有的 `disk`、`xfeat`、`superpoint`、`alike`、`aliked`、`ours` / `posa` 即可。`alike` 与 `aliked` 是不同模型。DeDoDe 使用 **v2 L 检测器 + B 描述子**，UPAL 使用点分支，不使用线段匹配。

你的模型可以选择 checkpoint：

```cmd
python -m benchmarks.descriptor_match_visualization_megadepthview.visualize --model ours --pair-index 0 --ours-weights "checkpoints/rdd-200scenes-iter16-epoch=00-auc@10=0.598.ckpt" --device cuda
```

还可通过索引中两张图的文件名或路径选择图像对，顺序与输入相反时会同步交换两张图的相机参数：

```cmd
python -m benchmarks.descriptor_match_visualization_megadepthview.visualize --model xfeat --pair-index 0 --image0 "1357199615_feaf87b03e_o.jpg" --image1 "3186900279_1696bfbb1f_o.jpg" --device cuda
```

两张图必须组成索引中的一对，才能取得相机位姿并计算误差；若同一图像对出现多次，可以同时指定 `--pair-index` 选择相应标注。路径参数仅用于匹配索引中的文件名；实际图像从 `data-root/images` 读取。查看其他数据集位置可用 `--data-root` 和 `--index-file`。

所有模型依次运行同一对图像（每个模型各启动一个进程；`ours` 和 `posa` 是同一方法，只运行一次）：

```cmd
python -m benchmarks.descriptor_match_visualization_megadepthview.visualize --model all --pair-index 0 --device cuda --ours-weights "checkpoints/rdd-200scenes-iter16-epoch=00-auc@10=0.598.ckpt"
```

任何模型失败时会继续执行其余模型，最后列出失败项。每种方法支持使用 `--weights` 替换主要 checkpoint；DeDoDe 描述子权重可通过 `--descriptor-weights` 指定。PosA checkpoint 若不包含架构配置，传入 `--config configs/你的配置.yaml`。所有模型默认使用 `benchmarks/mega1500forall/extractors.py` 中的本机权重，ALIKE 默认使用 `third_party/ALIKE/models/alike-n.pth`。

## 输出

默认在 `results/descriptor_match_visualization_megadepthview/<model>/` 生成：

- `pair_000000.png`：两张原始图像并排，绿色为满足 GT 极线约束的匹配，红色为不满足的匹配；标出匹配数、精度、相对位姿误差、RANSAC 内点数，以及整对图像的匹配调用耗时。
- `pair_000000.npz`：原图坐标 `points0_xy`、`points1_xy`，匹配置信度、逐点极线误差及判断结果。
- `pair_000000.json`：对应图像、权重、匹配参数、统计和位姿误差。位姿失败时误差为 `null`，匹配图仍然保存。

默认最多显示 400 条匹配线。选取线条时兼顾正确和错误匹配，因此图上两种颜色的比例不一定等于实际比例；标题、JSON 的统计和位姿估计始终使用全部匹配。使用 `--max-draw-matches 0` 显示全部线条。为保护已有结果，默认不覆盖已存在的文件；更换 `--output-dir` 或显式使用 `--overwrite`。

图上的“正确”采用与项目原评估一致的 GT **归一化平方对称极线误差 < 1e-4**（可通过 `--epi-threshold` 修改）。这是几何一致性判断，不等同于有深度验证的真实像素对应：在极线上但对应错误的点仍可能标绿。位姿误差分别报告旋转误差、平移方向误差和两者的最大值；估计失败不会被当成 0°。

默认匹配协议是 Dual-Softmax、逆温度 20、阈值 0.01，和 `mega1500forall` 相同；可选择 `--matcher mnn --mnn-threshold 0.0`。`--resize`、`--max-keypoints`、匹配器、阈值和测试图像会影响结果，比较各模型时请保持一致。图像对耗时包含预处理、两张图的检测描述和匹配，不含读图、位姿和绘图，且没有预热，不是严格的单图 inference 性能基准。

RIPE++、TraqPoint 的 DINOv3 及 UPAL 需要 Python 3.10+；现有 `sdr` 是 Python 3.9。建议使用已经具备 PyTorch/CUDA 的兼容环境并安装 `benchmarks/mega1500forall/requirements.txt`；具体权重和环境说明见该目录的 README。图像过大或显存不足时，可以先用 `--resize 320 --max-keypoints 128` 做功能检查，再恢复正式参数。

## 在所有图像对中筛选可视化样例

`rank_pairs.py` 用 PosA checkpoint 逐条计算索引中的正确和错误匹配数，不估计位姿；匹配与极线阈值默认与上面的可视化脚本一致。示例：

```cmd
python -m benchmarks.descriptor_match_visualization_megadepthview.rank_pairs --weights "checkpoints/rdd-200scenes-iter32-epoch=00-auc@10=0.589.ckpt" --device cuda --resize 1600 --max-keypoints 4096 --output-dir results/megaview_pair_ranking
```

每条索引完成后会写入 `pairs.jsonl`，最终 `ranking.json` 给出按正确数降序、错误数升序排列的去重结果，以及正确数和错误数之间的 Pareto 前沿。`top5_precision_at_least_95_percent` 是精度至少 95% 时按正确数排序的补充结果，其 95% 是可视化筛选条件，并非官方评估阈值。若过程中断，使用同一命令并添加 `--resume` 续跑；脚本会检查 checkpoint、索引和参数是否一致。有失败索引时，不应把排名视为全数据集结果。
