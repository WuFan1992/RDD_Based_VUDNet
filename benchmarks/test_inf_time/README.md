# MegaDepth-1500 单图 inference 计时

在项目根目录运行，每次选择一个模型。读取顺序与 `benchmarks/mega_1500.py` 一致：按五个索引文件顺序、每个 `pair_infos` 顺序、先 image0 后 image1；遇到重复路径只计第一次，选取前 **100 张不同图像**。默认从 0015 开始；若只需 0022，使用 `--scene 0022`。选择的文件路径和逐图时间写入 `images.csv`，不同模型的 `summary.json` 中 `image_list_sha256` 应一致。

```cmd
python -m benchmarks.test_inf_time.run --model xfeat --scene all --device cuda --resize 1600 --max-keypoints 4096 --warmup 10 --output-dir results/test_inf_time/xfeat
```

可选模型：`disk`、`xfeat`、`superpoint`、`aliked`、`rdd`、`ripe`、`ripepp`、`traqpoint`、`dedodev2`、`upal` 和 `posa`（`ours` 为兼容别名）。每次独立进程执行，以避免模型源码中的 `src` 模块冲突。输出目录须为新目录，避免覆盖已有结果。

## 自定义权重

默认路径与 `benchmarks/mega1500forall` 相同；缓存缺失或需要切换 checkpoint 时使用 `--weights`：

```cmd
python -m benchmarks.test_inf_time.run --model superpoint --weights "D:/weights/superpoint_v1.pth" --device cuda --output-dir results/test_inf_time/superpoint
python -m benchmarks.test_inf_time.run --model ours --weights "checkpoints/rdd-epoch=00-auc@10=0.589.ckpt" --device cuda --output-dir results/test_inf_time/ours
python -m benchmarks.test_inf_time.run --model dedodev2 --weights "D:/weights/dedode_detector_L_v2.pth" --descriptor-weights "D:/weights/dedode_descriptor_B.pth" --device cuda --output-dir results/test_inf_time/dedode
python -m benchmarks.test_inf_time.run --model traqpoint --weights "D:/weights/traqpoint_best.pth" --dino-weights "D:/weights/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth" --device cuda --output-dir results/test_inf_time/traqpoint
```

你的 checkpoint 如果没有嵌入架构配置，添加 `--config configs/你的配置.yaml`。TraqPoint 自定义 DINO 权重的文件内容必须是官方 ConvNeXt-Base 对应 checkpoint，文件名可以不同。

## 计时范围

先加载模型和权重，对首张图进行 `--warmup` 次预热，不计入结果；每张图像读取、解码、resize 和传到 GPU 均在计时之前完成。GPU 在计时前后同步，使用 `perf_counter` 测量一次单图检测、关键点筛选及描述子提取的完整调用，包括调用内部必要的 CPU 调度。内部由模型执行的预处理也属于调用时间。不会执行特征匹配或位姿估计。

`summary.json` 的 `total_inference_ms` 是 100 次总时间，`mean_inference_ms` 是总时间除以 100；也记录中位数、p90、模型和 GPU 信息。损坏或不存在的入选图像会报错停止，避免不同模型静默使用不同图片。建议所有模型使用同样的 GPU、环境、`--scene`、`--resize`、点数与预热次数。模型使用各自检测阈值，实际点数可能不同；比较时请同时查看 `mean_keypoints`。UPAL 测量点特征，不做线段检测。不同模型内部计算路径与精度可能不同，结果不是论文官方速度。

RIPE++、TraqPoint、UPAL 需要 Python 3.10+；依赖安装与各模型说明见 `benchmarks/mega1500forall/README.md`。RDD 和 TraqPoint 若 CUDA 扩展未编译会使用较慢的 PyTorch 回退，应在报告时间时注明。
