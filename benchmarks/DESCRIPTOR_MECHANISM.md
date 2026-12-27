# A/B 描述子机制评估（现有 checkpoint，无需重训）

入口：`python -m benchmarks.compare_descriptors`。

本工具固定图像、深度 GT、特征网格、候选数量和采样索引，分别运行 A/B descriptor。
不使用 detector，不按模型的匹配置信度筛选点，不做正样本 cap，也不计算 AUC。
保持原训练、mega_1500.py 与现有结果不变；输出目录必须是新目录，避免覆盖已有结果。

## 输入与运行

1. `--weights-a` / `--weights-b`：descriptor 阶段选中的 Lightning checkpoint（例如 seed0 的 A 索引15、B索引12）。用实际 checkpoint 路径替换示例，不能填 detector checkpoint 后将结果解释成 descriptor 阶段证据。
2. `--data-root`：原始 MegaDepth_v1 根目录，必须同时具有 RGB 与深度 H5。单独的仅含 RGB 的 mega_1500 测试副本不足以计算几何 GT。
3. `--indices`：包含 image_paths、depth_paths、intrinsics、poses、pair_infos 的 0022 scene-info NPZ，图像路径必须对应数据根目录。
4. `--pairs-from`：mega_1500.py 使用的三个测试 NPZ，只用来限制图像对，不要求具有 depth_paths。程序通过路径匹配到几何索引中的同一有向图像对；正常全量运行若有图像对找不到会报错并输出 missing_pairs.json，不会静默替换成其他图像对。省略此项时评估 --indices 中全部图像对。

PowerShell 示例（路径需要替换；在仓库根目录执行）：

```powershell
python -m benchmarks.compare_descriptors `
  --weights-a "D:/runs/A/descriptor/selected.ckpt" `
  --weights-b "D:/runs/B/descriptor/selected.ckpt" `
  --data-root "D:/datasets/MegaDepth_v1" `
  --indices "D:/datasets/train_data/megadepth_indices/scene_info_0.1_0.7/0022.npz" `
  --pairs-from "D:/datasets/megadepth_test_1500/0022_0.1_0.3.npz" "D:/datasets/megadepth_test_1500/0022_0.3_0.5.npz" "D:/datasets/megadepth_test_1500/0022_0.5_0.7.npz" `
  --output "results/descriptor_mechanism/seed0" `
  --device cuda --image-size 1600 --max-points 4096 --block-size 512 `
  --cap 0.85 --seed 0 --save-point-values
```

先用相同命令增加 `--max-pairs 3`，并换一个新输出目录，完成真实数据 smoke test，再跑全量。
如果 GPU 显存不足，可先降低 `--block-size`；降低 `--max-points` 会改变候选集合难度，因此需固定该参数重新比较 A/B。
两个 checkpoint 都通过项目 build() 严格加载；Lightning checkpoint 默认复用自身 model_config；纯 state_dict 需要显式提供对应的 `--config-a` / `--config-b`。模型 stride 必须相同，否则明确报错。

## GT 与采样

复用 src.dataset.utils.warp 的深度插值、遮挡/深度一致性、内参、位姿、bbox 与像素坐标约定。
沿用训练的双向重投影误差 < 1.5 像素与等长一对一特征网格候选协议；显式检查源/目标各自边界并确定性去重，支持矩形及两图尺寸不同。

本工具不直接调用 spvs_coarse：该函数的查找表使用目标图尺寸保存源坐标，并捕获所有异常，对不同尺寸图像可能静默返回零匹配。这里复用其底层几何与监督规则，显式完成边界检查、稳定去重，非预期几何错误会抛出；只有 EmptyTensorError 被视作没有有效 GT。

坐标取整数特征格并在该格直接提取描述子，与训练的采样方式一致；不使用 detector 的亚像素插值。非对角候选沿用训练负样本定义，没有额外的空间邻域 false-negative 屏蔽；密集近邻存在监督歧义，解读结果时应保留此限制。

每对先生成共同 GT，再用基于 pair 路径 SHA256 与 --seed 的 CPU Generator 选最多 4096 点。与模型输出无关，GT 及采样索引会保存。最少需要30个对应点（可用 --min-points 修改，至少2个）；不足的整对对 A/B 同时跳过。统计仅针对共同保留的候选，不代表整张图的检出率。更改种子、候选数量、分辨率会改变协议。

## 输出与解释

- `manifest.json`：参数、checkpoint 与索引 SHA256、stride、PyTorch 版本。
- `gt/*.npz`：共同 GT 浮点特征坐标、采样索引及图像名；A/B 使用同一候选顺序。
- `pairs.csv`：逐图像对 A/B 指标、B-A 配对差值。图像对 ID、几何索引路径也保留。
- `summary.json`：点加权总统计、图像对等权均值、逐点 B-A 差值的均值/P10/P50/P90。总 gap 分位数从汇总后的全部点计算，并非平均各图像对的分位数。
- `skipped_pairs.json`：有效深度 GT 不足的图像对。
- `missing_pairs.json`：请求但几何索引未提供的图像对；smoke-test 下也包含未运行的图像对。
- `point_values/*.npz`（--save-point-values）：每个点的指标，与同 ID 的 gt 文件逐行对齐。

主指标：

| 名称 | 定义 |
|---|---|
| positive_cosine | L2归一化后 GT 正样本相似度，不乘20 |
| negative_row / negative_col | 排除 GT 对角后的行/列最难负样本 |
| hard_negative_cosine | 两个方向最难负样本的较大值 |
| gap_row / gap_col | 正样本减对应方向最难负样本 |
| gap_min | min(gap_row,gap_col)，提供均值与P10/P50/P90 |
| gap_min_positive | gap_min > 0 的比例，严格大于 |
| top1_row / top1_col | 正确 GT 为该行/列 argmax 的比例 |
| mnn_correct | GT 同时为行列 argmax 的比例，即GT MNN召回率 |
| mnn_predicted | 以每个源点计，存在互选预测的比例 |
| mnn_precision | 正确GT互选数量 / 全部互选预测数量；无预测为null |
| at_or_above_cap | 正样本 >= 0.85 的比例；仅统计，不截断 |

argmax 平局按最小候选索引处理；严格 gap>0 不计平局，所以它与 MNN GT正确比例在平局时可能不同。
分块计算相似度，GPU相似度临时空间约 block_size * N，不构造完整 NxN。全局精确分位数需要在CPU保留逐点指标；数据量很大时需关注主机内存。

先比较 summary 中 B-A 的 gap_min、gap_min_positive、top1 与 mnn_correct/mnn_precision。
正样本相似度降低本身不算成功；负样本下降也应同时看 gap 与排序。
图像对等权结果与点加权结果都应报告，避免 GT 多的图像对主导结论。
这里没有显著性检验，也没有自动将指标变化解释为 AUC 增益的原因。

## 验证

```powershell
python -m pytest tests/test_descriptor_ranking.py tests/test_descriptor_loss.py -q -p no:cacheprovider
```

测试包含分块/完整矩阵一致性、正确与错误互选、平局、无效描述子、矩形不同尺寸深度GT、无深度回退、确定性种子、导出全流程及已有目录保护。导出流程使用合成数据测试，不是真实数据性能结果。
真实数据运行需要 MegaDepth 的图像、深度和匹配索引，以及模型权重和项目训练依赖（包括 yacs）。合成测试结果不能替代真实数据评估。

更新：--indices 和 --pairs-from 支持目录（按名称排序读取该目录直接包含的全部 *.npz，并去重）。若目录含多个场景，应显式指定0022文件或用 --pairs-from 限定测试图像对。输入路径与输出目录检查在模型加载前执行。
