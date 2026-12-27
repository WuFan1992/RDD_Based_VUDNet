# 固定 ALIKED 关键点的匹配阈值扫描

入口：`python -m benchmarks.sweep_fixed_keypoints`。使用各自最终选中的 detector checkpoint 中的 descriptor 分支，不调用自有 detector。
默认扫描 `[0.001, 0.003, 0.01, 0.03, 0.1]`，均为 Dual-Softmax 双向概率乘积阈值，不是 cosine cap，也不是 RANSAC 像素阈值。

## 运行

复用此前 seed0 固定关键点实验的缓存，避免重新运行 ALIKED。权重换成真实的最终模型路径：

```text
python -m benchmarks.sweep_fixed_keypoints --weights-a "你的A最终detector.ckpt" --weights-b "你的B最终detector.ckpt" --data-root datasets/megadepth_test_1500 --keypoints-from results/fixed_keypoints/seed0_check/keypoints --output-dir results/threshold_sweep/seed0_check --device cuda --top-k 4096 --eval-seed 0 --thresholds 0.001 0.003 0.01 0.03 0.1 --max-pairs 3
```

先检查3对图像。成功后删除 `--max-pairs 3`，换新目录 `results/threshold_sweep/seed0_full`，再跑全量。
seed1使用对应最终模型，复用 `results/fixed_keypoints/seed1_check/keypoints`，输出到新目录 `seed1_full`。
评估seed保持0，确保A/B、各阈值使用相同逐图像对OpenCV RNG设置。

--keypoints-from 也接受原实验根目录（自动查找 keypoints/）。缓存必须完整覆盖本次图像；只做3对检查生成的缓存不能用于全量扫描。程序不修改原缓存，缺图或预处理像素不一致会报错。
--top-k需与原缓存相同。更改候选数量需要重新生成共同关键点。
省略 --keypoints-from 会使用原项目ALIKED新建关键点缓存，A完成后冻结给B读取。
--config-a / --config-b 用于缺少 model_config 的权重；正常Lightning checkpoint沿用自身模型配置。

## 计算方式与资源

- 每模型、每张唯一图像只提取一次描述子，保存在 descriptors/A、descriptors/B，float32精度不变。
- 每模型、每对图像只计算一次完整 Dual-Softmax，保存不加阈值（thr=0）的互选候选及置信度到 matches/A、matches/B。
- mutual maxima 与阈值无关，因此对同一候选按 confidence >= threshold 筛选，与直接使用原匹配器对应阈值等价；保留候选顺序和相同分数的平局行为。
- 每个阈值都重新计算位姿，使用相同逐对OpenCV seed。不能复用低阈值的位姿或内点mask。
- 重复扫描阈值不运行ALIKED、descriptor或相似度矩阵，但仍读取图像、匹配缓存并运行几何诊断与RANSAC。
- 缓存会占用磁盘：两份模型、数百张图像的float32描述子可能达到数GB；不会缓存完整NxN相似度矩阵。运行结束后缓存保留供审计，不自动删除。
- 输出目录必须是新目录，既有fixed_keypoints、pose_mechanism和A/B结果不覆盖。

## 输出

- manifest.json：权重/配置/索引指纹、阈值、源关键点缓存及评估设置。
- keypoint_audit.json：A/B及全部阈值的共享关键点覆盖检查。
- threshold_0.001/、threshold_0.003/、threshold_0.01/ 等：每阈值的A/和B/完整pose诊断，以及 comparison.json、paired.csv。
- curves.csv：每模型、每阈值的总体及三个overlap分组指标。包括匹配数量、几何正确率、内点、失败率、AUC等。
- nearest_count.csv：针对B每个扫描点，找A中平均匹配数量最接近的已扫描点。保留各自阈值、数量差、精度及AUC差值。仅根据数量选取，不依据AUC挑选。
- descriptors/、matches/：模型推理与互选置信度缓存。

nearest_count 的 relative_count_difference = (A_mean_matches-B_mean_matches)/max(B_mean_matches,1)。
这个文件是离散扫描点的近似数量对照，不是每对图像严格等量；数量差仍大时，应在相应范围加密阈值，不能直接宣称等量下有收益。不会插值伪造AUC，也不会自动挑选测试集最优阈值。
所有比例与AUC以[0,1]表示；乘100可换成百分比/百分点。

## 分析顺序

1. 先看0.01点能否复现先前fixed_keypoints结果（需要相同权重、关键点缓存、图像对、预处理和eval-seed）。
2. 比较同一阈值下A/B的数量、精度、正确匹配绝对数量和位姿表现。
3. 看数量接近时，A是否能达到B的精度或AUC；不要只挑最好AUC比较。
4. seed0/1分别报告，并结合三个overlap组。当前测试集用于机制探索，后续实际阈值选择应使用独立验证集。

这不是完整精度-召回率曲线：没有ALIKED候选的完整GT对应分母，导出的是精度-匹配数量/正确匹配数量工作点。

## 验证

17项测试通过，覆盖原 sparse DualSoftmaxMatcher阈值等价性、平局、空匹配、只读缓存、描述子跨阈值复用、阈值向benchmark传递与manifest记录、扫描汇总及近似数量对照、完整合成扫描入口。命令帮助、模块编译及diff格式检查通过。
合成测试不代表真实数据上的性能；请结合相应实验的实际输出解释扫描结果。
