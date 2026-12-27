# 固定第三方关键点：比较 A/B 最终模型描述子

入口：`python -m benchmarks.compare_fixed_keypoints`。
此实验使用最终选中的 detector checkpoint 中的 descriptor 分支。checkpoint 会严格完整加载，但模型自身 detector 和检测分数都不参与选点或匹配。

## 共同候选如何保证

- 使用项目现有 `third_party.extract_aliked_kpts` 冻结 ALIKED，最多4096点；只使用它的坐标与检测分数，不使用ALIKED描述子。
- 第一遍 A 评估时，对每张唯一图像只检测一次，并保存到 keypoints/。重复图像直接读缓存。
- 完成 A 后冻结缓存。B 只能读取已有坐标；请求新图像或预处理像素不一致会报错，不能重新检测。
- 仅对第三方检测器输出统一执行有限值/图像边界过滤和按分数排序取前top-k。这个过程发生在任何模型描述子计算前，不根据A/B描述子分别筛点。
- A/B均调用 `model.descriptor`，特征图L2归一化 → 原有bicubic interpolator在共享亚像素坐标采样 → 描述子L2归一化。不会调用 model.forward、extract 或 extract_3rd_party，以避免隐式重新检测。
- 使用原有 DualSoftmaxMatcher（inv_temperature=20、thr=0.01）；不在推理时使用cap。
- 沿用 PosAHelper 的 BGR输入tensor、长边1600、尺寸取32倍数及坐标回映射约定，未额外修改通道顺序；与项目既有第三方提取流程保持一致。实际处理后的像素SHA256也校验，避免A/B预处理不一致。
- 复用 mega_1500.py 的测试对与位姿估计，默认仅三个0022 NPZ。默认逐图像对 OpenCV seed=0。PoseLib和LightGlue不是此次匹配后端。

## 运行

权重必须替换成各自最终选中的 detector checkpoint，不要用早期 descriptor checkpoint代替。
同一命令同时评估A和B，免去分别执行导致候选不一致。

先进行3对图像检查（在仓库根目录执行，单行命令适用于cmd/PowerShell）：

```text
python -m benchmarks.compare_fixed_keypoints --weights-a "你的A最终detector.ckpt" --weights-b "你的B最终detector.ckpt" --data-root datasets/megadepth_test_1500 --output-dir results/fixed_keypoints/seed0_check --device cuda --top-k 4096 --eval-seed 0 --max-pairs 3
```

成功后删除 `--max-pairs 3`，换全新输出目录 `results/fixed_keypoints/seed0_full`，即为全量900对（数量以索引实际内容为准）。3对检查只是按索引顺序的前缀，不代表全测试集。
seed1换为相应的最终模型checkpoint和输出目录，保留评估seed=0。
旧checkpoint缺少 model_config 或使用裸state_dict时，需分别增加 --config-a / --config-b。

需要原项目ALIKED依赖、其权重及模型依赖可用。未增加新的检测器安装流程；若首次使用ALIKED触发权重下载，应在运行环境中按原项目方式准备。
A/B模型依次加载和释放，以减少同时驻留GPU的显存；图像特征不缓存，每次从对应模型计算。缓存仅存固定关键点，不存GPU特征图。

## 输出

- manifest.json：两份最终权重SHA256、配置/索引指纹及公共设置。
- keypoints/*.npz：每张唯一图像的公共关键点、分数、原图与处理后尺寸、处理后像素指纹。可复核坐标，缓存不含图像或描述子。
- keypoints/index.json：关键点数量和坐标/分数指纹。
- shared_keypoint_counts.csv：每个图像对两边公共关键点的数量。
- A/ 和 B/：沿用pose诊断的 pairs.csv、pairs.json、summary.json、manifest.json。
- paired.csv：逐对A/B匹配数量、GT极线几何正确数、精度、估计器内点及比例的配对差值，同时保留位姿误差和成功标志。
- comparison.json：A/B总体统计、B-A差值及关键点共享检查；比例/AUC均为[0,1]单位。

输出目录必须是新目录，不会覆盖此前A/B测试结果。固定关键点协议的AUC不可当作原生detector结果直接替换。

## 如何解释

1. 若B在固定ALIKED关键点上仍提高匹配精度/内点和AUC，支持收益至少部分来自最终descriptor及其匹配行为，而非只来自各自detector选点。
2. 若收益消失或反转，说明原生detector选点或选点与descriptor的交互可能很重要；不能直接证明收益全部来自detector，因为ALIKED点分布也改变了。
3. 此实验不区分原始相似度排序与DualSoftmax置信度筛选的贡献。不要把固定关键点上的精度改善自动解释为所有点的排序改善。
4. 不同匹配数量、图像对的位姿波动仍需结合逐对记录分析；极线精度与一对一深度GT正确率不是同一指标。
5. 比较不同训练seed时可核对keypoints/index.json指纹；同一运行内部A/B共享像素/关键点由代码检查保证，不等于宣称所有硬件和独立运行完全确定。

## 验证

测试覆盖检测器每张图只运行一次、B禁止重新检测、缓存坐标及顺序共享、候选数量一致、处理后像素变化拒绝、模型自有detector不调用、空候选、公共无效坐标过滤、配对导出和合成全入口流程。
合成测试不是实际数据上的性能证据；应结合相应真实实验的输出解释结果。
