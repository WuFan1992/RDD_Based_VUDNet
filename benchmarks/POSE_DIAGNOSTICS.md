# MegaDepth-0022 detector 测试诊断导出

在原先的 mega_1500.py 命令上增加 `--output-dir`，选择全新目录。
模型匹配、resize=1600、匹配阈值0.01、关键点数量、位姿估计后端、RANSAC阈值及AUC积分定义沿用原流程。
不增加 --output-dir 时继续采用原有文本结果输出位置；增加后 result.txt 与所有新报告放在独立目录，图示也放在该目录的 plots/，避免覆盖先前 A/B 结果。

## 运行

使用最终选中的 detector checkpoint，而不是 descriptor 阶段 checkpoint。
在仓库根目录执行（替换真实权重路径；PowerShell与cmd均可执行单行命令）：

```text
python -m benchmarks.mega_1500 --data_root datasets/megadepth_test_1500 --weights "你的A最佳detector.ckpt" --method sparse --pose_estimator opencv --output-dir results/pose_mechanism/seed0_A
python -m benchmarks.mega_1500 --data_root datasets/megadepth_test_1500 --weights "你的B最佳detector.ckpt" --method sparse --pose_estimator opencv --output-dir results/pose_mechanism/seed0_B
```

默认仍只评估脚本中的三个0022 NPZ（不是完整1500），具体数量由索引确定。
默认不改变评估随机状态。如果要固定逐图像对 OpenCV RNG，可对 A/B 两条命令都加 `--eval-seed 0`，并换新输出目录。
设置此参数属于新的评估随机协议，A/B都应重新测试；新AUC可能与历史数值不同。该选项只控制OpenCV RNG，不保证所有GPU算子或PoseLib后端确定性。
可用 `--epi-threshold 0.0001` 修改诊断用的GT几何阈值（默认1e-4，与原图示一致）。它不是像素阈值，不修改匹配筛选或RANSAC阈值。

## 文件

- pairs.csv：逐对指标。失败的角度为 inf，保留失败行。
- pairs.json：同一批逐对指标；失败角度用 null，避免非标准JSON Infinity。
- summary.json：overall全体和groups三个测试NPZ分组；均保留失败样本。
- summary.csv：同一汇总的平铺表格；可直接在 Excel 中并排比较 B、D、Ours。
- over_20_pairs.csv / over_20_pairs.json：所有 pose_error_deg 严格大于20度的图像对，包含估计失败（inf）图像对。
- over_20_summary.json：该大误差子集的匹配数、精度、内点、失败率与匹配／内点空间覆盖统计；同时给出它占全体的比例。
- manifest.json：权重路径与SHA256、配置路径与SHA256、索引SHA256、评估参数、软件版本等。
- result.txt：原脚本的AUC和mAP结果字典。

## 逐对字段

| 字段 | 含义 |
|---|---|
| pair_id | 由有向图像路径生成的稳定ID，可用于A/B配对 |
| scene / pair_index / image0 / image1 | 测试NPZ分组、组内索引与两图路径 |
| num_matches | 匹配器阈值筛选后、位姿估计前的匹配数量 |
| num_geometrically_correct | GT归一化平方对称极线距离严格小于 epi_threshold 的数量 |
| matching_precision | num_geometrically_correct / num_matches；无匹配记0 |
| num_inliers | 位姿估计器返回的mask中的内点数量，不是GT正确匹配数 |
| inlier_ratio | num_inliers / num_matches；无匹配或估计器未返回位姿时记0 |
| pose_estimation_success | 返回位姿且旋转、平移角误差均有限 |
| failure_reason | insufficient_matches（少于5）；estimator_returned_none；nonfinite_pose_error；成功为空字符串 |
| rotation_error_deg | 旋转角误差 |
| translation_error_deg | 平移方向角误差，沿用原代码的符号歧义处理 |
| pose_error_deg | max(rotation_error_deg,translation_error_deg) |

几何精度是极线约束意义下的正确率，不是深度GT的一对一对应正确率；与 descriptor_ranking 的 MNN precision 定义不同。
GT极线误差在CPU上对全部匹配计算，包括位姿估计失败的图像对，避免仅对成功图像对统计造成偏差。
不把返回了错误位姿（例如误差25度）直接称为“估计器失败”；它进入 pose_error_over_20_rate。
非有限位姿误差明确记为失败并以inf进入AUC，避免NaN污染；正常有限结果与原AUC计算一致。

## 汇总字段

- num_pairs / total_matches / mean_matches
- matching_precision_pair_mean：图像对等权平均，无匹配的图像对记0。
- matching_precision_match_weighted：全体几何正确匹配数 / 全体匹配数。
- mean_inliers / inlier_ratio_pair_mean / inlier_ratio_match_weighted
- num_pose_success / num_pose_failures / pose_estimation_failure_rate / failure_counts
- pose_error_success_mean_deg / pose_error_success_median_deg：仅有限成功位姿，须与失败率一起看。
- pose_error_over_20_rate：包括估计失败的全体图像对，误差严格大于20度的比例。
- auc_5 / auc_10 / auc_20：以[0,1]表示，所有图像对参与，失败为inf。
- mean_match_grid_occupancy / mean_inlier_grid_occupancy：两图平均的 8×8 网格覆盖比例；可用 `--coverage-grid-size` 修改网格边长。
- mean_match_hull_area / mean_inlier_hull_area：两图平均的归一化二维凸包面积，反映匹配或内点的空间范围。
- mean_match_spread_ratio / mean_inlier_spread_ratio：两图平均的坐标协方差最小/最大特征值比；接近 0 表示近似共线，接近 1 表示两个方向均有展开。

## 验证

测试覆盖GT精度与内点分离、0匹配、估计失败时仍计算GT精度、非有限误差、mask长度检查、全失败AUC、失败导出、超过20度与估计失败的区分、导出开关不改变AUC和输出目录保护。
端到端测试使用合成图像和受控估计器，不是真实模型性能。尚未重新运行真实900对最佳detector评估。
