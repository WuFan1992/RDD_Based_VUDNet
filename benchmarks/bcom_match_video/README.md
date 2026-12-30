# BCOM 4a 匹配和相对位姿视频

在项目根目录执行：

```bash
python -m benchmarks.bcom_match_video.create_video --device cuda --output-dir results/bcom_match_video
```

以 `datasets/bcom/4a/images/00001440.jpg` 为基准，按照数字顺序读取编号 1328 至 1592（含两端）之间**存在的全部图像**，不额外按固定步长采样。三行分别显示 Ours、DISK 和 XFeat 的候选匹配；默认每秒显示 2 帧。输入路径、编号、权重、帧率可通过 `--help` 查看或修改，输出目录须为新目录。

位姿参考来自 `sparse/0` 的 COLMAP 重建，而非独立测量的真实位姿。使用其 `SIMPLE_RADIAL` 相机内参和径向畸变系数：在原图上提取匹配，将匹配点去畸变后估计本质矩阵和相对位姿，再与 COLMAP 参考位姿比较。柱状图显示旋转误差和平移方向误差中较大的数值；视频中标注为 `vs COLMAP`。重建可能有误差，也可能与用于重建的特征相关，结果不能直接当作独立真值上的基准测试。点云未用于位姿估计。

保留原实验设置：三种方法均使用 Dual-Softmax、长边 1600、最多 4096 个关键点。视频默认每行最多绘制 100 条绿色候选匹配以便观看，全部匹配均用于位姿估计。绿色不代表匹配一定正确。基准图与自身比较时没有平移基线，因此显示 N/A；CSV 的 `status` 可区分此情况与估计失败。

生成文件包括视频、逐帧逐方法的 `pose_errors.csv` 和参数记录 `manifest.json`。位姿误差单位为角度；相对平移仅评估方向，不估计尺度。

## 红绿线版本

```bash
python -m benchmarks.bcom_match_video.create_video --device cuda --color-by-epipolar --output-dir results/bcom_match_video_colored
```

此选项用 COLMAP 参考相对位姿、相机内参和去畸变后的匹配点，计算平方归一化对称极线误差，默认沿用 `mega_1500.py` 的 `1e-4` 阈值，可用 `--epipolar-threshold` 更改。绿色表示误差低于阈值、与参考几何一致；红色表示不一致；灰色表示基线为零或其他退化情况，无法判断。COLMAP 不属于独立真值，且极线一致只是一项必要几何条件，因此绿色不保证匹配绝对正确。

每一行的 G/R/U 数字分别为全部匹配中几何一致、不一致和未知的数量。屏幕最多显示 `--max-drawn-matches` 条线；有不一致匹配时优先保留一部分红线，方便观察，因此显示的颜色比例并不等于全部匹配的比例。所有匹配仍用于位姿估计。逐帧统计保存在 CSV 的 `epi_consistent`、`epi_inconsistent`、`epi_unknown` 列中。
