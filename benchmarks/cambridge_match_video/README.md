# Cambridge 匹配与相对位姿视频

在项目根目录执行：

```bash
python -m benchmarks.cambridge_match_video.create_video --device cuda --output-dir results/cambridge_match_video
```

默认以 `datasets/cambridge/imgs/seq3/frame00084.png` 为基准，按数字顺序读取 frame 00050 至 00110（含两端）的所有已存在图像，输出 2 fps 视频。三行依次展示 Ours、DISK 和 XFeat 的候选匹配，柱状图展示相对位姿误差。

位姿参考来自 `datasets/cambridge/sparse/0` 的 COLMAP 重建，并非独立测量的真实位姿。每张图像使用重建中对应的 `SIMPLE_RADIAL` 相机内参及畸变系数：在原图提取并匹配，去畸变后估计本质矩阵和相对位姿，再与 COLMAP 参考位姿比较。柱状图数值为旋转误差与平移方向误差中较大的一个，单位为度；相对平移不估计尺度。参考帧与自身比较时平移方向未定义，显示 N/A。

参数沿用之前的视频：三种方法使用 Dual-Softmax、长边 1600、最多 4096 个关键点。每行默认最多画 100 条绿色候选匹配，全部匹配均用于位姿估计；绿色不表示匹配一定正确。图像等比例缩放显示，不改变画面比例。

输出 `cambridge_comparison_2fps.mp4`、逐帧逐方法统计 `pose_errors.csv` 和参数记录 `manifest.json`。输出目录须为新目录；通过 `--help` 查看可调参数。

## 红绿线版本

```bash
python -m benchmarks.cambridge_match_video.create_video --device cuda --color-by-epipolar --image-dir datasets/cambridge/seq3 --output-dir results/cambridge_match_video_colored
```

脚本也会自动尝试 `datasets/cambridge/imgs/seq3` 和 `datasets/cambridge/seq3`。绿色与红色分别表示低于和不低于默认 `1e-4` 平方归一化对称极线误差阈值；灰色表示零基线或其他退化情况无法判断。该判断先根据各自相机内参去畸变和归一化，再使用 COLMAP 参考位姿进行计算。COLMAP 不属于独立真值，且极线一致只是一项必要几何条件，因此绿色不保证匹配绝对正确。

每一行的 G/R/U 数字分别为全部匹配中几何一致、不一致和未知的数量。屏幕最多显示 `--max-drawn-matches` 条线；有不一致匹配时优先保留一部分红线，因此可见线条的颜色比例可能不同于总匹配的比例。所有匹配仍用于位姿估计，逐帧统计保存在 CSV 的 `epi_consistent`、`epi_inconsistent`、`epi_unknown` 列中。
