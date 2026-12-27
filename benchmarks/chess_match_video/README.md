# Chess 图像匹配与相对位姿视频

在项目根目录执行：

```bash
python -m benchmarks.chess_match_video.create_video --device cuda --output-dir results/chess_match_video
```

默认参考 `seq-01` 的 frame 400，将 frame 200 到 600（包括两端）每隔 10 帧作为移动图像，共 41 帧，以 5 fps 输出。三行依次为 Ours、DISK、XFeat，每行左侧为参考图，右侧为移动图。右侧柱状图显示每个方法的相对位姿误差。

默认使用 `checkpoints/rdd-200scenes-iter32-epoch=00-auc@10=0.589.ckpt`、PyTorch Hub 缓存中的 `depth-save.pth` 和项目中的 `xfeat.pt`；可分别使用 `--ours-weights`、`--disk-weights`、`--xfeat-weights` 指定其他路径。自有模型权重未包含配置时可以用 `--config` 指定对应的 YAML。输出目录必须不存在，避免覆盖已有结果。

位姿估计复用项目 `mega_1500.py` 的协议：三种方法均使用 Dual-Softmax（inverse temperature 20、匹配阈值 0.01），使用匹配点、`coarse/cameras.bin` 的 SIMPLE_PINHOLE 内参以及 OpenCV 本质矩阵估计相对位姿，与相机到世界坐标的 `frame-*.pose.txt` 计算的真实相对位姿进行比较。图中柱高为旋转误差和有符号歧义的平移方向误差的最大值，单位为度；`pose_errors.csv` 分别记录两种误差。图表上限为 90 度，超过上限时柱子截断，数字仍显示实际值。绝对尺度无法从这种两视图本质矩阵恢复。

frame 400 与自身比较时没有平移基线，平移方向和组合误差不可定义，因此标记为 N/A；位姿估计失败或真实位姿不可用时也显示 N/A，CSV 中的 `status` 可以区分情况。`coarse` 中的 3D 点云没有用于此两视图实验。

绿色连线表示候选匹配，**不表示已经验证正确**。默认每行最多绘制 100 条线以避免遮挡，但位姿估计使用全部匹配；可用 `--max-drawn-matches` 调整。模型均使用已有 benchmark 的预处理、长边 1600、最多 4096 个关键点。

输出 `chess_comparison.mp4`、逐帧逐方法的 `pose_errors.csv` 和参数记录 `manifest.json`。例如，试运行三帧或使用其他分辨率：

```bash
python -m benchmarks.chess_match_video.create_video --device cuda --start 200 --end 600 --step 200 --output-dir results/chess_match_video_smoke
python -m benchmarks.chess_match_video.create_video --device cuda --resize 640 --output-dir results/chess_match_video_640
```
