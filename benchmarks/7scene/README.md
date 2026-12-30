# 7-Scenes Fire：单参考图像相机重定位

本目录不修改项目现有训练、匹配或评估代码。它复用 `benchmarks/mega1500forall/extractors.py` 的模型和统一匹配器，单独实现以下流程：

1. 在 `seq-01` 的参考图像中，用 HLoc 的 NetVLAD Pitts30K 为 `seq-03`、`seq-04` 每张 query 找到最相似的 **一张**图像。
2. 用指定方法分别提取两张图的关键点和描述子，并用相同的 Dual-Softmax 或 MNN 匹配。
3. 把参考图中匹配到的关键点与 COLMAP 该图的已有 2D–3D 观测按像素距离关联，得到 query 2D–3D 对应。
4. OpenCV PnP RANSAC 估计 query 的绝对位姿；将 COLMAP 坐标系对齐至 7-Scenes GT，再计算旋转角度误差和相机中心的欧氏距离误差。

参考检索结果只需计算一次，并由所有模型共享。该协议是用户指定的 Fire 单检索图协议，不应直接称为标准完整 7-Scenes benchmark，也不能直接与参考图数量、点云或匹配方法不同的论文结果等同。

## 数据与重要限制

默认路径 `datasets/fire`，支持 `imgs/seq-01/seq-01/` 这样的双层文件夹，也支持 `imgs/seq-01/` 单层布局；每帧应有 `.color.png` 和 `.pose.txt`。点云读取 `sparse/cameras.bin`、`images.bin`、`points3D.bin`。当前数据包含 1000 张 seq-01 参考图和 seq-03、seq-04 各 1000 张 query。

**现有稀疏模型的重建图像包含 seq-01 和 seq-02。**本评估只检索 seq-01、只使用 seq-01 图像的 2D–3D 观测，但点云本身包含 seq-02 重建信息，因此不能声称点云只由 seq-01 构建。若实验必须严格只使用 seq-01 构图，需提供重新构建的仅 seq-01 COLMAP 模型。

不同检测器的关键点与 COLMAP 原有特征不是同一批点，本代码采用最近邻像素关联，默认半径 2 像素，重复 3D 点去重；这是一种近似，并非特征一致性已验证的真实对应。`--association-radius` 需要在所有方法之间保持一致，并可以做敏感性分析。检索失败、关联失败、PnP 失败都会影响结果。

使用 seq-01 有效 GT 相机中心拟合一个 3D Sim(3)，将点云坐标系的估计变换到 GT 世界坐标系；query 的 GT **不参与**对齐或位姿估计。你当前的数据中参考对齐的相机中心残差中位数约 **0.007 m**、95 分位约 **0.017 m**；旋转残差中位数约 **1.57°**、95 分位约 **1.71°**。这一系统差异的来源尚未确定，会影响尤其是小角度阈值下的结果解释。对齐结果写入每次的 `manifest.json`；不能将该评估误称为没有使用参考 GT 的定位。

## 环境和权重

使用现有 `sdr` 环境或与 MegaDepth 多模型评测相同的环境，并安装 HLoc、pycolmap 和 SciPy。当前代码已在本机 `hloc 1.4`、`pycolmap 0.6.1` 和 CUDA 环境验证：

```bash
pip install -r benchmarks/mega1500forall/requirements.txt
pip install "hloc @ git+https://github.com/cvg/Hierarchical-Localization.git@v1.4" "pycolmap==0.6.1" scipy
```

RIPE++、TraqPoint、UPAL 需要对应依赖和 Python 版本；方法权重、默认路径以及安装细节见 `benchmarks/mega1500forall/README.md`。`aliked` 表示 ALIKED-N16。`posa` 和 `ours` 使用你的网络，`ours` 为兼容别名。

NetVLAD 权重已下载到 `benchmarks/7scene/weights/netvlad/VGG16-NetVLAD-Pitts30K.mat`（约 555 MB）；它是官方 HLoc 使用的 MATLAB 格式权重。如果迁移项目时没有复制大文件，可运行：

```bash
python -m benchmarks.7scene.download_netvlad
```

若权重保存在其他位置，运行检索时用 `--netvlad-cache-root` 指向其父级：此目录下应有 `netvlad/VGG16-NetVLAD-Pitts30K.mat`。无需重新运行训练。

## 执行

先进行小规模完整流程检查：

```bash
python -m benchmarks.7scene.retrieval --dataset-root datasets/fire --output results/fire/netvlad_smoke.npz --device cuda --max-reference 10 --max-queries 2
python -m benchmarks.7scene.run --model xfeat --dataset-root datasets/fire --retrieval results/fire/netvlad_smoke.npz --output-dir results/fire/xfeat_smoke --device cuda --max-keypoints 1024
```

这是截取的参考集和查询集，不能用作正式分数。完整检索文件已在本机生成：`results/fire/netvlad_full.npz`（1000 个参考图，2000 个 query），可直接用于各模型。如需重新生成，请先选择一个不存在的输出文件名：

```bash
python -m benchmarks.7scene.retrieval --dataset-root datasets/fire --output results/fire/netvlad_full.npz --device cuda
```

对每个模型复用相同检索文件，每次指定不同的输出目录：

```bash
python -m benchmarks.7scene.run --model xfeat --dataset-root datasets/fire --retrieval results/fire/netvlad_full.npz --output-dir results/fire/xfeat --device cuda --eval-seed 0
python -m benchmarks.7scene.run --model posa --weights "checkpoints/your_model.ckpt" --dataset-root datasets/fire --retrieval results/fire/netvlad_full.npz --output-dir results/fire/posa --device cuda --eval-seed 0
```

如果自己的 checkpoint 未嵌入网络配置，添加 `--config configs/你的配置.yaml`。其余方法可用 `--model disk`、`superpoint`、`aliked`、`rdd`、`ripe`、`ripepp`、`traqpoint`、`dedodev2`、`upal`；`--weights` 指定主要权重，DeDoDe 描述子权重可另用 `--descriptor-weights`。每次运行一个模型，避免第三方模块命名冲突。输出目录必须是新目录。

确认各模型环境和权重齐全后，也可在 Windows **cmd** 中依次运行第三方方法：

```cmd
for %m in (disk xfeat superpoint aliked rdd ripe ripepp traqpoint dedodev2 upal) do python -m benchmarks.7scene.run --model %m --dataset-root datasets/fire --retrieval results/fire/netvlad_full.npz --output-dir results/fire/%m --device cuda --eval-seed 0
```

在 `.bat` 文件中把 `%m` 改为 `%%m`。已经运行过的方法需要换一个新目录；自己的 `posa` 使用上面的命令单独指定权重。如果某个方法缺少依赖或权重，该方法会报错，需要按提示补齐后重跑。

默认长边 640，最多 4096 点，Dual-Softmax 逆温度 20、阈值 0.01，关联半径 2 像素，PnP RANSAC 阈值 4 像素、迭代 10000、置信度 0.999。参数可通过命令行修改；如改成互相最近邻，用 `--matcher mnn --mnn-threshold 0`。请保持所有模型的同一参数和检索文件。RDD/PosA 沿用项目的 BGR 输入，其余模型使用 RGB，行为与现有 MegaDepth 评估适配器一致。

## 输出和指标

- `queries.csv` / `queries.json`：每张 query 的参考图、相似度、匹配数量、2D–3D 数量、PnP 内点、估计的 camera-to-world 4×4 矩阵、旋转误差（度）、相机中心距离误差（米）、失败状态。
- `summary.json`：整体及各序列的有效 GT 数、定位成功数、失败率、成功样本的平移和旋转误差中位数，以及 5 cm/5°、10 cm/5°、25 cm/5° 召回率。
- `manifest.json`：权重、点云和检索结果的 SHA-256，参数、内参、参考序列对齐和残差，是否为小规模测试。

召回率的分母包括所有有效 GT query，定位失败计为未召回；无效 GT 单独统计。中位误差仅统计成功定位样本，因此必须同时查看失败率与召回率，不能仅凭中位误差判断性能。每次 `--eval-seed` 固定 OpenCV 随机种子；不同模型和硬件仍可能出现数值差异。
