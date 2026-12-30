# PosA: Local Feature Detection and Description

PosA is a local feature detector and descriptor developed from [RDD](https://github.com/xtcpete/rdd). It extracts sparse keypoints and descriptors and matches image pairs with Dual-Softmax. The descriptor fuses multi-scale backbone features directly; the current PosA network does **not** contain a deformable transformer. Descriptor training supports focal Dual-Softmax, orphan matching, positive capping and optional PVGR/PVGR-Utility, controlled by YAML files in `configs/`.

This repository includes a two-image matching demo, two-stage MegaDepth training, and relative-pose evaluation on MegaDepth-1500 and ScanNet-1500.

## Contents

- [Installation](#installation)
- [Pretrained checkpoints](#pretrained-checkpoints)
- [Two-image inference](#two-image-inference)
- [Training](#training)
- [Evaluation](#evaluation)
- [License and acknowledgements](#license-and-acknowledgements)

## Installation

Run commands from the repository root. The following combination matches the local `sdr` environment used for the demo: Python 3.9, PyTorch 2.6.0 and torchvision 0.21.0. Choose a PyTorch build compatible with your operating system, GPU and driver; see the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/).

```bash
conda create -n posa python=3.9.25 pip -y
conda activate posa

# Example: NVIDIA GPU and CUDA 12.4 PyTorch wheels
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
```

For CPU-only inference, install the matching CPU versions of `torch` and `torchvision` using PyTorch's instructions before installing `requirements.txt`. Check the installation with:

```bash
python -c "import torch, cv2, kornia; print('torch:', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
```

`requirements.txt` covers PosA inference, training and the two evaluation workflows below. It is based on the versions installed in the original environment, not a fully locked environment. The optional Aachen/HLoc pipeline and comparisons with other third-party models require additional packages; see their respective files under `benchmarks/`. The current PosA network does not require compiling a deformable-attention extension.

## Pretrained checkpoints

Use a **trained PosA detector checkpoint** for inference and evaluation. A checkpoint from the descriptor stage alone is not the final two-stage model. Checkpoints and datasets are excluded by `.gitignore` and must be obtained or supplied separately; this repository does not currently specify a public download link for PosA weights.

Examples below assume `checkpoints/your_detector.ckpt`. Replace it with your actual path. When present, model configuration is read from the checkpoint; otherwise pass `--config` with the YAML used for training. Existing non-transformer RDD-format checkpoints and `RDD:` YAML roots remain supported. Checkpoints containing deformable-transformer parameters require their original architecture.

## Two-image inference

```bash
python inference.py --image0 assets/image0.jpg --image1 assets/image1.jpg --weights checkpoints/your_detector.ckpt --output outputs/matches.jpg --save-matches outputs/matches.npz --device cuda
```

The script reads two images, extracts sparse keypoints and descriptors, performs Dual-Softmax matching, and saves a side-by-side image with match count. It draws up to 200 highest-confidence matches by default; `--max-draw 0` draws all of them. The optional `.npz` stores **all** matched original-image coordinates (`keypoints0`, `keypoints1`) and confidence scores (`scores`). Without ground-truth geometry, the green lines do not indicate whether a match is correct.

The defaults are `--resize 1600`, `--max-keypoints 4096` and `--matching-threshold 0.01`. Use `--device cpu` when CUDA is unavailable, or reduce the image size and point count for a quick test. OpenCV reads images in BGR order, consistent with the project's MegaDepth evaluator.

For direct use from Python:

```python
import cv2
import torch
from src.PosA import build
from src.PosA_helper import PosAHelper

model = build(weights="checkpoints/your_detector.ckpt")
model.to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()
matcher = PosAHelper(model)
image0 = cv2.imread("assets/image0.jpg")  # BGR
image1 = cv2.imread("assets/image1.jpg")
points0, points1, confidence = matcher.match(image0, image1, thr=0.01, resize=1600, top_k=4096)
```

`points0` and `points1` are NumPy arrays of shape `[N, 2]` in the original image coordinate systems. Feature extraction alone is available via `model.extract(image_tensor)`; see [src/PosA.py](src/PosA.py).

## Training

### Prepare data

Obtain the MegaDepth images and depth maps from the [MegaDepth project](https://www.cs.cornell.edu/projects/megadepth/) and compatible image-pair indices, for example from [LoFTR's training instructions](https://github.com/zju3dv/LoFTR/blob/master/docs/TRAINING.md). The current code expects this layout when `--megadepth_root_path datasets`:

```text
datasets/
├── MegaDepth_v1/                    # images and depth maps, with paths matching the indices
├── scene_info_0.1_0.7/             # training scene .npz files
└── train_data/megadepth_indices/
    └── scene_info_val_1500/         # validation scene .npz files
```

The loader currently uses every `.npz` directly under `scene_info_0.1_0.7`, rather than a separate training-list file. Validation indices can be changed with `--val_indices_root`; a relative path is interpreted under the MegaDepth root. Check that the indices refer to the image and depth files in `MegaDepth_v1/`, and use disjoint training, validation and test splits when reporting held-out performance.

Descriptor validation currently uses the ALIKED detector through `third_party/LightGlue`. If that directory is absent, obtain the [LightGlue repository](https://github.com/cvg/LightGlue) at that path before training:

```bash
git clone https://github.com/cvg/LightGlue.git third_party/LightGlue
```

ALIKED's pretrained `aliked-n16.pth` is downloaded by its loader on first use and cached by PyTorch. For offline training, populate the PyTorch Hub checkpoint cache in advance. The default pretrained training backbone may likewise require an initial download. These downloads are not needed to load a complete PosA checkpoint for the two-image demo.

### Stage 1: train the descriptor

```bash
python -m training.train --megadepth_root_path datasets --config configs/descriptor_g_u_pvgr_utility.yaml --ckpt_save_path outputs/training --aerial_train_dataset none --batch_size 1 --num_workers 8 --seed 0 --descriptor_epochs 20 --accelerator gpu --devices 1
```

The command sets `--aerial_train_dataset none` for MegaDepth-only training; the code otherwise defaults to adding an Air-to-Ground dataset. `20` epochs is an example, not a generally optimal value. The checkpoint callback monitors validation `auc@10`, saves the top five checkpoints and `last.ckpt` under `outputs/training/descriptor/version_*/checkpoints/`.

### Stage 2: train the detector

Choose the descriptor checkpoint with the best **validation** AUC@10 and pass its actual path:

```bash
python -m training.train --megadepth_root_path datasets --config configs/descriptor_g_u_pvgr_utility.yaml --ckpt_save_path outputs/training --aerial_train_dataset none --batch_size 1 --num_workers 8 --seed 0 --train_detector --detector_from path/to/best_descriptor.ckpt --detector_epochs 20 --accelerator gpu --devices 1
```

Choose the detector checkpoint using validation AUC@10, then evaluate it on a separate test set. Checkpoints and TensorBoard logs are saved under `outputs/training/detector/version_*/`. To resume an interrupted stage, use `--resume_descriptor path/to/last.ckpt` or `--resume_detector path/to/last.ckpt` with the matching settings. The command-line batch size is per device; the training code scales the learning rate using the effective batch size.

`configs/descriptor_a_focal_dual_softmax.yaml`, `configs/descriptor_b_positive_cap.yaml` and `configs/descriptor_g_u_pvgr_utility.yaml` are examples of alternative training configurations. Inspect each YAML for its enabled losses and use the same intended configuration when resuming or starting the detector stage. Multi-GPU training can be requested with `--accelerator gpu --devices 4 --strategy ddp`; adjust resources and batch size to the machine.

## Evaluation

### MegaDepth-1500

The five index files and test images are available through the [upstream RDD test-data links](https://github.com/xtcpete/rdd) or the [XFeat dataset downloader](https://github.com/verlab/accelerated_features#evaluation). After downloading, arrange the test root so that the five `.npz` files and the image paths recorded inside them resolve correctly:

```text
datasets/megadepth_test_1500/
├── 0015_0.1_0.3.npz
├── 0015_0.3_0.5.npz
├── 0022_0.1_0.3.npz
├── 0022_0.3_0.5.npz
├── 0022_0.5_0.7.npz
└── Undistorted_SfM/                # test images as referenced by the indices
```

```bash
python -m benchmarks.mega_1500 --data_root datasets/megadepth_test_1500 --weights checkpoints/your_detector.ckpt --method sparse --pose_estimator opencv --eval-seed 0 --output-dir results/megadepth1500/posa
```

The output directory must not already exist. The script reports relative-pose AUC at 5°, 10° and 20° and writes `result.txt`, a manifest and pair-level diagnostics. Its full default test set contains 1,500 pairs from scenes 0015 and 0022; if those scenes or images were used for training or checkpoint selection, do not interpret this as an unseen-scene result. See [the multi-model evaluator](benchmarks/mega1500forall/README.md) for controlled comparisons and scene subsets.

### ScanNet-1500

Follow the [ScanNet data instructions](benchmarks/scannet/README.md) to obtain the 1,500-pair test set using the XFeat downloader and locate its `test.npz`, RGB images, camera poses and intrinsics. With the usual XFeat directory layout, the downloader writes into `datasets/ScanNet1500` when its `--download_dir` is `datasets`.

```bash
python -m benchmarks.scannet.evaluate_posa --data-root datasets/ScanNet1500 --weights checkpoints/your_detector.ckpt --output-dir results/scannet1500/posa --method sparse --max-keypoints 4096 --resize 640 480 --pose-estimator poselib --eval-seed 0 --device cuda
```

The output directory must not exist. This evaluator defaults to PoseLib and the XFeat-style sweep of RANSAC pixel thresholds from 0.5 to 6.0, selecting the largest mean AUC on those test pairs. `summary.json` records every threshold and the selected AUC@5/10/20; `manifest.json` and per-threshold directories retain settings and pair diagnostics. For a held-out evaluation without tuning on test results, select a threshold in advance and pass, for example, `--ransac-thresholds 1.0`. `--max-pairs 10` is useful for a smoke test but is not a full benchmark. See the [ScanNet README](benchmarks/scannet/README.md) for both supported dataset layouts and additional options.

## License and acknowledgements

PosA is built on [RDD](https://github.com/xtcpete/rdd); upstream authors, citation and acknowledgements are available in the RDD repository. This repository retains its existing [license](LICENSE). Third-party implementations and weights are subject to their own licenses. The optional LightGlue matcher is separate from the PosA feature network, and upstream RDD results are not PosA results.
