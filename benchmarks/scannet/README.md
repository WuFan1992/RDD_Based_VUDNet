# ScanNet-1500: PosA evaluation

This directory evaluates a trained PosA descriptor/detector on the standard
**ScanNet-1500** indoor relative-pose benchmark.  It does not alter the model,
training code, or MegaDepth benchmark.

The protocol is deliberately aligned with the public XFeat evaluator:

- 1,500 fixed ScanNet image pairs;
- native PosA Dual-Softmax matching, by default with 4,096 detected points;
- relative-pose AUC at 5, 10 and 20 degrees;
- a PoseLib RANSAC pixel-threshold sweep from 0.5 to 6.0 pixels, with the same
  best-mean-AUC selection rule used in XFeat's public code.

For a strict comparison that does not tune on ScanNet, pass exactly one
pre-chosen threshold, for example `--ransac-thresholds 1.0`.

## 1. Download the evaluation set

For the paper-comparable **cross-dataset** result, download *only*
`scannet_test_1500`; do not train on ScanNet.  The most convenient public
downloader is the one supplied by XFeat:

```bash
git clone https://github.com/verlab/accelerated_features.git external/xfeat
cd external/xfeat
python -m modules.dataset.download --scannet-1500 --download_dir ../../datasets/ScanNet
```

The expected layout is either of the following (both are accepted):

```text
datasets/ScanNet/
├── test.npz
└── scannet_test_1500/
    └── scene0000_00/
        ├── color/
        ├── pose/
        └── intrinsic/intrinsic_color.txt
```

```text
datasets/scannet_test_1500/
├── test.npz
├── intrinsics.npz                 # optional with the newer layout above
└── scene0000_00/
    ├── color/
    └── pose/
```

The second layout is used by older PosA/TraqPoint test-set packages.  When the
test archive puts `test.npz` one directory above `scannet_test_1500`, simply
pass that parent directory as `--data-root`.

## 2. Install the optional pose backend

XFeat uses PoseLib for ScanNet relative-pose estimation:

```bash
pip install poselib
```

If installing PoseLib is inconvenient, add `--pose-estimator opencv`; this is
valid for an internal ablation but its numbers must not be directly compared to
the PoseLib/XFeat table.

## 3. Smoke test, then full evaluation

Run the following from the repository root.  First check the data/model path on
ten pairs:

```powershell
python -m benchmarks.scannet.evaluate_posa `
  --data-root datasets/ScanNet `
  --weights checkpoints/your_detector.ckpt `
  --config configs/descriptor_g_u_pvgr_utility.yaml `
  --output-dir results/scannet/smoke_seed0 `
  --max-pairs 10 --device cuda
```

Use a **new** output directory for the complete 1,500-pair run:

```powershell
python -m benchmarks.scannet.evaluate_posa `
  --data-root datasets/ScanNet `
  --weights checkpoints/your_detector.ckpt `
  --config configs/descriptor_g_u_pvgr_utility.yaml `
  --output-dir results/scannet/B_seed0 `
  --method sparse --max-keypoints 4096 `
  --pose-estimator poselib --resize 640 480 --eval-seed 0 --device cuda
```

The top-level `summary.json` contains AUCs at every RANSAC threshold and the
XFeat-style selected result.  Each `ransac_*px/` directory also contains
`pairs.csv`, `summary.csv`, `over_20_pairs.csv`, and their JSON equivalents,
including matching precision, estimator inliers, pose failures, and spatial
coverage.  The `manifest.json` records checkpoint/config hashes and the exact
protocol.

## Which data should be used for training?

To reproduce the **evaluation setting of XFeat and TraqPoint**, keep the
current project training data as **MegaDepth** and test the resulting detector
checkpoint on ScanNet-1500.  TraqPoint's public instructions explicitly use
MegaDepth for its descriptor stage and list ScanNet-1500 as an evaluation set;
therefore training on ScanNet and then reporting ScanNet-1500 would be an
in-domain result, not a directly comparable cross-dataset result.

Your existing two-stage training is therefore the right training command:

```powershell
# Stage 1: descriptor
python -m training.train `
  --megadepth_root_path datasets `
  --config configs/descriptor_g_u_pvgr_utility.yaml `
  --ckpt_save_path outputs/scannet_transfer/descriptor `
  --aerial_train_dataset none --batch_size 1 --seed 0 --descriptor_epochs 20

# Stage 2: detector, using the best AUC@10 descriptor checkpoint
python -m training.train `
  --megadepth_root_path datasets `
  --config configs/descriptor_g_u_pvgr_utility.yaml `
  --ckpt_save_path outputs/scannet_transfer/detector `
  --aerial_train_dataset none --batch_size 1 --seed 0 `
  --train_detector --detector_from outputs/scannet_transfer/descriptor/descriptor/version_0/checkpoints/your_best.ckpt `
  --detector_epochs 20
```

Replace the example checkpoint path with the descriptor checkpoint selected by
your usual validation AUC@10 rule.  Evaluate the best detector checkpoint,
again selected from MegaDepth validation, with the command in section 3.

If you instead want a **new ScanNet in-domain training experiment**, obtain
ScanNet v2 from the official project after accepting its Terms of Use.  Download
the RGB-D sensor streams (`.sens`), then extract color, depth, poses, and
intrinsics with their `SensReader`.  This repository deliberately does not yet
feed raw `.sens` files into its MegaDepth dataset class: using ScanNet color and
depth frames safely requires handling their color/depth calibration and a
ScanNet pair-index generator.  That is a separate dataset-adaptation change;
it should not be mixed with the paper-comparable transfer experiment above.

After the ScanNet team grants access, their supplied `download-scannet.py`
supports a minimal RGB-D download such as:

```powershell
python download-scannet.py -o datasets/ScanNet_raw --type .sens
python SensReader/python/reader.py `
  --filename datasets/ScanNet_raw/scans/scene0000_00/scene0000_00.sens `
  --output_path datasets/ScanNet_extracted/scene0000_00 `
  --export_color_images --export_depth_images --export_poses --export_intrinsics
```

The second command is only a one-scene extraction example.  Do not start a
full ScanNet download or train on the resulting raw frames until a calibrated
ScanNet dataset adapter and pair-index generation step have been added to this
project.
