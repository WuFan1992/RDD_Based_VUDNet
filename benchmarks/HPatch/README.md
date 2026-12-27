# HPatches: PosA homography evaluation

`evaluate_posa_hpatches.py` evaluates an already trained PosA checkpoint using:

- the **ALIKE/D2-Net HPatches sequence split**: reference `1.ppm` matched to
  targets `2.ppm`--`6.ppm`; the eight high-resolution D2-Net sequences are
  excluded by default, leaving **52 illumination + 56 viewpoint = 108
  sequences / 540 pairs**;
- PosA's native sparse detector, descriptor, and Dual-Softmax matcher;
- **MAGSAC++**, through OpenCV `cv2.USAC_MAGSAC`, to estimate each homography;
- **MHA@3, MHA@5 and MHA@7**, defined by the average pixel distance between the
  four reference-image corners warped with the GT and estimated homographies.

The split and corner-error metric reproduce the public ALIKE protocol. Its
original public evaluator used ordinary `cv2.RANSAC`; this script intentionally
replaces that estimator with MAGSAC++ as requested. The default MAGSAC++
threshold is **1.5 px**, which should be kept fixed for every compared method.

## 1. Download HPatches sequences

Download the **HPatches sequence release**, not the HPatches patch benchmark:

The official old server is intermittently unavailable, so the bundled scripts
use the current HPatches mirror:

`https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip`

On Linux/HPC:

```bash
bash benchmarks/HPatch/download_hpatches.sh /path/to/datasets
```

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\benchmarks\HPatch\download_hpatches.ps1 `
  -Destination D:\datasets
```

After extraction, `--data-root` must point directly to:

```text
/path/to/datasets/hpatches-sequences-release/
  i_*/1.ppm ... 6.ppm, H_1_2 ... H_1_6
  v_*/1.ppm ... 6.ppm, H_1_2 ... H_1_6
```

Do not manually delete the eight high-resolution sequences. The evaluator
excludes them by default so it can verify the expected 52/56 ALIKE split. Use
`--include-high-resolution-sequences` only for a deliberately different,
116-sequence protocol.

## 2. Environment

Use the same environment as PosA inference. The script requires OpenCV with
`cv2.USAC_MAGSAC`; confirm it before running:

```bash
python -c "import cv2; print(cv2.__version__, cv2.USAC_MAGSAC)"
```

If `USAC_MAGSAC` is absent, upgrade OpenCV to a build with USAC/MAGSAC++
support. The current project environment was verified with OpenCV 4.11.0.

## 3. Run PosA evaluation

Run from the project root. The configuration must describe the architecture
used by the selected checkpoint; it can be omitted only when the checkpoint
contains `hyper_parameters.model_config`.

```bash
python -m benchmarks.HPatch.evaluate_posa_hpatches \
  --data-root /path/to/datasets/hpatches-sequences-release \
  --weights checkpoints/rdd_best.ckpt \
  --config configs/descriptor_o_no_orphan.yaml \
  --output-dir results/hpatches/rdd_best \
  --device cuda \
  --resize 1600 \
  --max-keypoints 4096 \
  --match-threshold 0.01 \
  --magsac-threshold 1.5
```

For a quick code/data check only, add `--max-pairs 5`. Do **not** use that
partial run as a final MHA result.

## Outputs

- `pair_results.csv`: every pair's match count, MAGSAC++ inliers, corner error,
  MHA pass/fail flags, and inference time;
- `summary.json`: MHA and homography failure rate for `all`, `illumination`,
  and `viewpoint` splits;
- terminal: compact MHA@3/5/7 summary in percent.

The denominator for every MHA includes failed homography estimates; failures
receive infinite corner error and therefore count as incorrect at every
threshold.

## Reproducibility notes

For a paper table, use identical `--resize`, `--max-keypoints`, matching
threshold, MAGSAC++ threshold, confidence, max iterations and `--seed` for all
methods. The script sets an OpenCV seed per image pair and records every value
in `summary.json`.
