# Official local-feature inference timing

`time_official_local_features.py` measures a complete **single-image** sparse
feature extraction: the network forward pass, keypoint selection, and
descriptor sampling. It does not time image I/O, image resize, checkpoint
loading, matching, RANSAC, or pose estimation.

The following official repositories and weights have been placed in
`third_party/`:

| Method | Source | Local checkpoint |
| --- | --- | --- |
| RDD | `third_party/rdd_official` | `third_party/weights/rdd/rdd.pth` |
| RIPE | `third_party/ripe_official` | `third_party/weights/ripe/ripe_weights.pth` |
| TraqPoint | `third_party/traqpoint_official` | `third_party/weights/traqpoint/traqpoint_best.pth` |
| RIPE++ | `third_party/ripepp_official` | `third_party/weights/ripepp/ripe++.ckpt` |

All commands must be started from the project root. For a meaningful GPU
latency number, keep the same image, resize, GPU, and keypoint budget across
methods.

```powershell
python -m benchmarks.inference_timing.time_official_local_features `
  --method rdd --image PATH_TO_IMAGE --device cuda --resize 1600 `
  --max-keypoints 4096 --warmup 10 --runs 50 `
  --output results/inference_time/rdd.json
```

Replace `rdd` with `ripe`, `traqpoint`, or `ripepp` to time the other three
methods. The JSON report contains the mean, median, p90, minimum, and maximum
per-image latency in milliseconds plus the returned keypoint count.

## Method-specific prerequisites

- **RDD and RIPE** were loaded successfully with the existing `sdr`
  environment on CUDA. RDD will use a slower PyTorch deformable-attention
  fallback unless its optional CUDA operator is compiled; report this clearly
  if you compare its latency with other methods.
- **TraqPoint** also requires
  `dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth`. Its authors require
  that you obtain this DINOv3 weight through the official release after
  accepting its licence. Copy it to
  `third_party/traqpoint_official/third_party/` before running the timer.
- **RIPE++** requires Python 3.10 or newer. The existing `sdr` environment is
  Python 3.9, so run this method in a separate Python 3.10+ environment with
  the dependencies declared by `third_party/ripepp_official/pyproject.toml`.
  The timing script checks this before importing RIPE++.

The `--runs` repetitions are only for a stable estimate of the latency of one
inference call on the same image. They do not form a batch and no result is
averaged across images.
