# Validation match visualisation

This directory is independent of training and of the existing benchmark files.
It adds no hooks to the model or dataloader.  Each entry point reads the same
ordered validation sequence:

1. all `.npz` files in `datasets/train_data/megadepth_indices/scene_info_val_1500`, sorted by filename;
2. the original `pair_infos` order inside each file.

Use the same `--data-root`, `--resize`, `--max-keypoints`, `--eval-seed`, and
`--pair-index` values for every method. `--pair-index N` produces the same
single validation pair for all methods, which is convenient for paper figures.

Every PNG contains:

- green lines: GT-correct matches (`squared symmetric epipolar error < 1e-4` by default);
- red lines: GT-incorrect matches;
- the counts of green/red/total matches and their GT match precision;
- one complete image-pair inference time in milliseconds (including that method's preprocessing,
  detection, description and matching, but excluding image I/O, GT geometry, pose estimation and drawing);
- relative-pose rotation error, translation error, and `max(R,t)` pose error,
  estimated from that method's matches using the same calibrated OpenCV RANSAC
  path and thresholds as `benchmarks/mega_1500.py`;
- RANSAC inlier count/ratio, or `FAILED` when pose estimation cannot return a pose.

`manifest.csv` and `manifest.json` contain the same per-pair values in a
machine-readable form. `inference_summary.json` reports mean, median, min,
max and total inference time over the exported pairs. `skipped_pairs.jsonl`
records unreadable or corrupt MegaDepth image pairs without stopping an export.

The RGB external baselines use mutual nearest-neighbour cosine matching. PosA
uses its native Dual-Softmax matcher. These tools are intended for qualitative
figures, not as a replacement for the project pose benchmark; keep the normal
`mega_1500.py` evaluation for quantitative tables.

## Commands

Run commands from the project root. The examples export the same validation
pair (`--pair-index 0`) to five separate folders. Remove `--pair-index 0` to
export every validation pair, or use `--max-pairs K` for an ordered prefix.

```powershell
python -m benchmarks.descriptor_match_visualization.visualize_posa `
  --weights checkpoints/your_rdd.ckpt `
  --output-dir results/descriptor_match_visualizations/rdd `
  --pair-index 0 --device cuda

python -m benchmarks.descriptor_match_visualization.visualize_superpoint `
  --output-dir results/descriptor_match_visualizations/superpoint `
  --pair-index 0 --device cuda

python -m benchmarks.descriptor_match_visualization.visualize_disk `
  --output-dir results/descriptor_match_visualizations/disk `
  --pair-index 0 --device cuda

python -m benchmarks.descriptor_match_visualization.visualize_alike `
  --alike-root D:/third_party/ALIKE `
  --alike-weights D:/third_party/ALIKE/models/alike-n.pth `
  --output-dir results/descriptor_match_visualizations/alike `
  --pair-index 0 --device cuda

python -m benchmarks.descriptor_match_visualization.visualize_xfeat `
  --xfeat-root D:/third_party/accelerated_features `
  --xfeat-weights D:/third_party/accelerated_features/weights/xfeat.pt `
  --output-dir results/descriptor_match_visualizations/xfeat `
  --pair-index 0 --device cuda
```

`visualize_alike.py` deliberately uses the official **ALIKE** checkout, not
the related ALIKED implementation that is vendored elsewhere in this project.
This keeps the paper label faithful to the actual model.  XFeat and ALIKE
therefore require a local upstream checkout and weights, supplied through their
respective command-line arguments. The public SuperPoint and DISK weights are
downloaded by their upstream loaders if they are not already in the
PyTorch/Kornia cache. For offline cluster use, run once on a networked machine
or pre-populate the corresponding model cache.

For the full validation sequence, a paper-friendly display cap is used by
default (`--max-draw-matches 400`); it affects only how many lines are drawn,
never the green/red counts or pose estimate. Use `--max-draw-matches -1` to
draw every returned match.
