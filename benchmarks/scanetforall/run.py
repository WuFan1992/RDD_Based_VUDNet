"""Evaluate local features using the project's ScanNet-1500 protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from benchmarks.mega1500forall.extractors import METHODS, THIRD, PairMatcher, build_extractor, defaults, require
from benchmarks.pose_diagnostics import export_report, pair_record
from benchmarks.scannet.evaluate_posa import (
    DEFAULT_RANSAC_THRESHOLDS, _estimate_relative_pose, _read_camera_to_world,
    _relative_pose_from_c2w, _resize_and_scale_intrinsics, _result_summary,
    _sha256, _threshold_tag, load_pairs,
)
from benchmarks.utils import compute_pose_error, compute_symmetrical_epipolar_errors


DEFAULT_DATA_ROOT = Path("//shr_filer/filer/projects/ARCAD/Data/FanWU/scanet/ScanNet1500")


class ScanNetMatcher(PairMatcher):
    """The ScanNet evaluator has already resized the image and its intrinsics."""

    def prepare(self, image):
        # Match PosAHelper's existing BGR input for local/RDD models. External
        # models consume RGB, as in mega1500forall. No second resizing here.
        image = image if self.method in {"rdd", "ours", "posa"} else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return tensor.to(self.device), torch.ones(2, device=self.device)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=METHODS, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--gt-path", type=Path)
    parser.add_argument("--weights", type=Path, help="Override the model's default checkpoint.")
    parser.add_argument("--descriptor-weights", type=Path, default=THIRD / "weights/dedode/dedode_descriptor_B.pth")
    parser.add_argument("--config", type=Path, help="Training model YAML for ours/posa, if needed.")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory; existing results are not overwritten.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resize", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(640, 480))
    parser.add_argument("--no-resize", dest="resize", action="store_const", const=None)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--matcher", choices=("dual-softmax", "mnn"), default="dual-softmax")
    parser.add_argument("--matching-threshold", type=float, default=0.01, help="Dual-Softmax confidence threshold.")
    parser.add_argument("--inverse-temperature", type=float, default=20.0)
    parser.add_argument("--mnn-threshold", type=float, default=0.0, help="Minimum cosine similarity for MNN.")
    parser.add_argument("--pose-estimator", choices=("poselib", "opencv"), default="poselib")
    parser.add_argument("--ransac-thresholds", type=float, nargs="+", default=DEFAULT_RANSAC_THRESHOLDS)
    parser.add_argument("--epi-threshold", type=float, default=5e-4)
    parser.add_argument("--coverage-grid-size", type=int, default=8)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int, default=-1, help="-1 for all pairs; positive value for a prefix smoke test.")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    if args.config is not None and args.model not in {"ours", "posa"}:
        parser.error("--config is only used for --model ours/posa")
    if args.max_keypoints < 1 or args.max_pairs == 0 or args.max_pairs < -1:
        parser.error("--max-keypoints must be positive; --max-pairs must be -1 or positive")
    if args.resize is not None and min(args.resize) < 32:
        parser.error("--resize width and height must be at least 32")
    if not math.isfinite(args.matching_threshold) or not 0 <= args.matching_threshold <= 1:
        parser.error("--matching-threshold must be finite and in [0,1]")
    if not math.isfinite(args.inverse_temperature) or args.inverse_temperature <= 0:
        parser.error("--inverse-temperature must be finite and positive")
    if not math.isfinite(args.mnn_threshold) or not -1 <= args.mnn_threshold <= 1:
        parser.error("--mnn-threshold must be finite and in [-1,1]")
    if not math.isfinite(args.epi_threshold) or args.epi_threshold <= 0 or args.coverage_grid_size < 1:
        parser.error("--epi-threshold and --coverage-grid-size must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in args.ransac_thresholds):
        parser.error("--ransac-thresholds must be finite and positive")
    if len({_threshold_tag(x) for x in args.ransac_thresholds}) != len(args.ransac_thresholds):
        parser.error("--ransac-thresholds must produce distinct output directory names")
    return args


def evaluate(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable: {args.device}")
    if args.pose_estimator == "poselib":
        try:
            import poselib  # noqa: F401
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError("PoseLib or its compiled backend failed to import in this Python environment. "
                               "Install a compatible poselib build, or use --pose-estimator opencv for an internal comparison.") from exc

    weights = require(args.weights or defaults(args.model), f"{args.model} checkpoint")
    extra_weights = []
    if args.model == "dedodev2":
        extra_weights.append(require(args.descriptor_weights, "DeDoDe-B descriptor checkpoint"))
    if args.model == "traqpoint":
        extra_weights.append(require(THIRD / "traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth", "TraqPoint DINOv3 checkpoint"))
    config = require(args.config, "model config") if args.config else None
    pairs, sequence_root, gt_path = load_pairs(args.data_root, args.gt_path)
    if args.max_pairs > 0:
        pairs = pairs[:args.max_pairs]
    torch.manual_seed(args.eval_seed)
    np.random.seed(args.eval_seed % (2**32))
    extractor = build_extractor(args.model, weights, args.descriptor_weights, config, device, args.max_keypoints)
    helper = ScanNetMatcher(args.model, extractor, device, None, args.matcher, args.matching_threshold,
                            args.inverse_temperature, args.mnn_threshold)
    thresholds = tuple(float(value) for value in args.ransac_thresholds)
    records = {threshold: [] for threshold in thresholds}
    resize = tuple(args.resize) if args.resize is not None else None

    with torch.inference_mode():
        for pair_index, pair in enumerate(tqdm(pairs, desc=f"ScanNet-1500 {args.model}")):
            raw0 = cv2.imread(str(pair.image0), cv2.IMREAD_COLOR)
            raw1 = cv2.imread(str(pair.image1), cv2.IMREAD_COLOR)
            image0, k0, _ = _resize_and_scale_intrinsics(raw0, pair.intrinsics, resize)
            image1, k1, _ = _resize_and_scale_intrinsics(raw1, pair.intrinsics, resize)
            pose_gt = _relative_pose_from_c2w(_read_camera_to_world(pair.pose0), _read_camera_to_world(pair.pose1))
            seed_key = f"{pair.scene}|{pair.frame0}|{pair.frame1}"
            pair_seed = (int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16) + args.eval_seed) % (2**31 - 1)
            cv2.setRNGSeed(pair_seed)
            keypoints0, keypoints1, _ = helper.match(image0, image1)
            epi_errors = compute_symmetrical_epipolar_errors(pose_gt, keypoints0, keypoints1, k0, k1, device="cpu").cpu().numpy()

            for threshold in thresholds:
                cv2.setRNGSeed(pair_seed)
                estimate = _estimate_relative_pose(keypoints0, keypoints1, k0, k1, threshold, args.pose_estimator)
                if estimate is None:
                    translation_error = rotation_error = float("inf")
                    inlier_mask, returned_pose = None, False
                else:
                    rotation, translation, inlier_mask = estimate
                    translation_error, rotation_error = compute_pose_error(pose_gt, rotation, translation)
                    returned_pose = True
                records[threshold].append(pair_record(
                    pair.scene, pair_index, pair.image0.relative_to(sequence_root), pair.image1.relative_to(sequence_root),
                    epi_errors, inlier_mask, translation_error, rotation_error, returned_pose,
                    epi_threshold=args.epi_threshold, points0=keypoints0, points1=keypoints1,
                    image_size0=(image0.shape[1], image0.shape[0]), image_size1=(image1.shape[1], image1.shape[0]),
                    coverage_grid_size=args.coverage_grid_size,
                ))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "benchmark": "ScanNet-1500", "protocol": "fixed pairs, one matching pass per pair, RANSAC pixel-threshold sweep",
        "data_root": str(args.data_root.resolve()), "sequence_root": str(sequence_root),
        "gt_path": str(gt_path), "gt_sha256": _sha256(gt_path),
        "model": args.model, "weights": str(weights), "weights_sha256": _sha256(weights),
        "extra_weights_sha256": {str(path): _sha256(path) for path in extra_weights},
        "config": str(config) if config else None, "config_sha256": _sha256(config) if config else None,
        "num_pairs": len(pairs), "max_pairs": args.max_pairs, "limited_run_not_full_benchmark": args.max_pairs > 0,
        "matcher_policy": args.matcher, "matching_threshold": args.matching_threshold,
        "inverse_temperature": args.inverse_temperature, "mnn_cosine_threshold": args.mnn_threshold,
        "max_keypoints": args.max_keypoints, "resize_width_height": resize,
        "color_order": "BGR" if args.model in {"ours", "posa", "rdd"} else "RGB",
        "pose_estimator": args.pose_estimator, "ransac_pixel_thresholds": list(thresholds),
        "epipolar_threshold": args.epi_threshold, "coverage_grid_size": args.coverage_grid_size,
        "eval_seed": args.eval_seed, "opencv_version": cv2.__version__, "torch_version": torch.__version__,
        "python_version": sys.version.split()[0], "device": str(device),
        "upal_evaluation": "point features only" if args.model == "upal" else None,
        "dedode_variant": "v2 detector L + descriptor B" if args.model == "dedodev2" else None,
    }
    summaries = {}
    for threshold, rows in records.items():
        directory = args.output_dir / f"ransac_{_threshold_tag(threshold)}px"
        directory.mkdir()
        report = export_report(directory, rows, {**manifest, "ransac_pixel_threshold": threshold})
        summaries[str(threshold)] = _result_summary(report)
    best_threshold = max(thresholds, key=lambda threshold: summaries[str(threshold)]["mean_auc"])
    summary = {
        "selection_rule": "maximum mean of AUC@5, AUC@10 and AUC@20 over the listed RANSAC thresholds",
        "best_ransac_pixel_threshold": best_threshold, "best": summaries[str(best_threshold)],
        "all_thresholds": summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main():
    args = parse_args()
    summary = evaluate(args)
    best = summary["best"]
    print(f"ScanNet-1500 {args.model}: AUC@5/10/20 = {best['auc_5']:.2f}/{best['auc_10']:.2f}/{best['auc_20']:.2f} "
          f"(RANSAC {summary['best_ransac_pixel_threshold']:g}px; {args.matcher})")


if __name__ == "__main__":
    main()
