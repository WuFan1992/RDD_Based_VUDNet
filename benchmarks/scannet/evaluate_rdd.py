"""Evaluate an RDD checkpoint on the ScanNet-1500 relative-pose benchmark.

This evaluator follows the public XFeat ScanNet-1500 protocol: matches are
computed once for each of the 1,500 fixed pairs, then relative pose is
estimated at one or more RANSAC pixel thresholds.  It supports both common
public layouts of the benchmark:

1. ``<root>/scannet_test_1500/sceneXXXX_YY/...`` plus ``<root>/test.npz``
   (the layout used by XFeat); and
2. ``<root>/sceneXXXX_YY/...`` plus ``<root>/test.npz`` and, optionally,
   ``intrinsics.npz`` (the historic RDD/TraqPoint layout).

No ScanNet training images are used by this script.


python -m benchmarks.scannet.evaluate_rdd `
  --data-root //shr_filer/filer/projects/ARCAD/Data/FanWU/scanet/ScanNet1500/ `
  --weights checkpoints/rdd-epoch=00-auc@10=0.589.ckpt `
  --config configs/descriptor_g_u_pvgr_utility.yaml `
  --output-dir results/scannet/seed0_full `
  --method sparse --max-keypoints 4096 `
  --pose-estimator poselib --resize 640 480 `
  --eval-seed 0 --device cuda

"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from benchmarks.pose_diagnostics import export_report, pair_record
from benchmarks.utils import compute_pose_error, compute_symmetrical_epipolar_errors, estimate_pose


DEFAULT_RANSAC_THRESHOLDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)


@dataclass(frozen=True)
class ScanNetPair:
    scene: str
    frame0: str
    frame1: str
    image0: Path
    image1: Path
    pose0: Path
    pose1: Path
    intrinsics: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_scalar(value) -> str:
    """Convert values from the benchmark's object array into a path stem."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _scene_name(scene_id, scan_id) -> str:
    first = _normalise_scalar(scene_id)
    second = _normalise_scalar(scan_id)
    if first.startswith("scene"):
        return first
    return f"scene{int(float(first)):04d}_{int(float(second)):02d}"


def _resolve_sequence_root(data_root: Path) -> Path:
    """Return the directory that directly contains ``sceneXXXX_YY`` folders."""
    direct_scenes = list(data_root.glob("scene????_??"))
    nested = data_root / "scannet_test_1500"
    nested_scenes = list(nested.glob("scene????_??")) if nested.is_dir() else []
    if direct_scenes:
        return data_root
    if nested_scenes:
        return nested
    raise FileNotFoundError(
        "Could not find ScanNet scene folders. Expected either "
        f"{data_root}/sceneXXXX_YY or {nested}/sceneXXXX_YY."
    )


def _resolve_gt_path(data_root: Path, sequence_root: Path, requested: Optional[Path]) -> Path:
    candidates = [requested] if requested is not None else []
    candidates.extend([data_root / "test.npz", sequence_root / "test.npz", sequence_root.parent / "test.npz"])
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find test.npz. Pass --gt-path explicitly, or place it next to the "
        "scannet_test_1500 directory."
    )


def _load_legacy_intrinsics(data_root: Path, sequence_root: Path) -> Dict[str, np.ndarray]:
    for path in (data_root / "intrinsics.npz", sequence_root / "intrinsics.npz", sequence_root.parent / "intrinsics.npz"):
        if path.is_file():
            archive = np.load(path, allow_pickle=True)
            return {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
    return {}


def _load_intrinsics(scene_dir: Path, scene: str, legacy: Dict[str, np.ndarray]) -> np.ndarray:
    intrinsic_file = scene_dir / "intrinsic" / "intrinsic_color.txt"
    if intrinsic_file.is_file():
        matrix = np.loadtxt(intrinsic_file, dtype=np.float64)
    elif scene in legacy:
        matrix = legacy[scene]
    else:
        raise FileNotFoundError(
            f"Missing intrinsics for {scene}. Expected {intrinsic_file} or an intrinsics.npz entry."
        )
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[0] < 3 or matrix.shape[1] < 3 or not np.isfinite(matrix[:3, :3]).all():
        raise ValueError(f"Invalid intrinsics for {scene}: shape={matrix.shape}")
    return matrix[:3, :3].copy()


def _frame_file(directory: Path, frame: str, extensions: Sequence[str]) -> Path:
    for extension in extensions:
        candidate = directory / f"{frame}{extension}"
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(directory / f"{frame}{extension}") for extension in extensions)
    raise FileNotFoundError(f"Missing ScanNet frame. Looked for: {expected}")


def load_pairs(data_root: Path, gt_path: Optional[Path] = None) -> Tuple[list[ScanNetPair], Path, Path]:
    data_root = data_root.resolve()
    sequence_root = _resolve_sequence_root(data_root)
    gt_path = _resolve_gt_path(data_root, sequence_root, gt_path)
    gt = np.load(gt_path, allow_pickle=True)
    if "name" not in gt:
        raise KeyError(f"{gt_path} has no 'name' array")
    names = gt["name"]
    if names.ndim != 2 or names.shape[1] < 4:
        raise ValueError(f"Expected test.npz['name'] with shape [N, >=4], got {names.shape}")

    legacy_intrinsics = _load_legacy_intrinsics(data_root, sequence_root)
    pairs: list[ScanNetPair] = []
    for raw in names:
        scene = _scene_name(raw[0], raw[1])
        frame0, frame1 = _normalise_scalar(raw[2]), _normalise_scalar(raw[3])
        scene_dir = sequence_root / scene
        if not scene_dir.is_dir():
            raise FileNotFoundError(f"Scene referenced by {gt_path} is absent: {scene_dir}")
        pairs.append(
            ScanNetPair(
                scene=scene,
                frame0=frame0,
                frame1=frame1,
                image0=_frame_file(scene_dir / "color", frame0, (".jpg", ".png", ".jpeg", ".JPG")),
                image1=_frame_file(scene_dir / "color", frame1, (".jpg", ".png", ".jpeg", ".JPG")),
                pose0=_frame_file(scene_dir / "pose", frame0, (".txt",)),
                pose1=_frame_file(scene_dir / "pose", frame1, (".txt",)),
                intrinsics=_load_intrinsics(scene_dir, scene, legacy_intrinsics),
            )
        )
    if not pairs:
        raise ValueError(f"No pairs found in {gt_path}")
    return pairs, sequence_root, gt_path


def _read_camera_to_world(path: Path) -> np.ndarray:
    pose = np.asarray(np.loadtxt(path, dtype=np.float64), dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"Invalid camera-to-world pose: {path}")
    return pose


def _relative_pose_from_c2w(pose0: np.ndarray, pose1: np.ndarray) -> np.ndarray:
    """Return the 3x4 transform that maps camera-0 coordinates to camera-1."""
    rotation0, translation0 = pose0[:3, :3], pose0[:3, 3:4]
    rotation1, translation1 = pose1[:3, :3], pose1[:3, 3:4]
    rotation = rotation1.T @ rotation0
    translation = rotation1.T @ (translation0 - translation1)
    return np.concatenate([rotation, translation], axis=1)


def _resize_and_scale_intrinsics(
    image: np.ndarray, intrinsics: np.ndarray, size: Optional[Tuple[int, int]]
):
    if image is None:
        raise ValueError("OpenCV failed to decode a ScanNet color image")
    original_height, original_width = image.shape[:2]
    if size is None:
        return image, intrinsics.copy(), (original_width, original_height)
    target_width, target_height = size
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Resize dimensions must be positive")
    if (original_width, original_height) == (target_width, target_height):
        return image, intrinsics.copy(), (original_width, original_height)
    scaled = intrinsics.copy()
    scaled[0, :] *= target_width / float(original_width)
    scaled[1, :] *= target_height / float(original_height)
    scaled[2, :] = (0.0, 0.0, 1.0)
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA), scaled, (original_width, original_height)


def _threshold_tag(threshold: float) -> str:
    return f"{threshold:g}".replace(".", "p")


def _match(helper: Any, image0: np.ndarray, image1: np.ndarray, method: str,
           matching_threshold: float, max_keypoints: int):
    if method == "sparse":
        return helper.match(image0, image1, thr=matching_threshold, resize=None, top_k=max_keypoints)
    if method == "dense":
        return helper.match_dense(image0, image1, thr=matching_threshold, resize=None)
    if method == "lightglue":
        return helper.match_lg(image0, image1, thr=matching_threshold, resize=None, top_k=max_keypoints)
    raise ValueError(f"Unsupported method: {method}")


def _normalised_ransac_threshold(pixel_threshold: float, k0: np.ndarray, k1: np.ndarray) -> float:
    # ``benchmarks.utils.estimate_pose`` expects a normalised threshold.  The
    # denominator is the mean focal length used by the XFeat/OpenCV protocol.
    focal_mean = np.mean(np.abs(k0[:2, :2])) + np.mean(np.abs(k1[:2, :2]))
    if focal_mean <= 0 or not np.isfinite(focal_mean):
        raise ValueError("Invalid focal lengths in ScanNet intrinsics")
    return pixel_threshold / float(focal_mean)


def _poselib_camera(intrinsics: np.ndarray) -> dict:
    """Use the same PINHOLE-camera representation as XFeat's evaluator."""
    return {
        "model": "PINHOLE",
        "width": int(round(2.0 * intrinsics[0, 2])),
        "height": int(round(2.0 * intrinsics[1, 2])),
        "params": [
            float(intrinsics[0, 0]),
            float(intrinsics[1, 1]),
            float(intrinsics[0, 2]),
            float(intrinsics[1, 2]),
        ],
    }


def _estimate_relative_pose(
    keypoints0: np.ndarray,
    keypoints1: np.ndarray,
    k0: np.ndarray,
    k1: np.ndarray,
    pixel_threshold: float,
    estimator: str,
):
    """Estimate pose with XFeat-compatible PoseLib settings or OpenCV."""
    if len(keypoints0) < 5:
        return None
    if estimator == "poselib":
        try:
            import poselib
        except ImportError as exc:
            raise ImportError(
                "PoseLib is required for --pose-estimator poselib. Install it with `pip install poselib`, "
                "or run the internal OpenCV variant with --pose-estimator opencv."
            ) from exc
        pose, details = poselib.estimate_relative_pose(
            keypoints0.astype(np.float64).tolist(),
            keypoints1.astype(np.float64).tolist(),
            _poselib_camera(k0),
            _poselib_camera(k1),
            {
                "max_iterations": 10000,
                "success_prob": 0.99999,
                "max_epipolar_error": pixel_threshold,
            },
            {},
        )
        inliers = np.asarray(details.get("inliers", []), dtype=bool).reshape(-1)
        if pose is None or len(inliers) != len(keypoints0) or not np.any(inliers):
            return None
        return np.asarray(pose.R), np.asarray(pose.t).reshape(3, 1), inliers

    return estimate_pose(
        keypoints0,
        keypoints1,
        k0,
        k1,
        _normalised_ransac_threshold(pixel_threshold, k0, k1),
        conf=0.99999,
        estimator="opencv",
    )


def _result_summary(report: dict) -> dict:
    stats = report["overall"]
    return {
        "auc_5": 100.0 * stats["auc_5"],
        "auc_10": 100.0 * stats["auc_10"],
        "auc_20": 100.0 * stats["auc_20"],
        "mean_auc": 100.0 * (stats["auc_5"] + stats["auc_10"] + stats["auc_20"]) / 3.0,
        "pose_failure_rate": stats["pose_estimation_failure_rate"],
        "mean_matches": stats["mean_matches"],
        "inlier_ratio": stats["inlier_ratio_pair_mean"],
    }


def evaluate(args: argparse.Namespace) -> dict:
    # Keep command-line help and layout inspection independent of the model's
    # optional training dependencies (notably yacs).
    from src.RDD import build
    from src.RDD_helper import RDD_helper

    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    if args.max_pairs == 0 or args.max_pairs < -1:
        raise ValueError("--max-pairs must be -1 or a positive integer")
    if not 0.0 <= args.matching_threshold <= 1.0:
        raise ValueError("--matching-threshold must be in [0, 1]")
    if args.max_keypoints < 1:
        raise ValueError("--max-keypoints must be positive")
    if args.epi_threshold <= 0 or not np.isfinite(args.epi_threshold):
        raise ValueError("--epi-threshold must be finite and positive")
    if args.coverage_grid_size < 1:
        raise ValueError("--coverage-grid-size must be positive")
    thresholds = tuple(float(value) for value in args.ransac_thresholds)
    if not thresholds or any(value <= 0 or not np.isfinite(value) for value in thresholds):
        raise ValueError("--ransac-thresholds must contain finite positive pixel thresholds")

    pairs, sequence_root, gt_path = load_pairs(args.data_root, args.gt_path)
    if args.max_pairs > 0:
        pairs = pairs[:args.max_pairs]

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device requests CUDA, but PyTorch cannot see a CUDA device")
    device = torch.device(args.device)
    # ``RDD.eval()`` initialises the soft detector but, unlike the standard
    # nn.Module implementation, currently returns ``None``.  Do not chain it
    # after ``to()`` or the local ``model`` variable would become ``None``.
    model = build(config=args.config, weights=args.weights)
    model.to(device)
    model.eval()
    helper = RDD_helper(model)
    records: Dict[float, list[dict]] = {threshold: [] for threshold in thresholds}

    resize = None if args.resize is None else (int(args.resize[0]), int(args.resize[1]))
    with torch.inference_mode():
        for pair_index, pair in enumerate(tqdm(pairs, desc="ScanNet-1500")):
            image0_raw = cv2.imread(str(pair.image0), cv2.IMREAD_COLOR)
            image1_raw = cv2.imread(str(pair.image1), cv2.IMREAD_COLOR)
            image0, k0, _ = _resize_and_scale_intrinsics(image0_raw, pair.intrinsics, resize)
            image1, k1, _ = _resize_and_scale_intrinsics(image1_raw, pair.intrinsics, resize)
            pose_gt = _relative_pose_from_c2w(_read_camera_to_world(pair.pose0), _read_camera_to_world(pair.pose1))

            if args.eval_seed is not None:
                seed_key = f"{pair.scene}|{pair.frame0}|{pair.frame1}"
                pair_seed = (int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16) + args.eval_seed) % (2**31 - 1)
                cv2.setRNGSeed(pair_seed)
            keypoints0, keypoints1, _confidence = _match(
                helper, image0, image1, args.method, args.matching_threshold, args.max_keypoints
            )
            epipolar_errors = compute_symmetrical_epipolar_errors(
                pose_gt, keypoints0, keypoints1, k0, k1, device="cpu"
            ).cpu().numpy()

            for pixel_threshold in thresholds:
                if args.eval_seed is not None:
                    # Essential-matrix RANSAC is stochastic; use the same seed
                    # for every model and preserve a distinct stream per setting.
                    cv2.setRNGSeed(pair_seed)
                estimate = _estimate_relative_pose(
                    keypoints0,
                    keypoints1,
                    k0,
                    k1,
                    pixel_threshold,
                    args.pose_estimator,
                )
                if estimate is None:
                    rotation_error = translation_error = float("inf")
                    inlier_mask = None
                    returned_pose = False
                else:
                    rotation_est, translation_est, inlier_mask = estimate
                    translation_error, rotation_error = compute_pose_error(pose_gt, rotation_est, translation_est)
                    returned_pose = True
                records[pixel_threshold].append(
                    pair_record(
                        pair.scene,
                        pair_index,
                        pair.image0.relative_to(sequence_root),
                        pair.image1.relative_to(sequence_root),
                        epipolar_errors,
                        inlier_mask,
                        translation_error,
                        rotation_error,
                        returned_pose,
                        epi_threshold=args.epi_threshold,
                        points0=keypoints0,
                        points1=keypoints1,
                        image_size0=(image0.shape[1], image0.shape[0]),
                        image_size1=(image1.shape[1], image1.shape[0]),
                        coverage_grid_size=args.coverage_grid_size,
                    )
                )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "benchmark": "ScanNet-1500",
        "protocol": "fixed pairs, one RDD matching pass per pair, RANSAC pixel-threshold sweep",
        "data_root": str(args.data_root.resolve()),
        "sequence_root": str(sequence_root),
        "gt_path": str(gt_path),
        "gt_sha256": _sha256(gt_path),
        "weights": str(args.weights),
        "weights_sha256": _sha256(args.weights),
        "config": str(args.config) if args.config else None,
        "config_sha256": _sha256(args.config) if args.config else None,
        "num_pairs": len(pairs),
        "method": args.method,
        "pose_estimator": args.pose_estimator,
        "matching_threshold": args.matching_threshold,
        "max_keypoints": args.max_keypoints,
        "resize_width_height": resize,
        "epipolar_threshold": args.epi_threshold,
        "coverage_grid_size": args.coverage_grid_size,
        "eval_seed": args.eval_seed,
        "ransac_pixel_thresholds": list(thresholds),
        "opencv_version": cv2.__version__,
        "torch_version": torch.__version__,
    }
    threshold_summaries = {}
    for pixel_threshold, rows in records.items():
        threshold_dir = args.output_dir / f"ransac_{_threshold_tag(pixel_threshold)}px"
        threshold_dir.mkdir(parents=False, exist_ok=False)
        report = export_report(
            threshold_dir,
            rows,
            {**manifest, "ransac_pixel_threshold": pixel_threshold},
        )
        threshold_summaries[str(pixel_threshold)] = _result_summary(report)

    # This is deliberately the same selection rule used by XFeat's public
    # evaluator.  For a strictly held-out comparison, fix this threshold before
    # looking at the final ScanNet results instead of selecting it here.
    best_threshold = max(
        thresholds,
        key=lambda threshold: threshold_summaries[str(threshold)]["mean_auc"],
    )
    summary = {
        "selection_rule": "maximum mean of AUC@5, AUC@10 and AUC@20 over the listed RANSAC thresholds",
        "best_ransac_pixel_threshold": best_threshold,
        "best": threshold_summaries[str(best_threshold)],
        "all_thresholds": threshold_summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Benchmark root or its parent; see benchmarks/scannet/README.md.")
    parser.add_argument("--gt-path", type=Path, default=None,
                        help="Optional explicit test.npz path.")
    parser.add_argument("--weights", type=Path, required=True, help="RDD Lightning checkpoint or state dict.")
    parser.add_argument("--config", type=Path, default=None, help="Model YAML; omitted if embedded in a Lightning checkpoint.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory. It is never overwritten.")
    parser.add_argument("--method", choices=("sparse", "dense", "lightglue"), default="sparse")
    parser.add_argument("--pose-estimator", choices=("poselib", "opencv"), default="poselib")
    parser.add_argument("--matching-threshold", type=float, default=0.01)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--resize", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(640, 480),
                        help="Explicit input size. Use --no-resize to retain source size (default: 640 480).")
    parser.add_argument("--no-resize", dest="resize", action="store_const", const=None,
                        help="Do not resize images before extraction; intrinsics remain in source pixels.")
    parser.add_argument("--ransac-thresholds", type=float, nargs="+", default=DEFAULT_RANSAC_THRESHOLDS,
                        help="RANSAC pixel threshold(s). Defaults to the XFeat sweep 0.5 ... 6.0.")
    parser.add_argument("--epi-threshold", type=float, default=5e-4,
                        help="GT squared symmetric epipolar-distance threshold for matching precision (ScanNet default: 5e-4).")
    parser.add_argument("--coverage-grid-size", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=-1, help="Use a prefix of pairs for a smoke test; -1 uses all 1,500.")
    parser.add_argument("--eval-seed", type=int, default=0,
                        help="Per-pair OpenCV-RANSAC seed; use the same value for all compared models.")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda, cuda:0, or cpu.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate(args)
    best = summary["best"]
    print(
        "ScanNet-1500 best result "
        f"(RANSAC {summary['best_ransac_pixel_threshold']:g}px): "
        f"AUC@5/10/20 = {best['auc_5']:.2f}/{best['auc_10']:.2f}/{best['auc_20']:.2f}"
    )


if __name__ == "__main__":
    main()
