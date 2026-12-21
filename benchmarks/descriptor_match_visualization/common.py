"""Common, side-effect-free utilities for descriptor match visualisation.

The command-line entry points in this directory use this module to ensure
that every method reads exactly the same MegaDepth validation pairs, in the
same order, and evaluates the same geometric criterion.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from benchmarks.utils import (
    compute_pose_error,
    compute_relative_pose,
    compute_symmetrical_epipolar_errors,
    estimate_pose,
)


# Keep this conversion identical to src.dataset.megadepth.fix_path_from_d2net,
# but local so that this qualitative tool never changes the training package.
def fix_path_from_d2net(path: object) -> str:
    """Convert legacy D2-Net MegaDepth entries to the local dataset layout."""
    if path is None:
        return ""
    path = str(path)
    return (
        path.replace("Undistorted_SfM/", "")
        .replace("images", "dense0/imgs")
        .replace("phoenix/S6/zl548/MegaDepth_v1/", "")
    )


@dataclass
class ValidationPair:
    """All metadata needed to run one ordered validation pair."""

    global_pair_index: int
    index_file: Path
    scene_name: str
    pair_index: int
    image0_relative: str
    image1_relative: str
    image0_path: Path
    image1_path: Path
    K0: np.ndarray
    K1: np.ndarray
    R_gt: np.ndarray
    t_gt: np.ndarray

    @property
    def T0_to_1(self) -> np.ndarray:
        return np.concatenate((self.R_gt, self.t_gt.reshape(3, 1)), axis=-1)


@dataclass
class PoseResult:
    """Result of estimating relative pose from the displayed matches."""

    success: bool
    translation_error_deg: Optional[float]
    rotation_error_deg: Optional[float]
    pose_error_deg: Optional[float]
    ransac_inlier_count: int
    ransac_inlier_ratio: float


Matcher = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add arguments shared by the five public entry points."""
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("datasets"),
        help=(
            "Dataset root.  By default images are read from "
            "<data-root>/MegaDepth_v1 and validation indices from "
            "<data-root>/train_data/megadepth_indices/scene_info_val_1500."
        ),
    )
    parser.add_argument(
        "--val-indices-root",
        type=Path,
        default=Path("train_data/megadepth_indices/scene_info_val_1500"),
        help="Validation-index directory, relative to --data-root unless absolute.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="MegaDepth image root. Defaults to <data-root>/MegaDepth_v1.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for PNG figures, manifest.csv, manifest.json, and skipped_pairs.jsonl.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=1600,
        help="Long image side for feature extraction; <= 0 keeps original resolution.",
    )
    parser.add_argument(
        "--max-keypoints",
        type=int,
        default=4096,
        help="Maximum detected points per image.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional prefix length of the ordered validation sequence.",
    )
    parser.add_argument(
        "--pair-index",
        type=int,
        default=None,
        help="Optional global validation-pair index. Useful for producing one paper figure.",
    )
    parser.add_argument(
        "--epi-threshold",
        type=float,
        default=1e-4,
        help="GT squared symmetric epipolar-error threshold for green/red labels.",
    )
    parser.add_argument(
        "--pose-estimator",
        choices=("opencv", "poselib"),
        default="opencv",
        help="Relative-pose estimator. Default matches mega_1500.py.",
    )
    parser.add_argument(
        "--ransac-pixel-threshold",
        type=float,
        default=0.5,
        help="Pixel RANSAC threshold before intrinsics normalisation; matches mega_1500.py.",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=0,
        help="Per-pair OpenCV RANSAC seed. Use the same value for all methods.",
    )
    parser.add_argument(
        "--max-draw-matches",
        type=int,
        default=400,
        help=(
            "Maximum lines drawn per figure. Counts always use every match; "
            "<= 0 draws every match."
        ),
    )
    parser.add_argument(
        "--display-max-side",
        type=int,
        default=1000,
        help="Maximum long side of each image in saved PNGs; does not affect matching.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, e.g. cuda or cpu.",
    )
    return parser


def validate_common_args(args: argparse.Namespace) -> None:
    if args.resize == 0:
        raise ValueError("--resize must be positive or negative (to keep original size), not zero.")
    if args.max_keypoints < 1:
        raise ValueError("--max-keypoints must be positive.")
    if args.max_pairs is not None and args.max_pairs < 1:
        raise ValueError("--max-pairs must be positive when provided.")
    if args.pair_index is not None and args.pair_index < 0:
        raise ValueError("--pair-index must be non-negative.")
    if args.epi_threshold <= 0:
        raise ValueError("--epi-threshold must be positive.")
    if args.display_max_side < 1:
        raise ValueError("--display-max-side must be positive.")
    if args.ransac_pixel_threshold <= 0:
        raise ValueError("--ransac-pixel-threshold must be positive.")


def resolve_dataset_paths(args: argparse.Namespace) -> Tuple[Path, Path]:
    data_root = Path(args.data_root)
    index_root = Path(args.val_indices_root)
    if not index_root.is_absolute():
        index_root = data_root / index_root
    image_root = Path(args.image_root) if args.image_root is not None else data_root / "MegaDepth_v1"
    return index_root, image_root


def iter_validation_pairs(args: argparse.Namespace) -> Iterator[ValidationPair]:
    """Yield validation pairs in deterministic file and pair_infos order.

    The default directory is the same one passed to the project validation
    datamodule.  Files are sorted lexicographically and no random sampling is
    performed, so all five scripts see exactly the same global pair indices.
    """
    index_root, image_root = resolve_dataset_paths(args)
    if not index_root.is_dir():
        raise FileNotFoundError(f"Validation-index directory does not exist: {index_root}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"MegaDepth image root does not exist: {image_root}")

    index_files = sorted(index_root.glob("*.npz"))
    if not index_files:
        raise FileNotFoundError(f"No .npz validation indices found in: {index_root}")

    global_index = 0
    yielded = 0
    for index_file in index_files:
        # The project currently patches np.load in some execution paths to
        # return a plain dict instead of NpzFile.  Support both forms; only
        # NpzFile needs explicit closing.
        scene = np.load(index_file, allow_pickle=True)
        try:
            scene_keys = scene.files if hasattr(scene, "files") else scene.keys()
            required = {"pair_infos", "intrinsics", "poses", "image_paths"}
            missing = required.difference(scene_keys)
            if missing:
                raise KeyError(f"{index_file} is missing fields: {sorted(missing)}")

            pairs = scene["pair_infos"]
            intrinsics = scene["intrinsics"]
            poses = scene["poses"]
            image_paths = scene["image_paths"]
            scene_name = index_file.stem

            for pair_index, pair_info in enumerate(pairs):
                pair_global_index = global_index
                global_index += 1

                if args.pair_index is not None and pair_global_index != args.pair_index:
                    continue
                if args.max_pairs is not None and yielded >= args.max_pairs:
                    return

                idx0, idx1 = map(int, pair_info[0])
                image0_relative = fix_path_from_d2net(image_paths[idx0])
                image1_relative = fix_path_from_d2net(image_paths[idx1])
                image0_path = _resolve_image_path(image_root, image0_relative)
                image1_path = _resolve_image_path(image_root, image1_relative)

                T0 = np.asarray(poses[idx0], dtype=np.float64)
                T1 = np.asarray(poses[idx1], dtype=np.float64)
                R_gt, t_gt = compute_relative_pose(T0[:3, :3], T0[:3, 3], T1[:3, :3], T1[:3, 3])
                yield ValidationPair(
                    global_pair_index=pair_global_index,
                    index_file=index_file,
                    scene_name=scene_name,
                    pair_index=pair_index,
                    image0_relative=image0_relative,
                    image1_relative=image1_relative,
                    image0_path=image0_path,
                    image1_path=image1_path,
                    K0=np.asarray(intrinsics[idx0], dtype=np.float64).copy(),
                    K1=np.asarray(intrinsics[idx1], dtype=np.float64).copy(),
                    R_gt=np.asarray(R_gt, dtype=np.float64),
                    t_gt=np.asarray(t_gt, dtype=np.float64),
                )
                yielded += 1
        finally:
            close = getattr(scene, "close", None)
            if callable(close):
                close()


def _resolve_image_path(image_root: Path, image_relative: str) -> Path:
    image_path = Path(image_relative)
    return image_path if image_path.is_absolute() else image_root / image_path


def load_bgr_image(path: Path) -> np.ndarray:
    """Read a non-empty image and give a concise error for a broken asset."""
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
        if path.stat().st_size == 0:
            raise OSError(f"Image exists but is zero bytes: {path}")
    except OSError:
        raise
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"OpenCV could not read image: {path}")
    return image


def resized_rgb_tensor(
    image_bgr: np.ndarray,
    resize_long_side: int,
    device: torch.device,
    multiple: int = 32,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Return an RGB tensor and scale from original to tensor coordinates.

    Rounding spatial sizes to a multiple of 32 follows the RDD sparse
    inference path.  Keypoints are later divided by this scale, hence all
    geometric evaluation is performed in the original image coordinate frame.
    """
    original_h, original_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    if resize_long_side is not None and resize_long_side > 0:
        scale = float(resize_long_side) / float(max(original_h, original_w))
        target_h = max(multiple, int((original_h * scale) // multiple * multiple))
        target_w = max(multiple, int((original_w * scale) // multiple * multiple))
        if (target_h, target_w) != (original_h, original_w):
            image_rgb = cv2.resize(image_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

    resized_h, resized_w = image_rgb.shape[:2]
    scale_xy = np.array([resized_w / original_w, resized_h / original_h], dtype=np.float64)
    tensor = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1).float()
    tensor = (tensor / 255.0).unsqueeze(0).to(device)
    return tensor, scale_xy


@torch.inference_mode()
def mutual_nearest_neighbor(
    descriptors0: torch.Tensor,
    descriptors1: torch.Tensor,
    min_similarity: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MNN matching with cosine similarity for L2-normalised descriptors."""
    if descriptors0.ndim != 2 or descriptors1.ndim != 2:
        raise ValueError("Descriptors must have shape [N, D].")
    if descriptors0.shape[0] == 0 or descriptors1.shape[0] == 0:
        empty_index = torch.empty(0, dtype=torch.long, device=descriptors0.device)
        empty_score = torch.empty(0, dtype=descriptors0.dtype, device=descriptors0.device)
        return empty_index, empty_index, empty_score

    descriptors0 = torch.nn.functional.normalize(descriptors0, p=2, dim=-1)
    descriptors1 = torch.nn.functional.normalize(descriptors1, p=2, dim=-1)
    similarity = descriptors0 @ descriptors1.transpose(0, 1)
    scores0, index1 = similarity.max(dim=1)
    index0_from_1 = similarity.argmax(dim=0)
    index0 = torch.arange(descriptors0.shape[0], device=descriptors0.device)
    keep = index0_from_1[index1] == index0
    if min_similarity > -1.0:
        keep &= scores0 >= min_similarity
    return index0[keep], index1[keep], scores0[keep]


def sanitize_matches(
    points0: object,
    points1: object,
    confidence: object,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate matcher output and drop non-finite matches before geometry."""
    points0 = np.asarray(points0, dtype=np.float64).reshape(-1, 2)
    points1 = np.asarray(points1, dtype=np.float64).reshape(-1, 2)
    confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
    if len(points0) != len(points1) or len(points0) != len(confidence):
        raise ValueError(
            "Matcher returned inconsistent shapes: "
            f"points0={points0.shape}, points1={points1.shape}, confidence={confidence.shape}."
        )
    valid = np.isfinite(points0).all(axis=1) & np.isfinite(points1).all(axis=1) & np.isfinite(confidence)
    return points0[valid], points1[valid], confidence[valid]


def _synchronize_for_timing(device_name: str) -> None:
    """Synchronise CUDA so wall-clock inference timing is not under-reported."""
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device={device_name!r} requests CUDA, but CUDA is unavailable.")
        torch.cuda.synchronize(device)


def timed_match(
    matcher: Matcher,
    image0_bgr: np.ndarray,
    image1_bgr: np.ndarray,
    device_name: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run exactly one complete image-pair inference and return elapsed ms.

    Timing includes the method's preprocessing/resizing, detection,
    description, and matching. It excludes image disk I/O, GT geometry, pose
    estimation, visualisation, and manifest writing.
    """
    _synchronize_for_timing(device_name)
    start = time.perf_counter()
    points0, points1, confidence = matcher(image0_bgr, image1_bgr)
    _synchronize_for_timing(device_name)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return points0, points1, confidence, elapsed_ms


def gt_epipolar_errors(pair: ValidationPair, points0: np.ndarray, points1: np.ndarray) -> np.ndarray:
    if len(points0) == 0:
        return np.empty((0,), dtype=np.float64)
    errors = compute_symmetrical_epipolar_errors(
        pair.T0_to_1, points0, points1, pair.K0, pair.K1, device="cpu"
    )
    return errors.detach().cpu().numpy().astype(np.float64, copy=False)


def estimate_pair_pose(
    pair: ValidationPair,
    points0: np.ndarray,
    points1: np.ndarray,
    args: argparse.Namespace,
) -> PoseResult:
    """Use the same calibrated pose path and threshold definition as mega_1500.py."""
    if len(points0) < 5:
        return PoseResult(False, None, None, None, 0, 0.0)

    if args.eval_seed is not None:
        key = f"{pair.image0_relative}|{pair.image1_relative}"
        pair_seed = (int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) + args.eval_seed) % (2**31 - 1)
        cv2.setRNGSeed(int(pair_seed))

    normalised_threshold = args.ransac_pixel_threshold / (
        np.mean(np.abs(pair.K0[:2, :2])) + np.mean(np.abs(pair.K1[:2, :2]))
    )
    result = estimate_pose(
        points0,
        points1,
        pair.K0,
        pair.K1,
        normalised_threshold,
        conf=0.99999,
        estimator=args.pose_estimator,
    )
    if result is None:
        return PoseResult(False, None, None, None, 0, 0.0)

    R_est, t_est, inlier_mask = result
    T_est = np.concatenate((np.asarray(R_est), np.asarray(t_est).reshape(3, 1)), axis=-1)
    translation_error, rotation_error = compute_pose_error(T_est, pair.R_gt, pair.t_gt)
    inlier_mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
    if len(inlier_mask) != len(points0):
        # Defensive only: OpenCV normally returns one value per correspondence.
        inlier_mask = np.zeros(len(points0), dtype=bool)
    inlier_count = int(inlier_mask.sum())
    return PoseResult(
        success=True,
        translation_error_deg=float(translation_error),
        rotation_error_deg=float(rotation_error),
        pose_error_deg=float(max(translation_error, rotation_error)),
        ransac_inlier_count=inlier_count,
        ransac_inlier_ratio=float(inlier_count / len(points0)) if len(points0) else 0.0,
    )


def select_matches_to_draw(
    correct_mask: np.ndarray,
    confidence: np.ndarray,
    max_draw_matches: int,
) -> np.ndarray:
    """Keep high-confidence matches while retaining both green and red evidence."""
    total = len(confidence)
    if max_draw_matches <= 0 or total <= max_draw_matches:
        return np.arange(total, dtype=np.int64)

    order = np.argsort(-confidence, kind="stable")
    correct_order = order[correct_mask[order]]
    incorrect_order = order[~correct_mask[order]]
    half = max_draw_matches // 2
    selected: List[int] = list(correct_order[:half]) + list(incorrect_order[:half])
    selected_set = set(selected)
    if len(selected) < max_draw_matches:
        for index in order:
            if int(index) not in selected_set:
                selected.append(int(index))
                selected_set.add(int(index))
            if len(selected) >= max_draw_matches:
                break
    return np.asarray(selected, dtype=np.int64)


def _scaled_display_image(image_bgr: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale == 1.0:
        return image_bgr.copy(), scale
    width = max(1, int(round(w * scale)))
    height = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA), scale


def draw_match_figure(
    image0_bgr: np.ndarray,
    image1_bgr: np.ndarray,
    points0: np.ndarray,
    points1: np.ndarray,
    correct_mask: np.ndarray,
    confidence: np.ndarray,
    pose: PoseResult,
    inference_time_ms: float,
    pair: ValidationPair,
    method_name: str,
    epi_threshold: float,
    max_draw_matches: int,
    display_max_side: int,
    output_path: Path,
) -> int:
    """Write a green/red match image and return the number of shown lines."""
    display0, scale0 = _scaled_display_image(image0_bgr, display_max_side)
    display1, scale1 = _scaled_display_image(image1_bgr, display_max_side)
    h0, w0 = display0.shape[:2]
    h1, w1 = display1.shape[:2]
    header_height, gap = 142, 8
    canvas_h = header_height + max(h0, h1)
    canvas_w = w0 + gap + w1
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    canvas[header_height : header_height + h0, :w0] = display0
    canvas[header_height : header_height + h1, w0 + gap : w0 + gap + w1] = display1

    selected = select_matches_to_draw(correct_mask, confidence, max_draw_matches)
    # Draw errors first, then correct matches, so green inliers remain readable.
    selected = selected[np.argsort(correct_mask[selected], kind="stable")]
    for match_index in selected:
        p0 = points0[match_index] * scale0
        p1 = points1[match_index] * scale1
        point0 = (int(round(p0[0])), int(round(p0[1] + header_height)))
        point1 = (int(round(p1[0] + w0 + gap)), int(round(p1[1] + header_height)))
        color = (0, 180, 0) if correct_mask[match_index] else (0, 0, 230)  # BGR: green / red
        cv2.line(canvas, point0, point1, color, 1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, point0, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, point1, 2, color, -1, lineType=cv2.LINE_AA)

    total = int(len(points0))
    correct = int(correct_mask.sum())
    incorrect = total - correct
    precision = 100.0 * correct / total if total else 0.0
    if pose.success:
        pose_text = (
            f"Pose (matches -> RANSAC): R={pose.rotation_error_deg:.2f} deg, "
            f"t={pose.translation_error_deg:.2f} deg, max={pose.pose_error_deg:.2f} deg; "
            f"RANSAC inliers={pose.ransac_inlier_count}/{total} ({100.0 * pose.ransac_inlier_ratio:.1f}%)"
        )
    else:
        pose_text = "Pose (matches -> RANSAC): FAILED"

    text_lines = [
        f"{method_name} | validation pair {pair.global_pair_index:06d} | {pair.scene_name}, pair {pair.pair_index}",
        f"Inference / image pair (no pose): {inference_time_ms:.2f} ms",
        f"GT epipolar correctness (< {epi_threshold:.1e}): green={correct}, red={incorrect}, total={total}, precision={precision:.1f}%",
        pose_text,
        f"Displayed lines: {len(selected)}/{total}  (green=GT-correct; red=GT-incorrect)",
    ]
    for row, text in enumerate(text_lines):
        cv2.putText(
            canvas,
            text,
            (12, 24 + row * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if row else 0.62,
            (20, 20, 20),
            1,
            lineType=cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write figure: {output_path}")
    return int(len(selected))


def _json_value(value: object) -> object:
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _safe_filename_component(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def _output_name(pair: ValidationPair) -> str:
    return f"{pair.global_pair_index:06d}__{_safe_filename_component(pair.scene_name)}__{pair.pair_index:06d}.png"


def _write_manifests(
    output_dir: Path,
    method_name: str,
    args: argparse.Namespace,
    records: Sequence[Dict[str, object]],
    skipped: Sequence[Dict[str, object]],
) -> None:
    inference_times_ms = np.asarray(
        [record["inference_time_ms"] for record in records if record.get("inference_time_ms") is not None],
        dtype=np.float64,
    )
    timing_summary = {
        "definition": (
            "one complete image-pair inference: method preprocessing/resizing + detection + description + matching; "
            "excludes image I/O, GT geometry, pose estimation, and drawing"
        ),
        "unit": "ms per image pair",
        "pair_count": int(len(inference_times_ms)),
        "mean_ms": float(inference_times_ms.mean()) if len(inference_times_ms) else None,
        "median_ms": float(np.median(inference_times_ms)) if len(inference_times_ms) else None,
        "min_ms": float(inference_times_ms.min()) if len(inference_times_ms) else None,
        "max_ms": float(inference_times_ms.max()) if len(inference_times_ms) else None,
        "total_ms": float(inference_times_ms.sum()) if len(inference_times_ms) else None,
    }
    manifest_json = {
        "method": method_name,
        "geometry_definition": {
            "correct_match": f"GT squared symmetric epipolar error < {args.epi_threshold}",
            "pose_error": "max(rotation_error_deg, translation_error_deg) from calibrated relative-pose RANSAC",
            "pose_estimator": args.pose_estimator,
            "ransac_pixel_threshold": args.ransac_pixel_threshold,
            "eval_seed": args.eval_seed,
        },
        "order": "sorted validation .npz filenames, then the original pair_infos order within each file",
        "inference_timing": timing_summary,
        "records": [{key: _json_value(value) for key, value in record.items()} for record in records],
        "skipped_pair_count": len(skipped),
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest_json, handle, indent=2, ensure_ascii=False)
    with (output_dir / "inference_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(timing_summary, handle, indent=2, ensure_ascii=False)

    if records:
        fieldnames = list(records[0].keys())
    else:
        fieldnames = [
            "global_pair_index", "scene_name", "pair_index", "status", "output_image",
            "total_matches", "correct_matches", "incorrect_matches", "match_precision",
            "translation_error_deg", "rotation_error_deg", "pose_error_deg", "pose_success",
        ]
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: _json_value(value) for key, value in record.items()})

    with (output_dir / "skipped_pairs.jsonl").open("w", encoding="utf-8") as handle:
        for skipped_record in skipped:
            handle.write(json.dumps({key: _json_value(value) for key, value in skipped_record.items()}, ensure_ascii=False))
            handle.write("\n")


def run_visualization(args: argparse.Namespace, method_name: str, matcher: Matcher) -> None:
    """Run a method on ordered validation pairs and save paper-ready figures.

    A failed/corrupt image pair is recorded in skipped_pairs.jsonl and does not
    abort an otherwise long qualitative export.  Model initialisation errors
    intentionally propagate: silently producing a figure from a wrong model is
    less useful than an explicit setup error.
    """
    validate_common_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    skipped: List[Dict[str, object]] = []
    for pair in iter_validation_pairs(args):
        try:
            image0 = load_bgr_image(pair.image0_path)
            image1 = load_bgr_image(pair.image1_path)
            points0, points1, confidence, inference_time_ms = timed_match(
                matcher, image0, image1, args.device
            )
            points0, points1, confidence = sanitize_matches(points0, points1, confidence)
            epipolar_errors = gt_epipolar_errors(pair, points0, points1)
            correct_mask = epipolar_errors < args.epi_threshold
            pose = estimate_pair_pose(pair, points0, points1, args)

            output_path = figures_dir / _output_name(pair)
            displayed_count = draw_match_figure(
                image0,
                image1,
                points0,
                points1,
                correct_mask,
                confidence,
                pose,
                inference_time_ms,
                pair,
                method_name,
                args.epi_threshold,
                args.max_draw_matches,
                args.display_max_side,
                output_path,
            )
            total = int(len(points0))
            correct = int(correct_mask.sum())
            records.append(
                {
                    "global_pair_index": pair.global_pair_index,
                    "scene_name": pair.scene_name,
                    "pair_index": pair.pair_index,
                    "index_file": str(pair.index_file),
                    "image0_relative": pair.image0_relative,
                    "image1_relative": pair.image1_relative,
                    "image0_path": str(pair.image0_path),
                    "image1_path": str(pair.image1_path),
                    "status": "ok",
                    "output_image": str(output_path),
                    "total_matches": total,
                    "correct_matches": correct,
                    "incorrect_matches": total - correct,
                    "match_precision": (correct / total) if total else 0.0,
                    "displayed_matches": displayed_count,
                    "inference_time_ms": inference_time_ms,
                    "epipolar_error_mean": float(epipolar_errors.mean()) if total else None,
                    "epipolar_error_median": float(np.median(epipolar_errors)) if total else None,
                    "pose_success": pose.success,
                    "translation_error_deg": pose.translation_error_deg,
                    "rotation_error_deg": pose.rotation_error_deg,
                    "pose_error_deg": pose.pose_error_deg,
                    "ransac_inlier_count": pose.ransac_inlier_count,
                    "ransac_inlier_ratio": pose.ransac_inlier_ratio,
                }
            )
            pose_text = "FAILED" if not pose.success else f"{pose.pose_error_deg:.2f} deg"
            print(
                f"[{method_name}] pair {pair.global_pair_index:06d}: "
                f"inference={inference_time_ms:.2f} ms, green={correct}, red={total - correct}, pose={pose_text}"
            )
        except Exception as exc:  # Continue across corrupt/partial MegaDepth copies.
            skipped_record = {
                "global_pair_index": pair.global_pair_index,
                "scene_name": pair.scene_name,
                "pair_index": pair.pair_index,
                "image0_path": str(pair.image0_path),
                "image1_path": str(pair.image1_path),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            skipped.append(skipped_record)
            print(
                f"[{method_name}] skipped pair {pair.global_pair_index:06d}: "
                f"{type(exc).__name__}: {exc}"
            )

    _write_manifests(output_dir, method_name, args, records, skipped)
    if not records:
        raise RuntimeError(
            f"No figures were written to {output_dir}. Inspect skipped_pairs.jsonl for the pair errors."
        )
    print(
        f"[{method_name}] saved {len(records)} figure(s) to {figures_dir}; "
        f"skipped {len(skipped)} pair(s)."
    )
