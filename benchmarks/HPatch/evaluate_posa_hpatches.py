"""Evaluate a trained PosA checkpoint on HPatches with MAGSAC++ and MHA.

Protocol
--------
The sequence split and corner-error metric follow ALIKE's public HPatches
evaluation: image 1 is matched to images 2--6, and the estimated/GT
homographies warp the four reference-image corners.  For compatibility with
the commonly used D2-Net/ALIKE split, eight high-resolution sequences are
excluded by default, producing 52 illumination + 56 viewpoint sequences and
540 pairs.  Unlike the original ALIKE script's cv2.RANSAC call, this evaluator
uses OpenCV USAC_MAGSAC (MAGSAC++) for homography estimation.

Example
-------
python -m benchmarks.HPatch.evaluate_posa_hpatches \
    --data-root /data/hpatches-sequences-release \
    --weights checkpoints/rdd_best.ckpt \
    --config configs/descriptor_o_no_orphan.yaml \
    --output-dir results/hpatches/rdd_best \
    --device cuda
    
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
    
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm


# This is precisely the list removed by D2-Net's hpatches download script and
# consequently the 108-sequence subset used by the original ALIKE evaluator.
D2NET_HIGH_RESOLUTION_SEQUENCES = frozenset(
    {
        "i_contruction",
        "i_crownnight",
        "i_dc",
        "i_pencils",
        "i_whitebuilding",
        "v_artisans",
        "v_astronautis",
        "v_talent",
    }
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an PosA checkpoint on HPatches using the ALIKE MHA protocol "
            "and OpenCV USAC_MAGSAC (MAGSAC++)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing i_*/v_* sequence folders with 1.ppm..6.ppm and H_1_2..H_1_6.",
    )
    parser.add_argument("--weights", type=Path, required=True, help="Trained PosA .ckpt/.pth checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional PosA YAML. Omit to load model_config saved in the checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for pair_results.csv and summary.json.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resize",
        type=int,
        default=1600,
        help="PosA inference long side. Use <= 0 to preserve original image size.",
    )
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.01,
        help="PosA Dual-Softmax confidence threshold.",
    )
    parser.add_argument(
        "--magsac-threshold",
        type=float,
        default=1.5,
        help="USAC_MAGSAC reprojection threshold in input-image pixels.",
    )
    parser.add_argument("--magsac-confidence", type=float, default=0.999)
    parser.add_argument("--magsac-max-iters", type=int, default=10000)
    parser.add_argument(
        "--mha-thresholds",
        type=float,
        nargs="+",
        default=(3.0, 5.0, 7.0),
        help="MHA corner-error thresholds in pixels.",
    )
    parser.add_argument(
        "--include-high-resolution-sequences",
        action="store_true",
        help=(
            "Evaluate all available sequences. By default, exclude D2-Net's eight high-resolution "
            "sequences to reproduce the 52 illumination + 56 viewpoint ALIKE split."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Per-pair OpenCV seed for reproducible MAGSAC++ sampling.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional ordered prefix for smoke tests. Do not use for final MHA.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"HPatches sequence directory does not exist: {args.data_root}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"PosA checkpoint does not exist: {args.weights}")
    if args.config is not None and not args.config.is_file():
        raise FileNotFoundError(f"PosA config does not exist: {args.config}")
    if args.resize == 0:
        raise ValueError("--resize must be positive or negative (original image size), not zero.")
    if args.max_keypoints < 1:
        raise ValueError("--max-keypoints must be positive.")
    if not 0.0 <= args.match_threshold <= 1.0:
        raise ValueError("--match-threshold must be in [0, 1].")
    if args.magsac_threshold <= 0:
        raise ValueError("--magsac-threshold must be positive.")
    if not 0.0 < args.magsac_confidence < 1.0:
        raise ValueError("--magsac-confidence must lie strictly between 0 and 1.")
    if args.magsac_max_iters < 1:
        raise ValueError("--magsac-max-iters must be positive.")
    if not args.mha_thresholds or any(threshold <= 0 for threshold in args.mha_thresholds):
        raise ValueError("--mha-thresholds must contain one or more positive values.")
    if args.max_pairs is not None and args.max_pairs < 1:
        raise ValueError("--max-pairs must be positive.")
    if not hasattr(cv2, "USAC_MAGSAC"):
        raise RuntimeError(
            "This OpenCV build has no cv2.USAC_MAGSAC. Install OpenCV >= 4.5 with USAC/MAGSAC++ support."
        )


def discover_sequences(data_root: Path, include_high_resolution: bool) -> List[Path]:
    """Discover complete HPatches sequences in deterministic order."""
    sequences: List[Path] = []
    for sequence in sorted(data_root.iterdir(), key=lambda path: path.name):
        if not sequence.is_dir() or not sequence.name.startswith(("i_", "v_")):
            continue
        if not include_high_resolution and sequence.name in D2NET_HIGH_RESOLUTION_SEQUENCES:
            continue
        required = [sequence / f"{image_index}.ppm" for image_index in range(1, 7)]
        required += [sequence / f"H_1_{image_index}" for image_index in range(2, 7)]
        if not all(path.is_file() for path in required):
            missing = [str(path.name) for path in required if not path.is_file()]
            raise FileNotFoundError(f"Incomplete HPatches sequence {sequence}: missing {missing}")
        sequences.append(sequence)
    if not sequences:
        raise FileNotFoundError(
            f"No HPatches i_*/v_* sequence folders were found in {data_root}. "
            "Pass the extracted hpatches-sequences-release directory, not its parent archive directory."
        )
    return sequences


def build_posa_matcher(args: argparse.Namespace):
    """Build the project PosA inference path without altering existing code."""
    from src.PosA import build
    from src.PosA_helper import PosAHelper

    device = torch.device(args.device)
    model = build(config=args.config, weights=args.weights)
    model.to(device)
    # PosA.eval() currently configures SoftDetect but does not return self.
    model.eval()
    helper = PosAHelper(model).to(device).eval()

    @torch.inference_mode()
    def match(image0_bgr: np.ndarray, image1_bgr: np.ndarray):
        return helper.match(
            image0_bgr,
            image1_bgr,
            thr=args.match_threshold,
            resize=args.resize if args.resize > 0 else None,
            top_k=args.max_keypoints,
        )

    return match


def _set_pair_seed(sequence_name: str, target_index: int, seed: Optional[int]) -> None:
    if seed is None:
        return
    source = f"{sequence_name}|1|{target_index}".encode("utf-8")
    pair_seed = (int(hashlib.sha256(source).hexdigest()[:8], 16) + seed) % (2**31 - 1)
    cv2.setRNGSeed(int(pair_seed))


def estimate_homography_magsac(
    points0: np.ndarray,
    points1: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Estimate the 1->target homography using OpenCV's MAGSAC++ backend."""
    if len(points0) < 4:
        return None, np.zeros(len(points0), dtype=bool)
    homography, inlier_mask = cv2.findHomography(
        points0.astype(np.float64),
        points1.astype(np.float64),
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=args.magsac_threshold,
        maxIters=args.magsac_max_iters,
        confidence=args.magsac_confidence,
    )
    if homography is None or not np.isfinite(homography).all():
        return None, np.zeros(len(points0), dtype=bool)
    if inlier_mask is None:
        return homography, np.zeros(len(points0), dtype=bool)
    return homography, np.asarray(inlier_mask, dtype=bool).reshape(-1)


def warp_points(points_xy: np.ndarray, homography: np.ndarray) -> Optional[np.ndarray]:
    """Apply a homography and reject invalid/projective-infinite results."""
    points_h = np.concatenate(
        (np.asarray(points_xy, dtype=np.float64), np.ones((len(points_xy), 1), dtype=np.float64)), axis=1
    )
    warped_h = (np.asarray(homography, dtype=np.float64) @ points_h.T).T
    denominator = warped_h[:, 2]
    if np.any(np.abs(denominator) < 1e-12):
        return None
    warped = warped_h[:, :2] / denominator[:, None]
    return warped if np.isfinite(warped).all() else None


def mean_corner_error(
    reference_shape: Tuple[int, int],
    homography_gt: np.ndarray,
    homography_estimated: Optional[np.ndarray],
) -> float:
    """ALIKE MHA corner error: mean L2 distance of four warped corners in px."""
    if homography_estimated is None:
        return float("inf")
    height, width = reference_shape
    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]],
        dtype=np.float64,
    )
    projected_gt = warp_points(corners, homography_gt)
    projected_estimated = warp_points(corners, homography_estimated)
    if projected_gt is None or projected_estimated is None:
        return float("inf")
    return float(np.linalg.norm(projected_gt - projected_estimated, axis=1).mean())


def _as_json_value(value: object) -> object:
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _subset_summary(records: Sequence[Dict[str, object]], thresholds: Sequence[float]) -> Dict[str, object]:
    errors = np.asarray([float(record["corner_error_px"]) for record in records], dtype=np.float64)
    match_counts = np.asarray([int(record["match_count"]) for record in records], dtype=np.float64)
    inlier_counts = np.asarray([int(record["magsac_inlier_count"]) for record in records], dtype=np.float64)
    valid_homography = np.asarray([bool(record["homography_success"]) for record in records], dtype=bool)
    summary: Dict[str, object] = {
        "pair_count": int(len(records)),
        "homography_success_rate": float(valid_homography.mean()) if len(records) else 0.0,
        "homography_failure_rate": float(1.0 - valid_homography.mean()) if len(records) else 0.0,
        "mean_match_count": float(match_counts.mean()) if len(records) else 0.0,
        "mean_magsac_inlier_count": float(inlier_counts.mean()) if len(records) else 0.0,
        "mean_magsac_inlier_ratio": float(
            np.mean(
                [
                    int(record["magsac_inlier_count"]) / int(record["match_count"])
                    if int(record["match_count"]) else 0.0
                    for record in records
                ]
            )
        ) if len(records) else 0.0,
        "mean_corner_error_px_successful_only": float(errors[np.isfinite(errors)].mean())
        if np.isfinite(errors).any() else None,
        "mha": {
            f"MHA@{threshold:g}": float(np.mean(errors <= threshold)) if len(records) else 0.0
            for threshold in thresholds
        },
    }
    return summary


def write_results(
    output_dir: Path,
    args: argparse.Namespace,
    sequences: Sequence[Path],
    records: Sequence[Dict[str, object]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise RuntimeError("No HPatches pairs were evaluated; no result files were written.")

    fieldnames = list(records[0].keys())
    with (output_dir / "pair_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: _as_json_value(value) for key, value in record.items()})

    illumination = [record for record in records if record["split"] == "illumination"]
    viewpoint = [record for record in records if record["split"] == "viewpoint"]
    summary = {
        "protocol": {
            "base": "ALIKE HPatches homography protocol: image 1 matched to images 2..6; mean four-corner transfer error",
            "estimator": "OpenCV cv2.USAC_MAGSAC (MAGSAC++)",
            "magsac_threshold_px": args.magsac_threshold,
            "magsac_confidence": args.magsac_confidence,
            "magsac_max_iters": args.magsac_max_iters,
            "mha_thresholds_px": list(args.mha_thresholds),
            "d2net_high_resolution_sequences_excluded": not args.include_high_resolution_sequences,
            "excluded_sequences": sorted(D2NET_HIGH_RESOLUTION_SEQUENCES)
            if not args.include_high_resolution_sequences else [],
            "matching": "PosA native sparse Dual-Softmax matcher",
            "resize_long_side": args.resize if args.resize > 0 else None,
            "max_keypoints": args.max_keypoints,
            "dual_softmax_match_threshold": args.match_threshold,
            "seed": args.seed,
        },
        "sequence_count": len(sequences),
        "sequence_counts": {
            "illumination": sum(sequence.name.startswith("i_") for sequence in sequences),
            "viewpoint": sum(sequence.name.startswith("v_") for sequence in sequences),
        },
        "all": _subset_summary(records, args.mha_thresholds),
        "illumination": _subset_summary(illumination, args.mha_thresholds),
        "viewpoint": _subset_summary(viewpoint, args.mha_thresholds),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("\n===== HPatches MHA (MAGSAC++) =====")
    for subset_name in ("all", "illumination", "viewpoint"):
        values = summary[subset_name]
        mha = values["mha"]
        formatted_mha = " | ".join(f"{name}={100.0 * value:.2f}%" for name, value in mha.items())
        print(
            f"{subset_name:12s} pairs={values['pair_count']:3d} | {formatted_mha} | "
            f"H-failure={100.0 * values['homography_failure_rate']:.2f}%"
        )
    print(f"Saved pair-level records to: {output_dir / 'pair_results.csv'}")
    print(f"Saved summary to: {output_dir / 'summary.json'}")


def evaluate(args: argparse.Namespace) -> None:
    validate_args(args)
    sequences = discover_sequences(args.data_root, args.include_high_resolution_sequences)
    if not args.include_high_resolution_sequences:
        n_illumination = sum(sequence.name.startswith("i_") for sequence in sequences)
        n_viewpoint = sum(sequence.name.startswith("v_") for sequence in sequences)
        if (n_illumination, n_viewpoint) != (52, 56):
            raise RuntimeError(
                "The ALIKE/D2-Net split should contain 52 illumination and 56 viewpoint sequences after filtering, "
                f"but found {n_illumination} and {n_viewpoint}. Check that --data-root is the complete "
                "hpatches-sequences-release directory. Use --include-high-resolution-sequences only if you "
                "intentionally want a non-ALIKE split."
            )

    matcher = build_posa_matcher(args)
    records: List[Dict[str, object]] = []
    should_stop = False
    for sequence in tqdm(sequences, desc="HPatches sequences"):
        image0_path = sequence / "1.ppm"
        image0 = cv2.imread(str(image0_path), cv2.IMREAD_COLOR)
        if image0 is None:
            raise OSError(f"OpenCV could not read reference image: {image0_path}")
        reference_shape = image0.shape[:2]
        split = "illumination" if sequence.name.startswith("i_") else "viewpoint"

        for target_index in range(2, 7):
            if args.max_pairs is not None and len(records) >= args.max_pairs:
                should_stop = True
                break
            image1_path = sequence / f"{target_index}.ppm"
            image1 = cv2.imread(str(image1_path), cv2.IMREAD_COLOR)
            if image1 is None:
                raise OSError(f"OpenCV could not read target image: {image1_path}")
            homography_gt = np.loadtxt(sequence / f"H_1_{target_index}").astype(np.float64)
            if homography_gt.shape != (3, 3):
                raise ValueError(f"GT homography must be 3x3: {sequence / f'H_1_{target_index}'}")

            _set_pair_seed(sequence.name, target_index, args.seed)
            inference_start = perf_counter()
            points0, points1, confidence = matcher(image0, image1)
            if torch.cuda.is_available() and torch.device(args.device).type == "cuda":
                torch.cuda.synchronize(torch.device(args.device))
            inference_time_ms = (perf_counter() - inference_start) * 1000.0

            points0 = np.asarray(points0, dtype=np.float64).reshape(-1, 2)
            points1 = np.asarray(points1, dtype=np.float64).reshape(-1, 2)
            confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
            if not (len(points0) == len(points1) == len(confidence)):
                raise ValueError(
                    f"PosA matcher returned inconsistent shapes on {sequence.name}, target {target_index}: "
                    f"{points0.shape}, {points1.shape}, {confidence.shape}."
                )
            valid = np.isfinite(points0).all(axis=1) & np.isfinite(points1).all(axis=1) & np.isfinite(confidence)
            points0, points1 = points0[valid], points1[valid]
            estimated_homography, inlier_mask = estimate_homography_magsac(points0, points1, args)
            corner_error = mean_corner_error(reference_shape, homography_gt, estimated_homography)
            inlier_count = int(inlier_mask.sum())
            record: Dict[str, object] = {
                "sequence": sequence.name,
                "split": split,
                "target_image_index": target_index,
                "reference_image": str(image0_path),
                "target_image": str(image1_path),
                "match_count": int(len(points0)),
                "magsac_inlier_count": inlier_count,
                "magsac_inlier_ratio": float(inlier_count / len(points0)) if len(points0) else 0.0,
                "homography_success": estimated_homography is not None,
                "corner_error_px": corner_error,
                "inference_time_ms": inference_time_ms,
            }
            for threshold in args.mha_thresholds:
                record[f"MHA@{threshold:g}"] = bool(corner_error <= threshold)
            records.append(record)
        if should_stop:
            break

    if args.max_pairs is not None:
        print(f"WARNING: --max-pairs={args.max_pairs}; this is a smoke test, not a final HPatches MHA score.")
    write_results(args.output_dir, args, sequences, records)


def main() -> None:
    args = build_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
