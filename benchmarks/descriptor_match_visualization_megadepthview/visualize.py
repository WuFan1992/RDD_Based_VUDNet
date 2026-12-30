"""Visualize one indexed MegaDepth-View pair using a local-feature model."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmarks.descriptor_match_visualization.common import (
    PoseResult, ValidationPair, draw_match_figure, load_bgr_image, sanitize_matches, timed_match,
)
from benchmarks.mega1500forall.extractors import (
    METHODS as BENCHMARK_METHODS, ROOT, THIRD, PairMatcher, build_extractor, defaults, repo, require,
)
from benchmarks.utils import compute_pose_error, compute_relative_pose, compute_symmetrical_epipolar_errors, estimate_pose


METHODS = BENCHMARK_METHODS + ("alike",)
DEFAULT_ROOT = ROOT / "datasets" / "megadepth_view"
DEFAULT_OUTPUT = ROOT / "results" / "descriptor_match_visualization_megadepthview"
DEFAULT_DESCRIPTOR = THIRD / "weights" / "dedode" / "dedode_descriptor_B.pth"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=METHODS + ("all",), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--index-file", type=Path, help="Override hard_indices.npz; images remain under data-root/images.")
    parser.add_argument("--pair-index", type=int, help="Zero-based index in hard_indices.npz; defaults to 0.")
    parser.add_argument("--image0", help="First indexed image name or path; requires --image1.")
    parser.add_argument("--image1", help="Second indexed image name or path; requires --image0.")
    parser.add_argument("--weights", type=Path, help="Checkpoint override for one selected model.")
    parser.add_argument("--ours-weights", type=Path, help="PosA checkpoint override, including when --model all.")
    parser.add_argument("--descriptor-weights", type=Path, default=DEFAULT_DESCRIPTOR,
                        help="DeDoDe-v2 B descriptor checkpoint.")
    parser.add_argument("--config", type=Path, help="PosA training configuration when not stored in checkpoint.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resize", type=int, default=1600)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--matcher", choices=("dual-softmax", "mnn"), default="dual-softmax")
    parser.add_argument("--matching-threshold", type=float, default=0.01)
    parser.add_argument("--inverse-temperature", type=float, default=20.0)
    parser.add_argument("--mnn-threshold", type=float, default=0.0)
    parser.add_argument("--epi-threshold", type=float, default=1e-4)
    parser.add_argument("--ransac-pixel-threshold", type=float, default=0.5)
    parser.add_argument("--pose-estimator", choices=("opencv", "poselib"), default="opencv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-draw-matches", type=int, default=400, help="<=0 draws all matches.")
    parser.add_argument("--display-max-side", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files for this model/pair.")
    args = parser.parse_args()
    if bool(args.image0) != bool(args.image1):
        parser.error("--image0 and --image1 must be supplied together.")
    if args.pair_index is not None and args.pair_index < 0:
        parser.error("--pair-index must be non-negative.")
    if args.resize < 32 or args.max_keypoints < 1 or args.display_max_side < 1:
        parser.error("--resize must be >=32; --max-keypoints and --display-max-side must be positive.")
    if not 0 <= args.matching_threshold <= 1 or args.inverse_temperature <= 0 or not -1 <= args.mnn_threshold <= 1:
        parser.error("Invalid matcher threshold or inverse temperature.")
    if args.epi_threshold <= 0 or args.ransac_pixel_threshold <= 0:
        parser.error("Geometric and RANSAC thresholds must be positive.")
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be between 0 and 2^31-1.")
    if args.model == "all" and args.weights:
        parser.error("--weights applies to one model; use --ours-weights for PosA with --model all.")
    if args.model not in {"all", "ours", "posa"} and args.config:
        parser.error("--config is only used for PosA/ours.")
    if args.weights and args.ours_weights and args.model in {"ours", "posa"}:
        parser.error("Specify only one of --weights or --ours-weights for PosA.")
    return args


def resolve_root(path: Path) -> Path:
    root = path.expanduser().resolve()
    # The locally downloaded archive contains an extra megadepth_view folder.
    for candidate in (root, root / "megadepth_view"):
        if (candidate / "images").is_dir():
            return candidate
    raise FileNotFoundError(f"Cannot find the MegaDepth-View images directory under {root}.")


def image_name(value):
    return str(value).replace("\\", "/").split("/")[-1]


def load_pair(root: Path, index_path: Path, pair_index=None, image0=None, image1=None):
    with np.load(require(index_path, "MegaDepth-View index"), allow_pickle=True) as index:
        if "indices" not in index:
            raise KeyError(f"{index_path} does not contain 'indices'.")
        pairs = index["indices"]
        reverse = False
        if image0 is not None:
            requested = (image_name(image0), image_name(image1))
            hits = []
            for idx, entry in enumerate(pairs):
                names = tuple(image_name(name) for name in entry["pair_names"])
                if names == requested:
                    hits.append((idx, False))
                elif names == requested[::-1]:
                    hits.append((idx, True))
            if not hits:
                raise ValueError(f"The requested image pair is not present in {index_path}; GT labels require an indexed pair.")
            if pair_index is not None:
                hits = [hit for hit in hits if hit[0] == pair_index]
                if not hits:
                    raise ValueError(f"The requested image pair does not match --pair-index {pair_index}.")
            if len(hits) > 1:
                raise ValueError(f"The requested image pair appears at indices {[hit[0] for hit in hits]}; "
                                 "also specify --pair-index to choose the camera annotations.")
            pair_index, reverse = hits[0]
        else:
            pair_index = 0 if pair_index is None else pair_index
        if pair_index >= len(pairs):
            raise IndexError(f"pair-index {pair_index} is out of range; {len(pairs)} pairs are available.")
        entry = pairs[pair_index]
        intrinsic_key = "intrinsic" if "intrinsic" in entry else "intrisinic" if "intrisinic" in entry else None
        if intrinsic_key is None:
            raise KeyError(f"Pair {pair_index} has neither 'intrinsic' nor 'intrisinic'.")
        names = list(entry["pair_names"])
        intrinsics = list(entry[intrinsic_key])
        poses = list(entry["pose"])
        if reverse:
            names.reverse()
            intrinsics.reverse()
            poses.reverse()
        K0, K1 = [np.asarray(K, dtype=np.float64) for K in intrinsics]
        T0, T1 = [np.asarray(T, dtype=np.float64) for T in poses]
        if any(K.shape != (3, 3) or not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-12 for K in (K0, K1)):
            raise ValueError(f"Pair {pair_index} contains invalid intrinsics.")
        if any(T.shape != (4, 4) or not np.isfinite(T).all() for T in (T0, T1)):
            raise ValueError(f"Pair {pair_index} contains invalid camera poses.")
        rotation, translation = compute_relative_pose(T0[:3, :3], T0[:3, 3], T1[:3, :3], T1[:3, 3])
        if np.linalg.norm(translation) < 1e-10:
            raise ValueError(f"Pair {pair_index} has a near-zero baseline; epipolar labels and translation error are undefined.")
        paths = [root / "images" / str(name) for name in names]
        pair = ValidationPair(global_pair_index=pair_index, index_file=index_path, scene_name=index_path.stem,
                              pair_index=pair_index, image0_relative=str(names[0]), image1_relative=str(names[1]),
                              image0_path=paths[0], image1_path=paths[1], K0=K0, K1=K1, R_gt=rotation, t_gt=translation)
    return pair, intrinsic_key, reverse


def load_alike(weight: Path, device: torch.device, topk: int):
    with repo(THIRD / "ALIKE"):
        from alike import ALike, configs
        config = dict(configs["alike-n"])
        config.update(top_k=topk, n_limit=topk, model_path=str(weight), device=str(device))
        model = ALike(**config).eval()

    def extract(image):
        descriptors, scores = model.extract_dense_map(image)
        keypoints, sampled, _, _ = model.dkd(scores, descriptors, sub_pixel=True)
        height, width = image.shape[-2:]
        points = (keypoints[0] + 1) / 2 * keypoints[0].new_tensor([[width - 1, height - 1]])
        return {"keypoints": points, "descriptors": sampled[0]}
    return extract


def estimate_relative_pose(pair, p0, p1, args):
    failed = PoseResult(False, None, None, None, 0, 0.0)
    if len(p0) < 5:
        return failed
    norm_threshold = args.ransac_pixel_threshold / (
        np.mean(np.abs(pair.K0[:2, :2])) + np.mean(np.abs(pair.K1[:2, :2])))
    cv2.setRNGSeed(args.seed)
    try:
        result = estimate_pose(p0, p1, pair.K0, pair.K1, norm_threshold, conf=0.99999, estimator=args.pose_estimator)
    except (cv2.error, np.linalg.LinAlgError, ValueError) as exc:
        print(f"Pose estimation failed: {exc}", file=sys.stderr)
        return failed
    if result is None:
        return failed
    rotation, translation, mask = result
    error_t, error_r = compute_pose_error(pair.T0_to_1, np.asarray(rotation), np.asarray(translation))
    if not np.isfinite([error_t, error_r]).all():
        return failed
    inliers = np.asarray(mask, dtype=bool).reshape(-1)
    if len(inliers) != len(p0):
        raise ValueError("Pose estimator returned an incompatible inlier mask.")
    return PoseResult(True, float(error_t), float(error_r), float(max(error_t, error_r)),
                      int(inliers.sum()), float(inliers.mean()))


def run_one(args):
    root = resolve_root(args.data_root)
    index = require(args.index_file or root / "hard_indices.npz", "MegaDepth-View index")
    pair, intrinsic_key, reversed_pair = load_pair(root, index, args.pair_index, args.image0, args.image1)
    output_dir = args.output_dir.expanduser().resolve() / args.model
    stem = f"pair_{pair.pair_index:06d}"
    if reversed_pair:
        stem += "_reversed"
    figure = output_dir / f"{stem}.png"
    matches_file = output_dir / f"{stem}.npz"
    metadata_file = output_dir / f"{stem}.json"
    for path in (figure, matches_file, metadata_file):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output already exists: {path}. Choose a new --output-dir or pass --overwrite.")
    image0, image1 = load_bgr_image(pair.image0_path), load_bgr_image(pair.image1_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable: {device}")
    weight = args.weights or (args.ours_weights if args.model in {"posa", "ours"} else None)
    if weight is None:
        weight = (THIRD / "ALIKE" / "models" / "alike-n.pth") if args.model == "alike" else defaults(args.model)
    weight = require(weight, f"{args.model} checkpoint")
    descriptor = require(args.descriptor_weights, "DeDoDe descriptor checkpoint") if args.model == "dedodev2" else None
    config = require(args.config, "model config") if args.config and args.model in {"ours", "posa"} else None
    extractor = (load_alike(weight, device, args.max_keypoints) if args.model == "alike" else
                 build_extractor(args.model, weight, descriptor, config, device, args.max_keypoints))
    matcher = PairMatcher(args.model, extractor, device, args.resize, args.matcher, args.matching_threshold,
                          args.inverse_temperature, args.mnn_threshold)
    p0, p1, scores, inference_ms = timed_match(matcher.match, image0, image1, args.device)
    original_count = len(scores)
    p0, p1, scores = sanitize_matches(p0, p1, scores)
    if len(p0):
        errors = compute_symmetrical_epipolar_errors(pair.T0_to_1, p0, p1, pair.K0, pair.K1, device="cpu").cpu().numpy()
        if not np.isfinite(errors).all():
            raise ValueError("Epipolar error is undefined for some matches; cannot assign trustworthy green/red labels.")
    else:
        errors = np.empty(0, dtype=np.float64)
    correct = errors < args.epi_threshold
    pose = estimate_relative_pose(pair, p0, p1, args)
    output_dir.mkdir(parents=True, exist_ok=True)
    shown = draw_match_figure(image0, image1, p0, p1, correct, scores, pose, inference_ms, pair, args.model,
                              args.epi_threshold, args.max_draw_matches, args.display_max_side, figure)
    np.savez_compressed(matches_file, points0_xy=p0, points1_xy=p1, confidence=scores,
                        epipolar_error=errors, epipolar_correct=correct)
    total, correct_count = len(scores), int(correct.sum())
    metadata = {
        "model": args.model, "pair_index": pair.pair_index, "reversed": reversed_pair,
        "data_root": str(root), "index_file": str(index), "intrinsics_field": intrinsic_key,
        "image0": str(pair.image0_path), "image1": str(pair.image1_path), "weights": str(weight),
        "descriptor_weights": str(descriptor) if descriptor else None, "config": str(config) if config else None,
        "device": str(device), "resize": args.resize, "max_keypoints": args.max_keypoints,
        "matcher": args.matcher, "matching_threshold": args.matching_threshold,
        "inverse_temperature": args.inverse_temperature, "mnn_threshold": args.mnn_threshold,
        "total_matches": total, "discarded_nonfinite_matches": original_count - total,
        "correct_matches": correct_count, "incorrect_matches": total - correct_count,
        "match_precision": correct_count / total if total else None, "displayed_matches": shown,
        "epipolar_threshold": args.epi_threshold,
        "correctness_definition": "GT squared symmetric epipolar error below threshold; geometric consistency is not exact correspondence ground truth",
        "pose_success": pose.success, "rotation_error_deg": pose.rotation_error_deg,
        "translation_error_deg": pose.translation_error_deg, "pose_error_deg": pose.pose_error_deg,
        "ransac_inliers": pose.ransac_inlier_count if pose.success else None,
        "ransac_inlier_ratio": pose.ransac_inlier_ratio if pose.success else None,
        "pose_estimator": args.pose_estimator, "ransac_pixel_threshold": args.ransac_pixel_threshold, "seed": args.seed,
        "pair_inference_ms": inference_ms,
        "pair_inference_definition": "one image-pair preprocessing, detection, description and matching call; excludes image I/O, pose and drawing; not a controlled speed benchmark",
        "figure": str(figure), "matches_file": str(matches_file),
    }
    metadata_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: metadata[key] for key in ("model", "pair_index", "total_matches", "correct_matches",
                                                       "incorrect_matches", "match_precision", "pose_error_deg", "figure")},
                     indent=2, ensure_ascii=False))


def run_all(args):
    # PosA and ours are aliases; run the latter once. ALIKE and ALIKED are
    # separate methods and both remain available.
    methods = [method for method in METHODS if method != "posa"]
    failed = []
    for method in methods:
        command = [sys.executable, "-m", "benchmarks.descriptor_match_visualization_megadepthview.visualize",
                   "--model", method, "--data-root", str(args.data_root.resolve()), "--output-dir", str(args.output_dir.resolve()),
                   "--device", args.device, "--resize", str(args.resize), "--max-keypoints", str(args.max_keypoints),
                   "--matcher", args.matcher, "--matching-threshold", str(args.matching_threshold),
                   "--inverse-temperature", str(args.inverse_temperature), "--mnn-threshold", str(args.mnn_threshold),
                   "--epi-threshold", str(args.epi_threshold), "--ransac-pixel-threshold", str(args.ransac_pixel_threshold),
                   "--pose-estimator", args.pose_estimator, "--seed", str(args.seed),
                   "--max-draw-matches", str(args.max_draw_matches), "--display-max-side", str(args.display_max_side),
                   "--descriptor-weights", str(args.descriptor_weights.resolve())]
        if args.index_file:
            command += ["--index-file", str(args.index_file.resolve())]
        if args.image0:
            command += ["--image0", args.image0, "--image1", args.image1]
        if args.pair_index is not None:
            command += ["--pair-index", str(args.pair_index)]
        if args.ours_weights:
            command += ["--ours-weights", str(args.ours_weights.resolve())]
        if args.config and method == "ours":
            command += ["--config", str(args.config.resolve())]
        if args.overwrite:
            command.append("--overwrite")
        print(f"\n--- {method} ---", flush=True)
        if subprocess.run(command, cwd=ROOT, check=False).returncode:
            failed.append(method)
    print(f"\nFailed models: {', '.join(failed) if failed else 'none'}")
    if failed:
        raise SystemExit(1)


def main():
    args = parse_args()
    if args.model == "all":
        run_all(args)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
