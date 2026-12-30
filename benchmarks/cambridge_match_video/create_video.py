"""Render Cambridge matches and relative-pose errors against COLMAP poses."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmarks.bcom_match_video.create_video import load_images, undistort
from benchmarks.chess_match_video.create_video import METHODS, NAMES, ReferenceCache, epipolar_status, render_frame
from benchmarks.mega1500forall.extractors import ROOT, PairMatcher, build_extractor, defaults, require
from benchmarks.utils import compute_pose_error, estimate_pose


def load_cameras(path):
    cameras = {}
    with Path(path).open("rb") as file:
        raw_count = file.read(8)
        if len(raw_count) != 8:
            raise ValueError("Invalid COLMAP cameras file")
        for _ in range(struct.unpack("<Q", raw_count)[0]):
            header = file.read(24)
            if len(header) != 24:
                raise ValueError("Truncated COLMAP camera")
            cid, model, width, height = struct.unpack("<iiQQ", header)
            if model != 2:
                raise ValueError(f"Camera {cid}: only COLMAP SIMPLE_RADIAL is supported; got model {model}")
            parameters = file.read(32)
            if len(parameters) != 32:
                raise ValueError("Truncated SIMPLE_RADIAL parameters")
            f, cx, cy, k = struct.unpack("<4d", parameters)
            if not np.isfinite([f, cx, cy, k]).all() or f <= 0:
                raise ValueError(f"Invalid camera parameters for camera {cid}")
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
            distortion = np.array([k, 0, 0, 0, 0], dtype=np.float64)
            cameras[cid] = {"size": (width, height), "K": K, "distortion": distortion}
    return cameras


def relative_pose_error(p0, p1, pose0, pose1, camera0, camera1, seed, threshold):
    empty = {"rotation_error_deg": None, "translation_error_deg": None, "pose_error_deg": None, "inliers": None}
    gt = np.linalg.inv(pose1) @ pose0
    if not np.isfinite(gt).all():
        return {"status": "invalid_reference", **empty}
    if np.linalg.norm(gt[:3, 3]) < 1e-8:
        return {"status": "zero_baseline", **empty}
    K0, K1 = camera0["K"], camera1["K"]
    corrected0 = undistort(p0, K0, camera0["distortion"])
    corrected1 = undistort(p1, K1, camera1["distortion"])
    norm_threshold = threshold / (np.mean(np.abs(K0[:2, :2])) + np.mean(np.abs(K1[:2, :2])))
    cv2.setRNGSeed(int(seed))
    result = estimate_pose(corrected0, corrected1, K0, K1, norm_threshold, conf=0.99999, estimator="opencv")
    if result is None:
        return {"status": "pose_failed", **empty}
    rotation, translation, inliers = result
    error_t, error_r = compute_pose_error(gt, rotation, translation)
    if not np.isfinite([error_t, error_r]).all():
        return {"status": "pose_failed", **empty}
    return {"status": "ok", "rotation_error_deg": float(error_r),
            "translation_error_deg": float(error_t), "pose_error_deg": float(max(error_r, error_t)),
            "inliers": int(np.asarray(inliers).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/cambridge")
    parser.add_argument("--sequence", default="seq3")
    parser.add_argument("--image-dir", type=Path, help="Image directory; defaults to data-root/imgs/sequence or data-root/sequence.")
    parser.add_argument("--ours-weights", type=Path, default=ROOT / "checkpoints/rdd-200scenes-iter32-epoch=00-auc@10=0.589.ckpt")
    parser.add_argument("--disk-weights", type=Path, default=defaults("disk"))
    parser.add_argument("--xfeat-weights", type=Path, default=defaults("xfeat"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/cambridge_match_video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reference", type=int, default=84)
    parser.add_argument("--start", type=int, default=50)
    parser.add_argument("--end", type=int, default=110)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--resize", type=int, default=1600)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--max-drawn-matches", type=int, default=100)
    parser.add_argument("--axis-max", type=float, default=90)
    parser.add_argument("--ransac-threshold", type=float, default=0.5)
    parser.add_argument("--color-by-epipolar", action="store_true", help="Color epipolar-consistent matches green, inconsistent red, unknown gray.")
    parser.add_argument("--epipolar-threshold", type=float, default=1e-4, help="Squared normalized symmetric epipolar-error threshold.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.start > args.end or args.fps <= 0 or args.resize < 32 or args.max_keypoints < 1 or args.max_drawn_matches < 1 or args.axis_max <= 0 or args.ransac_threshold <= 0 or not np.isfinite(args.epipolar_threshold) or args.epipolar_threshold <= 0:
        parser.error("Invalid range or non-positive display/evaluation parameter")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}; choose a new directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    image_dir = args.image_dir or args.data_root / "imgs" / args.sequence
    if args.image_dir is None and not image_dir.is_dir():
        image_dir = args.data_root / args.sequence
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    image_paths = sorted((p for p in image_dir.glob("frame*.png") if p.stem[5:].isdigit() and args.start <= int(p.stem[5:]) <= args.end), key=lambda p: int(p.stem[5:]))
    if not image_paths:
        raise ValueError(f"No matching images in {image_dir}")
    reference_path = require(image_dir / f"frame{args.reference:05d}.png", "reference image")
    sparse = args.data_root / "sparse/0"
    cameras = load_cameras(require(sparse / "cameras.bin", "COLMAP cameras"))
    registered = load_images(require(sparse / "images.bin", "COLMAP images"))
    def key(path):
        return f"{args.sequence}/{path.name}"
    selected = [reference_path] + image_paths
    missing = [key(p) for p in selected if key(p) not in registered]
    if missing:
        raise ValueError(f"COLMAP poses missing: {missing}")
    for path in selected:
        if registered[key(path)][0] not in cameras:
            raise ValueError(f"COLMAP camera missing for {path.name}")
    ref_camera_id, ref_pose = registered[key(reference_path)]
    ref_camera = cameras[ref_camera_id]
    reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
    if reference is None or (reference.shape[1], reference.shape[0]) != ref_camera["size"]:
        raise ValueError(f"Unreadable reference or wrong dimensions: {reference_path}")
    weights = {m: require(getattr(args, f"{m}_weights"), f"{m} checkpoint") for m in METHODS}
    config = require(args.config, "model config") if args.config else None
    rows = {int(p.stem[5:]): {} for p in image_paths}
    for method in METHODS:
        print(f"Loading {NAMES[method]}...", flush=True)
        extractor = build_extractor(method, weights[method], None, config if method == "ours" else None, device, args.max_keypoints)
        cached = ReferenceCache(extractor)
        matcher = PairMatcher(method, cached, device, args.resize, "dual-softmax", 0.01, 20.0, 0.0)
        for number, path in enumerate(image_paths, 1):
            idx = int(path.stem[5:])
            camera_id, pose = registered[key(path)]
            camera = cameras[camera_id]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None or (image.shape[1], image.shape[0]) != camera["size"]:
                raise ValueError(f"Unreadable image or wrong dimensions: {path}")
            p0, p1, score = matcher.match(reference, image)
            result = relative_pose_error(p0, p1, ref_pose, pose, ref_camera, camera,
                                         (args.seed + idx) % (2**31 - 1), args.ransac_threshold)
            rows[idx][method] = {"points0": p0, "points1": p1, "matches": len(score), **result}
            if args.color_by_epipolar:
                u0 = undistort(p0, ref_camera["K"], ref_camera["distortion"])
                u1 = undistort(p1, camera["K"], camera["distortion"])
                status = epipolar_status(u0, u1, ref_pose, pose, ref_camera["K"], args.epipolar_threshold, K1=camera["K"])
                rows[idx][method].update(match_status=status, epi_consistent=int(np.count_nonzero(status == 1)),
                                         epi_inconsistent=int(np.count_nonzero(status == 0)), epi_unknown=int(np.count_nonzero(status == -1)))
            print(f"{NAMES[method]} {number}/{len(image_paths)} frame={idx} matches={len(score)} status={result['status']} error={result['pose_error_deg']}", flush=True)
        del matcher, cached, extractor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.output_dir.mkdir(parents=True)
    video_path = args.output_dir / f"cambridge_comparison_{args.fps:g}fps.mp4"
    def render(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        idx = int(path.stem[5:])
        return render_frame(reference, image, idx, args.reference, rows[idx], args.max_drawn_matches,
                            args.axis_max, dataset_label="CAMBRIDGE", reference_label="COLMAP", color_matches=args.color_by_epipolar)
    first = render(image_paths[0])
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {video_path}")
    try:
        for path in image_paths:
            writer.write(render(path))
    finally:
        writer.release()
    with (args.output_dir / "pose_errors.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ["frame", "method", "matches", "inliers", "rotation_error_deg", "translation_error_deg", "pose_error_deg", "status"]
        if args.color_by_epipolar:
            fields += ["epi_consistent", "epi_inconsistent", "epi_unknown"]
        out = csv.DictWriter(file, fieldnames=fields)
        out.writeheader()
        for path in image_paths:
            idx = int(path.stem[5:])
            for method in METHODS:
                out.writerow({"frame": idx, "method": method, **{k: rows[idx][method][k] for k in fields[2:]}})
    metadata = {"sequence": args.sequence, "reference_image": reference_path.name, "frames": [p.name for p in image_paths], "fps": args.fps,
                "reference_pose": "COLMAP sparse reconstruction poses, not independent ground truth; world-to-camera values inverted to camera-to-world",
                "camera_model": "COLMAP SIMPLE_RADIAL; use each image's individual camera intrinsics and radial distortion",
                "reference_camera_id": ref_camera_id, "reference_camera_K": ref_camera["K"].tolist(),
                "reference_camera_radial_k": float(ref_camera["distortion"][0]),
                "frame_camera_ids": {p.name: registered[key(p)][0] for p in image_paths},
                "pose_input": "Matching on original images; each image's matching points are undistorted with its own camera before relative pose estimation",
                "pose_error": "max(rotation error, translation-direction error in degrees); translation sign ambiguity ignored",
                "pose_estimator": "OpenCV essential matrix + recoverPose", "ransac_threshold_pixels": args.ransac_threshold,
                "seed": args.seed, "matcher": "dual-softmax", "inverse_temperature": 20.0, "matching_threshold": 0.01,
                "resize_long_side": args.resize, "max_keypoints": args.max_keypoints, "max_drawn_matches": args.max_drawn_matches,
                "note": "Green lines are tentative matches, not verified inliers; only a subset is drawn. All matches are used for pose.",
                "weights": {m: str(p) for m, p in weights.items()}, "config": str(config) if config else None,
                "point_cloud": "not used for two-view relative pose estimation"}
    if args.color_by_epipolar:
        metadata["match_color"] = {"green": "COLMAP symmetric epipolar error below threshold", "red": "error at or above threshold",
                                   "gray": "unknown: zero baseline or degenerate epipolar geometry",
                                   "squared_normalized_threshold": args.epipolar_threshold,
                                   "camera_parameters": "each image's own intrinsics and radial distortion",
                                   "limitation": "COLMAP is not independent ground truth; epipolar consistency does not prove a correspondence is correct",
                                   "line_sampling": "up to one quarter reserved for inconsistent matches when available; other lines filled with consistent and unknown matches"}
        metadata["note"] = "Line colors use COLMAP epipolar geometry; sampled lines are not representative of the color counts. All matches are used for pose."
    (args.output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved video: {video_path.resolve()}\nSaved statistics: {(args.output_dir / 'pose_errors.csv').resolve()}", flush=True)


if __name__ == "__main__":
    main()
