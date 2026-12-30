"""Render synchronized BCOM matches and errors against COLMAP reference poses."""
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

from benchmarks.chess_match_video.create_video import METHODS, NAMES, ReferenceCache, epipolar_status, evaluate, render_frame
from benchmarks.mega1500forall.extractors import ROOT, PairMatcher, build_extractor, defaults, require


def load_camera(path):
    raw = Path(path).read_bytes()
    if len(raw) != 64 or struct.unpack_from("<Q", raw)[0] != 1:
        raise ValueError(f"Expected a single SIMPLE_RADIAL COLMAP camera in {path}")
    camera_id, model, width, height = struct.unpack_from("<iiQQ", raw, 8)
    if model != 2:
        raise ValueError(f"Expected COLMAP SIMPLE_RADIAL (model 2), found {model}")
    f, cx, cy, k = struct.unpack_from("<4d", raw, 32)
    if not np.isfinite([f, cx, cy, k]).all() or f <= 0:
        raise ValueError("Invalid camera parameters")
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    # COLMAP SIMPLE_RADIAL: x_distorted = x * (1 + k*r^2).
    distortion = np.array([k, 0, 0, 0, 0], dtype=np.float64)
    return camera_id, (width, height), K, distortion


def qvec_to_rotation(qvec):
    q = np.asarray(qvec, dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid COLMAP rotation quaternion")
    w, x, y, z = q / norm
    return np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                     [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                     [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])


def load_images(path):
    """Read COLMAP images.bin into name -> (camera_id, camera-to-world)."""
    images = {}
    with Path(path).open("rb") as file:
        count = struct.unpack("<Q", file.read(8))[0]
        for _ in range(count):
            data = file.read(64)
            if len(data) != 64:
                raise ValueError("Truncated COLMAP image record")
            record = struct.unpack("<i7di", data)
            name_bytes = bytearray()
            while True:
                char = file.read(1)
                if not char:
                    raise ValueError("Truncated COLMAP image name")
                if char == b"\0":
                    break
                name_bytes.extend(char)
            name = name_bytes.decode("utf-8")
            points_data = file.read(8)
            if len(points_data) != 8:
                raise ValueError("Truncated COLMAP point count")
            num_points = struct.unpack("<Q", points_data)[0]
            file.seek(num_points * 24, 1)
            world_to_camera = np.eye(4)
            world_to_camera[:3, :3] = qvec_to_rotation(record[1:5])
            world_to_camera[:3, 3] = record[5:8]
            images[name] = (record[8], np.linalg.inv(world_to_camera))
    return images


def undistort(points, K, distortion):
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return cv2.undistortPoints(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), K, distortion, P=K).reshape(-1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/bcom/4a")
    parser.add_argument("--ours-weights", type=Path, default=ROOT / "checkpoints/rdd-200scenes-iter32-epoch=00-auc@10=0.589.ckpt")
    parser.add_argument("--disk-weights", type=Path, default=defaults("disk"))
    parser.add_argument("--xfeat-weights", type=Path, default=defaults("xfeat"))
    parser.add_argument("--config", type=Path, help="Ours model YAML if missing from checkpoint")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/bcom_match_video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reference", type=int, default=1440)
    parser.add_argument("--start", type=int, default=1328)
    parser.add_argument("--end", type=int, default=1592)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--resize", type=int, default=1600)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--max-drawn-matches", type=int, default=100)
    parser.add_argument("--axis-max", type=float, default=90)
    parser.add_argument("--ransac-threshold", type=float, default=0.5)
    parser.add_argument("--color-by-epipolar", action="store_true", help="Color COLMAP epipolar-consistent matches green, inconsistent red, unknown gray.")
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
    image_dir = args.data_root / "images"
    image_paths = sorted((p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem.isdigit() and args.start <= int(p.stem) <= args.end), key=lambda p: int(p.stem))
    if not image_paths:
        raise ValueError(f"No matching images in {image_dir}")
    all_reference = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem.isdigit() and int(p.stem) == args.reference]
    if len(all_reference) != 1 or len({int(p.stem) for p in image_paths}) != len(image_paths):
        raise ValueError("Reference must exist once and selected image IDs must be unique")
    reference_path = all_reference[0]
    sparse = args.data_root / "sparse/0"
    camera_id, dimensions, K, distortion = load_camera(require(sparse / "cameras.bin", "COLMAP camera"))
    registered = load_images(require(sparse / "images.bin", "COLMAP images"))
    selected = [reference_path] + image_paths
    missing = [p.name for p in selected if p.name not in registered]
    wrong_camera = [p.name for p in selected if p.name in registered and registered[p.name][0] != camera_id]
    if missing or wrong_camera:
        raise ValueError(f"COLMAP poses missing: {missing}; unexpected camera: {wrong_camera}")
    reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
    if reference is None or (reference.shape[1], reference.shape[0]) != dimensions:
        raise ValueError(f"Unreadable reference or wrong dimensions: {reference_path}")
    weights = {m: require(getattr(args, f"{m}_weights"), f"{m} checkpoint") for m in METHODS}
    config = require(args.config, "model config") if args.config else None
    reference_pose = registered[reference_path.name][1]
    rows = {int(p.stem): {} for p in image_paths}
    for method in METHODS:
        print(f"Loading {NAMES[method]}...", flush=True)
        extractor = build_extractor(method, weights[method], None, config if method == "ours" else None, device, args.max_keypoints)
        cached = ReferenceCache(extractor)
        matcher = PairMatcher(method, cached, device, args.resize, "dual-softmax", 0.01, 20.0, 0.0)
        for number, path in enumerate(image_paths, 1):
            idx = int(path.stem)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None or (image.shape[1], image.shape[0]) != dimensions:
                raise ValueError(f"Unreadable image or wrong dimensions: {path}")
            p0, p1, score = matcher.match(reference, image)
            u0, u1 = undistort(p0, K, distortion), undistort(p1, K, distortion)
            pose1 = registered[path.name][1]
            result = evaluate(u0, u1, reference_pose, pose1, K, (args.seed + idx) % (2**31 - 1), args.ransac_threshold)
            rows[idx][method] = {"points0": p0, "points1": p1, "matches": len(score), **result}
            if args.color_by_epipolar:
                status = epipolar_status(u0, u1, reference_pose, pose1, K, args.epipolar_threshold)
                rows[idx][method].update(match_status=status, epi_consistent=int(np.count_nonzero(status == 1)),
                                         epi_inconsistent=int(np.count_nonzero(status == 0)), epi_unknown=int(np.count_nonzero(status == -1)))
            print(f"{NAMES[method]} {number}/{len(image_paths)} frame={idx} matches={len(score)} status={result['status']} error={result['pose_error_deg']}", flush=True)
        del matcher, cached, extractor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.output_dir.mkdir(parents=True)
    video_path = args.output_dir / f"bcom_comparison_{args.fps:g}fps.mp4"
    def render(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return render_frame(reference, image, int(path.stem), args.reference, rows[int(path.stem)],
                            args.max_drawn_matches, args.axis_max, dataset_label="BCOM 4A", reference_label="COLMAP",
                            color_matches=args.color_by_epipolar)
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
            idx = int(path.stem)
            for method in METHODS:
                out.writerow({"frame": idx, "method": method, **{k: rows[idx][method][k] for k in fields[2:]}})
    metadata = {"reference_image": reference_path.name, "frames": [p.name for p in image_paths], "fps": args.fps,
                "reference_pose": "COLMAP sparse reconstruction poses, not independent ground truth; world-to-camera values inverted to camera-to-world",
                "camera_model": "COLMAP SIMPLE_RADIAL", "camera_matrix": K.tolist(), "radial_k": float(distortion[0]),
                "pose_input": "Matching on original images; points are undistorted with OpenCV before relative pose estimation",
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
                                   "limitation": "COLMAP is not independent ground truth; epipolar consistency does not prove a correspondence is correct",
                                   "line_sampling": "up to one quarter reserved for inconsistent matches when available; other lines filled with consistent and unknown matches"}
        metadata["note"] = "Line colors use COLMAP epipolar geometry; sampled lines are not representative of the color counts. All matches are used for pose."
    (args.output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved video: {video_path.resolve()}\nSaved statistics: {(args.output_dir / 'pose_errors.csv').resolve()}", flush=True)


if __name__ == "__main__":
    main()
