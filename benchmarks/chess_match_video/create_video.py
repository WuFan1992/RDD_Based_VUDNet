"""Make a synchronized Ours/DISK/XFeat match and relative-pose video."""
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

from benchmarks.mega1500forall.extractors import ROOT, PairMatcher, build_extractor, defaults, require
from benchmarks.utils import compute_pose_error, estimate_pose


METHODS = ("ours", "disk", "xfeat")
NAMES = {"ours": "Ours", "disk": "DISK", "xfeat": "XFeat"}
COLORS = {"ours": (244, 179, 80), "disk": (92, 178, 242), "xfeat": (164, 125, 224)}


def camera_from_colmap(path):
    # cameras.bin contains a single SIMPLE_PINHOLE camera (COLMAP model ID 0).
    data = Path(path).read_bytes()
    if len(data) < 56 or struct.unpack_from("<Q", data)[0] != 1:
        raise ValueError(f"Expected a single COLMAP camera in {path}")
    _, model, width, height = struct.unpack_from("<iiQQ", data, 8)
    if model != 0:
        raise ValueError(f"Expected COLMAP SIMPLE_PINHOLE camera, got model id {model}")
    f, cx, cy = struct.unpack_from("<3d", data, 32)
    if not np.isfinite([f, cx, cy]).all() or f <= 0:
        raise ValueError("Invalid camera parameters")
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), (width, height)


def load_pose(path):
    pose = np.loadtxt(path, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return None
    return pose


def epipolar_status(points0, points1, pose0, pose1, K, threshold, K1=None):
    """-1 unknown, 0 inconsistent, 1 consistent under the reference geometry."""
    status = np.full(len(points0), -1, dtype=np.int8)
    if not len(points0) or pose0 is None or pose1 is None:
        return status
    relative = np.linalg.inv(pose1) @ pose0
    t = relative[:3, 3]
    norm = np.linalg.norm(t)
    if not np.isfinite(relative).all() or norm < 1e-8:
        return status
    x, y, z = t / norm
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    E = cross @ relative[:3, :3]
    invK0 = np.linalg.inv(K)
    invK1 = np.linalg.inv(K if K1 is None else K1)
    p0 = np.column_stack((points0, np.ones(len(points0)))) @ invK0.T
    p1 = np.column_stack((points1, np.ones(len(points1)))) @ invK1.T
    lines1, lines0 = p0 @ E.T, p1 @ E
    residual = np.sum(p1 * lines1, axis=1) ** 2
    d0 = np.sum(lines0[:, :2] ** 2, axis=1)
    d1 = np.sum(lines1[:, :2] ** 2, axis=1)
    valid = np.isfinite(residual) & np.isfinite(d0) & np.isfinite(d1) & (d0 > 1e-24) & (d1 > 1e-24)
    errors = residual[valid] * (1.0 / d0[valid] + 1.0 / d1[valid])
    status[valid] = (errors < threshold).astype(np.int8)
    return status


def evaluate(points0, points1, pose0, pose1, K, seed, threshold):
    if pose0 is None or pose1 is None:
        return {"status": "invalid_ground_truth", "rotation_error_deg": None,
                "translation_error_deg": None, "pose_error_deg": None, "inliers": None}
    # The 7-Scenes pose files are camera-to-world; map frame 0 into frame 1.
    gt = np.linalg.inv(pose1) @ pose0
    if np.linalg.norm(gt[:3, 3]) < 1e-8:
        return {"status": "zero_baseline", "rotation_error_deg": None,
                "translation_error_deg": None, "pose_error_deg": None, "inliers": None}
    cv2.setRNGSeed(int(seed))
    normalised = threshold / (2 * np.mean(np.abs(K[:2, :2])))
    estimate = estimate_pose(points0, points1, K, K, normalised, conf=0.99999, estimator="opencv")
    if estimate is None:
        return {"status": "pose_failed", "rotation_error_deg": None,
                "translation_error_deg": None, "pose_error_deg": None, "inliers": None}
    rotation, translation, inliers = estimate
    error_t, error_r = compute_pose_error(gt, rotation, translation)
    if not np.isfinite([error_t, error_r]).all():
        return {"status": "pose_failed", "rotation_error_deg": None,
                "translation_error_deg": None, "pose_error_deg": None, "inliers": None}
    return {"status": "ok", "rotation_error_deg": float(error_r),
            "translation_error_deg": float(error_t), "pose_error_deg": float(max(error_r, error_t)),
            "inliers": int(np.asarray(inliers).sum())}


class ReferenceCache:
    """Cache features of the fixed image; PairMatcher calls it first in each pair."""
    def __init__(self, extractor):
        self.extractor = extractor
        self.reference = None
        self.expect_reference = True

    def __call__(self, image):
        if self.expect_reference:
            if self.reference is None:
                self.reference = self.extractor(image)
            result = self.reference
        else:
            result = self.extractor(image)
        self.expect_reference = not self.expect_reference
        return result


def text(image, value, xy, size=0.6, color=(225, 230, 238), thickness=1):
    cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def fit_panel(image, width, height):
    """Fit an image without distortion and return its exact coordinate transform."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    rw = min(width, max(1, round(w * scale)))
    rh = min(height, max(1, round(h * scale)))
    x, y = (width - rw) // 2, (height - rh) // 2
    panel = np.full((height, width, 3), (25, 22, 21), dtype=np.uint8)
    panel[y:y + rh, x:x + rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
    return panel, np.array([rw / w, rh / h]), np.array([x, y])


def select_colored_matches(status, limit):
    """Show a few inconsistent matches when present; colors are not proportional to counts."""
    groups = {v: np.flatnonzero(status == v) for v in (-1, 0, 1)}
    selected = []
    def take(value, count):
        candidates = groups[value]
        n = min(count, len(candidates))
        if n:
            positions = np.linspace(0, len(candidates) - 1, n, dtype=int)
            selected.extend(candidates[positions].tolist())
            groups[value] = np.delete(candidates, positions)
    take(0, max(1, limit // 4))
    take(1, limit - len(selected))
    take(-1, limit - len(selected))
    take(0, limit - len(selected))
    return np.asarray(selected, dtype=int)


def render_frame(reference, moving, frame_id, reference_id, data, max_lines, axis_max,
                 dataset_label="CHESS", reference_label="GT", color_matches=False):
    panel_w, panel_h, row_h, chart_w = 480, 360, 395, 400
    left = 20
    top = 60
    width = left + panel_w * 2 + 20 + chart_w + 20
    height = top + row_h * 3 + 30
    height += height % 2
    image = np.full((height, width, 3), (25, 22, 21), dtype=np.uint8)
    text(image, f"{dataset_label}  |  Relative pose comparison", (20, 32), 0.8, (245, 245, 245), 2)
    text(image, f"Reference {reference_id:06d}  ->  frame {frame_id:06d}", (650, 32), 0.7)
    ref_small, scale0, offset0 = fit_panel(reference, panel_w, panel_h)
    mov_small, scale1, offset1 = fit_panel(moving, panel_w, panel_h)
    for row, method in enumerate(METHODS):
        y = top + row * row_h
        item = data[method]
        image[y:y + panel_h, left:left + panel_w] = ref_small
        image[y:y + panel_h, left + panel_w:left + panel_w * 2] = mov_small
        p0, p1 = item["points0"], item["points1"]
        count = len(p0)
        if count:
            # Uniform deterministic selection only affects visual clutter, never pose estimation.
            indices = (select_colored_matches(item["match_status"], max_lines) if color_matches
                       else np.linspace(0, count - 1, min(count, max_lines), dtype=int))
            for idx in indices:
                a = np.rint(p0[idx] * scale0 + offset0 + [left, y]).astype(int)
                b = np.rint(p1[idx] * scale1 + offset1 + [left + panel_w, y]).astype(int)
                color = {1: (40, 232, 45), 0: (40, 40, 245), -1: (185, 185, 185)}[int(item["match_status"][idx])] if color_matches else (40, 232, 45)
                cv2.line(image, tuple(a), tuple(b), color, 1, cv2.LINE_AA)
                cv2.circle(image, tuple(a), 2, color, -1, cv2.LINE_AA)
                cv2.circle(image, tuple(b), 2, color, -1, cv2.LINE_AA)
        cv2.rectangle(image, (left, y), (left + 210, y + 29), (20, 20, 20), -1)
        text(image, f"{NAMES[method]} | reference", (left + 8, y + 21), 0.55, (255, 255, 255), 1)
        cv2.rectangle(image, (left + panel_w, y), (left + panel_w + 170, y + 29), (20, 20, 20), -1)
        text(image, f"frame {frame_id:06d}", (left + panel_w + 8, y + 21), 0.55, (255, 255, 255), 1)
        if color_matches:
            status = item["match_status"]
            caption = (f"{NAMES[method]}: {count} matches | G:{np.count_nonzero(status == 1)} "
                       f"R:{np.count_nonzero(status == 0)} U:{np.count_nonzero(status == -1)} | {min(count, max_lines)} shown")
        else:
            caption = f"{NAMES[method]}: {count} matches  |  {min(count, max_lines)} shown"
        text(image, caption, (left, y + panel_h + 23), 0.52)
    x0 = left + panel_w * 2 + 45
    chart_y = top + 100
    chart_h = 600
    chart_bottom = chart_y + chart_h
    text(image, f"Pose error vs {reference_label} (deg)", (x0, top + 25), 0.61, (245, 245, 245), 2)
    text(image, "max(rotation, translation direction)", (x0, top + 52), 0.47)
    for value in (0, axis_max / 2, axis_max):
        y = int(round(chart_bottom - chart_h * value / axis_max))
        cv2.line(image, (x0 + 43, y), (x0 + 347, y), (75, 75, 75), 1)
        text(image, f"{value:g}", (x0, y + 5), 0.45)
    for index, method in enumerate(METHODS):
        item = data[method]
        value = item["pose_error_deg"]
        x = x0 + 67 + 92 * index
        if value is not None:
            bar_top = int(round(chart_bottom - chart_h * min(value, axis_max) / axis_max))
            cv2.rectangle(image, (x, bar_top), (x + 56, chart_bottom), COLORS[method], -1)
            label = f"{value:.1f}"
            text(image, label, (x - 3, max(chart_y - 10, bar_top - 8)), 0.55, (250, 250, 250), 1)
        else:
            text(image, "N/A", (x, chart_bottom - 10), 0.55, (230, 230, 230), 1)
        text(image, NAMES[method], (x - 4, chart_bottom + 25), 0.5)
    text(image, f"Axis capped at {axis_max:g} deg; labels show actual values", (x0, chart_bottom + 55), 0.42)
    if color_matches:
        text(image, "Green: consistent  Red: inconsistent", (x0, chart_bottom + 84), 0.42)
        text(image, f"Gray: unknown | based on {reference_label} geometry", (x0, chart_bottom + 131), 0.42)
        text(image, "Counts include all matches; lines are sampled", (x0, chart_bottom + 154), 0.42)
    else:
        text(image, "Green lines: tentative matches, not verified inliers", (x0, chart_bottom + 84), 0.42)
    text(image, f"N/A: zero baseline, invalid {reference_label}, or pose failed", (x0, chart_bottom + 108), 0.42)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, default=ROOT / "datasets/chess/imgs/seq-01/seq-01")
    parser.add_argument("--camera", type=Path, default=ROOT / "datasets/chess/coarse/cameras.bin")
    parser.add_argument("--ours-weights", type=Path, default=ROOT / "checkpoints/rdd-200scenes-iter32-epoch=00-auc@10=0.589.ckpt")
    parser.add_argument("--disk-weights", type=Path, default=defaults("disk"))
    parser.add_argument("--xfeat-weights", type=Path, default=defaults("xfeat"))
    parser.add_argument("--config", type=Path, help="Ours model YAML if the checkpoint lacks configuration")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/chess_match_video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reference", type=int, default=400)
    parser.add_argument("--start", type=int, default=200)
    parser.add_argument("--end", type=int, default=600)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--resize", type=int, default=1600)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--max-drawn-matches", type=int, default=100)
    parser.add_argument("--axis-max", type=float, default=90)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ransac-threshold", type=float, default=0.5)
    parser.add_argument("--color-by-epipolar", action="store_true", help="Color epipolar-consistent matches green, inconsistent red, unknown gray.")
    parser.add_argument("--epipolar-threshold", type=float, default=1e-4, help="Squared normalized symmetric epipolar-error threshold.")
    args = parser.parse_args()
    if args.step <= 0 or args.start > args.end or args.fps <= 0 or args.resize < 32 or args.max_keypoints < 1 or args.max_drawn_matches < 1 or args.axis_max <= 0 or args.ransac_threshold <= 0 or not np.isfinite(args.epipolar_threshold) or args.epipolar_threshold <= 0:
        parser.error("Invalid range or non-positive display/evaluation parameter")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}; choose a new directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    weights = {m: require(getattr(args, f"{m}_weights"), f"{m} checkpoint") for m in METHODS}
    config = require(args.config, "model config") if args.config else None
    K, dimensions = camera_from_colmap(require(args.camera, "COLMAP camera"))
    frames = list(range(args.start, args.end + 1, args.step))
    def paths(index):
        base = args.sequence / f"frame-{index:06d}"
        return Path(str(base) + ".color.png"), Path(str(base) + ".pose.txt")
    for idx in set(frames + [args.reference]):
        for path in paths(idx):
            require(path, f"frame {idx}")
    ref_path, ref_pose_path = paths(args.reference)
    reference = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if reference is None or (reference.shape[1], reference.shape[0]) != dimensions:
        raise ValueError("Reference image missing or does not match COLMAP camera dimensions")
    ref_pose = load_pose(ref_pose_path)
    rows = {idx: {} for idx in frames}
    # Build one network at a time to keep GPU memory use manageable.
    for method in METHODS:
        print(f"Loading {NAMES[method]}...", flush=True)
        extractor = build_extractor(method, weights[method], None, config if method == "ours" else None, device, args.max_keypoints)
        cached = ReferenceCache(extractor)
        matcher = PairMatcher(method, cached, device, args.resize, "dual-softmax", 0.01, 20.0, 0.0)
        for j, idx in enumerate(frames):
            image_path, pose_path = paths(idx)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None or (image.shape[1], image.shape[0]) != dimensions:
                raise ValueError(f"Invalid image dimensions or unreadable image: {image_path}")
            p0, p1, score = matcher.match(reference, image)
            pose1 = load_pose(pose_path)
            result = evaluate(p0, p1, ref_pose, pose1, K,
                              (args.seed + idx) % (2**31 - 1), args.ransac_threshold)
            rows[idx][method] = {"points0": p0, "points1": p1, "matches": len(score), **result}
            if args.color_by_epipolar:
                status = epipolar_status(p0, p1, ref_pose, pose1, K, args.epipolar_threshold)
                rows[idx][method].update(match_status=status, epi_consistent=int(np.count_nonzero(status == 1)),
                                         epi_inconsistent=int(np.count_nonzero(status == 0)), epi_unknown=int(np.count_nonzero(status == -1)))
            print(f"{NAMES[method]} {j + 1}/{len(frames)} frame={idx} matches={len(score)} status={result['status']} error={result['pose_error_deg']}", flush=True)
        del matcher, cached, extractor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.output_dir.mkdir(parents=True)
    video_path = args.output_dir / "chess_comparison.mp4"
    first = render_frame(reference, cv2.imread(str(paths(frames[0])[0])), frames[0], args.reference, rows[frames[0]], args.max_drawn_matches, args.axis_max, color_matches=args.color_by_epipolar)
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {video_path}")
    try:
        for idx in frames:
            image = cv2.imread(str(paths(idx)[0]), cv2.IMREAD_COLOR)
            writer.write(render_frame(reference, image, idx, args.reference, rows[idx], args.max_drawn_matches, args.axis_max, color_matches=args.color_by_epipolar))
    finally:
        writer.release()
    with (args.output_dir / "pose_errors.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ["frame", "method", "matches", "inliers", "rotation_error_deg", "translation_error_deg", "pose_error_deg", "status"]
        if args.color_by_epipolar:
            fields += ["epi_consistent", "epi_inconsistent", "epi_unknown"]
        out = csv.DictWriter(file, fieldnames=fields)
        out.writeheader()
        for idx in frames:
            for method in METHODS:
                out.writerow({"frame": idx, "method": method, **{k: rows[idx][method][k] for k in fields[2:]}})
    meta = {"reference_frame": args.reference, "frames": frames, "fps": args.fps,
            "camera_matrix": K.tolist(), "camera_source": str(args.camera.resolve()),
            "ground_truth": "7-Scenes .pose.txt is camera-to-world; relative GT = inverse(T_world_from_frame) @ T_world_from_reference",
            "pose_error": "max(rotation error, translation-direction error in degrees); translation sign ambiguity ignored",
            "pose_estimator": "OpenCV essential matrix + recoverPose", "ransac_threshold_pixels": args.ransac_threshold,
            "seed": args.seed, "matcher": "dual-softmax", "inverse_temperature": 20.0, "matching_threshold": 0.01,
            "resize_long_side": args.resize, "max_keypoints": args.max_keypoints, "max_drawn_matches": args.max_drawn_matches,
            "note": "Green lines are tentative matches, not ground-truth verified; only a subset is drawn. All matches are used for pose.",
            "weights": {m: str(p) for m, p in weights.items()}, "config": str(config) if config else None,
            "point_cloud": "not used: two-view relative pose uses 2D correspondences and calibrated intrinsics"}
    if args.color_by_epipolar:
        meta["match_color"] = {"green": "symmetric epipolar error below threshold", "red": "error at or above threshold",
                               "gray": "unknown: zero baseline, invalid pose, or degenerate epipolar geometry",
                               "squared_normalized_threshold": args.epipolar_threshold,
                               "limitation": "Epipolar consistency alone does not prove a correspondence is correct",
                               "line_sampling": "up to one quarter reserved for inconsistent matches when available; other lines filled with consistent and unknown matches"}
        meta["note"] = "Line colors use reference-pose epipolar geometry; sampled lines are not representative of the color counts. All matches are used for pose."
    (args.output_dir / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved video: {video_path.resolve()}\nSaved statistics: {(args.output_dir / 'pose_errors.csv').resolve()}", flush=True)


if __name__ == "__main__":
    main()
