"""Detect and match PosA features in two images and save a visualization."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.PosA import build
from src.PosA_helper import PosAHelper


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image0", type=Path, required=True, help="First image.")
    parser.add_argument("--image1", type=Path, required=True, help="Second image.")
    parser.add_argument("--weights", type=Path, required=True, help="Trained PosA detector checkpoint.")
    parser.add_argument("--config", type=Path, help="Model YAML if not embedded in the checkpoint.")
    parser.add_argument("--output", type=Path, default=Path("outputs/matches.jpg"), help="Output visualization.")
    parser.add_argument("--save-matches", type=Path, help="Optional .npz file with all matched coordinates and scores.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resize", type=int, default=1600, help="Maximum image side before matching.")
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--matching-threshold", type=float, default=0.01, help="Dual-Softmax confidence threshold.")
    parser.add_argument("--max-draw", type=int, default=200, help="Maximum number of highest-confidence matches to draw; 0 draws all.")
    args = parser.parse_args()
    if args.resize < 32 or args.max_keypoints < 1 or args.max_draw < 0:
        parser.error("--resize must be >= 32, --max-keypoints positive, and --max-draw non-negative.")
    if not 0 <= args.matching_threshold <= 1:
        parser.error("--matching-threshold must be in [0, 1].")
    if args.save_matches and args.save_matches.suffix.lower() != ".npz":
        parser.error("--save-matches must end in .npz.")
    inputs = [args.image0, args.image1, args.weights] + ([args.config] if args.config else [])
    for path in inputs:
        if not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    output_paths = [args.output] + ([args.save_matches] if args.save_matches else [])
    resolved_inputs = {path.resolve() for path in inputs}
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        parser.error("Visualization and match output paths must be different.")
    if any(path.resolve() in resolved_inputs for path in output_paths):
        parser.error("Output paths must not overwrite an input image, checkpoint, or configuration.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or install a compatible PyTorch build.")
    return args


def draw_matches(image0, image1, points0, points1, scores, max_draw):
    height0, width0 = image0.shape[:2]
    height1, width1 = image1.shape[:2]
    header = 36
    canvas = np.zeros((max(height0, height1) + header, width0 + width1, 3), dtype=np.uint8)
    canvas[header:header + height0, :width0] = image0
    canvas[header:header + height1, width0:] = image1
    indices = np.argsort(-scores)
    if max_draw:
        indices = indices[:max_draw]
    for index in indices:
        x0, y0 = np.rint(points0[index]).astype(int)
        x1, y1 = np.rint(points1[index]).astype(int)
        p0, p1 = (int(x0), int(y0) + header), (int(x1) + width0, int(y1) + header)
        cv2.line(canvas, p0, p1, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, p0, 2, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"Matches: {len(scores)} | shown: {len(indices)}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    args = parse_args()
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in (args.image0, args.image1)]
    for path, image in zip((args.image0, args.image1), images):
        if image is None:
            raise ValueError(f"Could not decode image: {path}")
    model = build(config=args.config, weights=str(args.weights)).to(torch.device(args.device))
    model.eval()
    helper = PosAHelper(model)
    points0, points1, scores = helper.match(*images, thr=args.matching_threshold,
                                           resize=args.resize, top_k=args.max_keypoints)
    visualization = draw_matches(*images, points0, points1, scores, args.max_draw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), visualization):
        raise OSError(f"Failed to write visualization: {args.output}")
    if args.save_matches:
        args.save_matches.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_matches, keypoints0=points0, keypoints1=points1, scores=scores)
        print(f"Saved all match coordinates and scores: {args.save_matches}")
    print(f"Found {len(scores)} matches; saved visualization: {args.output}")


if __name__ == "__main__":
    main()
