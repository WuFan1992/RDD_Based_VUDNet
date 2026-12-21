"""Visualise DISK matches on the ordered MegaDepth validation pairs.

python -m benchmarks.descriptor_match_visualization.visualize_disk    
--output-dir results/descriptor_match_visualizations/disk   --pair-index 1 --device cuda            

"""

from __future__ import annotations

import argparse
from typing import Callable, Tuple

import numpy as np
import torch

try:
    from .common import add_common_arguments, mutual_nearest_neighbor, resized_rgb_tensor, run_visualization
except ImportError:  # pragma: no cover
    from common import add_common_arguments, mutual_nearest_neighbor, resized_rgb_tensor, run_visualization


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export green/red MegaDepth validation matches for bundled DISK."
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Cosine-similarity rejection after mutual-nearest-neighbour matching.",
    )
    parser.add_argument(
        "--weights",
        default="depth",
        choices=("depth", "epipolar"),
        help="Kornia DISK pretrained weights.",
    )
    parser.add_argument("--nms-window-size", type=int, default=5, help="DISK NMS window size.")
    parser.add_argument("--detection-threshold", type=float, default=0.0, help="DISK detector score threshold.")
    return parser


def build_matcher(args: argparse.Namespace) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from third_party.LightGlue.lightglue import DISK

    device = torch.device(args.device)
    extractor = DISK(
        weights=args.weights,
        max_num_keypoints=args.max_keypoints,
        nms_window_size=args.nms_window_size,
        detection_threshold=args.detection_threshold,
    ).to(device).eval()

    @torch.inference_mode()
    def match(image0_bgr: np.ndarray, image1_bgr: np.ndarray):
        tensor0, scale0 = resized_rgb_tensor(image0_bgr, args.resize, device)
        tensor1, scale1 = resized_rgb_tensor(image1_bgr, args.resize, device)
        feature0 = extractor({"image": tensor0})
        feature1 = extractor({"image": tensor1})
        index0, index1, confidence = mutual_nearest_neighbor(
            feature0["descriptors"][0], feature1["descriptors"][0], args.min_similarity
        )
        points0 = feature0["keypoints"][0][index0].detach().cpu().numpy() / scale0
        points1 = feature1["keypoints"][0][index1].detach().cpu().numpy() / scale1
        return points0, points1, confidence.detach().cpu().numpy()

    return match


def main() -> None:
    args = build_parser().parse_args()
    run_visualization(args, "DISK", build_matcher(args))


if __name__ == "__main__":
    main()
