"""Visualise XFeat matches on the ordered MegaDepth validation pairs.


python -m benchmarks.descriptor_match_visualization.visualize_xfeat   
--xfeat-weights third_party/accelerated_features/accelerated_features/weights/xfeat.pt 
--xfeat-root third_party/accelerated_features/accelerated_features/  
--output-dir results/descriptor_match_visualizations/xfeat   --pair-index 1 --device cuda


"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch

try:
    from .common import add_common_arguments, mutual_nearest_neighbor, resized_rgb_tensor, run_visualization
except ImportError:  # pragma: no cover
    from common import add_common_arguments, mutual_nearest_neighbor, resized_rgb_tensor, run_visualization


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export green/red MegaDepth validation matches for the official XFeat implementation."
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--xfeat-root",
        type=Path,
        required=True,
        help="Root of the official accelerated_features checkout (contains modules/xfeat.py).",
    )
    parser.add_argument(
        "--xfeat-weights",
        type=Path,
        default=None,
        help="Optional xfeat.pt. Defaults to <xfeat-root>/weights/xfeat.pt.",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.82,
        help="XFeat MNN cosine-similarity threshold (official sparse-matching default).",
    )
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.05,
        help="XFeat sparse keypoint detector threshold.",
    )
    return parser


def build_matcher(args: argparse.Namespace) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    xfeat_root = Path(args.xfeat_root)
    if not (xfeat_root / "modules" / "xfeat.py").is_file():
        raise FileNotFoundError(
            "--xfeat-root must be the official accelerated_features checkout containing modules/xfeat.py: "
            f"{xfeat_root}"
        )
    weights = Path(args.xfeat_weights) if args.xfeat_weights is not None else xfeat_root / "weights" / "xfeat.pt"
    if not weights.is_file():
        raise FileNotFoundError(
            f"XFeat weights are missing: {weights}. Download the official xfeat.pt and pass --xfeat-weights."
        )

    root_as_text = str(xfeat_root.resolve())
    if root_as_text not in sys.path:
        sys.path.insert(0, root_as_text)
    try:
        from modules.xfeat import XFeat
    except ImportError as exc:
        raise ImportError(
            "Could not import the official XFeat package. Verify --xfeat-root and its dependencies."
        ) from exc

    device = torch.device(args.device)
    extractor = XFeat(
        weights=str(weights),
        top_k=args.max_keypoints,
        detection_threshold=args.detection_threshold,
    )
    # The official constructor auto-selects CUDA. Honour --device after construction.
    extractor.dev = device
    extractor.net.to(device).eval()
    extractor.eval()

    @torch.inference_mode()
    def match(image0_bgr: np.ndarray, image1_bgr: np.ndarray):
        tensor0, scale0 = resized_rgb_tensor(image0_bgr, args.resize, device)
        tensor1, scale1 = resized_rgb_tensor(image1_bgr, args.resize, device)
        feature0 = extractor.detectAndCompute(tensor0, top_k=args.max_keypoints)[0]
        feature1 = extractor.detectAndCompute(tensor1, top_k=args.max_keypoints)[0]
        index0, index1, confidence = mutual_nearest_neighbor(
            feature0["descriptors"], feature1["descriptors"], args.min_similarity
        )
        points0 = feature0["keypoints"][index0].detach().cpu().numpy() / scale0
        points1 = feature1["keypoints"][index1].detach().cpu().numpy() / scale1
        return points0, points1, confidence.detach().cpu().numpy()

    return match


def main() -> None:
    args = build_parser().parse_args()
    run_visualization(args, "XFeat", build_matcher(args))


if __name__ == "__main__":
    main()
