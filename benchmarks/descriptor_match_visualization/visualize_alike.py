"""Visualise original ALIKE matches on ordered MegaDepth validation pairs.

python -m benchmarks.descriptor_match_visualization.visualize_alike   --alike-weights third_party/ALIKE/models/alike-n.pth 
--alike-root third_party/ALIKE  
--output-dir results/descriptor_match_visualizations/alike   
--pair-index 1 --device cuda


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
        description="Export green/red MegaDepth validation matches for the official ALIKE implementation."
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Cosine-similarity rejection after mutual-nearest-neighbour matching.",
    )
    parser.add_argument(
        "--model-name",
        default="alike-n",
        choices=("alike-t", "alike-s", "alike-n", "alike-l"),
        help="Official ALIKE checkpoint variant.",
    )
    parser.add_argument(
        "--alike-root",
        type=Path,
        required=True,
        help="Root of the official ALIKE checkout (contains alike.py and alnet.py).",
    )
    parser.add_argument(
        "--alike-weights",
        type=Path,
        default=None,
        help="Optional .pth weights. Defaults to <alike-root>/models/<model-name>.pth.",
    )
    parser.add_argument(
        "--no-sub-pixel",
        action="store_true",
        help="Disable original ALIKE sub-pixel keypoint refinement.",
    )
    return parser


def build_matcher(args: argparse.Namespace) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    alike_root = Path(args.alike_root)
    if not (alike_root / "alike.py").is_file() or not (alike_root / "alnet.py").is_file():
        raise FileNotFoundError(
            "--alike-root must be the official ALIKE checkout containing alike.py and alnet.py: "
            f"{alike_root}"
        )
    weights = (
        Path(args.alike_weights)
        if args.alike_weights is not None
        else alike_root / "models" / f"{args.model_name}.pth"
    )
    if not weights.is_file():
        raise FileNotFoundError(
            f"ALIKE weights are missing: {weights}. Download the official {args.model_name} checkpoint "
            "and pass --alike-weights."
        )

    root_as_text = str(alike_root.resolve())
    if root_as_text not in sys.path:
        sys.path.insert(0, root_as_text)
    try:
        from alike import ALike, configs
    except ImportError as exc:
        raise ImportError(
            "Could not import the official ALIKE package. Verify --alike-root and its dependencies."
        ) from exc

    device = torch.device(args.device)
    config = dict(configs[args.model_name])
    config.update(
        top_k=args.max_keypoints,
        device=str(device),
        model_path=str(weights),
    )
    extractor = ALike(**config).eval()

    @torch.inference_mode()
    def match(image0_bgr: np.ndarray, image1_bgr: np.ndarray):
        tensor0, scale0 = resized_rgb_tensor(image0_bgr, args.resize, device)
        tensor1, scale1 = resized_rgb_tensor(image1_bgr, args.resize, device)
        # The official ALIKE API consumes an HxWx3 RGB NumPy image. Converting
        # this already-resized tensor back to uint8 preserves the common input
        # scale used for every baseline and avoids a second resize in ALIKE.
        rgb0 = (tensor0[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        rgb1 = (tensor1[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        feature0 = extractor(rgb0, image_size_max=max(rgb0.shape[:2]), sort=True, sub_pixel=not args.no_sub_pixel)
        feature1 = extractor(rgb1, image_size_max=max(rgb1.shape[:2]), sort=True, sub_pixel=not args.no_sub_pixel)
        descriptors0 = torch.from_numpy(feature0["descriptors"]).to(device)
        descriptors1 = torch.from_numpy(feature1["descriptors"]).to(device)
        index0, index1, confidence = mutual_nearest_neighbor(
            descriptors0, descriptors1, args.min_similarity
        )
        points0 = np.asarray(feature0["keypoints"])[index0.detach().cpu().numpy()] / scale0
        points1 = np.asarray(feature1["keypoints"])[index1.detach().cpu().numpy()] / scale1
        return points0, points1, confidence.detach().cpu().numpy()

    return match


def main() -> None:
    args = build_parser().parse_args()
    run_visualization(args, "ALIKE", build_matcher(args))


if __name__ == "__main__":
    main()
