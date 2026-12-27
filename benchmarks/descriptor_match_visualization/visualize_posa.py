"""Visualise matches from a trained PosA descriptor/detector checkpoint.


python -m benchmarks.descriptor_match_visualization.visualize_posa `
  --weights checkpoints/your_model.ckpt `
  --output-dir results/descriptor_match_visualizations/rdd `
  --pair-index 0 --device cuda


"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch

try:  # Supports both `python -m ...` and direct invocation from this folder.
    from .common import add_common_arguments, run_visualization
except ImportError:  # pragma: no cover
    from common import add_common_arguments, run_visualization


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export green/red MegaDepth validation matches for a trained PosA model."
    )
    add_common_arguments(parser)
    parser.add_argument("--weights", type=Path, required=True, help="PosA .ckpt/.pth checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional PosA YAML. Omit to recover model_config stored in the checkpoint.",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.01,
        help="Dual-Softmax confidence threshold, identical in meaning to mega_1500.py.",
    )
    return parser


def build_matcher(args: argparse.Namespace) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not args.weights.is_file():
        raise FileNotFoundError(f"PosA checkpoint does not exist: {args.weights}")
    if args.config is not None and not args.config.is_file():
        raise FileNotFoundError(f"PosA config does not exist: {args.config}")
    if not 0.0 <= args.match_threshold <= 1.0:
        raise ValueError("--match-threshold must lie in [0, 1].")

    from src.PosA import build
    from src.PosA_helper import PosAHelper

    device = torch.device(args.device)
    # PosA.eval() configures its SoftDetect module but does not return self in
    # the current project implementation, so do not chain `.to(...).eval()`.
    model = build(config=args.config, weights=args.weights)
    model.to(device)
    model.eval()
    helper = PosAHelper(model).to(device).eval()

    def match(image0_bgr: np.ndarray, image1_bgr: np.ndarray):
        return helper.match(
            image0_bgr,
            image1_bgr,
            thr=args.match_threshold,
            resize=args.resize if args.resize > 0 else None,
            top_k=args.max_keypoints,
        )

    return match


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    matcher = build_matcher(args)
    run_visualization(args, "PosA", matcher)


if __name__ == "__main__":
    main()
