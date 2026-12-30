"""Render a reproducible uniform subset of previously saved matches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.descriptor_match_visualization import common
from benchmarks.descriptor_match_visualization_megadepthview.visualize import load_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--display-max-side", type=int, default=1000)
    args = parser.parse_args()
    if args.count < 1 or args.display_max_side < 1 or args.seed < 0:
        parser.error("--count and --display-max-side must be positive, and --seed non-negative")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    matches_path = Path(metadata["matches_file"])
    with np.load(matches_path) as data:
        p0, p1 = data["points0_xy"], data["points1_xy"]
        scores, correct = data["confidence"], data["epipolar_correct"]
    pair, _, _ = load_pair(Path(metadata["data_root"]), Path(metadata["index_file"]),
                           pair_index=metadata["pair_index"], image0=metadata["image0"], image1=metadata["image1"])
    image0, image1 = common.load_bgr_image(pair.image0_path), common.load_bgr_image(pair.image1_path)
    success = bool(metadata["pose_success"])
    pose = common.PoseResult(success, metadata["translation_error_deg"], metadata["rotation_error_deg"],
                             metadata["pose_error_deg"], metadata["ransac_inliers"] or 0,
                             metadata["ransac_inlier_ratio"] or 0.0)
    n = min(args.count, len(correct))
    selected = np.random.default_rng(args.seed).choice(len(correct), size=n, replace=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"pair_{pair.pair_index:06d}_uniform{args.count}"
    image_path = args.output_dir / (stem + ".png")
    info_path = args.output_dir / (stem + ".json")
    if image_path.exists() or info_path.exists():
        raise FileExistsError(f"Output exists: {image_path}; choose a different --output-dir")
    with patch.object(common, "select_matches_to_draw", return_value=selected):
        common.draw_match_figure(image0, image1, p0, p1, correct, scores, pose,
                                 metadata["pair_inference_ms"], pair, metadata["model"],
                                 metadata["epipolar_threshold"], args.count, args.display_max_side, image_path)
    info = {"source_metadata": str(args.metadata.resolve()), "source_matches": str(matches_path),
            "sampling": "uniform random without replacement across all matches, independent of score and correctness",
            "seed": args.seed, "displayed_matches": n, "displayed_correct": int(correct[selected].sum()),
            "displayed_incorrect": int(n - correct[selected].sum()), "full_match_count": len(correct),
            "figure": str(image_path.resolve())}
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
