"""HLoc Aachen Day-Night v1.1 localization pipeline for a trained PosA model.

The official Aachen query poses are private. This script therefore produces a
complete submission pose file, not a local recall score. Submit that file to
the Visual Localization Benchmark to obtain the official 0.25m/2deg,
0.5m/5deg, and 5m/10deg results.


python -m benchmarks.aachen_day_night.pipeline_posa   --dataset-root datasets/aachen_v1.1   --weights checkpoints/rdd-epoch=00-auc@10=0.589.ckpt   
--config configs/descriptor_g_u_pvgr_utility.yaml   --outputs results/aachen_day_night/my_method   --run-name your_method   --device cuda   
--resize 1600   --max-keypoints 4096  --match-threshold 0.01   --num-covis 20   --num-loc 50   --pnp-ransac-threshold 12


"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

try:
    from . import hloc_pycolmap_compat, posa_features, posa_matcher
except ImportError:  # pragma: no cover - supports direct invocation too.
    from benchmarks.aachen_day_night import hloc_pycolmap_compat, posa_features, posa_matcher


def _require_hloc():
    # HLoc v1.4 is the compatible release for this project's Python 3.9
    # environment.  Its COLMAP database helper still uses ``np.NaN``, an
    # alias removed by NumPy 2.  Restore that alias locally before importing
    # HLoc; this changes neither NumPy files nor the installed HLoc package.
    import numpy as np

    if not hasattr(np, "NaN"):
        np.NaN = np.nan
    try:
        from hloc import (
            extract_features,
            localize_sfm,
            pairs_from_covisibility,
            pairs_from_retrieval,
            triangulation,
        )
    except ImportError as exc:
        raise ImportError(
            "Aachen evaluation requires Hierarchical-Localization and pycolmap. "
            "Install this repository's requirements in the environment used for evaluation."
        ) from exc
    return extract_features, localize_sfm, pairs_from_covisibility, pairs_from_retrieval, triangulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Localize Aachen Day-Night v1.1 queries with a trained PosA model through HLoc."
    )
    parser.add_argument("--dataset-root", type=Path, required=True, help="Extracted Aachen v1.1 dataset root.")
    parser.add_argument("--weights", type=Path, required=True, help="PosA checkpoint to evaluate.")
    parser.add_argument("--config", type=Path, default=None, help="Optional PosA YAML architecture config.")
    parser.add_argument("--outputs", type=Path, required=True, help="Directory for all HLoc/PosA artifacts.")
    parser.add_argument("--run-name", default="rdd-dualsoftmax", help="Output label used in feature/match/result filenames.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resize", type=int, default=1600, help="PosA local-feature extraction long side.")
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--match-threshold", type=float, default=0.01)
    parser.add_argument("--num-covis", type=int, default=20, help="Database covisibility neighbours for PosA triangulation.")
    parser.add_argument("--num-loc", type=int, default=50, help="NetVLAD database retrievals per query.")
    parser.add_argument("--pnp-ransac-threshold", type=float, default=12.0)
    parser.add_argument(
        "--triangulation-mode",
        choices=("full", "low-memory"),
        default="full",
        help=(
            "'full' runs COLMAP's final global bundle adjustment (paper-comparable, "
            "but memory intensive); 'low-memory' skips that global BA."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--retrieval-pairs",
        type=Path,
        default=None,
        help="Optional precomputed query-database pairs. If omitted, HLoc extracts NetVLAD and generates top-K pairs.",
    )
    parser.add_argument("--overwrite-features", action="store_true")
    parser.add_argument("--overwrite-matches", action="store_true")
    parser.add_argument(
        "--rebuild-reference",
        action="store_true",
        help="Re-triangulate the PosA reference model even when a complete model already exists.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {args.dataset_root}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"PosA checkpoint does not exist: {args.weights}")
    if args.config is not None and not args.config.is_file():
        raise FileNotFoundError(f"PosA config does not exist: {args.config}")
    if args.resize == 0 or args.max_keypoints < 1:
        raise ValueError("--resize must be nonzero and --max-keypoints must be positive.")
    if not 0.0 <= args.match_threshold <= 1.0:
        raise ValueError("--match-threshold must lie in [0, 1].")
    if args.num_covis < 1 or args.num_loc < 1 or args.num_workers < 0:
        raise ValueError("--num-covis/--num-loc must be positive and --num-workers non-negative.")
    images = args.dataset_root / "images_upright"
    reference_model = args.dataset_root / "3D-models" / "aachen_v_1_1"
    query_files = list((args.dataset_root / "queries").glob("*_time_queries_with_intrinsics.txt"))
    missing = []
    if not images.is_dir():
        missing.append(str(images))
    if not reference_model.is_dir():
        missing.append(str(reference_model))
    if not query_files:
        missing.append(str(args.dataset_root / "queries" / "*_time_queries_with_intrinsics.txt"))
    if args.retrieval_pairs is not None and not args.retrieval_pairs.is_file():
        missing.append(str(args.retrieval_pairs))
    if missing:
        raise FileNotFoundError("Aachen v1.1 dataset is incomplete; missing: " + "; ".join(missing))


def _has_complete_reference_model(path: Path) -> bool:
    """True only for a fully written COLMAP binary reconstruction."""
    return all((path / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin"))


def run(args: argparse.Namespace) -> Path:
    validate_args(args)
    extract_features, _, pairs_from_covisibility, pairs_from_retrieval, _ = _require_hloc()

    dataset = args.dataset_root
    images = dataset / "images_upright"
    sift_sfm = dataset / "3D-models" / "aachen_v_1_1"
    outputs = args.outputs
    outputs.mkdir(parents=True, exist_ok=True)

    safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in args.run_name)
    feature_path = outputs / f"feats-{safe_name}-n{args.max_keypoints}-r{args.resize}.h5"
    sfm_pairs = outputs / f"pairs-db-covis{args.num_covis}.txt"
    sfm_matches = outputs / f"matches-{safe_name}-db-covis{args.num_covis}.h5"
    reference_sfm = outputs / f"sfm-{safe_name}-covis{args.num_covis}"
    generated_loc_pairs = outputs / f"pairs-query-netvlad{args.num_loc}.txt"
    loc_pairs = args.retrieval_pairs if args.retrieval_pairs is not None else generated_loc_pairs
    loc_matches = outputs / f"matches-{safe_name}-{Path(loc_pairs).stem}.h5"
    results = outputs / f"Aachen-v1.1_{safe_name}_netvlad{args.num_loc}.txt"

    features = posa_features.main(
        images,
        feature_path,
        args.weights,
        config=args.config,
        max_keypoints=args.max_keypoints,
        resize_max=args.resize,
        device=args.device,
        num_workers=args.num_workers,
        overwrite=args.overwrite_features,
    )

    pairs_from_covisibility.main(sift_sfm, sfm_pairs, num_matched=args.num_covis)
    posa_matcher.main(
        sfm_pairs,
        features,
        sfm_matches,
        threshold=args.match_threshold,
        device=args.device,
        overwrite=args.overwrite_matches,
    )
    reused_reference_model = _has_complete_reference_model(reference_sfm) and not args.rebuild_reference
    if reused_reference_model:
        print(f"Reusing completed PosA reference model: {reference_sfm}")
    else:
        hloc_pycolmap_compat.triangulate_main(
            reference_sfm,
            sift_sfm,
            images,
            sfm_pairs,
            features,
            sfm_matches,
            low_memory=args.triangulation_mode == "low-memory",
        )

    if args.retrieval_pairs is None:
        retrieval_conf = extract_features.confs["netvlad"]
        global_features = extract_features.main(retrieval_conf, images, outputs)
        pairs_from_retrieval.main(
            global_features,
            generated_loc_pairs,
            args.num_loc,
            query_prefix="query",
            db_model=reference_sfm,
        )

    posa_matcher.main(
        loc_pairs,
        features,
        loc_matches,
        threshold=args.match_threshold,
        device=args.device,
        overwrite=args.overwrite_matches,
    )
    hloc_pycolmap_compat.localize_main(
        reference_sfm,
        dataset / "queries" / "*_time_queries_with_intrinsics.txt",
        loc_pairs,
        features,
        loc_matches,
        results,
        ransac_thresh=args.pnp_ransac_threshold,
    )

    manifest = {
        "dataset_root": str(dataset),
        "weights": str(args.weights),
        "config": str(args.config) if args.config else None,
        "feature_path": str(features),
        "reference_sfm": str(reference_sfm),
        "sfm_pairs": str(sfm_pairs),
        "sfm_matches": str(sfm_matches),
        "localization_pairs": str(loc_pairs),
        "localization_matches": str(loc_matches),
        "submission_file": str(results),
        "max_keypoints": args.max_keypoints,
        "resize": args.resize,
        "match_threshold": args.match_threshold,
        "num_covis": args.num_covis,
        "num_loc": args.num_loc,
        "pnp_ransac_threshold": args.pnp_ransac_threshold,
        "triangulation_mode": args.triangulation_mode,
        "reference_model_reused": reused_reference_model,
        "note": "Aachen v1.1 query ground truth is private; submit submission_file to the Visual Localization Benchmark for official scores.",
    }
    with (outputs / f"{safe_name}_run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print("\nPosA Aachen pipeline completed.")
    print(f"Submission pose file: {results}")
    print("Query ground truth is private; upload this file to https://www.visuallocalization.net/submission/ for official scores.")
    return results


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
