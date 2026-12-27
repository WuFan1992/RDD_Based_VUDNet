"""Evaluate one local-feature method with this project's MegaDepth-1500 protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch

from benchmarks.mega_1500 import MegaDepthPoseMNNBenchmark
from benchmarks.mega1500forall.extractors import METHODS, ROOT, THIRD, PairMatcher, build_extractor, defaults, require
from benchmarks.utils import pose_auc


SCENES = {
    "0015": ["0015_0.1_0.3.npz", "0015_0.3_0.5.npz"],
    "0022": ["0022_0.1_0.3.npz", "0022_0.3_0.5.npz", "0022_0.5_0.7.npz"],
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for data in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def write_scene_auc(output_dir):
    """Aggregate overlap buckets by scene from all pair errors, including failures."""
    groups = {}
    with (Path(output_dir) / "pairs.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            groups.setdefault(row["scene"].split("_", 1)[0], []).append(float(row["pose_error_deg"]))
    result = {}
    for scene, errors in sorted(groups.items()):
        values = pose_auc(errors, [5, 10, 20])
        result[scene] = {"num_pairs": len(errors), **{f"auc_{threshold}": float(value)
                                                       for threshold, value in zip((5, 10, 20), values)}}
    (Path(output_dir) / "scene_auc.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=METHODS, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/megadepth_test_1500")
    parser.add_argument("--scene", choices=("all", "0015", "0022"), default="all")
    parser.add_argument("--weights", type=Path, help="Override the primary checkpoint for this model.")
    parser.add_argument("--descriptor-weights", type=Path, default=THIRD / "weights/dedode/dedode_descriptor_B.pth",
                        help="DeDoDe-v2 B descriptor checkpoint.")
    parser.add_argument("--config", type=Path, help="Your checkpoint's model YAML if required.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing results are not overwritten.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resize", type=int, default=1600, help="Long-side resize; dimensions rounded down to multiples of 32.")
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--matcher", choices=("dual-softmax", "mnn"), default="dual-softmax")
    parser.add_argument("--matching-threshold", type=float, default=0.01, help="Dual-softmax probability threshold.")
    parser.add_argument("--inverse-temperature", type=float, default=20.0)
    parser.add_argument("--mnn-threshold", type=float, default=0.0, help="Minimum cosine similarity for --matcher mnn.")
    parser.add_argument("--pose-estimator", choices=("opencv", "poselib"), default="opencv")
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int, help="Run only the first N pairs; smoke tests are not full benchmarks.")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}; choose a new directory.")
    if args.resize < 32 or args.max_keypoints < 1:
        parser.error("--resize must be >=32 and --max-keypoints must be positive.")
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max-pairs must be positive.")
    if not 0 <= args.matching_threshold <= 1:
        parser.error("--matching-threshold must be in [0,1].")
    if args.inverse_temperature <= 0 or not -1 <= args.mnn_threshold <= 1:
        parser.error("--inverse-temperature must be positive and --mnn-threshold must be in [-1,1].")
    if args.config is not None and args.model not in {"ours", "posa"}:
        parser.error("--config is only used for --model posa/ours.")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable: {args.device}")
    data_root = args.data_root.expanduser().resolve()
    selected = SCENES["0015"] + SCENES["0022"] if args.scene == "all" else SCENES[args.scene]
    index_paths = [require(data_root / name, "scene index") for name in selected]
    weights = require(args.weights or defaults(args.model), f"{args.model} checkpoint")
    extra_weights = []
    if args.model == "dedodev2":
        extra_weights.append(require(args.descriptor_weights, "DeDoDe-B descriptor checkpoint"))
    if args.model == "traqpoint":
        extra_weights.append(require(THIRD / "traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth", "TraqPoint DINOv3 checkpoint"))
    config = require(args.config, "model config") if args.config else None
    extractor = build_extractor(args.model, weights, args.descriptor_weights, config, device, args.max_keypoints)
    helper = PairMatcher(args.model, extractor, device, args.resize, args.matcher, args.matching_threshold,
                         args.inverse_temperature, args.mnn_threshold)
    benchmark = MegaDepthPoseMNNBenchmark(data_root=str(data_root), scene_names=selected)
    metadata = {
        "model": args.model,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "extra_weights_sha256": {str(path): sha256(path) for path in extra_weights},
        "indices_sha256": {p.name: sha256(p) for p in index_paths},
        "config": str(config) if config else None,
        "config_sha256": sha256(config) if config else None,
        "scene_subset": args.scene,
        "requested_top_k": args.max_keypoints,
        "matcher_policy": args.matcher,
        "dual_softmax_threshold": args.matching_threshold,
        "inverse_temperature": args.inverse_temperature,
        "mnn_cosine_threshold": args.mnn_threshold,
        "normalization": "RDD/PosA use native normalized descriptors; others L2 normalized before matching",
        "color_order": "BGR for RDD/PosA (project mega_1500 convention), RGB for other models",
        "resize_actual": args.resize,
        "device": str(device),
        "python_version": sys.version.split()[0],
        "limited_run_not_full_benchmark": args.max_pairs is not None,
        "upal_evaluation": "point features only; line branch is not used for matching" if args.model == "upal" else None,
        "dedode_variant": "v2 detector L + descriptor B" if args.model == "dedodev2" else None,
    }
    result = benchmark.benchmark(helper, model_name=args.model, plot=False, method="sparse",
                                 pose_estimator=args.pose_estimator, output_dir=args.output_dir,
                                 eval_seed=args.eval_seed, max_pairs=args.max_pairs,
                                 matching_threshold=args.matching_threshold, metadata=metadata)
    # The original evaluator writes resize=1600 unconditionally. Correct that
    # field for optional shorter smoke tests; all geometry stays in original pixels.
    manifest_path = args.output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["resize"] = args.resize
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_scene_auc(args.output_dir)
    print("\n" + json.dumps({"model": args.model, "scene": args.scene, "max_pairs": args.max_pairs,
                              "auc_percent": {k: round(100 * result[k], 2) for k in ("auc_5", "auc_10", "auc_20")},
                              "results": str(args.output_dir.resolve())}, indent=2))


if __name__ == "__main__":
    main()
