"""Measure 100 single-image feature extractions, excluding image loading."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from benchmarks.mega1500forall import extractors
from benchmarks.mega1500forall.extractors import METHODS, ROOT, THIRD, PairMatcher

SCENES = {
    "0015": ["0015_0.1_0.3.npz", "0015_0.3_0.5.npz"],
    "0022": ["0022_0.1_0.3.npz", "0022_0.3_0.5.npz", "0022_0.5_0.7.npz"],
}


def images_in_order(root, scene):
    names = SCENES["0015"] + SCENES["0022"] if scene == "all" else SCENES[scene]
    seen, selected = set(), []
    for name in names:
        path = extractors.require(root / name, "MegaDepth index")
        data = np.load(path, allow_pickle=True)
        try:
            for pair in data["pair_infos"]:
                for idx in pair[0]:
                    relative = str(data["image_paths"][int(idx)])
                    if relative not in seen:
                        seen.add(relative)
                        selected.append(relative)
                        if len(selected) == 100:
                            return selected
        finally:
            close = getattr(data, "close", None)
            if callable(close):
                close()
    raise ValueError(f"Only {len(selected)} unique images in selected scene indices; need 100.")


def load_extractor(args, device, weights):
    dino_default = THIRD / "traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth"
    if args.model != "traqpoint" or args.dino_weights is None:
        return extractors.build_extractor(args.model, weights, args.descriptor_weights, args.config, device, args.max_keypoints)
    dino = extractors.require(args.dino_weights, "TraqPoint DINOv3 checkpoint")
    original_require, original_load = extractors.require, torch.load

    def checked(path, label):
        if Path(path).resolve() == dino_default.resolve():
            return dino
        return original_require(path, label)

    def redirected(path, *a, **kw):
        if isinstance(path, (str, Path)) and Path(path).name == dino_default.name:
            path = dino
        return original_load(path, *a, **kw)

    with patch.object(extractors, "require", side_effect=checked), patch.object(torch, "load", side_effect=redirected):
        return extractors.build_extractor(args.model, weights, args.descriptor_weights, args.config, device, args.max_keypoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=METHODS, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/megadepth_test_1500")
    parser.add_argument("--scene", choices=("all", "0015", "0022"), default="all")
    parser.add_argument("--weights", type=Path, help="Primary checkpoint; overrides cache/project default.")
    parser.add_argument("--descriptor-weights", type=Path, default=THIRD / "weights/dedode/dedode_descriptor_B.pth")
    parser.add_argument("--dino-weights", type=Path, help="TraqPoint DINOv3 ConvNeXt-Base checkpoint.")
    parser.add_argument("--config", type=Path, help="YAML for your model if absent from its checkpoint.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resize", type=int, default=1600)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory.")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir already exists; choose a new directory.")
    if args.resize < 32 or args.max_keypoints < 1 or args.warmup < 0:
        parser.error("resize >= 32, max-keypoints > 0, and warmup >= 0 are required")
    if args.dino_weights and args.model != "traqpoint":
        parser.error("--dino-weights is only for TraqPoint")
    if args.config and args.model not in {"ours", "posa"}:
        parser.error("--config is only for PosA (posa or ours)")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    root = args.data_root.expanduser().resolve()
    names = images_in_order(root, args.scene)
    weights = extractors.require(args.weights or extractors.defaults(args.model), "model weights")
    config = extractors.require(args.config, "model config") if args.config else None
    args.config = config
    extractor = load_extractor(args, device, weights)
    prep = PairMatcher(args.model, extractor, device, args.resize, "dual-softmax", 0.01, 20., 0.)

    def prepare(name):
        path = extractors.require(root / name, "input image")
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Could not decode selected image: {path}")
        tensor, _ = prep.prepare(image)
        return tensor

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        first = prepare(names[0])
        for _ in range(args.warmup):
            extractor(first)
        sync()
        del first
        rows = []
        for index, name in enumerate(names, 1):
            tensor = prepare(name)
            sync()
            start = time.perf_counter()
            output = extractor(tensor)
            sync()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            count = len(output["keypoints"])
            rows.append({"index": index, "image": name, "inference_ms": elapsed_ms, "keypoints": count,
                         "input_height": tensor.shape[-2], "input_width": tensor.shape[-1]})
            del output, tensor
            if index % 10 == 0:
                print(f"[{args.model}] {index}/100", flush=True)

    times = np.asarray([row["inference_ms"] for row in rows], dtype=np.float64)
    manifest_hash = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    extra = {}
    if args.model == "dedodev2":
        extra["descriptor_weights"] = str(extractors.require(args.descriptor_weights, "DeDoDe descriptor"))
    if args.model == "traqpoint":
        extra["dino_weights"] = str(extractors.require(args.dino_weights or (THIRD / "traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth"), "DINOv3 checkpoint"))
    report = {"model": args.model, "weights": str(weights), "extra_weights": extra,
              "config": str(config) if config else None, "device": str(device),
              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "torch_version": torch.__version__, "scene": args.scene, "data_root": str(root),
              "selection": "first 100 distinct image paths encountered in benchmark pair order; image0 before image1",
              "image_list_sha256": manifest_hash, "num_images": len(rows), "resize_long_side": args.resize,
              "max_keypoints": args.max_keypoints, "warmup_calls_excluded": args.warmup,
              "timing": "synchronized wall-clock around one detector+descriptor extraction; no I/O, external resize, transfer, matching or pose",
              "total_inference_ms": float(times.sum()), "mean_inference_ms": float(times.sum() / 100),
              "median_inference_ms": float(np.median(times)), "p90_inference_ms": float(np.percentile(times, 90)),
              "mean_keypoints": float(np.mean([r["keypoints"] for r in rows]))}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "images.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
