"""Visualize keypoints from one image without matching or pose estimation.

python -m benchmarks.visualize_only_keypoint.visualize --method superpoint  --image datasets/img2.jpg  
--device cuda --resize 800 --max-keypoints 800 --radius 4

python -m benchmarks.visualize_only_keypoint.visualize --method ours --image datasets/img2.jpg 
--ours-weights "checkpoints/rdd-200scenes-iter16-epoch=00-auc@10=0.598.ckpt" 
--device cuda --resize 800 --max-keypoints 1024 --radius 4


"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"
METHODS = ("rdd", "ripe", "ripepp", "traqpoint", "ours", "disk", "xfeat", "alike", "superpoint")
DEFAULT_OURS = ROOT / "checkpoints" / "rdd-epoch=00-auc@10=0.589.ckpt"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS + ("posa", "all"))
    parser.add_argument("--image", required=True, type=Path, help="One input image.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "visualize_only_keypoint")
    parser.add_argument("--weights", type=Path, help="Override the checkpoint for a single method.")
    parser.add_argument("--ours-weights", type=Path, default=DEFAULT_OURS,
                        help="Your checkpoint; also applies when --method all.")
    parser.add_argument("--config", type=Path, help="Your training YAML if the checkpoint lacks model_config.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resize", type=int, default=1600, help="Long side for inference; 0 keeps original size.")
    parser.add_argument("--max-keypoints", type=int, default=2048)
    parser.add_argument("--radius", type=int, default=3, help="Marker radius in original-image pixels.")
    parser.add_argument("--color", default="#ff0000", help="Pillow color for markers, e.g. #ff0000 or green.")
    parser.add_argument("--alike-variant", choices=("alike-t", "alike-s", "alike-n", "alike-l"), default="alike-n")
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{label} is missing or empty: {path}")
    return path


@contextmanager
def repository(path: Path):
    if not path.is_dir():
        raise FileNotFoundError(f"Model repository not found: {path}")
    previous_dir = Path.cwd()
    previous_path = list(sys.path)
    try:
        sys.path.insert(0, str(path.resolve()))
        os.chdir(path)
        yield
    finally:
        os.chdir(previous_dir)
        sys.path[:] = previous_path


def default_weight(method: str, variant: str) -> Path:
    weights = THIRD_PARTY / "weights"
    paths = {
        "rdd": weights / "rdd" / "rdd.pth",
        "ripe": weights / "ripe" / "ripe_weights.pth",
        "ripepp": weights / "ripepp" / "ripe++.ckpt",
        "traqpoint": weights / "traqpoint" / "traqpoint_best.pth",
        "disk": Path(torch.hub.get_dir()) / "checkpoints" / "depth-save.pth",
        "xfeat": THIRD_PARTY / "accelerated_features" / "accelerated_features" / "weights" / "xfeat.pt",
        "alike": THIRD_PARTY / "ALIKE" / "models" / f"{variant}.pth",
        "superpoint": Path(torch.hub.get_dir()) / "checkpoints" / "superpoint_v1.pth",
    }
    if method == "superpoint" and not paths[method].is_file():
        paths[method] = (THIRD_PARTY / "traqpoint_official" / "third_party" / "Hierarchical-Localization"
                         / "third_party" / "SuperGluePretrainedNetwork" / "models" / "weights" / "superpoint_v1.pth")
    return paths[method]


def load_local_model(method: str, weight: Path, config_path: Path | None, device: torch.device, max_points: int):
    root = THIRD_PARTY / "rdd_official" if method == "rdd" else ROOT
    with repository(root):
        if method == "rdd":
            from src.RDD import _resolve_build_config, build
        else:
            from src.PosA import _resolve_build_config, build

        # A complete detector checkpoint contains the trained backbone. Avoid
        # downloading classification initialization that would be overwritten.
        config = None
        if config_path is not None:
            config = require_file(config_path, "configuration")
        elif method in {"ours", "posa"}:
            checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
            config = checkpoint.get("hyper_parameters", {}).get("model_config")
            del checkpoint
        config = _resolve_build_config(config=config)
        config = dict(config)
        config["descriptor"] = dict(config["descriptor"])
        config["descriptor"]["pretrain_backbone"] = False
        model = build(config=config, weights=str(weight)).to(device)
        model.top_k = max_points
        model.eval()  # Some RDD implementations return None from eval().
    return lambda image: model.extract(image)[0]["keypoints"]


def load_ripe(weight: Path, device: torch.device, max_points: int):
    with repository(THIRD_PARTY / "ripe_official"):
        from ripe import vgg_hyper
        model = vgg_hyper(weight).to(device).eval()
    return lambda image: model.detectAndCompute(image, threshold=0.5, top_k=max_points)[0]


def load_ripepp(weight: Path, device: torch.device, max_points: int):
    if sys.version_info < (3, 10):
        raise RuntimeError("RIPE++ requires Python >= 3.10; use a compatible environment for this method.")
    with repository(THIRD_PARTY / "ripepp_official"):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from ripepp.models.ripepp import RIPEPP
        from ripepp.utils.checkpoint import load_checkpoint

        checkpoint = load_checkpoint(weight, map_location="cpu")
        if checkpoint["config"] is None:
            raise ValueError(f"RIPE++ checkpoint has no embedded architecture config: {weight}")
        config = OmegaConf.create(checkpoint["config"])
        if "pretrained" in config.backbones:
            config.backbones.pretrained = False
        nonlinearity = None
        if "network" in config and "non_linearity_dect" in config.network:
            nonlinearity = instantiate(config.network.non_linearity_dect)
        model = RIPEPP(net=instantiate(config.backbones), keypoint_sampler=instantiate(config.keypoint_sampler),
                       window_size=config.get("window_size", 8), non_linearity_dect=nonlinearity,
                       descriptor_dim=config.get("descriptor_dim", 256))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model = model.to(device).eval()
    return lambda image: model.detectAndCompute(image, threshold=0.5, top_k=max_points)[0]


def load_traqpoint(weight: Path, device: torch.device, max_points: int):
    if sys.version_info < (3, 10):
        raise RuntimeError("TraqPoint's bundled DINOv3 requires Python >= 3.10; use a compatible environment.")
    repo = THIRD_PARTY / "traqpoint_official"
    require_file(repo / "third_party" / "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth",
                 "TraqPoint DINOv3 ConvNeXt-Base checkpoint")
    with repository(repo):
        from traqpoint.traqpoint import build
        from traqpoint.utils import read_config
        config = read_config("./configs/default.yaml")
        config.update(weights=str(weight), device=str(device), top_k=max_points)
        model = build(config=config)
        model.eval()
    return lambda image: model.extract(image)[0]["keypoints"]


def load_disk(weight: Path, device: torch.device, max_points: int):
    from kornia.feature import DISK
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    model = DISK().to(device)
    model.load_state_dict(checkpoint["extractor"], strict=True)
    model.eval()
    return lambda image: model(image, n=max_points, window_size=5, score_threshold=0.0,
                               pad_if_not_divisible=True)[0].keypoints


def load_xfeat(weight: Path, device: torch.device, max_points: int):
    with repository(THIRD_PARTY / "accelerated_features" / "accelerated_features"):
        from modules.xfeat import XFeat
        model = XFeat(weights=str(weight), top_k=max_points, detection_threshold=0.05)
        model.dev = device
        model.net.to(device).eval()
        model.eval()
    return lambda image: model.detectAndCompute(image, top_k=max_points)[0]["keypoints"]


def load_alike(weight: Path, variant: str, device: torch.device, max_points: int):
    with repository(THIRD_PARTY / "ALIKE"):
        from alike import ALike, configs
        config = dict(configs[variant])
        config.update(top_k=max_points, n_limit=max_points, model_path=str(weight), device=str(device))
        model = ALike(**config).eval()

    def extract(image):
        descriptor_map, score_map = model.extract_dense_map(image)
        points, _, _, _ = model.dkd(score_map, descriptor_map, sub_pixel=True)
        points = points[0]
        height, width = image.shape[-2:]
        return (points + 1) / 2 * points.new_tensor([[width - 1, height - 1]])
    return extract


def load_superpoint(weight: Path, device: torch.device, max_points: int):
    from third_party.LightGlue.lightglue import SuperPoint
    state = torch.load(weight, map_location="cpu", weights_only=True)
    # LightGlue's constructor otherwise downloads weights itself. Inject the
    # already-existing local state only for this construction.
    with patch("torch.hub.load_state_dict_from_url", return_value=state):
        model = SuperPoint(max_num_keypoints=max_points, nms_radius=4, detection_threshold=0.0005).to(device).eval()
    return lambda image: model({"image": image})["keypoints"][0]


def get_extractor(args, device: torch.device, weight: Path):
    if args.method in {"rdd", "ours", "posa"}:
        return load_local_model(args.method, weight, args.config if args.method in {"ours", "posa"} else None, device, args.max_keypoints)
    factories = {
        "ripe": lambda: load_ripe(weight, device, args.max_keypoints),
        "ripepp": lambda: load_ripepp(weight, device, args.max_keypoints),
        "traqpoint": lambda: load_traqpoint(weight, device, args.max_keypoints),
        "disk": lambda: load_disk(weight, device, args.max_keypoints),
        "xfeat": lambda: load_xfeat(weight, device, args.max_keypoints),
        "alike": lambda: load_alike(weight, args.alike_variant, device, args.max_keypoints),
        "superpoint": lambda: load_superpoint(weight, device, args.max_keypoints),
    }
    return factories[args.method]()


def run_one(args):
    image_path = require_file(args.image, "input image")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable: {device}")
    if args.resize < 0 or args.max_keypoints < 1 or args.radius < 1:
        raise ValueError("--resize must be >= 0; --max-keypoints and --radius must be positive.")
    weight = args.weights or (args.ours_weights if args.method in {"ours", "posa"} else default_weight(args.method, args.alike_variant))
    weight = require_file(weight, f"{args.method} checkpoint")
    with Image.open(image_path) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    width, height = original.size
    scale = args.resize / max(width, height) if args.resize else 1.0
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if min(size) < 32:
        raise ValueError(f"Inference image is {size}; both dimensions must be at least 32 pixels.")
    resized = original if size == original.size else original.resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).to(device)
    extract = get_extractor(args, device, weight)
    with torch.inference_mode():
        points = extract(tensor)
    if torch.is_tensor(points):
        points = points.detach().cpu().numpy()
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    points /= np.array([size[0] / width, size[1] / height], dtype=np.float32)
    valid = np.isfinite(points).all(axis=1)
    valid &= (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    discarded = int((~valid).sum())
    points = points[valid]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{image_path.stem}_{args.method}"
    image_output = args.output_dir / f"{stem}.png"
    data_output = args.output_dir / f"{stem}.npz"
    metadata_output = args.output_dir / f"{stem}.json"
    result = original.copy()
    draw = ImageDraw.Draw(result)
    for x, y in points:
        r = args.radius
        draw.ellipse((float(x-r), float(y-r), float(x+r), float(y+r)), fill=args.color)
    result.save(image_output)
    np.savez_compressed(data_output, keypoints_xy=points)
    metadata = {"method": args.method, "image": str(image_path), "weights": str(weight), "device": str(device),
                "original_size_wh": [width, height], "inference_size_wh": list(size),
                "max_keypoints_requested": args.max_keypoints, "drawn_keypoints": len(points),
                "discarded_out_of_bounds_or_nonfinite": discarded, "points_coordinate_system": "original image xy"}
    metadata_output.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{args.method}] keypoints={len(points)} image={image_output.resolve()} data={data_output.resolve()}")


def run_all(args):
    if args.weights:
        raise ValueError("--weights applies to one method only; use --ours-weights for --method all.")
    failed = []
    for method in METHODS:
        command = [sys.executable, "-m", "benchmarks.visualize_only_keypoint.visualize", "--method", method,
                   "--image", str(args.image.resolve()), "--output-dir", str(args.output_dir.resolve()),
                   "--ours-weights", str(args.ours_weights.resolve()), "--device", args.device,
                   "--resize", str(args.resize), "--max-keypoints", str(args.max_keypoints),
                   "--radius", str(args.radius), "--color", args.color, "--alike-variant", args.alike_variant]
        if args.config is not None:
            command += ["--config", str(args.config.resolve())]
        print(f"\n--- {method} ---", flush=True)
        if subprocess.run(command, cwd=ROOT, check=False).returncode:
            failed.append(method)
    print(f"\nFinished. Failed methods: {', '.join(failed) if failed else 'none'}")
    if failed:
        raise SystemExit(1)


def main():
    args = arguments()
    if args.method == "all":
        run_all(args)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
