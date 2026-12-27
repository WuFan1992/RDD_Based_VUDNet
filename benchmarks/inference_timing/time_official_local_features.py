"""Time one complete local-feature extraction with official model releases.

This program intentionally measures only single-image local-feature extraction:
the detector, descriptor, keypoint selection, and descriptor sampling.  Image
I/O, resizing, model construction, matching, and geometric verification are
outside the timed interval.

Run one method per Python process.  Keeping the processes separate prevents
the different official repositories from colliding on generic module names
such as ``src`` and keeps their CUDA memory footprints independent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = PROJECT_ROOT / "third_party"
WEIGHTS = THIRD_PARTY / "weights"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark official RDD, RIPE, TraqPoint, or RIPE++ feature extraction."
    )
    parser.add_argument("--method", choices=("rdd", "ripe", "traqpoint", "ripepp"), required=True)
    parser.add_argument("--image", type=Path, required=True, help="One RGB image to extract local features from.")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda or cuda:0.")
    parser.add_argument(
        "--resize",
        type=int,
        default=1600,
        help="Resize the input so its long side is this many pixels; use 0 to keep its original size.",
    )
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10, help="Untimed CUDA warm-up iterations.")
    parser.add_argument("--runs", type=int, default=50, help="Timed repetitions on the same image.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path.  The report is always also printed to the terminal.",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> torch.device:
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image does not exist: {args.image}")
    if args.resize < 0:
        raise ValueError("--resize must be non-negative.")
    if args.max_keypoints <= 0 or args.warmup < 0 or args.runs <= 0:
        raise ValueError("--max-keypoints and --runs must be positive; --warmup cannot be negative.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but PyTorch cannot see a CUDA device.")
    return device


def _load_image(path: Path, resize: int, device: torch.device) -> torch.Tensor:
    """Read and resize an image before timing; output is [1, 3, H, W] float32."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        if resize:
            scale = resize / max(width, height)
            if scale != 1.0:
                new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
        # Avoid a torchvision dependency in the timer itself.
        import numpy as np

        array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor.to(device, non_blocking=device.type == "cuda")


@contextmanager
def _official_repo(repo: Path):
    """Temporarily make an official repository win Python module resolution."""
    if not repo.is_dir():
        raise FileNotFoundError(f"Official repository is missing: {repo}")
    previous_cwd = Path.cwd()
    previous_path = list(sys.path)
    try:
        os.chdir(repo)
        sys.path.insert(0, str(repo))
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_path


def _rdd_extractor(device: torch.device, max_keypoints: int) -> Tuple[Callable[[torch.Tensor], Any], str]:
    repo = THIRD_PARTY / "rdd_official"
    checkpoint = WEIGHTS / "rdd" / "rdd.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RDD checkpoint is missing: {checkpoint}")
    with _official_repo(repo):
        # RDD's official package calls its top-level module ``src``.
        from src.RDD import build  # type: ignore

        model = build(weights=str(checkpoint)).to(device)
        model.top_k = max_keypoints
        # RDD.eval() does not return self, so do not chain this call.
        model.eval()

    def extract(image: torch.Tensor):
        return model.extract(image)

    return extract, "rdd_official/rdd.pth"


def _ripe_extractor(device: torch.device, max_keypoints: int) -> Tuple[Callable[[torch.Tensor], Any], str]:
    repo = THIRD_PARTY / "ripe_official"
    checkpoint = WEIGHTS / "ripe" / "ripe_weights.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RIPE checkpoint is missing: {checkpoint}")
    with _official_repo(repo):
        from ripe import vgg_hyper  # type: ignore

        model = vgg_hyper(checkpoint).to(device)
        model.eval()

    def extract(image: torch.Tensor):
        return model.detectAndCompute(image, threshold=0.5, top_k=max_keypoints)

    return extract, "ripe_official/ripe_weights.pth"


def _traqpoint_extractor(device: torch.device, max_keypoints: int) -> Tuple[Callable[[torch.Tensor], Any], str]:
    repo = THIRD_PARTY / "traqpoint_official"
    checkpoint = WEIGHTS / "traqpoint" / "traqpoint_best.pth"
    dino_weight = repo / "third_party" / "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"TraqPoint checkpoint is missing: {checkpoint}")
    if not dino_weight.is_file():
        raise FileNotFoundError(
            "TraqPoint additionally requires Meta's official DINOv3 ConvNeXt-Base weight.\n"
            f"Expected location: {dino_weight}\n"
            "Obtain it after accepting the DINOv3 license, then copy it to this exact path. "
            "The timer deliberately does not download an unofficial mirror."
        )
    with _official_repo(repo):
        from traqpoint.traqpoint import build  # type: ignore
        from traqpoint.utils import read_config  # type: ignore

        config = read_config("./configs/default.yaml")
        config["weights"] = str(checkpoint)
        config["device"] = str(device)
        config["top_k"] = max_keypoints
        model = build(config=config)
        model.eval()

    def extract(image: torch.Tensor):
        return model.extract(image)

    return extract, "traqpoint_official/traqpoint_best.pth + DINOv3 ConvNeXt-Base"


def _ripepp_extractor(device: torch.device, max_keypoints: int) -> Tuple[Callable[[torch.Tensor], Any], str]:
    if sys.version_info < (3, 10):
        raise RuntimeError(
            "RIPE++ official code requires Python >= 3.10, but this interpreter is "
            f"{sys.version.split()[0]}. Use a separate Python 3.10+ environment for --method ripepp."
        )
    repo = THIRD_PARTY / "ripepp_official"
    checkpoint = WEIGHTS / "ripepp" / "ripe++.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RIPE++ checkpoint is missing: {checkpoint}")
    with _official_repo(repo):
        from ripepp import load_model_from_checkpoint  # type: ignore

        model = load_model_from_checkpoint(checkpoint, device=str(device)).to(device)
        model.eval()

    def extract(image: torch.Tensor):
        return model.detectAndCompute(image, threshold=0.5, top_k=max_keypoints)

    return extract, "ripepp_official/ripe++.ckpt"


def _get_extractor(method: str, device: torch.device, max_keypoints: int):
    factories = {
        "rdd": _rdd_extractor,
        "ripe": _ripe_extractor,
        "traqpoint": _traqpoint_extractor,
        "ripepp": _ripepp_extractor,
    }
    return factories[method](device, max_keypoints)


def _keypoint_count(method: str, output: Any) -> int:
    if method in {"rdd", "traqpoint"}:
        return int(output[0]["keypoints"].shape[0])
    if method == "ripe":
        return int(output[0].shape[0])
    # RIPE++ returns [B, N, 2].
    return int(output[0].shape[1])


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(extract: Callable[[torch.Tensor], Any], image: torch.Tensor, device: torch.device, warmup: int, runs: int):
    with torch.inference_mode():
        for _ in range(warmup):
            extract(image)
        _synchronize(device)

        samples_ms = []
        output = None
        for _ in range(runs):
            _synchronize(device)
            started = time.perf_counter()
            output = extract(image)
            _synchronize(device)
            samples_ms.append((time.perf_counter() - started) * 1000.0)
    return output, samples_ms


def main() -> None:
    args = _parse_args()
    device = _validate_args(args)
    image = _load_image(args.image, args.resize, device)
    extract, weight_name = _get_extractor(args.method, device, args.max_keypoints)
    output, samples_ms = _measure(extract, image, device, args.warmup, args.runs)

    values = torch.tensor(samples_ms, dtype=torch.float64)
    report: Dict[str, Any] = {
        "method": args.method,
        "weights": weight_name,
        "device": str(device),
        "torch": torch.__version__,
        "image": str(args.image.resolve()),
        "input_shape_bchw": list(image.shape),
        "max_keypoints_requested": args.max_keypoints,
        "keypoints_returned": _keypoint_count(args.method, output),
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "latency_ms": {
            "mean": round(float(values.mean()), 3),
            "median": round(float(values.median()), 3),
            "p90": round(float(torch.quantile(values, 0.90)), 3),
            "min": round(float(values.min()), 3),
            "max": round(float(values.max()), 3),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
