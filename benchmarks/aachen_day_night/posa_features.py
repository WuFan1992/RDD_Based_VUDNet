"""Export PosA local features in the HLoc HDF5 format.

This module is intentionally separate from ``sfm/extract_posa.py`` so Aachen
evaluation can load the architecture saved in an arbitrary PosA checkpoint
without changing the existing SfM workflow.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import h5py
import numpy as np
import torch
from tqdm import tqdm


def _require_hloc():
    try:
        from hloc import logger
        from hloc.extract_features import ImageDataset
        from hloc.utils.io import list_h5_names
    except ImportError as exc:
        raise ImportError(
            "Aachen evaluation requires Hierarchical-Localization (hloc). "
            "Install the project requirements in the evaluation environment."
        ) from exc
    return logger, ImageDataset, list_h5_names


def _build_model(weights: Path, config: Optional[Path], max_keypoints: int, device: torch.device):
    from src.PosA import build

    model = build(config=config, weights=weights)
    model.to(device)
    # PosA.eval() configures SoftDetect but does not return self.
    model.eval()
    model.top_k = max_keypoints
    model.set_softdetect(top_k=max_keypoints, scores_th=model.detection_threshold)
    return model


@torch.inference_mode()
def main(
    image_dir: Union[str, Path],
    feature_path: Union[str, Path],
    weights: Union[str, Path],
    config: Optional[Union[str, Path]] = None,
    max_keypoints: int = 4096,
    resize_max: int = 1600,
    resize_force: bool = True,
    device: str = "cuda",
    num_workers: int = 4,
    image_list: Optional[Union[str, Path, Sequence[str]]] = None,
    overwrite: bool = False,
    as_half: bool = True,
) -> Path:
    """Extract PosA points/descriptors and write an HLoc-compatible HDF5 file.

    Keypoints are restored to original-image coordinates. Descriptors may be
    stored as float16 to control the considerable disk usage of Aachen.
    """
    logger, ImageDataset, list_h5_names = _require_hloc()
    image_dir, feature_path, weights = Path(image_dir), Path(feature_path), Path(weights)
    config = None if config is None else Path(config)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image root does not exist: {image_dir}")
    if not weights.is_file():
        raise FileNotFoundError(f"PosA checkpoint does not exist: {weights}")
    if config is not None and not config.is_file():
        raise FileNotFoundError(f"PosA config does not exist: {config}")
    if max_keypoints < 1:
        raise ValueError("max_keypoints must be positive.")
    if resize_max == 0:
        raise ValueError("resize_max must be positive or negative (original image size), not zero.")

    preprocessing = {
        "grayscale": False,
        "resize_max": resize_max if resize_max > 0 else None,
        "resize_force": bool(resize_force and resize_max > 0),
    }
    dataset = ImageDataset(image_dir, preprocessing, image_list)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    skip_names = set(list_h5_names(feature_path) if feature_path.exists() and not overwrite else ())
    dataset.names = [name for name in dataset.names if name not in skip_names]
    if not dataset.names:
        logger.info("PosA feature extraction: all requested images already exist in %s.", feature_path)
        return feature_path

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device={device!r} requests CUDA but CUDA is unavailable.")
    model = _build_model(weights, config, max_keypoints, torch_device)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch_device.type == "cuda",
    )

    logger.info("Exporting %d PosA feature sets to %s", len(dataset), feature_path)
    for index, data in enumerate(tqdm(loader, desc="PosA features")):
        name = dataset.names[index]
        image = data["image"].to(torch_device, non_blocking=True)
        prediction = model.extract(image)[0]

        keypoints = prediction["keypoints"].detach().cpu().numpy().astype(np.float32)
        scores = prediction["scores"].detach().cpu().numpy().astype(np.float32)
        descriptors = prediction["descriptors"].detach().cpu().numpy().T.astype(np.float32)
        original_size = data["original_size"][0].numpy().astype(np.int32)
        resized_size = np.array(data["image"].shape[-2:][::-1], dtype=np.float32)
        scales = original_size.astype(np.float32) / resized_size
        keypoints = (keypoints + 0.5) * scales[None] - 0.5

        with h5py.File(str(feature_path), "a", libver="latest") as file:
            if name in file:
                del file[name]
            group = file.create_group(name)
            group.create_dataset("keypoints", data=keypoints)
            group.create_dataset("keypoint_scores", data=scores)
            group.create_dataset("descriptors", data=descriptors.astype(np.float16 if as_half else np.float32))
            group.create_dataset("image_size", data=original_size)
            group["keypoints"].attrs["uncertainty"] = float(scales.mean())

    del model
    gc.collect()
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info("Finished PosA feature export: %s", feature_path)
    return feature_path
