"""Match exported PosA HLoc features with the native Dual-Softmax rule."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple, Union

import h5py
import numpy as np
import torch
from tqdm import tqdm


def _require_hloc():
    try:
        from hloc import logger
        from hloc.utils.parsers import names_to_pair
    except ImportError as exc:
        raise ImportError(
            "Aachen evaluation requires Hierarchical-Localization (hloc). "
            "Install the project requirements in the evaluation environment."
        ) from exc
    return logger, names_to_pair


def read_pairs(path: Union[str, Path]) -> List[Tuple[str, str]]:
    """Read HLoc pair text while preserving its first-seen direction/order."""
    pairs: List[Tuple[str, str]] = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            values = line.strip().split()
            if not values:
                continue
            if len(values) != 2:
                raise ValueError(f"{path}:{line_number} must contain exactly two image names.")
            name0, name1 = values
            unordered_key = tuple(sorted((name0, name1)))
            if name0 == name1 or unordered_key in seen:
                continue
            seen.add(unordered_key)
            pairs.append((name0, name1))
    return pairs


@torch.inference_mode()
def _dual_softmax_matches(
    descriptors0: np.ndarray,
    descriptors1: np.ndarray,
    threshold: float,
    inverse_temperature: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return HLoc matches0/scores0 using the project's Dual-Softmax rule."""
    # PosA HLoc features are stored [D, N]; HLoc's standard match format wants
    # a [N0] vector holding image-1 index or -1 for each image-0 keypoint.
    descriptors0 = torch.from_numpy(np.asarray(descriptors0, dtype=np.float32).T).to(device)
    descriptors1 = torch.from_numpy(np.asarray(descriptors1, dtype=np.float32).T).to(device)
    count0 = descriptors0.shape[0]
    matches0 = torch.full((count0,), -1, dtype=torch.int16, device=device)
    scores0 = torch.zeros((count0,), dtype=torch.float32, device=device)
    if count0 == 0 or descriptors1.shape[0] == 0:
        return matches0.cpu().numpy(), scores0.cpu().numpy()

    descriptors0 = torch.nn.functional.normalize(descriptors0, p=2, dim=-1)
    descriptors1 = torch.nn.functional.normalize(descriptors1, p=2, dim=-1)
    similarity = descriptors0 @ descriptors1.transpose(0, 1)
    probability = (similarity * inverse_temperature).softmax(dim=0) * (
        similarity * inverse_temperature
    ).softmax(dim=1)
    row_best = probability.max(dim=1, keepdim=True).values
    column_best = probability.max(dim=0, keepdim=True).values
    mutual = (probability == row_best) & (probability == column_best) & (probability >= threshold)
    indices0, indices1 = torch.where(mutual)
    matches0[indices0] = indices1.to(torch.int16)
    scores0[indices0] = probability[indices0, indices1]
    return matches0.cpu().numpy(), scores0.cpu().numpy()


@torch.inference_mode()
def main(
    pairs_path: Union[str, Path],
    features_path: Union[str, Path],
    matches_path: Union[str, Path],
    threshold: float = 0.01,
    inverse_temperature: float = 20.0,
    device: str = "cuda",
    overwrite: bool = False,
) -> Path:
    """Match all pair-list entries and write an HLoc-compatible matches HDF5."""
    logger, names_to_pair = _require_hloc()
    pairs_path, features_path, matches_path = map(Path, (pairs_path, features_path, matches_path))
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Pair list does not exist: {pairs_path}")
    if not features_path.is_file():
        raise FileNotFoundError(f"Feature file does not exist: {features_path}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1].")
    if inverse_temperature <= 0:
        raise ValueError("inverse_temperature must be positive.")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device={device!r} requests CUDA but CUDA is unavailable.")

    pairs = read_pairs(pairs_path)
    matches_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Matching %d image pairs with PosA native Dual-Softmax.", len(pairs))
    with h5py.File(str(features_path), "r") as feature_file, h5py.File(str(matches_path), "a", libver="latest") as match_file:
        for name0, name1 in tqdm(pairs, desc=f"PosA matches: {pairs_path.stem}"):
            pair_name = names_to_pair(name0, name1)
            reverse_name = names_to_pair(name1, name0)
            if not overwrite and (pair_name in match_file or reverse_name in match_file):
                continue
            if name0 not in feature_file or name1 not in feature_file:
                raise KeyError(f"Missing PosA features for pair: {name0}, {name1}")
            descriptors0 = feature_file[name0]["descriptors"].__array__()
            descriptors1 = feature_file[name1]["descriptors"].__array__()
            matches0, scores0 = _dual_softmax_matches(
                descriptors0, descriptors1, threshold, inverse_temperature, torch_device
            )
            if pair_name in match_file:
                del match_file[pair_name]
            group = match_file.create_group(pair_name)
            group.create_dataset("matches0", data=matches0)
            group.create_dataset("matching_scores0", data=scores0.astype(np.float16))
    logger.info("Finished writing matches: %s", matches_path)
    return matches_path
