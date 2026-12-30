"""Score all indexed MegaDepth-View pairs for qualitative figure selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from benchmarks.descriptor_match_visualization.common import load_bgr_image, sanitize_matches
from benchmarks.descriptor_match_visualization_megadepthview.visualize import DEFAULT_ROOT, resolve_root
from benchmarks.mega1500forall.extractors import PairMatcher, build_extractor, require
from benchmarks.utils import compute_relative_pose, compute_symmetrical_epipolar_errors


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FeatureCache:
    """Keep exact float32 features on CPU with a bounded least-recently-used cache."""
    def __init__(self, extractor, device, max_bytes):
        self.extractor = extractor
        self.device = device
        self.max_bytes = max_bytes
        self.items = OrderedDict()
        self.size = 0
        self.keys = []
        self.hits = 0
        self.misses = 0

    def set_pair(self, key0, key1):
        self.keys = [key0, key1]

    def __call__(self, tensor):
        key = self.keys.pop(0)
        if key in self.items:
            self.hits += 1
            features, nbytes = self.items.pop(key)
            self.items[key] = (features, nbytes)
            return {name: value.to(self.device) for name, value in features.items()}
        self.misses += 1
        features = self.extractor(tensor)
        selected = {name: features[name] for name in ("keypoints", "descriptors")}
        stored = {name: value.detach().to("cpu") for name, value in selected.items()}
        nbytes = sum(value.numel() * value.element_size() for value in stored.values())
        if nbytes <= self.max_bytes:
            while self.items and self.size + nbytes > self.max_bytes:
                _, (_, old_size) = self.items.popitem(last=False)
                self.size -= old_size
            self.items[key] = (stored, nbytes)
            self.size += nbytes
        return selected


def score_pair(index, entry, root, matcher, cache, epi_threshold):
    names = tuple(str(value) for value in entry["pair_names"])
    key = "intrinsic" if "intrinsic" in entry else "intrisinic" if "intrisinic" in entry else None
    if key is None:
        raise ValueError("Missing intrinsic/intrisinic")
    K0, K1 = [np.asarray(value, dtype=np.float64) for value in entry[key]]
    T0, T1 = [np.asarray(value, dtype=np.float64) for value in entry["pose"]]
    if any(K.shape != (3, 3) or not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-12 for K in (K0, K1)):
        raise ValueError("Invalid intrinsics")
    if any(T.shape != (4, 4) or not np.isfinite(T).all() for T in (T0, T1)):
        raise ValueError("Invalid camera pose")
    rotation, translation = compute_relative_pose(T0[:3, :3], T0[:3, 3], T1[:3, :3], T1[:3, 3])
    if np.linalg.norm(translation) < 1e-10:
        raise ValueError("Ground-truth baseline is too small for epipolar evaluation")
    relative = np.concatenate((rotation, translation[:, None]), axis=1)
    image0, image1 = [load_bgr_image(root / "images" / name) for name in names]
    cache.set_pair(*names)
    points0, points1, scores = matcher.match(image0, image1)
    points0, points1, scores = sanitize_matches(points0, points1, scores)
    if len(points0):
        errors = compute_symmetrical_epipolar_errors(relative, points0, points1, K0, K1, device="cpu").cpu().numpy()
        if not np.isfinite(errors).all():
            raise ValueError("Non-finite epipolar errors")
        correct = int((errors < epi_threshold).sum())
    else:
        correct = 0
    total = int(len(scores))
    return {"pair_index": index, "image0": names[0], "image1": names[1], "status": "ok",
            "correct": correct, "incorrect": total - correct, "total": total,
            "precision": correct / total if total else None}


def summarize(records, limit, manifest):
    success = [record for record in records.values() if record["status"] == "ok"]
    failures = [record for record in records.values() if record["status"] != "ok"]
    ordered = sorted(success, key=lambda row: (-row["correct"], row["incorrect"], row["pair_index"]))
    grouped = {}
    for row in success:
        key = tuple(sorted((row["image0"], row["image1"])))
        grouped.setdefault(key, []).append(row["pair_index"])
    distinct = []
    seen = set()
    for row in ordered:
        key = tuple(sorted((row["image0"], row["image1"])))
        if key in seen:
            continue
        seen.add(key)
        distinct.append({**row, "indices_for_same_image_pair": sorted(grouped[key])})
    # A point is dominated if another has >= correct and <= incorrect with
    # at least one strict inequality. Equal-count points are all non-dominated.
    frontier = []
    fewest_incorrect = None
    previous = None
    previous_on_frontier = False
    for row in distinct:
        value = row["incorrect"]
        equal_pair = previous_on_frontier and previous == (row["correct"], value)
        current_on_frontier = fewest_incorrect is None or value < fewest_incorrect or equal_pair
        if current_on_frontier:
            frontier.append(row)
        fewest_incorrect = value if fewest_incorrect is None else min(fewest_incorrect, value)
        previous = (row["correct"], value)
        previous_on_frontier = current_on_frontier
    high_precision = [row for row in distinct if row["precision"] is not None and row["precision"] >= 0.95]
    return {"protocol": manifest, "expected_indices": limit, "completed_indices": len(records),
            "successful_indices": len(success), "failed_indices": len(failures),
            "distinct_successful_image_pairs": len(distinct),
            "rank_definition": "correct descending, incorrect ascending, index ascending; one entry per image pair",
            "top5": distinct[:5], "pareto_frontier": frontier,
            "top5_precision_at_least_95_percent": high_precision[:5], "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resize", type=int, default=1600)
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--matching-threshold", type=float, default=0.01)
    parser.add_argument("--inverse-temperature", type=float, default=20.0)
    parser.add_argument("--epi-threshold", type=float, default=1e-4)
    parser.add_argument("--cache-mb", type=int, default=1024)
    parser.add_argument("--max-pairs", type=int, help="Optional prefix for smoke testing only.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resize < 32 or args.max_keypoints < 1 or args.cache_mb < 0 or args.epi_threshold <= 0:
        parser.error("Invalid resize, keypoint count, cache size, or epipolar threshold.")
    if not 0 <= args.matching_threshold <= 1 or args.inverse_temperature <= 0:
        parser.error("Invalid matching threshold or inverse temperature.")
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max-pairs must be positive.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    root = resolve_root(args.data_root)
    index = require(root / "hard_indices.npz", "MegaDepth-View index")
    weights = require(args.weights, "PosA checkpoint")
    with np.load(index, allow_pickle=True) as file:
        entries = file["indices"]
    limit = min(len(entries), args.max_pairs) if args.max_pairs else len(entries)
    out = args.output_dir.expanduser().resolve()
    manifest_path = out / "run_manifest.json"
    rows_path = out / "pairs.jsonl"
    manifest = {"dataset": str(root), "index_sha256": sha256(index), "weights": str(weights),
                "weights_sha256": sha256(weights), "device": str(device), "resize": args.resize,
                "max_keypoints": args.max_keypoints, "matcher": "dual-softmax", "matching_threshold": args.matching_threshold,
                "inverse_temperature": args.inverse_temperature, "epipolar_threshold": args.epi_threshold,
                "max_pairs": args.max_pairs, "total_index_entries": len(entries),
                "correctness": "GT squared symmetric epipolar error below threshold; not exact 3D correspondence"}
    records = {}
    if args.resume:
        if not manifest_path.is_file() or not rows_path.is_file():
            raise FileNotFoundError(f"Cannot resume: run_manifest.json and pairs.jsonl are required in {out}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Resume parameters, checkpoint, index or device differ from the original run.")
        with rows_path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    row = json.loads(line)
                    records[int(row["pair_index"])] = row
    else:
        out.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    extractor = build_extractor("ours", weights, None, None, device, args.max_keypoints)
    cache = FeatureCache(extractor, device, args.cache_mb * 1024 * 1024)
    matcher = PairMatcher("ours", cache, device, args.resize, "dual-softmax", args.matching_threshold,
                          args.inverse_temperature, 0.0)
    started = time.monotonic()
    consecutive_errors = 0
    with rows_path.open("a", encoding="utf-8", buffering=1) as file:
        for i in range(limit):
            if i in records and records[i]["status"] == "ok":
                continue
            try:
                with torch.inference_mode():
                    record = score_pair(i, entries[i], root, matcher, cache, args.epi_threshold)
                consecutive_errors = 0
            except Exception as exc:
                record = {"pair_index": i, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                print(f"ERROR pair={i}: {record['error']}", flush=True)
                traceback.print_exc()
                consecutive_errors += 1
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            records[i] = record
            if (i + 1) % 10 == 0 or i + 1 == limit:
                elapsed = time.monotonic() - started
                print(f"PROGRESS {i+1}/{limit} successes={sum(r['status']=='ok' for r in records.values())} "
                      f"errors={sum(r['status']!='ok' for r in records.values())} cache_hits={cache.hits} "
                      f"elapsed_min={elapsed/60:.1f}", flush=True)
            if consecutive_errors >= 5:
                raise RuntimeError("Five consecutive failures; fix the error and rerun with --resume.")
    result = summarize(records, limit, manifest)
    (out / "ranking.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("completed_indices", "successful_indices", "failed_indices", "top5")},
                     indent=2, ensure_ascii=False), flush=True)
    if result["failed_indices"]:
        raise SystemExit("Some indices failed; results are incomplete. Fix errors and rerun with --resume.")


if __name__ == "__main__":
    main()
