"""Adapters returning pixel keypoints and descriptors in the input frame."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import kornia
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
THIRD = ROOT / "third_party"
METHODS = ("disk", "xfeat", "superpoint", "aliked", "rdd", "ripe", "ripepp", "traqpoint", "dedodev2", "upal", "posa", "ours")


def require(path, label):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty {label}: {path}")
    return path


@contextmanager
def repo(path):
    path = Path(path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Model source directory is missing: {path}")
    old_dir, old_path = Path.cwd(), list(sys.path)
    try:
        os.chdir(path)
        sys.path.insert(0, str(path))
        yield
    finally:
        os.chdir(old_dir)
        sys.path[:] = old_path


def defaults(method):
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    paths = {
        "disk": hub / "depth-save.pth",
        "xfeat": THIRD / "accelerated_features/accelerated_features/weights/xfeat.pt",
        "superpoint": hub / "superpoint_v1.pth",
        "aliked": hub / "aliked-n16.pth",
        "rdd": THIRD / "weights/rdd/rdd.pth",
        "ripe": THIRD / "weights/ripe/ripe_weights.pth",
        "ripepp": THIRD / "weights/ripepp/ripe++.ckpt",
        "traqpoint": THIRD / "weights/traqpoint/traqpoint_best.pth",
        "dedodev2": THIRD / "weights/dedode/dedode_detector_L_v2.pth",
        "upal": THIRD / "upal_official/weights/upal.tar",
        "posa": ROOT / "checkpoints/rdd-epoch=00-auc@10=0.589.ckpt",
        "ours": ROOT / "checkpoints/rdd-epoch=00-auc@10=0.589.ckpt",
    }
    return paths[method]


def local_model(method, weights, config_path, device, topk):
    with repo(THIRD / "rdd_official" if method == "rdd" else ROOT):
        if method == "rdd":
            from src.RDD import _resolve_build_config, build
        else:
            from src.PosA import _resolve_build_config, build
        config = config_path
        if config is None and method in {"ours", "posa"}:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            config = state.get("hyper_parameters", {}).get("model_config")
            del state
        config = _resolve_build_config(config=config)
        config = dict(config)
        config["descriptor"] = dict(config["descriptor"])
        config["descriptor"]["pretrain_backbone"] = False
        model = build(config=config, weights=str(weights)).to(device)
        model.top_k = topk
        model.eval()
    return lambda x: (model.extract(x)[0])


def build_extractor(method, weight, second_weight, config_path, device, topk):
    if method in {"rdd", "ours", "posa"}:
        return local_model(method, weight, config_path, device, topk)
    if method == "disk":
        from kornia.feature import DISK
        model = DISK().to(device)
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["extractor"], strict=True)
        model.eval()
        def detect(x):
            f = model(x, n=topk, window_size=5, score_threshold=0.0, pad_if_not_divisible=True)[0]
            return {"keypoints": f.keypoints, "descriptors": f.descriptors}
        return detect
    if method == "xfeat":
        with repo(THIRD / "accelerated_features/accelerated_features"):
            from modules.xfeat import XFeat
            model = XFeat(weights=str(weight), top_k=topk, detection_threshold=0.05)
            model.dev = device
            model.net.to(device).eval()
            model.eval()
        return lambda x: model.detectAndCompute(x, top_k=topk)[0]
    if method in {"superpoint", "aliked"}:
        from third_party.LightGlue.lightglue import ALIKED, SuperPoint
        state = torch.load(weight, map_location="cpu", weights_only=True)
        with patch("torch.hub.load_state_dict_from_url", return_value=state):
            if method == "superpoint":
                model = SuperPoint(max_num_keypoints=topk, nms_radius=4, detection_threshold=0.0005)
            else:
                model = ALIKED(model_name="aliked-n16", max_num_keypoints=topk,
                               detection_threshold=0.2, nms_radius=2)
        model = model.to(device).eval()
        def detect(x):
            output = model({"image": x})
            return {"keypoints": output["keypoints"][0], "descriptors": output["descriptors"][0]}
        return detect
    if method == "ripe":
        with repo(THIRD / "ripe_official"):
            from ripe import vgg_hyper
            model = vgg_hyper(weight).to(device).eval()
        def detect(x):
            try:
                k, d, _ = model.detectAndCompute(x, threshold=0.5, top_k=topk)
            except RuntimeError as exc:
                if "No keypoints detected" not in str(exc):
                    raise
                return {"keypoints": x.new_empty((0, 2)), "descriptors": x.new_empty((0, 256))}
            return {"keypoints": k, "descriptors": d}
        return detect
    if method == "ripepp":
        if sys.version_info < (3, 10):
            raise RuntimeError("RIPE++ needs Python >=3.10 and hydra-core, omegaconf, lightning and matplotlib.")
        with repo(THIRD / "ripepp_official"):
            from hydra.utils import instantiate
            from omegaconf import OmegaConf
            from ripepp.models.ripepp import RIPEPP
            from ripepp.utils.checkpoint import load_checkpoint
            checkpoint = load_checkpoint(weight, map_location="cpu")
            if checkpoint["config"] is None:
                raise ValueError("RIPE++ checkpoint is missing its configuration.")
            config = OmegaConf.create(checkpoint["config"])
            if "pretrained" in config.backbones:
                config.backbones.pretrained = False
            nonlinearity = instantiate(config.network.non_linearity_dect) if "network" in config and "non_linearity_dect" in config.network else None
            model = RIPEPP(net=instantiate(config.backbones), keypoint_sampler=instantiate(config.keypoint_sampler),
                           window_size=config.get("window_size", 8), non_linearity_dect=nonlinearity,
                           descriptor_dim=config.get("descriptor_dim", 256))
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model = model.to(device).eval()
        def detect(x):
            k, d, _ = model.detectAndCompute(x, threshold=0.5, top_k=topk)
            return {"keypoints": k[0], "descriptors": d[0]}
        return detect
    if method == "traqpoint":
        if sys.version_info < (3, 10):
            raise RuntimeError("TraqPoint's bundled DINOv3 needs Python >=3.10.")
        source = THIRD / "traqpoint_official"
        require(source / "third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth", "TraqPoint DINOv3 weights")
        with repo(source):
            from traqpoint.traqpoint import build
            from traqpoint.utils import read_config
            config = read_config("./configs/default.yaml")
            config.update(weights=str(weight), device=str(device), top_k=topk)
            model = build(config=config)
            model.eval()
        return lambda x: model.extract(x)[0]
    if method == "dedodev2":
        source = THIRD / "dedode_official"
        second_weight = require(second_weight, "DeDoDe-B descriptor checkpoint")
        with repo(source):
            from DeDoDe import dedode_detector_L, dedode_descriptor_B
            from DeDoDe.detectors import dedode_detector as detector_module
            from DeDoDe.utils import to_pixel_coords
            detector = dedode_detector_L(device=device, weights=torch.load(weight, map_location="cpu", weights_only=True)).eval()
            descriptor = dedode_descriptor_B(device=device, weights=torch.load(second_weight, map_location="cpu", weights_only=True)).eval()
            sample_keypoints = detector_module.sample_keypoints
        def detect(x):
            mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            batch = {"image": (x - mean) / std}
            # Upstream binds a default device at import time; explicitly use
            # this image's device for CPU or non-default CUDA device support.
            with patch.object(detector_module, "sample_keypoints", partial(sample_keypoints, device=x.device)):
                normalized = detector.detect(batch, num_keypoints=min(topk, x.shape[-2] * x.shape[-1]))["keypoints"]
            descriptions = descriptor.describe_keypoints(batch, normalized)["descriptions"]
            return {"keypoints": to_pixel_coords(normalized, x.shape[-2], x.shape[-1])[0], "descriptors": descriptions[0]}
        return detect
    if method == "upal":
        if sys.version_info < (3, 10):
            raise RuntimeError("UPAL requires Python >=3.10 and huggingface_hub>=0.30.")
        with repo(THIRD / "upal_official"):
            from upal import load_model
            model = load_model(weight, device=device, max_num_keypoints=topk)
        return lambda x: model.extract(x, lines=False)
    raise ValueError(f"Unknown method: {method}")


class PairMatcher:
    """Use the original benchmark resize, then match descriptors from each model."""
    def __init__(self, method, extractor, device, resize, matcher, threshold, inv_temperature, mnn_threshold):
        self.method, self.extractor, self.device, self.resize = method, extractor, device, resize
        self.matcher, self.threshold, self.inv_temperature, self.mnn_threshold = matcher, threshold, inv_temperature, mnn_threshold

    def prepare(self, image):
        height, width = image.shape[:2]
        ratio = width / height
        size = (self.resize, int(self.resize * ratio)) if height > width else (int(self.resize / ratio), self.resize)
        size = tuple(int(v // 32 * 32) for v in size)
        if min(size) < 32:
            raise ValueError(f"Resized image is too small: original {(width, height)}, target {size}")
        # mega_1500 -> RDD_helper.parse_input uses cv2's BGR ordering. Keep it
        # for the RDD family; official external models consume RGB.
        rgb_or_bgr = image if self.method in {"rdd", "ours", "posa"} else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(np.ascontiguousarray(rgb_or_bgr)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = kornia.geometry.transform.resize(x, size, side="long", antialias=True, align_corners=None, interpolation="bilinear")
        scale = torch.tensor([x.shape[-1] / width, x.shape[-2] / height], device=self.device)
        return x.to(self.device), scale

    @torch.inference_mode()
    def match(self, image0, image1, thr=0.01, resize=1600):
        x0, scale0 = self.prepare(image0)
        x1, scale1 = self.prepare(image1)
        f0 = self.extractor(x0)
        f1 = self.extractor(x1)
        p0, p1 = f0["keypoints"], f1["keypoints"]
        d0, d1 = f0["descriptors"], f1["descriptors"]
        if d0.ndim != 2 or d1.ndim != 2 or p0.ndim != 2 or p1.ndim != 2:
            raise ValueError(f"Invalid model output shapes: {p0.shape}, {d0.shape}, {p1.shape}, {d1.shape}")
        if len(p0) != len(d0) or len(p1) != len(d1) or d0.shape[1] != d1.shape[1]:
            raise ValueError("Keypoint and descriptor counts or dimensions do not match.")
        if not len(p0) or not len(p1):
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32), np.empty((0,), np.float32)
        if not all(torch.isfinite(value).all().item() for value in (p0, p1, d0, d1)):
            raise ValueError("Extractor returned non-finite keypoints or descriptors; refusing to score this pair.")
        # Equivalent to RDD for its L2-normalized descriptors. Normalizing all
        # other models also makes the common matching policy well defined.
        if self.method in {"rdd", "ours", "posa"}:
            d0, d1 = d0.float(), d1.float()
        else:
            d0 = F.normalize(d0.float(), dim=-1)
            d1 = F.normalize(d1.float(), dim=-1)
        sim = d0 @ d1.T
        if self.matcher == "dual-softmax":
            logits = sim * self.inv_temperature
            scores = logits.softmax(dim=0) * logits.softmax(dim=1)
            mask = (scores == scores.max(dim=1, keepdim=True).values) & (scores == scores.max(dim=0, keepdim=True).values) & (scores >= self.threshold)
            inds = mask.nonzero(as_tuple=False)
        else:
            scores = sim
            best1 = sim.argmax(dim=1)
            best0 = sim.argmax(dim=0)
            rows = torch.arange(len(d0), device=sim.device)
            keep = (best0[best1] == rows) & (sim[rows, best1] >= self.mnn_threshold)
            inds = torch.stack((rows[keep], best1[keep]), dim=1)
        return ((p0[inds[:, 0]] / scale0).cpu().numpy(), (p1[inds[:, 1]] / scale1).cpu().numpy(),
                scores[inds[:, 0], inds[:, 1]].cpu().numpy())
