"""Common third-party keypoint cache and descriptor-only matching adapter."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class FixedKeypointCache:
    def __init__(self, directory, detector, top_k=4096):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.detector = detector
        self.top_k = top_k
        self.frozen = False
        self.records = {}

    @classmethod
    def open_frozen(cls, directory, top_k=4096):
        obj = cls.__new__(cls)
        obj.directory = Path(directory)
        obj.detector = None
        obj.top_k = top_k
        obj.frozen = True
        obj.records = json.loads((obj.directory/'index.json').read_text(encoding='utf-8'))
        return obj

    @torch.inference_mode()
    def get(self, image, processed, resize):
        # Content + preprocessing protocol: reused images are detected only once.
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(image).tobytes())
        h.update(str((image.shape, resize, self.top_k)).encode())
        key = h.hexdigest()
        path = self.directory/f'{key}.npz'
        shape = tuple(processed.shape[-2:])
        processed_hash = hashlib.sha256(processed.detach().cpu().numpy().tobytes()).hexdigest()
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if str(data['processed_sha256']) != processed_hash:
                    raise ValueError('A/B preprocessed pixels differ')
                if tuple(data['processed_shape']) != shape:
                    raise ValueError('A/B preprocessing shapes differ')
                pts = torch.from_numpy(data['keypoints'].copy()).to(processed.device)
                scores = torch.from_numpy(data['scores'].copy()).to(processed.device)
        else:
            if self.frozen:
                raise ValueError('B requested an image absent from the frozen A keypoint cache')
            pts, scores = self.detector(processed, processed.device)
            pts, scores = pts.reshape(-1,2).float(), scores.reshape(-1).float()
            if len(pts) != len(scores):
                raise ValueError('Third-party keypoint and score counts differ')
            height, width = shape
            valid = torch.isfinite(pts).all(-1) & torch.isfinite(scores)
            valid &= (pts[:,0]>=0)&(pts[:,0]<width)&(pts[:,1]>=0)&(pts[:,1]<height)
            pts, scores = pts[valid], scores[valid]
            order = torch.argsort(scores, descending=True, stable=True)[:self.top_k]
            pts, scores = pts[order], scores[order]
            np.savez_compressed(path, keypoints=pts.cpu().numpy(), scores=scores.cpu().numpy(),
                                processed_shape=np.asarray(shape), original_shape=np.asarray(image.shape),
                                processed_sha256=np.asarray(processed_hash))
            content = pts.cpu().numpy().tobytes()+scores.cpu().numpy().tobytes()
            self.records[key] = dict(num_keypoints=len(pts), processed_shape=list(shape),
                                     coordinates_scores_sha256=hashlib.sha256(content).hexdigest())
        return key, pts, scores

    def freeze(self):
        self.frozen = True
        (self.directory/'index.json').write_text(json.dumps(self.records, indent=2), encoding='utf-8')


class FixedKeypointMatcher:
    def __init__(self, model, cache, preprocessor=None, matcher=None):
        if preprocessor is None:
            from src.PosA_helper import PosAHelper
            preprocessor = PosAHelper(model)
        if matcher is None:
            from src.matchers.dual_softmax_matcher import DualSoftmaxMatcher
            matcher = DualSoftmaxMatcher(inv_temperature=20, thr=.01)
        self.model, self.cache = model, cache
        self.preprocessor, self.matcher = preprocessor, matcher
        self.used_keys = set()
        self.pair_keypoint_counts = []

    @torch.inference_mode()
    def describe(self, image, resize):
        image_tensor, scale = self.preprocessor.parse_input(image, resize=resize)
        image_tensor, rh, rw = self.model.preprocess_tensor(image_tensor)
        key, pts, scores = self.cache.get(image, image_tensor, resize)
        self.used_keys.add(key)
        if len(pts):
            # Never call model.forward/extract: the model's own detector is excluded.
            feature, _ = self.model.descriptor(image_tensor)
            feature = F.normalize(feature, dim=1)
            descriptor = self.model.interpolator(feature, pts[None],
                                                H=image_tensor.shape[-2], W=image_tensor.shape[-1])[0]
            descriptor = F.normalize(descriptor, dim=-1)
            if not torch.isfinite(descriptor).all() or (descriptor.norm(dim=-1)==0).any():
                raise ValueError('Nonfinite or zero descriptors; do not filter A/B candidates separately')
        else:
            descriptor = image_tensor.new_empty((0,0))
        # Match in original-image pixel coordinates, as in RDD_helper.match_3rd_party.
        points = pts * pts.new_tensor([rw,rh]) / scale
        return dict(keypoints=points, scores=scores, descriptors=descriptor)

    @torch.inference_mode()
    def match(self, image0, image1, thr=.01, resize=1600):
        a, b = self.describe(image0,resize), self.describe(image1,resize)
        self.pair_keypoint_counts.append((len(a['keypoints']),len(b['keypoints'])))
        if not len(a['keypoints']) or not len(b['keypoints']):
            return np.empty((0,2)),np.empty((0,2)),np.empty(0)
        p0,p1,confidence = self.matcher(a,b,thr)
        return p0.cpu().numpy(),p1.cpu().numpy(),confidence.cpu().numpy()
