"""Disk caches for exact Dual-Softmax threshold replay on fixed keypoints."""
import hashlib
import numpy as np
import torch
from benchmarks.fixed_keypoints import FixedKeypointMatcher


def image_key(image, resize, top_k):
    h=hashlib.sha256()
    h.update(np.ascontiguousarray(image).tobytes())
    h.update(str((image.shape,resize,top_k)).encode())
    return h.hexdigest()


class DescriptorCache(FixedKeypointMatcher):
    def __init__(self,model,cache,directory,**kwargs):
        super().__init__(model,cache,**kwargs)
        self.directory=directory
        self.directory.mkdir(parents=True,exist_ok=False)

    @torch.inference_mode()
    def describe(self,image,resize):
        key=image_key(image,resize,self.cache.top_k)
        path=self.directory/f'{key}.npz'
        if path.exists():
            self.used_keys.add(key)
            with np.load(path,allow_pickle=False) as data:
                return {k:torch.from_numpy(data[k].copy()).to(self.model.device)
                        for k in ['keypoints','scores','descriptors']}
        info=super().describe(image,resize)
        np.savez_compressed(path,**{k:v.cpu().numpy() for k,v in info.items()})
        return info


class ThresholdReplay:
    def __init__(self,base,directory):
        self.base=base
        self.directory=directory
        self.directory.mkdir(parents=True,exist_ok=False)
        self.pair_keypoint_counts=[]
        self.used_keys=set()

    def match(self,image0,image1,thr=.01,resize=1600):
        if not np.isfinite(thr) or not 0<=thr<=1:
            raise ValueError('threshold must be finite in [0,1]')
        keys=[image_key(im,resize,self.base.cache.top_k) for im in (image0,image1)]
        self.used_keys.update(keys)
        key=hashlib.sha256('|'.join(keys).encode()).hexdigest()
        path=self.directory/f'{key}.npz'
        if not path.exists():
            # Mutual maxima do not depend on the threshold. Preserve original order/ties.
            p0,p1,confidence=self.base.match(image0,image1,thr=0.,resize=resize)
            counts=self.base.pair_keypoint_counts[-1]
            np.savez_compressed(path,points0=p0,points1=p1,confidence=confidence,
                                num_keypoints=np.asarray(counts))
        with np.load(path,allow_pickle=False) as data:
            p0,p1,confidence=data['points0'],data['points1'],data['confidence']
            self.pair_keypoint_counts.append(tuple(data['num_keypoints'].tolist()))
        keep=confidence>=thr
        return p0[keep],p1[keep],confidence[keep]
