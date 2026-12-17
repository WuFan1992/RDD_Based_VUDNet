import os
import copy
import h5py
import torch
import pickle
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from torchvision import transforms
from torch.utils.data import Dataset

import cv2
from .utils import scale_intrinsics, warp_depth, warp_points2d



def fix_path_from_d2net(path):
    if not path:
        return None

    path = path.replace('Undistorted_SfM/', '')
    path = path.replace('images', 'dense0/imgs')
    path = path.replace('phoenix/S6/zl548/MegaDepth_v1/', '')

    return path

class MegaDepthDataset(Dataset):
    def __init__(
            self,
            root,
            npz_path,
            num_per_scene=100,
            image_size=256,
            min_overlap_score=0.1,
            max_overlap_score=0.9,
            gray=False,
            crop_or_scale='scale',  # crop, scale, crop_scale
            train=True,
    ):
        self.data_path = Path(root)
        self.num_per_scene = num_per_scene
        self.train = train
        self.image_size = image_size
        self.gray = gray
        self.crop_or_scale = crop_or_scale
        self.npz_path = Path(npz_path)

        self.scene_info = dict(np.load(npz_path, allow_pickle=True))
        self.pair_infos = self.scene_info['pair_infos'].copy()
        del self.scene_info['pair_infos']

        # 兼容 D2 Net 的路径格式
        for idx in range(len(self.scene_info['image_paths'])):
            self.scene_info['image_paths'][idx] = fix_path_from_d2net(self.scene_info['image_paths'][idx])

        for idx in range(len(self.scene_info['depth_paths'])):
            self.scene_info['depth_paths'][idx] = fix_path_from_d2net(self.scene_info['depth_paths'][idx])

        # A MegaDepth index can reference assets that are absent from a partial
        # dataset copy. Filter such pairs once here instead of letting a worker
        # fail later in __getitem__. The cache ensures each image/depth pair is
        # checked at most once even when it appears in many pair_infos entries.
        self._asset_status_cache = {}
        self.missing_asset_pair_count = 0
        self.missing_image_file_count = 0
        self.missing_depth_file_count = 0
        self.empty_image_file_count = 0
        self.empty_depth_file_count = 0
        self.missing_asset_examples = []

        overlap_pairs = [
            pair_info for pair_info in self.pair_infos
            if pair_info[1] > min_overlap_score and pair_info[1] < max_overlap_score
        ]
        self.pair_infos = self._filter_pairs_with_existing_assets(overlap_pairs)

        if num_per_scene > 0 and len(self.pair_infos) > num_per_scene:
            indices = np.random.choice(len(self.pair_infos), num_per_scene, replace=False)
            self.pair_infos = [self.pair_infos[idx] for idx in indices]
        self.transforms = transforms.Compose([transforms.ToPILImage(),
                                                  transforms.ToTensor()])

    def _resolve_asset_path(self, relative_path):
        """Resolve an index entry exactly as recover_pair will resolve it."""
        if relative_path is None:
            return None
        try:
            path = Path(str(relative_path))
        except (TypeError, ValueError):
            return None
        return path if path.is_absolute() else self.data_path / path

    def _view_assets_exist(self, view_idx):
        """Return whether the image and depth asset for one view are usable.

        ``Path.is_file()`` alone is insufficient for MegaDepth copies: an
        interrupted transfer can leave a zero-byte JPEG/HDF5 file behind.  Such
        a file exists, but PIL/h5py will fail later in a DataLoader worker and
        terminate the entire DDP job.  Treat zero-byte files as unavailable
        while filtering pair_infos, before workers start reading samples.
        """
        view_idx = int(view_idx)
        cached = self._asset_status_cache.get(view_idx)
        if cached is not None:
            return cached

        image_path = self._resolve_asset_path(self.scene_info['image_paths'][view_idx])
        depth_path = self._resolve_asset_path(self.scene_info['depth_paths'][view_idx])
        image_exists, image_empty = self._is_nonempty_file(image_path)
        depth_exists, depth_empty = self._is_nonempty_file(depth_path)

        if not image_exists:
            if image_empty:
                self.empty_image_file_count += 1
            else:
                self.missing_image_file_count += 1
        if not depth_exists:
            if depth_empty:
                self.empty_depth_file_count += 1
            else:
                self.missing_depth_file_count += 1
        if not image_exists or not depth_exists:
            if len(self.missing_asset_examples) < 3:
                self.missing_asset_examples.append({
                    'image': str(image_path) if image_path is not None else '<invalid image path>',
                    'depth': str(depth_path) if depth_path is not None else '<invalid depth path>',
                    'reason': (
                        'empty image file' if image_empty else
                        'empty depth file' if depth_empty else
                        'missing image or depth file'
                    ),
                })

        exists = bool(image_exists and depth_exists)
        self._asset_status_cache[view_idx] = exists
        return exists

    @staticmethod
    def _is_nonempty_file(path):
        """Return (usable, empty) without propagating filesystem errors."""
        if path is None:
            return False, False
        try:
            if not path.is_file():
                return False, False
            size = path.stat().st_size
            return size > 0, size == 0
        except OSError:
            # A broken symlink, permission issue, or transient I/O failure is
            # unsafe to send to a DataLoader worker.  Skip it like a missing file.
            return False, False

    def _filter_pairs_with_existing_assets(self, pair_infos):
        valid_pairs = []
        for pair_info in pair_infos:
            (idx0, idx1), _, _ = pair_info
            if self._view_assets_exist(idx0) and self._view_assets_exist(idx1):
                valid_pairs.append(pair_info)
            else:
                self.missing_asset_pair_count += 1
        return valid_pairs

    def __len__(self):
        return len(self.pair_infos)

    def recover_pair(self, idx):
        (idx0, idx1), overlap_score, central_matches = self.pair_infos[idx % len(self)]
        
        img_name0 = self.scene_info['image_paths'][idx0]
        img_name1 = self.scene_info['image_paths'][idx1]

        """
        depth0_rel = '/'.join([
            self.scene_info['depth_paths'][idx0]
            .replace('phoenix/S6/zl548/MegaDepth_v1', 'depth_undistorted')
            .split('/')[i] for i in [0, 1, -1]
        ])
        depth1_rel = '/'.join([
            self.scene_info['depth_paths'][idx1]
            .replace('phoenix/S6/zl548/MegaDepth_v1', 'depth_undistorted')
            .split('/')[i] for i in [0, 1, -1]
        ])
        """
        
        depth0_rel = self.scene_info['depth_paths'][idx0]
        depth1_rel = self.scene_info['depth_paths'][idx1]
        
        
        depth_path0 = self.data_path / depth0_rel
        with h5py.File(depth_path0, 'r') as hdf5_file:
            depth0 = np.array(hdf5_file['/depth'])
        assert np.min(depth0) >= 0
        image_path0 = self.data_path / img_name0
        image0 = Image.open(image_path0)
        if image0.mode != 'RGB':
            image0 = image0.convert('RGB')
        image0 = np.array(image0)
        assert image0.shape[0] == depth0.shape[0] and image0.shape[1] == depth0.shape[1]
        intrinsics0 = self.scene_info['intrinsics'][idx0].copy()
        pose0 = self.scene_info['poses'][idx0]

        depth_path1 = self.data_path / depth1_rel
        with h5py.File(depth_path1, 'r') as hdf5_file:
            depth1 = np.array(hdf5_file['/depth'])
        assert np.min(depth1) >= 0
        image_path1 = self.data_path / img_name1
        image1 = Image.open(image_path1)
        if image1.mode != 'RGB':
            image1 = image1.convert('RGB')
        image1 = np.array(image1)
        assert image1.shape[0] == depth1.shape[0] and image1.shape[1] == depth1.shape[1]
        intrinsics1 = self.scene_info['intrinsics'][idx1].copy()
        pose1 = self.scene_info['poses'][idx1]

        pose01 = pose1 @ np.linalg.inv(pose0)
        pose10 = np.linalg.inv(pose01)

        if self.train:
            if "crop" in self.crop_or_scale:
                # ================================================= compute central_match
                DOWNSAMPLE = 10
                # resize to speed up
                depth0s = cv2.resize(depth0, (depth0.shape[1] // DOWNSAMPLE, depth0.shape[0] // DOWNSAMPLE))
                depth1s = cv2.resize(depth1, (depth1.shape[1] // DOWNSAMPLE, depth1.shape[0] // DOWNSAMPLE))
                intrinsic0s = scale_intrinsics(intrinsics0, (DOWNSAMPLE, DOWNSAMPLE))
                intrinsic1s = scale_intrinsics(intrinsics1, (DOWNSAMPLE, DOWNSAMPLE))

                # warp
                depth01s = warp_depth(depth0s, intrinsic0s, intrinsic1s, pose01, depth1s.shape)
                depth10s = warp_depth(depth1s, intrinsic1s, intrinsic0s, pose10, depth0s.shape)

                depth01s[depth01s < 0] = 0
                depth10s[depth10s < 0] = 0

                valid01s = np.logical_and(depth01s > 0, depth1s > 0)
                valid10s = np.logical_and(depth10s > 0, depth0s > 0)

                pos0 = np.array(valid10s.nonzero())
                try:
                    idx0_random = np.random.choice(np.arange(pos0.shape[1]), 1)
                    uv0s = pos0[:, idx0_random][[1, 0]].reshape(1, 2)
                    d0s = np.array(depth0s[uv0s[0, 1], uv0s[0, 0]]).reshape(1, 1)

                    uv01s, _ = warp_points2d(uv0s, d0s, intrinsic0s, intrinsic1s, pose01)

                    uv0 = uv0s[0] * DOWNSAMPLE
                    uv1 = uv01s[0] * DOWNSAMPLE
                except ValueError:
                    uv0 = [depth0.shape[1] / 2, depth0.shape[0] / 2]
                    uv1 = [depth1.shape[1] / 2, depth1.shape[0] / 2]

                central_match = [uv0[1], uv0[0], uv1[1], uv1[0]]
                # ================================================= compute central_match

            if self.crop_or_scale == 'crop':
                # =============== padding
                h0, w0, _ = image0.shape
                h1, w1, _ = image1.shape
                if h0 < self.image_size:
                    padding = np.zeros((self.image_size - h0, w0, 3))
                    image0 = np.concatenate([image0, padding], axis=0).astype(np.uint8)
                    depth0 = np.concatenate([depth0, padding[:, :, 0]], axis=0).astype(np.float32)
                    h0, w0, _ = image0.shape
                if w0 < self.image_size:
                    padding = np.zeros((h0, self.image_size - w0, 3))
                    image0 = np.concatenate([image0, padding], axis=1).astype(np.uint8)
                    depth0 = np.concatenate([depth0, padding[:, :, 0]], axis=1).astype(np.float32)
                if h1 < self.image_size:
                    padding = np.zeros((self.image_size - h1, w1, 3))
                    image1 = np.concatenate([image1, padding], axis=0).astype(np.uint8)
                    depth1 = np.concatenate([depth1, padding[:, :, 0]], axis=0).astype(np.float32)
                    h1, w1, _ = image1.shape
                if w1 < self.image_size:
                    padding = np.zeros((h1, self.image_size - w1, 3))
                    image1 = np.concatenate([image1, padding], axis=1).astype(np.uint8)
                    depth1 = np.concatenate([depth1, padding[:, :, 0]], axis=1).astype(np.float32)
                # =============== padding
                image0, bbox0, image1, bbox1 = self.crop(image0, image1, central_match)

                depth0 = depth0[bbox0[0]: bbox0[0] + self.image_size, bbox0[1]: bbox0[1] + self.image_size]
                depth1 = depth1[bbox1[0]: bbox1[0] + self.image_size, bbox1[1]: bbox1[1] + self.image_size]

            elif self.crop_or_scale == 'scale':
                image0, depth0, intrinsics0 = self.scale(image0, depth0, intrinsics0)
                image1, depth1, intrinsics1 = self.scale(image1, depth1, intrinsics1)
                bbox0 = bbox1 = np.array([0., 0.])
            elif self.crop_or_scale == 'crop_scale':
                bbox0 = bbox1 = np.array([0., 0.])
                image0, depth0, intrinsics0 = self.crop_scale(image0, depth0, intrinsics0, central_match[:2])
                image1, depth1, intrinsics1 = self.crop_scale(image1, depth1, intrinsics1, central_match[2:])
            else:
                raise RuntimeError(f"Unkown type {self.crop_or_scale}")
        else:
            image0, depth0, intrinsics0 = self.scale_keep_aspect(image0, depth0, intrinsics0)
            image1, depth1, intrinsics1 = self.scale_keep_aspect(image1, depth1, intrinsics1)
            bbox0 = bbox1 = np.array([0., 0.])
        return (image0, depth0, intrinsics0, pose01, bbox0,
                image1, depth1, intrinsics1, pose10, bbox1)

    def scale(self, image, depth, intrinsic):
        img_size_org = image.shape
        image = cv2.resize(image, (self.image_size, self.image_size))
        depth = cv2.resize(depth, (self.image_size, self.image_size))
        intrinsic = scale_intrinsics(intrinsic, (img_size_org[1] / self.image_size, img_size_org[0] / self.image_size))
        return image, depth, intrinsic

    def scale_keep_aspect(self, image, depth, intrinsic):
        h_org, w_org, _ = image.shape
        target = self.image_size
        scale_factor = target / max(h_org, w_org)
        new_w = max(1, int(round(w_org * scale_factor)))
        new_h = max(1, int(round(h_org * scale_factor)))

        resized_image = cv2.resize(image, (new_w, new_h))
        resized_depth = cv2.resize(depth, (new_w, new_h))

        intrinsic = scale_intrinsics(intrinsic, (w_org / new_w, h_org / new_h))

        return resized_image, resized_depth, intrinsic

    def crop_scale(self, image, depth, intrinsic, centeral):
        h_org, w_org, three = image.shape
        image_size = min(h_org, w_org)
        if h_org > w_org:
            if centeral[1] - image_size // 2 < 0:
                h_start = 0
            elif centeral[1] + image_size // 2 > h_org:
                h_start = h_org - image_size
            else:
                h_start = int(centeral[1]) - image_size // 2
            w_start = 0
        else:
            if centeral[0] - image_size // 2 < 0:
                w_start = 0
            elif centeral[0] + image_size // 2 > w_org:
                w_start = w_org - image_size
            else:
                w_start = int(centeral[0]) - image_size // 2
            h_start = 0

        croped_image = image[h_start: h_start + image_size, w_start: w_start + image_size]
        croped_depth = depth[h_start: h_start + image_size, w_start: w_start + image_size]
        intrinsic[0, 2] = intrinsic[0, 2] - w_start
        intrinsic[1, 2] = intrinsic[1, 2] - h_start

        image = cv2.resize(croped_image, (self.image_size, self.image_size))
        depth = cv2.resize(croped_depth, (self.image_size, self.image_size))
        intrinsic = scale_intrinsics(intrinsic, (image_size / self.image_size, image_size / self.image_size))

        return image, depth, intrinsic

    def crop(self, image0, image1, central_match):
        bbox0_i = max(int(central_match[0]) - self.image_size // 2, 0)
        if bbox0_i + self.image_size >= image0.shape[0]:
            bbox0_i = image0.shape[0] - self.image_size
        bbox0_j = max(int(central_match[1]) - self.image_size // 2, 0)
        if bbox0_j + self.image_size >= image0.shape[1]:
            bbox0_j = image0.shape[1] - self.image_size

        bbox1_i = max(int(central_match[2]) - self.image_size // 2, 0)
        if bbox1_i + self.image_size >= image1.shape[0]:
            bbox1_i = image1.shape[0] - self.image_size
        bbox1_j = max(int(central_match[3]) - self.image_size // 2, 0)
        if bbox1_j + self.image_size >= image1.shape[1]:
            bbox1_j = image1.shape[1] - self.image_size

        return (image0[bbox0_i: bbox0_i + self.image_size, bbox0_j: bbox0_j + self.image_size],
                np.array([bbox0_i, bbox0_j]),
                image1[bbox1_i: bbox1_i + self.image_size, bbox1_j: bbox1_j + self.image_size],
                np.array([bbox1_i, bbox1_j])
                )

    def __getitem__(self, idx):
        (image0, depth0, intrinsics0, pose01, bbox0,
         image1, depth1, intrinsics1, pose10, bbox1) \
            = self.recover_pair(idx)

        if self.gray:
            gray0 = cv2.cvtColor(image0, cv2.COLOR_RGB2GRAY)
            gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
            gray0 = transforms.ToTensor()(gray0)
            gray1 = transforms.ToTensor()(gray1)
        if self.transforms is not None:
            image0, image1 = self.transforms(image0), self.transforms(image1)  # [C,H,W]
        ret = {'image0': image0,
               'image1': image1,
               'angle': 0,
               'overlap': self.pair_infos[idx][1],
               'dataset_name': 'MegaDepth',
               'pair_names': (self.scene_info['image_paths'][self.pair_infos[idx][0][0]],
                              self.scene_info['image_paths'][self.pair_infos[idx][0][1]]),
               'warp01_params': {'mode': 'se3',
                                 'width': self.image_size if self.train else image0.shape[2],
                                 'height': self.image_size if self.train else image0.shape[1],
                                 'pose01': torch.from_numpy(pose01.astype(np.float32)),
                                 'bbox0': torch.from_numpy(bbox0.astype(np.float32)),
                                 'bbox1': torch.from_numpy(bbox1.astype(np.float32)),
                                 'depth0': torch.from_numpy(depth0.astype(np.float32)),
                                 'depth1': torch.from_numpy(depth1.astype(np.float32)),
                                 'intrinsics0': torch.from_numpy(intrinsics0.astype(np.float32)),
                                 'intrinsics1': torch.from_numpy(intrinsics1.astype(np.float32))},
               'warp10_params': {'mode': 'se3',
                                 'width': self.image_size if self.train else image1.shape[2],
                                 'height': self.image_size if self.train else image1.shape[1],
                                 'pose01': torch.from_numpy(pose10.astype(np.float32)),
                                 'bbox0': torch.from_numpy(bbox1.astype(np.float32)),
                                 'bbox1': torch.from_numpy(bbox0.astype(np.float32)),
                                 'depth0': torch.from_numpy(depth1.astype(np.float32)),
                                 'depth1': torch.from_numpy(depth0.astype(np.float32)),
                                 'intrinsics0': torch.from_numpy(intrinsics1.astype(np.float32)),
                                 'intrinsics1': torch.from_numpy(intrinsics0.astype(np.float32))},
               }
        if self.gray:
            ret['gray0'] = gray0
            ret['gray1'] = gray1
        return ret


if __name__ == '__main__':
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt


    def visualize(image0, image1, depth0, depth1):
        # visualize image and depth
        plt.figure(figsize=(9, 9))
        plt.subplot(2, 2, 1)
        plt.imshow(image0, cmap='gray')
        plt.subplot(2, 2, 2)
        plt.imshow(depth0)
        plt.subplot(2, 2, 3)
        plt.imshow(image1, cmap='gray')
        plt.subplot(2, 2, 4)
        plt.imshow(depth1)
        plt.show()


    dataset = MegaDepthDataset(  # root='../data/megadepth',
        root='../data/imw2020val',
        train=False,
        using_cache=True,
        pairs_per_scene=100,
        image_size=256,
        colorjit=True,
        gray=False,
        crop_or_scale='scale',
    )
    dataset.build_dataset()

    batch_size = 2

    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)

    for idx, batch in enumerate(tqdm(loader)):
        image0, image1 = batch['image0'], batch['image1']  # [B,3,H,W]
        depth0, depth1 = batch['warp01_params']['depth0'], batch['warp01_params']['depth1']  # [B,H,W]
        intrinsics0, intrinsics1 = batch['warp01_params']['intrinsics0'], batch['warp01_params'][
            'intrinsics1']  # [B,3,3]

        batch_size, channels, h, w = image0.shape

        for b_idx in range(batch_size):
            visualize(image0[b_idx].permute(1, 2, 0), image1[b_idx].permute(1, 2, 0), depth0[b_idx], depth1[b_idx])
