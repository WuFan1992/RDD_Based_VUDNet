from __future__ import annotations

import glob
import random
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import ConcatDataset, DataLoader

from src.dataset.megadepth import MegaDepthDataset


def _seed_worker(worker_id: int, base_seed: int) -> None:
    seed = (base_seed + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CombinedDataModule(pl.LightningDataModule):
    """Lightning DataModule for MegaDepth training and validation."""

    def __init__(
        self,
        megadepth_root_path: Path,
        val_indices_root: Path,
        batch_size: int,
        num_workers: int,
        training_res: int,
        train_detector: bool,
        seed: int,
        no_crop: bool = False,
        val_res: int = 1600,
    ) -> None:
        super().__init__()
        self.megadepth_root = Path(megadepth_root_path)
        self.val_indices_root = Path(val_indices_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.training_res = training_res
        self.train_detector = train_detector
        self.seed = seed
        self.no_crop = no_crop
        self._needs_resample = True
        self.val_res = val_res
        self.train_dataset: Optional[ConcatDataset] = None
        self.val_dataset: Optional[ConcatDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage not in (None, "fit", "validate"):
            return
        if stage in (None, "fit"):
            self._ensure_train_dataset()
        if self.val_dataset is None:
            self.val_dataset = self._build_val_dataset()

    def _set_dataset_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)

    def _ensure_train_dataset(self) -> None:
        if self.train_dataset is None or self._needs_resample:
            self._set_dataset_seed()
            self.train_dataset = self._build_train_dataset()
            self._needs_resample = False

    def increment_seed_and_resample(self) -> None:
        self.seed += 1
        self.train_dataset = None
        self._needs_resample = True

    # Training / validation datasets -------------------------------------------------
    def _build_train_dataset(self) -> ConcatDataset:
        #indices_root = self.megadepth_root / 'train_data' /'megadepth_indices' / 'scene_info_0.1_0.7'   # when train with only one scene
        #indices_root = self.megadepth_root / 'scene_info_thirtyscene'   # when train with thirty scenes
        indices_root = self.megadepth_root / 'scene_info_0.1_0.7'
        #############################################
        #npz_paths = self._load_train_npz_paths(indices_root)
        #############################################
        # 这里只使用 0022 scene 的数据集
        npz_paths = list(indices_root.glob("*.npz"))
        print("npz_paths: ", npz_paths)

        if self.train_detector:
            min_overlap, max_overlap = 0.1, 0.8
            num_per_scene = 100
        else:
            min_overlap, max_overlap = 0.01, 0.7
            num_per_scene = 200

        def build_split(mode: str) -> ConcatDataset:
            root = str(self.megadepth_root) + '/MegaDepth_v1'  # # when train with only one scene
            #root = str(self.megadepth_root) + '/thirtysceneData' # when train with thirty scene
            datasets = [
                MegaDepthDataset(
                    root=root,
                    npz_path=path,
                    min_overlap_score=min_overlap,
                    max_overlap_score=max_overlap,
                    image_size=self.training_res,
                    num_per_scene=num_per_scene,
                    gray=False,
                    crop_or_scale=mode,
                )
                for path in npz_paths
            ]
            return ConcatDataset(datasets)
        datasets = [build_split(mode) for mode in self._train_modes()]
        return ConcatDataset(datasets)

    def _train_modes(self) -> tuple[str, ...]:
        return ("scale",) if self.no_crop else ("crop", "scale")

    def _load_train_npz_paths(self, indices_root: Path) -> list[str]:
        train_list_path = self.megadepth_root / 'megadepth_indices' / 'trainvaltest_list' / 'train_list.txt'
        if not train_list_path.exists():
            raise FileNotFoundError(f"MegaDepth train list not found: {train_list_path}")
        
        npz_paths: list[str] = []
        missing_entries: list[str] = []
        seen_paths: set[str] = set()

        for raw_entry in train_list_path.read_text().splitlines():
            entry = raw_entry.strip()
            if not entry or entry.startswith('#'):
                continue

            normalized_entry = entry if entry.endswith('.npz') else f'{entry}.npz'
            listed_path = Path(normalized_entry)
            if not listed_path.is_absolute():
                listed_path = indices_root / listed_path

            npz_path = str(listed_path)
            if not listed_path.exists():
                missing_entries.append(entry)
                continue
            if npz_path not in seen_paths:
                seen_paths.add(npz_path)
                npz_paths.append(npz_path)

        if missing_entries:
            missing_preview = ', '.join(missing_entries[:10])
            raise FileNotFoundError(
                f"MegaDepth train list contains missing indices under {indices_root}: {missing_preview}"
            )
        if not npz_paths:
            raise FileNotFoundError(f"No MegaDepth training indices found from {train_list_path}")
        
        return npz_paths

    def _build_val_dataset(self) -> Optional[ConcatDataset]:
        val_root = self.val_indices_root
        if not val_root.is_absolute():
            val_root = self.megadepth_root / val_root

        npz_paths = sorted(glob.glob(str(val_root / '*.npz')))
        if not npz_paths:
            raise FileNotFoundError(f"No MegaDepth validation indices found under {val_root}")

        root = str(self.megadepth_root) + '/MegaDepth_v1'
        datasets = [
            MegaDepthDataset(
                root = root,
                npz_path=path,
                min_overlap_score=0.0,
                max_overlap_score=1.0,
                image_size=self.val_res,
                num_per_scene=-1,
                gray=False,
                train=False,
            )
            for path in npz_paths
        ]
        return ConcatDataset(datasets)

    # DataLoaders --------------------------------------------------------------------
    def train_dataloader(self) -> DataLoader:
        self._ensure_train_dataset()
        assert self.train_dataset is not None, "setup() must be called before requesting dataloaders."
        worker_init_fn = partial(_seed_worker, base_seed=self.seed)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            worker_init_fn=worker_init_fn,
        )

    def val_dataloader(self) -> Optional[DataLoader]:
        if self.val_dataset is None:
            return []
        worker_init_fn = partial(_seed_worker, base_seed=self.seed)
        loader = DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            generator=torch.Generator().manual_seed(self.seed),
            num_workers=min(self.num_workers, 4),
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )
        return loader
