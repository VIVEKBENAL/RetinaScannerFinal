"""Stage 2: Resized image caching, mild augmentations, dataset, and class-imbalance helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.preprocess import load_rgb_image, preprocess_fundus_pil


def _cache_single_image(args: Tuple[str, str, Path, int]) -> str:
    """Crop black borders, resize once, and cache as lossless PNG if missing."""
    id_code, src_path, cache_dir, size = args
    dest = cache_dir / f"{id_code}.png"
    if not dest.exists():
        rgb = load_rgb_image(Path(src_path))
        processed = preprocess_fundus_pil(rgb, size=size)
        processed.save(dest, format="PNG")
    return str(dest)


def prepare_resized_cache(
    splits_df: pd.DataFrame,
    cache_dir: Path,
    size: int = IMAGE_SIZE,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Preprocess and resize all dataset images once into ``cache_dir``.

    Returns a copy of ``splits_df`` with a ``cached_path`` column.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (str(row.id_code), str(row.image_path), cache_dir, size)
        for row in splits_df.itertuples(index=False)
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        cached_paths = list(pool.map(_cache_single_image, tasks))

    out = splits_df.copy()
    out["cached_path"] = cached_paths
    return out


def build_transforms(
    is_train: bool,
    image_size: int = IMAGE_SIZE,
) -> transforms.Compose:
    """Build deterministic evaluation transforms or mild lesion-preserving train augmentations."""
    ops: list = []
    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15, fill=0),
                transforms.ColorJitter(
                    brightness=0.12,
                    contrast=0.12,
                    saturation=0.08,
                    hue=0.02,
                ),
            ]
        )
    ops.extend(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class FundusDataset(Dataset):
    """PyTorch Dataset reading cached (or raw) fundus images and binary refer labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[Callable] = None,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform or build_transforms(is_train=False, image_size=image_size)
        self.image_size = image_size
        self.use_cache = "cached_path" in self.df.columns

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        if self.use_cache:
            path = Path(row["cached_path"])
            with Image.open(path) as img:
                rgb = img.convert("RGB")
        else:
            rgb = preprocess_fundus_pil(
                load_rgb_image(Path(row["image_path"])),
                size=self.image_size,
            )

        tensor = self.transform(rgb)
        label = torch.tensor(float(row["refer"]), dtype=torch.float32)
        return tensor, label


def compute_pos_weight(labels: Sequence[int]) -> float:
    """Compute BCEWithLogitsLoss pos_weight = num_negative / num_positive."""
    arr = np.asarray(labels, dtype=np.int64)
    pos = int(np.sum(arr == 1))
    neg = int(np.sum(arr == 0))
    if pos == 0:
        return 1.0
    return float(neg / pos)


def build_weighted_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    """Create an inverse-frequency WeightedRandomSampler for imbalanced batches."""
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=2)
    class_weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    sample_weights = torch.as_tensor(class_weights[arr], dtype=torch.double)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(arr),
        replacement=True,
    )
