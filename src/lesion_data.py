"""Stage 2: IDRiD lesion segmentation dataset validation, image-level split, and patch extraction."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

from src.config import IMAGENET_MEAN, IMAGENET_STD, RANDOM_SEED, SUPPORTED_IMAGE_EXTS

LESION_NAMES: Tuple[str, str] = ("Haemorrhages", "Hard Exudates")


@dataclass(frozen=True)
class SegmentationSample:
    """Single IDRiD image paired with optional Haemorrhages and Hard Exudates mask paths."""

    image_id: str
    split_origin: str  # "official_train" or "official_test"
    image_path: Path
    haemorrhage_mask_path: Optional[Path]
    hard_exudate_mask_path: Optional[Path]


def _find_subdir(parent: Path, keywords: Sequence[str]) -> Optional[Path]:
    """Find first direct child subdirectory matching any keyword substring."""
    if not parent.exists():
        return None
    for cand in sorted(parent.iterdir()):
        if cand.is_dir():
            lower = cand.name.lower()
            if any(k.lower() in lower for k in keywords):
                return cand
    return None


def _index_images(folder: Path) -> Dict[str, Path]:
    return {
        p.stem: p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    }


def _match_mask_for_id(mask_lookup: Dict[str, Path], image_id: str, suffixes: Sequence[str]) -> Optional[Path]:
    if image_id in mask_lookup:
        return mask_lookup[image_id]
    for sfx in suffixes:
        key = f"{image_id}{sfx}"
        if key in mask_lookup:
            return mask_lookup[key]
    for stem, path in mask_lookup.items():
        if stem.startswith(f"{image_id}_") or stem.startswith(f"{image_id}-"):
            return path
    return None


def discover_idrid_root(search_root: Optional[Path] = None) -> Path:
    """Locate the IDRiD A. Segmentation root folder under /kaggle/input or search_root."""
    candidates: List[Path] = []
    if search_root is not None:
        candidates.append(search_root)
    else:
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists():
            candidates.extend(sorted(p for p in kaggle_input.iterdir() if p.is_dir()))
        local_idrid = Path("data/idrid")
        if local_idrid.exists():
            candidates.append(local_idrid)

    for root in candidates:
        for dirpath, dirnames, _ in os.walk(root):
            cand = Path(dirpath)
            orig = _find_subdir(cand, ("original images",))
            gt = _find_subdir(cand, ("segmentation groundtruths", "groundtruths"))
            if orig is not None and gt is not None:
                return cand
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if not any(
                    skip in d.lower()
                    for skip in (
                        "original images",
                        "groundtruth",
                        "disease grading",
                        "localization",
                    )
                )
            ]

    raise FileNotFoundError(
        "IDRiD segmentation dataset not found. Attach the IDRiD segmentation dataset "
        "containing Original Images and All Segmentation Groundtruths before running."
    )


def load_idrid_records(idrid_root: Path) -> Tuple[List[SegmentationSample], List[SegmentationSample]]:
    """Validate IDRiD images and masks; stop with FileNotFoundError if any required folder is missing."""
    orig_dir = _find_subdir(idrid_root, ("original images",))
    gt_dir = _find_subdir(idrid_root, ("segmentation groundtruths", "groundtruths"))
    if orig_dir is None or gt_dir is None:
        raise FileNotFoundError(
            f"Missing Original Images or Groundtruths directory inside '{idrid_root}'."
        )

    orig_train = _find_subdir(orig_dir, ("training",))
    orig_test = _find_subdir(orig_dir, ("testing",))
    gt_train = _find_subdir(gt_dir, ("training",))
    gt_test = _find_subdir(gt_dir, ("testing",))

    for name, path in (
        ("Original Training Set", orig_train),
        ("Original Testing Set", orig_test),
        ("Groundtruth Training Set", gt_train),
        ("Groundtruth Testing Set", gt_test),
    ):
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing required IDRiD directory: {name} under '{idrid_root}'.")

    assert orig_train and orig_test and gt_train and gt_test

    he_train_dir = _find_subdir(gt_train, ("haemorrhage", "hemorrhage"))
    ex_train_dir = _find_subdir(gt_train, ("hard exudate",))
    he_test_dir = _find_subdir(gt_test, ("haemorrhage", "hemorrhage"))
    ex_test_dir = _find_subdir(gt_test, ("hard exudate",))

    for name, path in (
        ("Training Haemorrhages masks", he_train_dir),
        ("Training Hard Exudates masks", ex_train_dir),
        ("Testing Haemorrhages masks", he_test_dir),
        ("Testing Hard Exudates masks", ex_test_dir),
    ):
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing required IDRiD mask directory: {name}.")

    assert he_train_dir and ex_train_dir and he_test_dir and ex_test_dir

    def build_split(
        img_dir: Path, he_dir: Path, ex_dir: Path, split_origin: str
    ) -> List[SegmentationSample]:
        img_map = _index_images(img_dir)
        he_map = _index_images(he_dir)
        ex_map = _index_images(ex_dir)

        if not img_map:
            raise FileNotFoundError(f"No images found in '{img_dir}'.")
        if not he_map:
            raise FileNotFoundError(f"No Haemorrhage mask files found in '{he_dir}'.")
        if not ex_map:
            raise FileNotFoundError(f"No Hard Exudate mask files found in '{ex_dir}'.")

        samples: List[SegmentationSample] = []
        for img_id, img_path in img_map.items():
            he_path = _match_mask_for_id(he_map, img_id, ("_HE", "_he"))
            ex_path = _match_mask_for_id(ex_map, img_id, ("_EX", "_ex"))
            # Stop if an image has neither target lesion mask file (indicates broken matching/dataset).
            if he_path is None and ex_path is None:
                raise FileNotFoundError(
                    f"No Haemorrhages or Hard Exudates mask found for image '{img_id}' in '{split_origin}'."
                )
            with Image.open(img_path) as im:
                w, h = im.size
            for mpath in (he_path, ex_path):
                if mpath is not None:
                    with Image.open(mpath) as mk:
                        if mk.size != (w, h):
                            raise ValueError(
                                f"Mask '{mpath.name}' size {mk.size} does not match image '{img_path.name}' {(w, h)}."
                            )

            samples.append(
                SegmentationSample(
                    image_id=img_id,
                    split_origin=split_origin,
                    image_path=img_path,
                    haemorrhage_mask_path=he_path,
                    hard_exudate_mask_path=ex_path,
                )
            )
        return samples

    train_records = build_split(orig_train, he_train_dir, ex_train_dir, "official_train")
    test_records = build_split(orig_test, he_test_dir, ex_test_dir, "official_test")
    return train_records, test_records


def split_train_val_by_image(
    train_records: Sequence[SegmentationSample],
    val_fraction: float = 0.20,
    seed: int = RANDOM_SEED,
) -> Tuple[List[SegmentationSample], List[SegmentationSample]]:
    """Split official training images into train and validation strictly at image level."""
    if len(train_records) < 4:
        raise ValueError("Need at least 4 training images to create an image-level train/val split.")
    strat_labels = [
        int(r.haemorrhage_mask_path is not None) * 2 + int(r.hard_exudate_mask_path is not None)
        for r in train_records
    ]
    # Fall back to unstratified split if any stratum has < 2 samples.
    unique, counts = np.unique(strat_labels, return_counts=True)
    use_strat = len(unique) > 1 and int(counts.min()) >= 2
    tr_idx, va_idx = train_test_split(
        np.arange(len(train_records)),
        test_size=val_fraction,
        random_state=seed,
        stratify=strat_labels if use_strat else None,
    )
    tr_list = [train_records[int(i)] for i in tr_idx]
    va_list = [train_records[int(i)] for i in va_idx]
    assert {r.image_id for r in tr_list}.isdisjoint({r.image_id for r in va_list})
    return tr_list, va_list


def load_cropped_resized_sample(
    sample: SegmentationSample,
    max_long_edge: int = 1536,
    border_tol: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load image + 2-channel binary mask, crop outer black borders jointly, and resize cleanly."""
    with Image.open(sample.image_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]

    def _read_mask(p: Optional[Path]) -> np.ndarray:
        if p is None:
            return np.zeros((h, w), dtype=np.uint8)
        with Image.open(p) as mk:
            m_arr = np.asarray(mk.convert("L"), dtype=np.uint8)
        return (m_arr > 0).astype(np.uint8)

    he_mask = _read_mask(sample.haemorrhage_mask_path)
    ex_mask = _read_mask(sample.hard_exudate_mask_path)

    fg = np.max(arr, axis=2) > border_tol
    if np.any(fg):
        rows = np.any(fg, axis=1)
        cols = np.any(fg, axis=0)
        y0, y1 = int(np.argmax(rows)), int(len(rows) - 1 - np.argmax(rows[::-1]))
        x0, x1 = int(np.argmax(cols)), int(len(cols) - 1 - np.argmax(cols[::-1]))
        if (y1 - y0 + 1) >= h * 0.2 and (x1 - x0 + 1) >= w * 0.2:
            arr = arr[y0 : y1 + 1, x0 : x1 + 1]
            he_mask = he_mask[y0 : y1 + 1, x0 : x1 + 1]
            ex_mask = ex_mask[y0 : y1 + 1, x0 : x1 + 1]

    ch, cw = arr.shape[:2]
    long_edge = max(ch, cw)
    if max_long_edge > 0 and long_edge > max_long_edge:
        scale = max_long_edge / float(long_edge)
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        arr = np.asarray(
            Image.fromarray(arr).resize((new_w, new_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        he_mask = np.asarray(
            Image.fromarray(he_mask * 255).resize((new_w, new_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        he_mask = (he_mask > 0).astype(np.uint8)
        ex_mask = np.asarray(
            Image.fromarray(ex_mask * 255).resize((new_w, new_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        ex_mask = (ex_mask > 0).astype(np.uint8)

    masks = np.stack([he_mask, ex_mask], axis=0).astype(np.float32)  # (2, H, W)
    return arr, masks


class IDRiDPatchDataset(Dataset):
    """High-resolution patch dataset with lesion-focused sampling for IDRiD training."""

    def __init__(
        self,
        samples: Sequence[SegmentationSample],
        patch_size: int = 512,
        patches_per_image: int = 12,
        max_long_edge: int = 1536,
        lesion_sample_prob: float = 0.75,
        augment: bool = True,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.lesion_sample_prob = lesion_sample_prob
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.cached_items: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for s in samples:
            img_arr, mask_arr = load_cropped_resized_sample(s, max_long_edge=max_long_edge)
            pos_coords = np.argwhere(np.max(mask_arr, axis=0) > 0)
            self.cached_items.append((img_arr, mask_arr, pos_coords))

    def __len__(self) -> int:
        return len(self.cached_items) * self.patches_per_image

    def _pad_if_needed(
        self, img: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        pad_h = max(0, self.patch_size - h)
        pad_w = max(0, self.patch_size - w)
        if pad_h == 0 and pad_w == 0:
            return img, mask
        img_p = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
        mask_p = np.pad(mask, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
        return img_p, mask_p

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_idx = idx // self.patches_per_image
        img, mask, pos_coords = self.cached_items[img_idx]
        img, mask = self._pad_if_needed(img, mask)
        h, w = img.shape[:2]
        ps = self.patch_size

        if len(pos_coords) > 0 and float(self.rng.random()) < self.lesion_sample_prob:
            cy, cx = pos_coords[int(self.rng.integers(0, len(pos_coords)))]
            jitter_y = int(self.rng.integers(-ps // 4, ps // 4 + 1))
            jitter_x = int(self.rng.integers(-ps // 4, ps // 4 + 1))
            y0 = int(np.clip(cy - ps // 2 + jitter_y, 0, h - ps))
            x0 = int(np.clip(cx - ps // 2 + jitter_x, 0, w - ps))
        else:
            y0 = int(self.rng.integers(0, max(1, h - ps + 1)))
            x0 = int(self.rng.integers(0, max(1, w - ps + 1)))

        patch_img = img[y0 : y0 + ps, x0 : x0 + ps].copy()
        patch_mask = mask[:, y0 : y0 + ps, x0 : x0 + ps].copy()

        if self.augment:
            if float(self.rng.random()) < 0.5:
                patch_img = np.ascontiguousarray(patch_img[:, ::-1, :])
                patch_mask = np.ascontiguousarray(patch_mask[:, :, ::-1])
            if float(self.rng.random()) < 0.5:
                patch_img = np.ascontiguousarray(patch_img[::-1, :, :])
                patch_mask = np.ascontiguousarray(patch_mask[:, ::-1, :])
            k_rot = int(self.rng.integers(0, 4))
            if k_rot > 0:
                patch_img = np.ascontiguousarray(np.rot90(patch_img, k_rot, axes=(0, 1)))
                patch_mask = np.ascontiguousarray(np.rot90(patch_mask, k_rot, axes=(1, 2)))
            brightness = float(self.rng.uniform(0.90, 1.10))
            contrast = float(self.rng.uniform(0.90, 1.10))
            patch_f = patch_img.astype(np.float32) * contrast + (brightness - 1.0) * 20.0
            patch_img = np.clip(patch_f, 0, 255).astype(np.uint8)

        arr_f = patch_img.astype(np.float32) / 255.0
        mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
        std = np.asarray(IMAGENET_STD, dtype=np.float32)
        chw = np.transpose((arr_f - mean) / std, (2, 0, 1))
        return torch.from_numpy(chw), torch.from_numpy(patch_mask)
