"""Unit tests for Stage 2 dataset caching, EfficientNet-B0 setup, and two-stage training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import IMAGE_SIZE
from src.dataset import (
    FundusDataset,
    build_transforms,
    build_weighted_sampler,
    compute_pos_weight,
    prepare_resized_cache,
)
from src.model import (
    build_efficientnet_b0,
    freeze_backbone,
    load_checkpoint,
    save_checkpoint,
    unfreeze_backbone,
)
from src.train import TrainConfig, train_two_stage


def _write_dummy_fundus(path: Path, size: tuple[int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(40, 200, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_prepare_resized_cache_resizes_and_reuses_files(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    raw_dir.mkdir()

    rows = []
    for i in range(4):
        p = raw_dir / f"img_{i}.png"
        _write_dummy_fundus(p, (300 + i * 20, 240), seed=10 + i)
        rows.append({"id_code": f"img_{i}", "image_path": str(p), "refer": i % 2})

    df = pd.DataFrame(rows)
    cached_df = prepare_resized_cache(df, cache_dir=cache_dir, size=IMAGE_SIZE, max_workers=2)
    assert "cached_path" in cached_df.columns

    first_mtimes = []
    for p_str in cached_df["cached_path"]:
        cp = Path(p_str)
        assert cp.exists()
        with Image.open(cp) as img:
            assert img.size == (IMAGE_SIZE, IMAGE_SIZE)
        first_mtimes.append(cp.stat().st_mtime_ns)

    # Re-running should reuse cached PNGs rather than overwriting them.
    prepare_resized_cache(df, cache_dir=cache_dir, size=IMAGE_SIZE, max_workers=2)
    second_mtimes = [Path(p).stat().st_mtime_ns for p in cached_df["cached_path"]]
    assert first_mtimes == second_mtimes


def test_class_imbalance_helpers_and_dataset_getitem(tmp_path: Path) -> None:
    assert compute_pos_weight([0, 0, 0, 0, 1]) == 4.0
    assert compute_pos_weight([0, 0]) == 1.0

    sampler = build_weighted_sampler([0, 0, 0, 1])
    assert len(list(sampler)) == 4

    img_path = tmp_path / "sample.png"
    _write_dummy_fundus(img_path, (224, 224), seed=7)
    df = pd.DataFrame([{"id_code": "sample", "image_path": str(img_path), "refer": 1}])
    ds = FundusDataset(df, transform=build_transforms(is_train=True))
    tensor, label = ds[0]
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert float(label.item()) == 1.0


def test_freeze_and_unfreeze_efficientnet_b0() -> None:
    model = build_efficientnet_b0(pretrained=False)
    freeze_backbone(model)
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    unfreeze_backbone(model)
    assert all(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_two_stage_training_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    raw_dir.mkdir()

    def make_split(prefix: str, count: int, offset: int) -> pd.DataFrame:
        items = []
        for i in range(count):
            p = raw_dir / f"{prefix}_{i}.png"
            _write_dummy_fundus(p, (224, 224), seed=offset + i)
            items.append({"id_code": f"{prefix}_{i}", "image_path": str(p), "refer": i % 2})
        return prepare_resized_cache(pd.DataFrame(items), cache_dir=cache_dir, max_workers=2)

    train_df = make_split("tr", 6, offset=100)
    val_df = make_split("va", 4, offset=200)

    cfg = TrainConfig(
        batch_size=2,
        head_epochs=1,
        finetune_epochs=2,
        patience=2,
        num_workers=0,
        pretrained=False,
    )
    model, history = train_two_stage(train_df, val_df, cfg=cfg, device=torch.device("cpu"))
    phases = {row["phase"] for row in history}
    assert phases == {"head", "finetune"}

    ckpt_path = tmp_path / "best_model.pt"
    save_checkpoint(ckpt_path, model=model, threshold_refer=0.42, threshold_low=0.25)
    loaded_model, payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["threshold_refer"] == 0.42
    assert payload["threshold_low"] == 0.25

    with torch.no_grad():
        out = loaded_model(torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE)))
        assert out.shape == (1, 1)
