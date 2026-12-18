"""Unit tests for Stage 2 IDRiD lesion segmentation module and graceful app fallback."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

import app as app_module
from src.lesion_data import (
    LESION_NAMES,
    IDRiDPatchDataset,
    discover_idrid_root,
    load_idrid_records,
    split_train_val_by_image,
)
from src.lesion_model import (
    DiceFocalLoss,
    PretrainedResNetUNet,
    load_lesion_checkpoint,
    predict_sliding_window,
    render_lesion_overlay,
    save_lesion_checkpoint,
)
from src.lesion_train import (
    compute_dice_score,
    compute_pr_auc,
    evaluate_lesion_predictions,
    summarize_lesion_findings_for_report,
    tune_lesion_thresholds,
)


def _build_synthetic_idrid_tree(root: Path, n_train: int = 8, n_test: int = 3) -> Path:
    seg_root = root / "A. Segmentation"
    orig_tr = seg_root / "1. Original Images" / "a. Training Set"
    orig_te = seg_root / "1. Original Images" / "b. Testing Set"
    he_tr = seg_root / "2. All Segmentation Groundtruths" / "a. Training Set" / "2. Haemorrhages"
    ex_tr = seg_root / "2. All Segmentation Groundtruths" / "a. Training Set" / "3. Hard Exudates"
    he_te = seg_root / "2. All Segmentation Groundtruths" / "b. Testing Set" / "2. Haemorrhages"
    ex_te = seg_root / "2. All Segmentation Groundtruths" / "b. Testing Set" / "3. Hard Exudates"

    for d in (orig_tr, orig_te, he_tr, ex_tr, he_te, ex_te):
        d.mkdir(parents=True, exist_ok=True)

    def write_pair(idx: int, orig_dir: Path, he_dir: Path, ex_dir: Path, skip_he: bool = False) -> None:
        code = f"IDRiD_{idx:02d}"
        img = Image.new("RGB", (600, 400), (0, 0, 0))
        d_img = ImageDraw.Draw(img)
        d_img.ellipse((60, 20, 540, 380), fill=(175, 85, 35))
        img.save(orig_dir / f"{code}.jpg", format="JPEG")

        ex_mask = Image.new("L", (600, 400), 0)
        ImageDraw.Draw(ex_mask).ellipse((200, 120, 260, 180), fill=255)
        ex_mask.save(ex_dir / f"{code}_EX.tif", format="TIFF")

        if not skip_he:
            he_mask = Image.new("L", (600, 400), 0)
            ImageDraw.Draw(he_mask).ellipse((310, 200, 370, 260), fill=255)
            he_mask.save(he_dir / f"{code}_HE.tif", format="TIFF")

    for i in range(1, n_train + 1):
        write_pair(i, orig_tr, he_tr, ex_tr, skip_he=(i == n_train))
    for j in range(51, 51 + n_test):
        write_pair(j, orig_te, he_te, ex_te)

    return seg_root


def test_missing_idrid_images_or_masks_stops_with_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_idrid_root(tmp_path)

    seg_root = _build_synthetic_idrid_tree(tmp_path)
    # Remove all testing haemorrhage masks -> must stop cleanly.
    for p in (seg_root / "2. All Segmentation Groundtruths" / "b. Testing Set" / "2. Haemorrhages").iterdir():
        p.unlink()
    with pytest.raises(FileNotFoundError):
        load_idrid_records(seg_root)


def test_idrid_image_level_split_and_patch_dataset(tmp_path: Path) -> None:
    nested_root = tmp_path / "datasets" / "owner" / "idrid-segmentation" / "A. Segmentation"
    seg_root = _build_synthetic_idrid_tree(nested_root, n_train=8, n_test=3)
    found = discover_idrid_root(tmp_path)
    assert found == seg_root

    train_pool, test_records = load_idrid_records(found)
    assert len(train_pool) == 8
    assert len(test_records) == 3

    tr_list, va_list = split_train_val_by_image(train_pool, val_fraction=0.25, seed=42)
    tr_ids = {r.image_id for r in tr_list}
    va_ids = {r.image_id for r in va_list}
    te_ids = {r.image_id for r in test_records}

    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)

    ds = IDRiDPatchDataset(tr_list, patch_size=256, patches_per_image=2, max_long_edge=512)
    img_t, mask_t = ds[0]
    assert img_t.shape == (3, 256, 256)
    assert mask_t.shape == (2, 256, 256)


def test_unet_forward_loss_and_sliding_window_inference() -> None:
    model = PretrainedResNetUNet(num_classes=2, pretrained=False)
    criterion = DiceFocalLoss()

    x = torch.randn(2, 3, 128, 128)
    y = torch.zeros(2, 2, 128, 128)
    y[:, 0, 30:50, 30:50] = 1.0

    logits = model(x)
    assert logits.shape == (2, 2, 128, 128)
    loss = criterion(logits, y)
    assert float(loss.item()) > 0.0
    loss.backward()

    rgb = np.full((320, 360, 3), 120, dtype=np.uint8)
    prob_map = predict_sliding_window(model, rgb, patch_size=256, stride=192, device="cpu")
    assert prob_map.shape == (2, 320, 360)
    assert float(prob_map.min()) >= 0.0
    assert float(prob_map.max()) <= 1.0


def test_validation_threshold_metrics_and_non_absence_report_rule() -> None:
    t1 = np.zeros((2, 32, 32), dtype=np.float32)
    t1[1, 8:16, 8:16] = 1.0  # Hard exudates positive only
    p1 = np.full((2, 32, 32), 0.05, dtype=np.float32)
    p1[1, 8:16, 8:16] = 0.85

    t2 = np.zeros((2, 32, 32), dtype=np.float32)
    t2[0, 4:10, 4:10] = 1.0
    p2 = np.full((2, 32, 32), 0.05, dtype=np.float32)
    p2[0, 4:10, 4:10] = 0.80

    pix_t, area_t, val_m = tune_lesion_thresholds([t1, t2], [p1, p2])
    assert set(pix_t.keys()) == set(LESION_NAMES)
    assert set(area_t.keys()) == set(LESION_NAMES)
    assert val_m["Hard Exudates"]["dice"] > 0.8

    test_m = evaluate_lesion_predictions([t1, t2], [p1, p2], pix_t)
    assert "dice" in test_m["Haemorrhages"]
    assert "pr_auc" in test_m["Hard Exudates"]
    assert compute_dice_score(np.array([1, 0]), np.array([1, 0])) == 1.0
    assert compute_pr_auc(np.array([0, 1, 1]), np.array([0.1, 0.8, 0.9])) == 1.0

    # When only Hard Exudates crosses threshold, report mentions Hard Exudates and NEVER claims Haemorrhages are absent.
    findings = summarize_lesion_findings_for_report(p1, pix_t, area_t)
    joined = " ".join(findings).lower()
    assert "hard exudates" in joined
    assert "haemorrhages" not in joined
    assert "absent" not in joined


def test_lesion_checkpoint_roundtrip_and_overlay_toggles(tmp_path: Path) -> None:
    model = PretrainedResNetUNet(num_classes=2, pretrained=False)
    ckpt = tmp_path / "lesion_unet.pt"
    pix_t = {"Haemorrhages": 0.45, "Hard Exudates": 0.55}
    area_t = {"Haemorrhages": 0.001, "Hard Exudates": 0.001}
    save_lesion_checkpoint(ckpt, model, pix_t, area_t, patch_size=256, max_long_edge=512)

    loaded, payload = load_lesion_checkpoint(ckpt, device="cpu")
    assert isinstance(loaded, PretrainedResNetUNet)
    assert payload["pixel_thresholds"] == pix_t

    base = Image.new("RGB", (64, 64), (150, 80, 40))
    prob_map = np.zeros((2, 64, 64), dtype=np.float32)
    prob_map[0, 10:25, 10:25] = 0.9
    prob_map[1, 35:50, 35:50] = 0.9

    none_on = render_lesion_overlay(base, prob_map, show_haemorrhages=False, show_hard_exudates=False, pixel_thresholds=pix_t)
    both_on = render_lesion_overlay(base, prob_map, show_haemorrhages=True, show_hard_exudates=True, pixel_thresholds=pix_t)
    assert np.array_equal(np.asarray(none_on), np.asarray(base))
    assert not np.array_equal(np.asarray(both_on), np.asarray(base))


def test_app_works_cleanly_when_lesion_model_or_module_missing(monkeypatch) -> None:
    # Even when lesion_unet.pt is absent or module disabled, app.py loads and renders cleanly.
    assert app_module.get_loaded_lesion_model("nonexistent_lesion_model.pt") is None
    monkeypatch.setattr(app_module, "_LESION_MODULE_AVAILABLE", False)
    assert app_module.get_loaded_lesion_model("artifacts/lesion_unet.pt") is None

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception


def test_idrid_kaggle_notebook_is_valid_json_and_python_syntax() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_idrid_kaggle.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    full_source = "\n\n".join("".join(c["source"]) for c in code_cells)
    ast.parse(full_source)
    assert "/kaggle/input" in full_source
    assert "/kaggle/working" in full_source
    assert "Haemorrhages" in full_source and "Hard Exudates" in full_source

    # Execute the notebook's U-Net + loss cell definitions offline to catch runtime issues like UnboundLocalError.
    model_cell_src = "".join(code_cells[3]["source"]).replace(
        "weights=ResNet34_Weights.DEFAULT", "weights=None"
    )
    ns: dict = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "np": np,
        "ResNet34_Weights": None,
        "resnet34": __import__("torchvision.models", fromlist=["resnet34"]).resnet34,
        "Dataset": torch.utils.data.Dataset,
        "Sequence": __import__("typing").Sequence,
        "Tuple": __import__("typing").Tuple,
        "List": __import__("typing").List,
        "Optional": __import__("typing").Optional,
        "SegmentationSample": object,
        "PATCH_SIZE": 128,
        "PATCHES_PER_IMAGE": 1,
        "LESION_NAMES": LESION_NAMES,
        "IMAGENET_MEAN": (0.485, 0.456, 0.406),
        "IMAGENET_STD": (0.229, 0.224, 0.225),
        "DEVICE": torch.device("cpu"),
        "average_precision_score": __import__("sklearn.metrics", fromlist=["average_precision_score"]).average_precision_score,
    }
    exec(model_cell_src, ns)  # noqa: S102 - test execution of controlled local notebook code
    nb_unet = ns["PretrainedResNetUNet"](num_classes=2)
    out = nb_unet(torch.randn(1, 3, 128, 128))
    assert out.shape == (1, 2, 128, 128)
