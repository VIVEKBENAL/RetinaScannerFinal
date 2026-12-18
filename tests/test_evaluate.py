"""Unit tests for Stage 3 threshold selection, binary metrics, and triage classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import IMAGE_SIZE
from src.evaluate import (
    classify_screening_score,
    compute_binary_metrics,
    evaluate_saved_model,
    select_thresholds,
)
from src.model import build_efficientnet_b0, load_checkpoint, save_checkpoint


def test_select_thresholds_favours_sensitivity() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.15, 0.25, 0.42, 0.55, 0.38, 0.60, 0.72, 0.85, 0.92])

    thresh_refer, thresh_low = select_thresholds(y_true, y_prob, target_sensitivity=0.90)
    metrics = compute_binary_metrics(y_true, y_prob, thresh_refer)

    assert metrics["sensitivity"] >= 0.90
    assert thresh_low < thresh_refer


def test_compute_binary_metrics_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.4, 0.9])

    metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    # tn=1, fp=1, fn=1, tp=1 -> sens=0.5, spec=0.5, prec=0.5, auc=0.75
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["sensitivity"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["roc_auc"] == 0.75


def test_classify_screening_score_bands() -> None:
    assert classify_screening_score(0.75, 0.50, 0.30) == ("Refer to eye doctor", "refer")
    assert classify_screening_score(0.40, 0.50, 0.30) == ("Unsure", "unsure")
    assert classify_screening_score(0.20, 0.50, 0.30) == ("No referable signs detected", "no_referral")


def test_evaluate_saved_model_roundtrip(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for split in ("val", "test"):
        for i in range(6):
            p = img_dir / f"{split}_{i}.png"
            arr = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 60 + i * 20, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(p)
            rows.append(
                {
                    "id_code": f"{split}_{i}",
                    "image_path": str(p),
                    "refer": i % 2,
                    "split": split,
                }
            )

    splits_path = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_path, index=False)

    model_path = tmp_path / "best_model.pt"
    model = build_efficientnet_b0(pretrained=False)
    save_checkpoint(model_path, model=model)

    metrics_out = tmp_path / "eval_metrics.json"
    results = evaluate_saved_model(
        splits_path=splits_path,
        model_path=model_path,
        metrics_out=metrics_out,
        cache_dir=None,
        batch_size=2,
        num_workers=0,
        device=torch.device("cpu"),
    )

    assert metrics_out.exists()
    assert "test_metrics" in results
    for key in ("sensitivity", "specificity", "precision", "roc_auc", "confusion_matrix"):
        assert key in results["test_metrics"]

    _, payload = load_checkpoint(model_path, device="cpu")
    assert payload["threshold_refer"] == results["threshold_refer"]
    assert payload["threshold_low"] == results["threshold_low"]
