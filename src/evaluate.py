"""Stage 3: Sensitivity-first validation threshold selection and test-set evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from src.config import (
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    EVAL_METRICS_PATH,
    IMAGE_SIZE,
    SPLITS_CSV_PATH,
)
from src.dataset import FundusDataset, build_transforms, prepare_resized_cache
from src.model import load_checkpoint, save_checkpoint
from src.train import predict_probabilities


def classify_screening_score(
    prob: float,
    threshold_refer: float,
    threshold_low: float,
) -> Tuple[str, str]:
    """Map a referral probability to one of the three screening outcomes."""
    if prob >= threshold_refer:
        return "Refer to eye doctor", "refer"
    if prob >= threshold_low:
        return "Unsure", "unsure"
    return "No referable signs detected", "no_referral"


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute sensitivity, specificity, precision, ROC-AUC, and confusion matrix."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_arr >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    roc_auc: Optional[float] = (
        float(roc_auc_score(y_true_int, y_prob_arr))
        if len(np.unique(y_true_int)) >= 2
        else None
    )

    return {
        "threshold": round(float(threshold), 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def select_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_sensitivity: float = 0.90,
    unsure_sensitivity: float = 0.96,
    default_margin: float = 0.12,
    min_unsure_gap: float = 0.05,
) -> Tuple[float, float]:
    """Choose referral threshold on validation data favouring sensitivity, plus an Unsure floor."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    candidates = np.unique(
        np.round(np.concatenate([np.linspace(0.05, 0.95, 181), y_prob_arr]), 4)
    )
    candidates = candidates[(candidates > 0.01) & (candidates < 0.99)]
    if len(candidates) == 0:
        return 0.50, 0.38

    best_thresh = None
    best_spec = -1.0
    best_f2 = -1.0
    fallback_thresh = 0.50

    for thresh in sorted(candidates, reverse=True):
        m = compute_binary_metrics(y_true_int, y_prob_arr, float(thresh))
        sens = m["sensitivity"]
        spec = m["specificity"]
        prec = m["precision"]

        # F2 weights sensitivity 4x higher than precision.
        denom = 4.0 * prec + sens
        f2 = (5.0 * prec * sens / denom) if denom > 0 else 0.0
        if f2 > best_f2 and spec > 0.05:
            best_f2 = f2
            fallback_thresh = float(thresh)

        if sens >= target_sensitivity and spec > best_spec:
            best_spec = spec
            best_thresh = float(thresh)

    threshold_refer = best_thresh if best_thresh is not None else fallback_thresh

    # Keep a meaningful borderline "Unsure" band strictly below threshold_refer.
    upper_low_bound = round(max(0.02, threshold_refer - min_unsure_gap), 4)
    low_candidates = [t for t in sorted(candidates, reverse=True) if t <= upper_low_bound]
    threshold_low = round(max(0.02, threshold_refer - default_margin), 4)
    for thresh in low_candidates:
        m = compute_binary_metrics(y_true_int, y_prob_arr, float(thresh))
        if m["sensitivity"] >= unsure_sensitivity:
            threshold_low = float(thresh)
            break

    threshold_low = min(threshold_low, upper_low_bound)
    if threshold_low >= threshold_refer:
        threshold_low = round(max(0.01, threshold_refer - 0.05), 4)

    return round(float(threshold_refer), 4), round(float(threshold_low), 4)


def evaluate_saved_model(
    splits_path: Path = SPLITS_CSV_PATH,
    model_path: Path = BEST_MODEL_PATH,
    metrics_out: Path = EVAL_METRICS_PATH,
    cache_dir: Optional[Path] = ARTIFACTS_DIR / "cache_224",
    target_sensitivity: float = 0.90,
    batch_size: int = 32,
    num_workers: int = 2,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Select threshold on validation set, evaluate once on test set, and update checkpoint."""
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits file at '{splits_path}'.")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint at '{model_path}'.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, payload = load_checkpoint(model_path, device=device)
    image_size = int(payload.get("image_size", IMAGE_SIZE))

    splits_df = pd.read_csv(splits_path)
    if cache_dir is not None:
        splits_df = prepare_resized_cache(splits_df, cache_dir=cache_dir, size=image_size)

    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    if val_df.empty or test_df.empty:
        raise ValueError("Validation and test splits must both be non-empty.")

    eval_tfms = build_transforms(is_train=False, image_size=image_size)
    val_loader = DataLoader(
        FundusDataset(val_df, transform=eval_tfms, image_size=image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        FundusDataset(test_df, transform=eval_tfms, image_size=image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    criterion = nn.BCEWithLogitsLoss()
    _, val_true, val_prob = predict_probabilities(model, val_loader, criterion, device)
    _, test_true, test_prob = predict_probabilities(model, test_loader, criterion, device)

    threshold_refer, threshold_low = select_thresholds(
        val_true, val_prob, target_sensitivity=target_sensitivity
    )
    val_metrics = compute_binary_metrics(val_true, val_prob, threshold_refer)
    test_metrics = compute_binary_metrics(test_true, test_prob, threshold_refer)

    triage_counts = {"refer": 0, "unsure": 0, "no_referral": 0}
    for p in test_prob:
        _, band = classify_screening_score(float(p), threshold_refer, threshold_low)
        triage_counts[band] += 1

    results = {
        "threshold_refer": threshold_refer,
        "threshold_low": threshold_low,
        "target_val_sensitivity": target_sensitivity,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_triage_counts": triage_counts,
        "test_samples": int(len(test_true)),
    }

    save_checkpoint(
        model_path,
        model=model,
        threshold_refer=threshold_refer,
        threshold_low=threshold_low,
        image_size=image_size,
        extra_metadata=results,
    )
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune threshold on val and evaluate on test.")
    parser.add_argument("--splits", type=Path, default=SPLITS_CSV_PATH)
    parser.add_argument("--model", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=EVAL_METRICS_PATH)
    parser.add_argument("--target-sensitivity", type=float, default=0.90)
    args = parser.parse_args()

    results = evaluate_saved_model(
        splits_path=args.splits,
        model_path=args.model,
        metrics_out=args.metrics_out,
        target_sensitivity=args.target_sensitivity,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
