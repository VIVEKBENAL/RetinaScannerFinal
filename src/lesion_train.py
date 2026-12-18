"""Stage 2: Training, validation threshold tuning, and official test evaluation for IDRiD lesions."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.config import ARTIFACTS_DIR, RANDOM_SEED
from src.lesion_data import (
    LESION_NAMES,
    IDRiDPatchDataset,
    SegmentationSample,
    discover_idrid_root,
    load_cropped_resized_sample,
    load_idrid_records,
    split_train_val_by_image,
)
from src.lesion_model import (
    DEFAULT_LESION_MODEL_PATH,
    DiceFocalLoss,
    PretrainedResNetUNet,
    predict_sliding_window,
    save_lesion_checkpoint,
)


@dataclass
class LesionTrainConfig:
    """Configuration for high-resolution U-Net lesion segmentation training."""

    patch_size: int = 512
    patches_per_image: int = 12
    max_long_edge: int = 1536
    batch_size: int = 4
    freeze_epochs: int = 4
    finetune_epochs: int = 20
    decoder_lr: float = 5e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5
    num_workers: int = 2
    seed: int = RANDOM_SEED
    pretrained: bool = True


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_dice_score(y_true: np.ndarray, y_pred_bin: np.ndarray, eps: float = 1e-7) -> float:
    """Compute binary Dice coefficient across arrays."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred_bin, dtype=np.float64)
    inter = float(np.sum(t * p))
    denom = float(np.sum(t) + np.sum(p))
    if denom == 0.0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def compute_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    """Compute Precision-Recall AUC (Average Precision), fast even on multi-megapixel masks."""
    t = np.asarray(y_true, dtype=np.uint8).ravel()
    p = np.asarray(y_prob, dtype=np.float32).ravel()
    pos_total = int(np.sum(t))
    if pos_total == 0:
        return None
    if t.size <= 2_000_000:
        return float(average_precision_score(t, p))

    # Exact 2000-bin histogram AP avoids >40M-element Python sorting OOMs while preserving accuracy.
    n_bins = 2000
    idx = np.clip((p * n_bins).astype(np.int32), 0, n_bins)
    tp_bins = np.bincount(idx, weights=t, minlength=n_bins + 1)[::-1]
    all_bins = np.bincount(idx, minlength=n_bins + 1)[::-1]
    cum_tp = np.cumsum(tp_bins)
    cum_all = np.cumsum(all_bins)
    precisions = np.divide(cum_tp, cum_all, out=np.zeros_like(cum_tp, dtype=np.float64), where=cum_all > 0)
    recalls = cum_tp / float(pos_total)
    ap = 0.0
    prev_r = 0.0
    for r, prec in zip(recalls, precisions):
        if r > prev_r:
            ap += float((r - prev_r) * prec)
            prev_r = float(r)
    return float(ap)


def _predict_samples(
    model: nn.Module,
    samples: Sequence[SegmentationSample],
    patch_size: int,
    max_long_edge: int,
    device: torch.device,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run sliding-window prediction on a list of high-res samples."""
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    for sample in samples:
        img_arr, mask_arr = load_cropped_resized_sample(sample, max_long_edge=max_long_edge)
        probs = predict_sliding_window(
            model=model,
            rgb_uint8=img_arr,
            patch_size=patch_size,
            stride=max(patch_size // 2, patch_size - 128),
            device=device,
        )
        all_targets.append(mask_arr)
        all_probs.append(probs)
    return all_targets, all_probs


def tune_lesion_thresholds(
    val_targets: Sequence[np.ndarray],
    val_probs: Sequence[np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, dict]]:
    """Select per-lesion pixel thresholds and minimum area thresholds on validation images."""
    pixel_thresholds: Dict[str, float] = {}
    area_thresholds: Dict[str, float] = {}
    val_metrics: Dict[str, dict] = {}

    for ch_idx, name in enumerate(LESION_NAMES):
        y_true_flat = np.concatenate([t[ch_idx].ravel() for t in val_targets])
        y_prob_flat = np.concatenate([p[ch_idx].ravel() for p in val_probs])

        best_t = 0.50
        best_dice = -1.0
        for cand in np.linspace(0.20, 0.80, 25):
            d = compute_dice_score(y_true_flat, y_prob_flat >= cand)
            if d > best_dice:
                best_dice = d
                best_t = float(cand)

        # Tune conservative image-level positive area threshold on validation images.
        pos_areas = [
            float(np.mean(p[ch_idx] >= best_t))
            for t, p in zip(val_targets, val_probs)
            if np.any(t[ch_idx] > 0)
        ]
        if pos_areas:
            # Allow catching positive images while filtering stray sub-0.02% pixel speckles.
            area_thresh = float(np.clip(np.percentile(pos_areas, 10) * 0.5, 0.0002, 0.01))
        else:
            area_thresh = 0.0005

        pr_auc = compute_pr_auc(y_true_flat, y_prob_flat)
        pixel_thresholds[name] = round(best_t, 4)
        area_thresholds[name] = round(area_thresh, 6)
        val_metrics[name] = {
            "pixel_threshold": pixel_thresholds[name],
            "area_threshold": area_thresholds[name],
            "dice": round(best_dice, 4),
            "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        }

    return pixel_thresholds, area_thresholds, val_metrics


def evaluate_lesion_predictions(
    targets: Sequence[np.ndarray],
    probs: Sequence[np.ndarray],
    pixel_thresholds: Dict[str, float],
) -> Dict[str, dict]:
    """Compute Dice and Precision-Recall AUC per lesion class on test predictions."""
    metrics: Dict[str, dict] = {}
    for ch_idx, name in enumerate(LESION_NAMES):
        thresh = float(pixel_thresholds[name])
        y_true_flat = np.concatenate([t[ch_idx].ravel() for t in targets])
        y_prob_flat = np.concatenate([p[ch_idx].ravel() for p in probs])

        global_dice = compute_dice_score(y_true_flat, y_prob_flat >= thresh)
        per_image_dice = [
            compute_dice_score(t[ch_idx], p[ch_idx] >= thresh)
            for t, p in zip(targets, probs)
        ]
        pr_auc = compute_pr_auc(y_true_flat, y_prob_flat)
        metrics[name] = {
            "pixel_threshold": thresh,
            "dice": round(global_dice, 4),
            "mean_image_dice": round(float(np.mean(per_image_dice)), 4) if per_image_dice else 0.0,
            "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        }
    return metrics


def extract_flagged_lesions(
    prob_map: np.ndarray,
    pixel_thresholds: Dict[str, float],
    area_thresholds: Dict[str, float],
) -> List[Tuple[str, float, float]]:
    """Return (lesion_key, area_pct, peak_score) for lesions above validation threshold."""
    flagged: List[Tuple[str, float, float]] = []
    key_map = {"Haemorrhages": "haemorrhages", "Hard Exudates": "hard_exudates"}
    for ch_idx, name in enumerate(LESION_NAMES):
        if ch_idx >= prob_map.shape[0]:
            continue
        p = prob_map[ch_idx]
        pix_t = float(pixel_thresholds.get(name, 0.5))
        area_t = float(area_thresholds.get(name, 0.0005))
        area_frac = float(np.mean(p >= pix_t))
        if area_frac >= area_t:
            flagged.append((key_map[name], area_frac * 100.0, float(np.max(p))))
    return flagged


def summarize_lesion_findings_for_report(
    prob_map: np.ndarray,
    pixel_thresholds: Dict[str, float],
    area_thresholds: Dict[str, float],
) -> List[str]:
    """Return report lines ONLY for lesions exceeding their validation threshold.

    Never emits a statement claiming that a lesion is absent.
    """
    findings: List[str] = []
    for ch_idx, name in enumerate(LESION_NAMES):
        if ch_idx >= prob_map.shape[0]:
            continue
        p = prob_map[ch_idx]
        pix_t = float(pixel_thresholds.get(name, 0.5))
        area_t = float(area_thresholds.get(name, 0.0005))
        pred_mask = p >= pix_t
        area_frac = float(np.mean(pred_mask))
        if area_frac >= area_t:
            peak_score = float(np.max(p))
            findings.append(
                f"Possible {name.lower()} flagged above experimental validation threshold "
                f"(predicted retinal area {area_frac * 100:.2f}%, peak score {peak_score:.2f}); "
                "experimental localization requires clinician confirmation."
            )
    return findings


def infer_lesion_overlays_from_pil(
    model: nn.Module,
    image: Image.Image,
    pixel_thresholds: Dict[str, float],
    area_thresholds: Dict[str, float],
    patch_size: int = 512,
    max_long_edge: int = 1536,
    device: str | torch.device = "cpu",
) -> Tuple[np.ndarray, List[str]]:
    """Run high-res sliding-window lesion inference on an accepted PIL fundus photo."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    long_edge = max(h, w)
    if max_long_edge > 0 and long_edge > max_long_edge:
        scale = max_long_edge / float(long_edge)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        arr = np.asarray(rgb.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    prob_map = predict_sliding_window(
        model=model,
        rgb_uint8=arr,
        patch_size=patch_size,
        stride=max(patch_size // 2, patch_size - 128),
        device=device,
    )
    findings = summarize_lesion_findings_for_report(prob_map, pixel_thresholds, area_thresholds)
    return prob_map, findings


def train_and_evaluate_idrid(
    idrid_root: Optional[Path] = None,
    model_out: Path = DEFAULT_LESION_MODEL_PATH,
    metrics_out: Path = ARTIFACTS_DIR / "idrid_eval_metrics.json",
    cfg: LesionTrainConfig = LesionTrainConfig(),
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Train ResNet34 U-Net on IDRiD patches, tune on val split, and test on official test set."""
    _set_seed(cfg.seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = discover_idrid_root(idrid_root)
    train_pool, test_samples = load_idrid_records(root)
    train_samples, val_samples = split_train_val_by_image(
        train_pool, val_fraction=0.20, seed=cfg.seed
    )

    train_ds = IDRiDPatchDataset(
        samples=train_samples,
        patch_size=cfg.patch_size,
        patches_per_image=cfg.patches_per_image,
        max_long_edge=cfg.max_long_edge,
        augment=True,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = PretrainedResNetUNet(num_classes=len(LESION_NAMES), pretrained=cfg.pretrained).to(device)
    criterion = DiceFocalLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    use_amp = device.type == "cuda"

    def _freeze_encoder(freeze: bool) -> None:
        for mod in (model.enc_stem, model.enc1, model.enc2, model.enc3, model.enc4):
            for param in mod.parameters():
                param.requires_grad = not freeze

    def _run_train_epoch(optimizer: torch.optim.Optimizer) -> float:
        model.train()
        total_loss = 0.0
        total_items = 0
        for imgs, masks in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, masks)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            bs = imgs.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
        return total_loss / max(total_items, 1)

    best_val_dice = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: List[dict] = []

    # Phase 1: train decoder with pretrained encoder frozen.
    _freeze_encoder(True)
    dec_params = [p for p in model.parameters() if p.requires_grad]
    dec_opt = torch.optim.AdamW(dec_params, lr=cfg.decoder_lr, weight_decay=cfg.weight_decay)

    for ep in range(1, cfg.freeze_epochs + 1):
        tr_loss = _run_train_epoch(dec_opt)
        vt, vp = _predict_samples(model, val_samples, cfg.patch_size, cfg.max_long_edge, device)
        mean_dice = float(
            np.mean(
                [
                    compute_dice_score(
                        np.concatenate([t[c].ravel() for t in vt]),
                        np.concatenate([p[c].ravel() for p in vp]) >= 0.5,
                    )
                    for c in range(len(LESION_NAMES))
                ]
            )
        )
        history.append({"phase": "decoder", "epoch": ep, "train_loss": round(tr_loss, 5), "val_mean_dice": round(mean_dice, 4)})
        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            best_state = copy.deepcopy(model.state_dict())

    # Phase 2: fine-tune encoder + decoder with differential LR and early stopping.
    model.load_state_dict(best_state)
    _freeze_encoder(False)
    enc_params = (
        list(model.enc_stem.parameters())
        + list(model.enc1.parameters())
        + list(model.enc2.parameters())
        + list(model.enc3.parameters())
        + list(model.enc4.parameters())
    )
    head_params = (
        list(model.dec4.parameters())
        + list(model.dec3.parameters())
        + list(model.dec2.parameters())
        + list(model.dec1.parameters())
        + list(model.final_head.parameters())
    )
    ft_opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": cfg.encoder_lr}, {"params": head_params, "lr": cfg.decoder_lr}],
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=max(cfg.finetune_epochs, 1), eta_min=1e-6)

    stale = 0
    for ep in range(1, cfg.finetune_epochs + 1):
        tr_loss = _run_train_epoch(ft_opt)
        vt, vp = _predict_samples(model, val_samples, cfg.patch_size, cfg.max_long_edge, device)
        mean_dice = float(
            np.mean(
                [
                    compute_dice_score(
                        np.concatenate([t[c].ravel() for t in vt]),
                        np.concatenate([p[c].ravel() for p in vp]) >= 0.5,
                    )
                    for c in range(len(LESION_NAMES))
                ]
            )
        )
        scheduler.step()
        history.append({"phase": "finetune", "epoch": ep, "train_loss": round(tr_loss, 5), "val_mean_dice": round(mean_dice, 4)})
        if mean_dice > best_val_dice + 1e-4:
            best_val_dice = mean_dice
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Tune thresholds on validation images, then evaluate once on official untouched test set.
    val_targets, val_probs = _predict_samples(model, val_samples, cfg.patch_size, cfg.max_long_edge, device)
    pixel_thresholds, area_thresholds, val_metrics = tune_lesion_thresholds(val_targets, val_probs)

    test_targets, test_probs = _predict_samples(model, test_samples, cfg.patch_size, cfg.max_long_edge, device)
    test_metrics = evaluate_lesion_predictions(test_targets, test_probs, pixel_thresholds)

    summary = {
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "official_test_images": len(test_samples),
        "patch_size": cfg.patch_size,
        "max_long_edge": cfg.max_long_edge,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }

    save_lesion_checkpoint(
        path=model_out,
        model=model,
        pixel_thresholds=pixel_thresholds,
        area_thresholds=area_thresholds,
        patch_size=cfg.patch_size,
        max_long_edge=cfg.max_long_edge,
        extra_metadata=summary,
    )
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
