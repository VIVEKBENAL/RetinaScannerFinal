"""Stage 2: Two-phase EfficientNet-B0 training (head warmup + fine-tuning) with early stopping."""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import (
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    IMAGE_SIZE,
    RANDOM_SEED,
    SPLITS_CSV_PATH,
    TRAIN_HISTORY_PATH,
)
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
    save_checkpoint,
    unfreeze_backbone,
)


@dataclass
class TrainConfig:
    """Hyperparameters for two-phase EfficientNet-B0 screening training."""

    image_size: int = IMAGE_SIZE
    batch_size: int = 32
    head_epochs: int = 5
    finetune_epochs: int = 15
    head_lr: float = 1e-3
    backbone_lr: float = 1e-4
    classifier_lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 4
    dropout: float = 0.2
    num_workers: int = 2
    use_weighted_sampler: bool = False
    seed: int = RANDOM_SEED
    pretrained: bool = True


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute ROC-AUC safely, returning 0.5 if only one class is present in a batch/split."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Run one training epoch and return mean binary cross-entropy loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_n = images.size(0)
        running_loss += float(loss.item()) * batch_n
        total_samples += batch_n

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate loader and return (mean_loss, y_true, y_prob)."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
        logits = model(images)
        loss = criterion(logits, labels)

        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        targets = labels.squeeze(1).cpu().numpy()

        batch_n = images.size(0)
        running_loss += float(loss.item()) * batch_n
        total_samples += batch_n
        all_targets.append(targets)
        all_probs.append(probs)

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32)
    y_prob = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)
    return running_loss / max(total_samples, 1), y_true, y_prob


def train_two_stage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: TrainConfig = TrainConfig(),
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, List[dict]]:
    """Train classifier head first, then fine-tune full network with early stopping."""
    set_seed(cfg.seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = FundusDataset(
        train_df,
        transform=build_transforms(is_train=True, image_size=cfg.image_size),
        image_size=cfg.image_size,
    )
    val_ds = FundusDataset(
        val_df,
        transform=build_transforms(is_train=False, image_size=cfg.image_size),
        image_size=cfg.image_size,
    )

    if cfg.use_weighted_sampler:
        sampler = build_weighted_sampler(train_df["refer"].tolist())
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        pos_weight_val = 1.0
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        pos_weight_val = compute_pos_weight(train_df["refer"].tolist())

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_efficientnet_b0(pretrained=cfg.pretrained, dropout=cfg.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: List[dict] = []
    best_score = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    # Phase 1: train only the classifier head with backbone frozen.
    freeze_backbone(model)
    head_opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.head_lr,
        weight_decay=cfg.weight_decay,
    )

    for epoch in range(1, cfg.head_epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, head_opt, device, scaler)
        val_loss, y_true, y_prob = predict_probabilities(model, val_loader, criterion, device)
        val_auc = _safe_roc_auc(y_true, y_prob)

        history.append(
            {
                "phase": "head",
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_roc_auc": round(val_auc, 5),
            }
        )
        if val_auc > best_score or (np.isclose(val_auc, best_score) and val_loss < best_val_loss):
            best_score = val_auc
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    # Phase 2: unfreeze backbone and fine-tune with lower LR + early stopping.
    model.load_state_dict(best_state)
    unfreeze_backbone(model)
    ft_opt = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": cfg.backbone_lr},
            {"params": model.classifier.parameters(), "lr": cfg.classifier_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        ft_opt,
        T_max=max(cfg.finetune_epochs, 1),
        eta_min=1e-6,
    )

    stale_epochs = 0
    for epoch in range(1, cfg.finetune_epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, ft_opt, device, scaler)
        val_loss, y_true, y_prob = predict_probabilities(model, val_loader, criterion, device)
        val_auc = _safe_roc_auc(y_true, y_prob)
        scheduler.step()

        history.append(
            {
                "phase": "finetune",
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_roc_auc": round(val_auc, 5),
            }
        )

        improved = (val_auc > best_score + 1e-4) or (
            abs(val_auc - best_score) <= 1e-4 and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_score = max(best_score, val_auc)
            best_val_loss = min(best_val_loss, val_loss)
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def run_training_pipeline(
    splits_path: Path = SPLITS_CSV_PATH,
    cache_dir: Path = ARTIFACTS_DIR / "cache_224",
    model_out: Path = BEST_MODEL_PATH,
    history_out: Path = TRAIN_HISTORY_PATH,
    cfg: TrainConfig = TrainConfig(),
) -> Tuple[nn.Module, List[dict]]:
    """Load splits.csv, cache resized images once, run two-stage training, and save artifacts."""
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Missing '{splits_path}'. Run Stage 1 data check (python -m src.data_check) first."
        )

    splits_df = pd.read_csv(splits_path)
    splits_df = prepare_resized_cache(splits_df, cache_dir=cache_dir, size=cfg.image_size)

    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("Train and validation splits must both be non-empty.")

    model, history = train_two_stage(train_df, val_df, cfg=cfg)
    save_checkpoint(
        model_out,
        model=model,
        image_size=cfg.image_size,
        extra_metadata={"train_samples": len(train_df), "val_samples": len(val_df)},
    )
    history_out.parent.mkdir(parents=True, exist_ok=True)
    history_out.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 diabetic retinopathy screener.")
    parser.add_argument("--splits", type=Path, default=SPLITS_CSV_PATH)
    parser.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "cache_224")
    parser.add_argument("--model-out", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--history-out", type=Path, default=TRAIN_HISTORY_PATH)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cfg = TrainConfig(
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
    )
    _, history = run_training_pipeline(
        splits_path=args.splits,
        cache_dir=args.cache_dir,
        model_out=args.model_out,
        history_out=args.history_out,
        cfg=cfg,
    )
    print(json.dumps(history[-5:], indent=2))


if __name__ == "__main__":
    main()
