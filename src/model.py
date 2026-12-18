"""Stage 2: Pretrained EfficientNet-B0 binary classifier and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def build_efficientnet_b0(
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Build EfficientNet-B0 with a single binary logit classification head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, 1),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze convolutional feature extractor so only the head trains in Phase 1."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_backbone(
    model: nn.Module,
    unfreeze_last_n_blocks: Optional[int] = None,
) -> None:
    """Unfreeze all backbone blocks (or only the last N blocks) for fine-tuning."""
    blocks = list(model.features.children())
    if unfreeze_last_n_blocks is None:
        start_idx = 0
    else:
        start_idx = max(0, len(blocks) - unfreeze_last_n_blocks)

    for idx, block in enumerate(blocks):
        req_grad = idx >= start_idx
        for param in block.parameters():
            param.requires_grad = req_grad

    for param in model.classifier.parameters():
        param.requires_grad = True


def save_checkpoint(
    path: Path,
    model: nn.Module,
    threshold_refer: float = 0.5,
    threshold_low: float = 0.35,
    image_size: int = IMAGE_SIZE,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model weights, operating thresholds, and metadata into a portable checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "arch": "efficientnet_b0",
        "image_size": int(image_size),
        "threshold_refer": float(threshold_refer),
        "threshold_low": float(threshold_low),
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "model_state_dict": model.state_dict(),
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, Dict[str, Any]]:
    """Load an EfficientNet-B0 checkpoint without requiring internet weights download."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_efficientnet_b0(pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
