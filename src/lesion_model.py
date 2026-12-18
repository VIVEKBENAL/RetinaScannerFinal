"""Stage 2: Pretrained-encoder U-Net, Dice + Focal loss, and sliding-window inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet34_Weights, resnet34

from src.config import ARTIFACTS_DIR, IMAGENET_MEAN, IMAGENET_STD
from src.lesion_data import LESION_NAMES

DEFAULT_LESION_MODEL_PATH = ARTIFACTS_DIR / "lesion_unet.pt"


class _DecoderBlock(nn.Module):
    """Upsample + skip concatenation + double 3x3 Conv-BN-ReLU block."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class PretrainedResNetUNet(nn.Module):
    """U-Net segmentation model backed by an ImageNet-pretrained ResNet34 encoder."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        enc = resnet34(weights=weights)

        self.enc_stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # /2, 64
        self.pool = enc.maxpool
        self.enc1 = enc.layer1  # /4, 64
        self.enc2 = enc.layer2  # /8, 128
        self.enc3 = enc.layer3  # /16, 256
        self.enc4 = enc.layer4  # /32, 512

        self.dec4 = _DecoderBlock(512, 256, 256)
        self.dec3 = _DecoderBlock(256, 128, 128)
        self.dec2 = _DecoderBlock(128, 64, 64)
        self.dec1 = _DecoderBlock(64, 64, 48)
        self.final_head = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp_size = x.shape[-2:]
        s0 = self.enc_stem(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.enc4(s3)

        d = self.dec4(b, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        out = F.interpolate(d, size=inp_size, mode="bilinear", align_corners=False)
        return self.final_head(out)


class DiceFocalLoss(nn.Module):
    """Combined multi-label soft Dice + Binary Focal loss for sparse retinal lesions."""

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.focal_alpha + (1.0 - targets) * (1.0 - self.focal_alpha)
        focal_loss = (alpha_t * ((1.0 - pt) ** self.focal_gamma) * bce).mean()

        # Soft Dice per channel summed over batch + spatial dims.
        probs_flat = probs.flatten(start_dim=2)
        targs_flat = targets.flatten(start_dim=2)
        intersection = (probs_flat * targs_flat).sum(dim=(0, 2))
        denom = probs_flat.sum(dim=(0, 2)) + targs_flat.sum(dim=(0, 2))
        dice_per_class = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()

        return self.dice_weight * dice_loss + self.focal_weight * focal_loss


def save_lesion_checkpoint(
    path: Path,
    model: nn.Module,
    pixel_thresholds: Dict[str, float],
    area_thresholds: Dict[str, float],
    patch_size: int = 512,
    max_long_edge: int = 1536,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save U-Net weights, per-lesion validation thresholds, and metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "arch": "resnet34_unet",
        "lesion_names": list(LESION_NAMES),
        "patch_size": int(patch_size),
        "max_long_edge": int(max_long_edge),
        "pixel_thresholds": {k: float(v) for k, v in pixel_thresholds.items()},
        "area_thresholds": {k: float(v) for k, v in area_thresholds.items()},
        "model_state_dict": model.state_dict(),
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata
    torch.save(payload, path)


def load_lesion_checkpoint(
    path: Path = DEFAULT_LESION_MODEL_PATH,
    device: str | torch.device = "cpu",
) -> tuple[PretrainedResNetUNet, Dict[str, Any]]:
    """Load trained U-Net checkpoint cleanly without internet access."""
    payload = torch.load(path, map_location=device, weights_only=False)
    lesion_names = payload.get("lesion_names", list(LESION_NAMES))
    model = PretrainedResNetUNet(num_classes=len(lesion_names), pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload


@torch.no_grad()
def predict_sliding_window(
    model: nn.Module,
    rgb_uint8: np.ndarray,
    patch_size: int = 512,
    stride: int = 384,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Predict full-resolution per-lesion probabilities using overlapping sliding windows."""
    dev = torch.device(device)
    model.eval()
    h, w = rgb_uint8.shape[:2]

    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    img_pad = np.pad(rgb_uint8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
    ph, pw = img_pad.shape[:2]

    ys = list(range(0, max(1, ph - patch_size + 1), stride))
    if ys[-1] + patch_size < ph:
        ys.append(ph - patch_size)
    xs = list(range(0, max(1, pw - patch_size + 1), stride))
    if xs[-1] + patch_size < pw:
        xs.append(pw - patch_size)

    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)

    # Smooth 2D cosine window avoids patch-seam artifacts.
    win_1d = np.hanning(patch_size + 2)[1:-1].astype(np.float32)
    win_2d = np.outer(win_1d, win_1d)
    win_2d = np.maximum(win_2d, 1e-3)

    num_classes = len(LESION_NAMES)
    prob_accum = np.zeros((num_classes, ph, pw), dtype=np.float32)
    weight_accum = np.zeros((1, ph, pw), dtype=np.float32)

    # Normalize full padded canvas once and run mini-batched patches for faster inference.
    norm_chw = np.transpose((img_pad.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1))
    coords = [(y0, x0) for y0 in ys for x0 in xs]
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(coords), batch_size):
            chunk = coords[start : start + batch_size]
            batch_np = np.stack(
                [norm_chw[:, y0 : y0 + patch_size, x0 : x0 + patch_size] for y0, x0 in chunk],
                axis=0,
            )
            inp = torch.from_numpy(batch_np).to(dev)
            probs_batch = torch.sigmoid(model(inp)).cpu().numpy()
            for (y0, x0), probs in zip(chunk, probs_batch):
                prob_accum[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += (
                    probs * win_2d[None, :, :]
                )
                weight_accum[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += win_2d[None, :, :]

    merged = prob_accum / np.maximum(weight_accum, 1e-6)
    return merged[:, :h, :w]


def render_lesion_overlay(
    base_rgb: Image.Image,
    prob_map: np.ndarray,
    show_haemorrhages: bool = True,
    show_hard_exudates: bool = True,
    pixel_thresholds: Optional[Dict[str, float]] = None,
    alpha: float = 0.55,
) -> Image.Image:
    """Blend active experimental lesion masks onto a copy of ``base_rgb``."""
    thresh_map = pixel_thresholds or {"Haemorrhages": 0.5, "Hard Exudates": 0.5}
    arr = np.asarray(base_rgb.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]

    # Resize probability maps if display image size differs from inference resolution.
    colors = [
        ("Haemorrhages", show_haemorrhages, np.array([220.0, 38.0, 38.0], dtype=np.float32)),
        ("Hard Exudates", show_hard_exudates, np.array([250.0, 204.0, 21.0], dtype=np.float32)),
    ]

    for ch_idx, (name, enabled, color_rgb) in enumerate(colors):
        if not enabled or ch_idx >= prob_map.shape[0]:
            continue
        p = prob_map[ch_idx]
        if p.shape != (h, w):
            p_img = Image.fromarray((np.clip(p, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
            p = np.asarray(p_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        t = float(thresh_map.get(name, 0.5))
        mask = (p >= t).astype(np.float32)[:, :, None]
        arr = arr * (1.0 - alpha * mask) + color_rgb[None, None, :] * (alpha * mask)

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
