"""Stage 4: In-memory screening inference pipeline for uploaded images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.config import IMAGE_SIZE
from src.evaluate import classify_screening_score
from src.gradcam import generate_gradcam
from src.preprocess import QualityCheckResult, check_image_quality, load_rgb_image


@dataclass
class ScreeningResult:
    """Complete in-memory screening outcome for one uploaded image."""

    accepted: bool
    quality: Optional[QualityCheckResult]
    decision_label: str
    risk_band: str
    probability: Optional[float]
    processed_image: Optional[Image.Image]
    gradcam_overlay: Optional[Image.Image]
    error_message: str = ""


def screen_uploaded_bytes(
    raw_bytes: bytes,
    model: nn.Module,
    threshold_refer: float,
    threshold_low: float,
    image_size: int = IMAGE_SIZE,
    device: torch.device | str = "cpu",
) -> ScreeningResult:
    """Run quality gates, classification, and Grad-CAM purely in memory."""
    try:
        rgb = load_rgb_image(raw_bytes)
    except Exception:  # noqa: BLE001 - present clean user-facing error on corrupt upload
        return ScreeningResult(
            accepted=False,
            quality=None,
            decision_label="Rejected",
            risk_band="rejected",
            probability=None,
            processed_image=None,
            gradcam_overlay=None,
            error_message="Could not read this file as an image. Please upload a PNG or JPG photo.",
        )

    quality = check_image_quality(rgb)
    if not quality.accepted:
        return ScreeningResult(
            accepted=False,
            quality=quality,
            decision_label="Rejected",
            risk_band="rejected",
            probability=None,
            processed_image=None,
            gradcam_overlay=None,
            error_message=quality.reason,
        )

    prob, processed, overlay, _ = generate_gradcam(
        model=model,
        image=rgb,
        device=device,
        image_size=image_size,
    )
    label, band = classify_screening_score(prob, threshold_refer, threshold_low)
    return ScreeningResult(
        accepted=True,
        quality=quality,
        decision_label=label,
        risk_band=band,
        probability=float(np.clip(prob, 0.0, 1.0)),
        processed_image=processed,
        gradcam_overlay=overlay,
    )
