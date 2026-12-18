"""Image preprocessing, normalization, and input quality checks for fundus photos."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps

from src.config import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE


@dataclass(frozen=True)
class QualityCheckResult:
    """Result of pre-screening an uploaded image for usability and retinal traits."""

    accepted: bool
    reason: str
    width: int
    height: int
    brightness: float
    blur_score: float
    red_blue_ratio: float


def load_rgb_image(source: Path | bytes) -> Image.Image:
    """Decode an image from a file path or raw bytes into an EXIF-corrected RGB PIL image."""
    if isinstance(source, (bytes, bytearray)):
        stream = BytesIO(bytes(source))
        with Image.open(stream) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    with Image.open(source) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def crop_black_borders(image: Image.Image, tolerance: int = 10) -> Image.Image:
    """Crop outer dark margins around the circular retinal field of view."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return image

    mask = np.max(arr[:, :, :3], axis=2) > tolerance
    if not np.any(mask):
        return image

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y_min, y_max = int(np.argmax(rows)), int(len(rows) - 1 - np.argmax(rows[::-1]))
    x_min, x_max = int(np.argmax(cols)), int(len(cols) - 1 - np.argmax(cols[::-1]))

    crop_h = y_max - y_min + 1
    crop_w = x_max - x_min + 1
    orig_h, orig_w = arr.shape[:2]

    # Guard against stray bright noise pixels collapsing the crop to a tiny region.
    if crop_h < orig_h * 0.15 or crop_w < orig_w * 0.15:
        return image

    return image.crop((x_min, y_min, x_max + 1, y_max + 1))


def pad_to_square(image: Image.Image, fill_color: Tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    """Pad an image symmetrically with black borders so resizing keeps aspect ratio."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill_color)
    offset = ((side - w) // 2, (side - h) // 2)
    canvas.paste(image, offset)
    return canvas


def preprocess_fundus_pil(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """Crop black borders, pad to square, and resize to target model dimensions."""
    cropped = crop_black_borders(image)
    squared = pad_to_square(cropped)
    return squared.resize((size, size), Image.Resampling.BILINEAR)


def to_normalized_chw(image: Image.Image) -> np.ndarray:
    """Convert an RGB PIL image to float32 CHW array normalized with ImageNet statistics."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    return np.transpose(norm, (2, 0, 1))


def _laplacian_variance(gray_arr: np.ndarray) -> float:
    """Compute 4-neighbor Laplacian variance as a fast, resolution-consistent blur metric."""
    padded = np.pad(gray_arr, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * gray_arr
    )
    return float(np.var(lap))


def check_image_quality(
    image: Image.Image,
    min_dim: int = 128,
    min_brightness: float = 22.0,
    min_blur_score: float = 12.0,
    min_red_blue_ratio: float = 1.25,
) -> QualityCheckResult:
    """Reject images that are too small, too dark, too blurry, or clearly not fundus photos."""
    w, h = image.size
    if min(w, h) < min_dim:
        return QualityCheckResult(
            accepted=False,
            reason=f"Image resolution ({w}x{h}) is too small. Please upload a clearer fundus photo.",
            width=w,
            height=h,
            brightness=0.0,
            blur_score=0.0,
            red_blue_ratio=0.0,
        )

    cropped = crop_black_borders(image)
    resized = pad_to_square(cropped).resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    # Measure luminance and color on active retinal foreground (ignoring dark corner masks).
    fg_mask = np.max(arr, axis=2) > 12.0
    fg_fraction = float(np.mean(fg_mask))
    if fg_fraction < 0.15:
        return QualityCheckResult(
            accepted=False,
            reason="Image is mostly black or too dark to evaluate.",
            width=w,
            height=h,
            brightness=float(np.mean(arr)),
            blur_score=0.0,
            red_blue_ratio=0.0,
        )

    fg_pixels = arr[fg_mask]
    r_mean = float(np.mean(fg_pixels[:, 0]))
    g_mean = float(np.mean(fg_pixels[:, 1]))
    b_mean = float(np.mean(fg_pixels[:, 2]))
    brightness = 0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean
    red_blue_ratio = r_mean / max(b_mean, 1.0)

    if brightness < min_brightness:
        return QualityCheckResult(
            accepted=False,
            reason="Image is too dark. Please upload a properly illuminated fundus photo.",
            width=w,
            height=h,
            brightness=brightness,
            blur_score=0.0,
            red_blue_ratio=red_blue_ratio,
        )

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    # Focus blur measurement on the central retinal area to avoid border edges inflating sharpness.
    center_gray = gray[48:208, 48:208]
    blur_score = _laplacian_variance(center_gray)

    if blur_score < min_blur_score:
        return QualityCheckResult(
            accepted=False,
            reason="Image appears too blurry. Please upload an in-focus fundus camera image.",
            width=w,
            height=h,
            brightness=brightness,
            blur_score=blur_score,
            red_blue_ratio=red_blue_ratio,
        )

    # Heuristic non-retina check: reject grayscale, blue/cool, over-bright white, or extreme UI images.
    white_fraction = float(np.mean(np.min(fg_pixels, axis=1) > 235.0))
    color_spread = max(abs(r_mean - g_mean), abs(r_mean - b_mean), abs(g_mean - b_mean))
    is_warm_retinal_tone = (
        r_mean >= g_mean * 0.98
        and red_blue_ratio >= min_red_blue_ratio
        and color_spread >= 10.0
        and white_fraction < 0.40
    )

    if not is_warm_retinal_tone:
        return QualityCheckResult(
            accepted=False,
            reason=(
                "This does not look like a retinal fundus camera image. "
                "Please upload a colour fundus photograph (ordinary eye or phone photos will not work)."
            ),
            width=w,
            height=h,
            brightness=brightness,
            blur_score=blur_score,
            red_blue_ratio=red_blue_ratio,
        )

    return QualityCheckResult(
        accepted=True,
        reason="Image passed basic quality and fundus appearance checks.",
        width=w,
        height=h,
        brightness=brightness,
        blur_score=blur_score,
        red_blue_ratio=red_blue_ratio,
    )
