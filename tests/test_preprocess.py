"""Unit tests for Stage 1 preprocessing and image quality checks."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.config import IMAGE_SIZE
from src.preprocess import (
    check_image_quality,
    crop_black_borders,
    preprocess_fundus_pil,
    to_normalized_chw,
)


def _make_synthetic_fundus(
    size: int = 256,
    margin: int = 0,
    brightness_scale: float = 1.0,
) -> Image.Image:
    """Create a synthetic fundus-like circular image with sharp vessel lines for tests."""
    total = size + 2 * margin
    img = Image.new("RGB", (total, total), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = cy = total // 2
    radius = size // 2 - 8
    fill = (
        int(180 * brightness_scale),
        int(85 * brightness_scale),
        int(35 * brightness_scale),
    )
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=fill)

    # Optic disc highlight.
    disc_fill = (
        int(235 * brightness_scale),
        int(185 * brightness_scale),
        int(95 * brightness_scale),
    )
    draw.ellipse((cx - 24, cy - 18, cx + 10, cy + 16), fill=disc_fill)

    # Crisp dark vessel arcs so Laplacian sharpness reflects real high-frequency detail.
    vessel = (
        int(90 * brightness_scale),
        int(25 * brightness_scale),
        int(15 * brightness_scale),
    )
    for angle_offset in (-45, -20, 15, 45, 70):
        draw.line(
            [
                (cx - 8, cy),
                (cx + 35, cy + angle_offset),
                (cx + radius - 16, cy + int(angle_offset * 1.4)),
            ],
            fill=vessel,
            width=3,
        )
        draw.line(
            [
                (cx - 8, cy),
                (cx - 45, cy - angle_offset),
                (cx - radius + 16, cy - int(angle_offset * 1.2)),
            ],
            fill=vessel,
            width=3,
        )
    return img


def test_crop_black_borders_removes_outer_padding() -> None:
    padded = _make_synthetic_fundus(size=200, margin=80)
    assert padded.size == (360, 360)

    cropped = crop_black_borders(padded)
    assert cropped.size[0] <= 200
    assert cropped.size[1] <= 200


def test_preprocess_fundus_pil_and_normalization_shape() -> None:
    padded = _make_synthetic_fundus(size=220, margin=50)
    processed = preprocess_fundus_pil(padded, size=IMAGE_SIZE)
    assert processed.size == (IMAGE_SIZE, IMAGE_SIZE)

    tensor_chw = to_normalized_chw(processed)
    assert tensor_chw.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor_chw.dtype == np.float32


def test_quality_accepts_sharp_warm_fundus() -> None:
    fundus = _make_synthetic_fundus(size=256, margin=20, brightness_scale=1.0)
    res = check_image_quality(fundus)
    assert res.accepted is True


def test_quality_rejects_dark_image() -> None:
    dark = _make_synthetic_fundus(size=256, margin=0, brightness_scale=0.05)
    res = check_image_quality(dark)
    assert res.accepted is False
    assert "dark" in res.reason.lower()


def test_quality_rejects_blurry_image() -> None:
    sharp = _make_synthetic_fundus(size=256, margin=0, brightness_scale=1.0)
    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=6.0))
    res = check_image_quality(blurry)
    assert res.accepted is False
    assert "blurry" in res.reason.lower()


def test_quality_rejects_non_retina_images() -> None:
    # White document-like background with dark lines.
    white_doc = Image.new("RGB", (256, 256), (250, 250, 250))
    d = ImageDraw.Draw(white_doc)
    for y in range(20, 230, 25):
        d.line([(20, y), (220, y)], fill=(30, 30, 30), width=3)
    res_doc = check_image_quality(white_doc)
    assert res_doc.accepted is False

    # Blue landscape/sky-like image with sharp bars.
    blue_img = Image.new("RGB", (256, 256), (40, 120, 220))
    db = ImageDraw.Draw(blue_img)
    for x in range(20, 230, 30):
        db.rectangle((x, 40, x + 10, 200), fill=(20, 60, 140))
    res_blue = check_image_quality(blue_img)
    assert res_blue.accepted is False
