"""Unit tests for Stage 4 Grad-CAM, in-memory screening, and Streamlit app logic."""

from __future__ import annotations

import ast
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from streamlit.testing.v1 import AppTest

import app as app_module
from src.config import IMAGE_SIZE
from src.gradcam import generate_gradcam
from src.inference import screen_uploaded_bytes
from src.model import build_efficientnet_b0


def _make_fundus_bytes(
    blur_radius: float = 0.0,
    brightness_scale: float = 1.0,
    blue_mode: bool = False,
) -> bytes:
    img = Image.new("RGB", (256, 256), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    if blue_mode:
        draw.rectangle((10, 10, 246, 246), fill=(30, 100, 220))
        for x in range(30, 220, 30):
            draw.rectangle((x, 40, x + 10, 200), fill=(15, 40, 140))
    else:
        fill = (
            int(180 * brightness_scale),
            int(85 * brightness_scale),
            int(35 * brightness_scale),
        )
        draw.ellipse((20, 20, 236, 236), fill=fill)
        draw.ellipse(
            (104, 110, 138, 144),
            fill=(
                int(235 * brightness_scale),
                int(185 * brightness_scale),
                int(95 * brightness_scale),
            ),
        )
        vessel = (
            int(90 * brightness_scale),
            int(25 * brightness_scale),
            int(15 * brightness_scale),
        )
        for dy in (-45, -18, 18, 45):
            draw.line([(120, 128), (165, 128 + dy), (215, 128 + int(dy * 1.3))], fill=vessel, width=3)
            draw.line([(120, 128), (75, 128 - dy), (40, 128 - int(dy * 1.2))], fill=vessel, width=3)

    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_gradcam_returns_valid_overlay_and_cleans_hooks() -> None:
    model = build_efficientnet_b0(pretrained=False)
    img = Image.open(BytesIO(_make_fundus_bytes())).convert("RGB")
    prob, processed, overlay, heatmap = generate_gradcam(model, img, device="cpu")

    assert 0.0 <= prob <= 1.0
    assert processed.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert overlay.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert heatmap.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
    # Hooks must be removed after inference so repeated calls do not leak.
    assert len(model.features[-1]._forward_hooks) == 0
    assert len(model.features[-1]._backward_hooks) == 0


def test_screen_uploaded_bytes_quality_gates_and_no_disk_storage(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = build_efficientnet_b0(pretrained=False)

    # Dark / blurry / non-retina rejected before inference.
    assert screen_uploaded_bytes(_make_fundus_bytes(brightness_scale=0.05), model, 0.5, 0.3).accepted is False
    assert screen_uploaded_bytes(_make_fundus_bytes(blur_radius=6.0), model, 0.5, 0.3).accepted is False
    assert screen_uploaded_bytes(_make_fundus_bytes(blue_mode=True), model, 0.5, 0.3).accepted is False
    assert screen_uploaded_bytes(b"corrupt-image", model, 0.5, 0.3).accepted is False

    # Valid fundus accepted with 3-way label & Grad-CAM.
    ok_res = screen_uploaded_bytes(_make_fundus_bytes(), model, threshold_refer=0.99, threshold_low=0.01)
    assert ok_res.accepted is True
    assert ok_res.decision_label in {
        "Refer to eye doctor",
        "No referable signs detected",
        "Unsure",
    }
    assert ok_res.gradcam_overlay is not None
    # Verify nothing was written to tmp_path during screening.
    assert list(tmp_path.iterdir()) == []


def test_streamlit_app_renders_minimal_ui_without_crashing() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    rendered_markdown = "\n".join(el.value for el in at.markdown)
    assert "Retina Screening" in rendered_markdown
    assert "Upload a fundus camera photo." in rendered_markdown
    # Raw JSON block and large yellow warning banners must not appear.
    assert len(at.json) == 0
    assert "disclaimer-box" not in rendered_markdown
    expander_labels = [e.label for e in at.expander]
    assert "Clinical context (optional)" in expander_labels
    assert "Details" in expander_labels
    assert app_module.DECISION_HEADINGS == {
        "refer": ("Refer", "accent-refer"),
        "no_referral": ("No referable signs", "accent-clear"),
        "unsure": ("Unsure", "accent-unsure"),
    }
    assert (
        app_module.RESULT_NOTE
        == "Screening aid, not a diagnosis. People with diabetes still need regular eye exams."
    )


def test_kaggle_notebook_is_valid_json_and_python_syntax() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_kaggle.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    full_source = "\n\n".join("".join(c["source"]) for c in code_cells)
    ast.parse(full_source)
    assert "/kaggle/input" in full_source
    assert "/kaggle/working" in full_source
    assert "kaggle competitions download" not in full_source.lower()
