"""Unit tests for offline 3D Lesion View, Performance Landscape, and IDRiD chart builders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from src.visualizers_3d import (
    build_3d_lesion_bowl_figure,
    build_lesion_bar_figure,
    build_lesion_pr_curve_figure,
    build_performance_landscape_figure,
    compute_lesion_summary_stats,
    compute_performance_landscape,
    load_saved_idrid_metrics,
    load_saved_idrid_pr_curves,
    load_saved_referral_predictions,
)


def _synthetic_circle_fundus(size: int = 200) -> Image.Image:
    img = Image.new("RGB", (size, size), (0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((10, 10, size - 10, size - 10), fill=(180, 85, 35))
    return img


def test_compute_lesion_summary_stats_regions_area_and_quadrants() -> None:
    photo = _synthetic_circle_fundus(200)
    probs = np.zeros((2, 200, 200), dtype=np.float32)

    # Place two separate haemorrhage patches: one in Upper-Left (300 px), one in Lower-Right (100 px).
    probs[0, 40:60, 40:55] = 0.85  # 20*15 = 300 pixels inside UL
    probs[0, 130:140, 130:140] = 0.90  # 10*10 = 100 pixels inside LR
    # Empty hard exudates channel.

    stats = compute_lesion_summary_stats(
        prob_map=probs,
        base_rgb=photo,
        pixel_thresholds={"Haemorrhages": 0.5, "Hard Exudates": 0.5},
    )

    he = stats["Haemorrhages"]
    ex = stats["Hard Exudates"]

    assert he.region_count == 2
    assert he.quadrant_pcts["upper_left"] == 75.0
    assert he.quadrant_pcts["upper_right"] == 0.0
    assert he.quadrant_pcts["lower_left"] == 0.0
    assert he.quadrant_pcts["lower_right"] == 25.0
    assert 0.5 < he.retina_area_pct < 3.0  # denominator is circular retina pixels, not full square

    assert ex.region_count == 0
    assert ex.retina_area_pct == 0.0
    assert all(v == 0.0 for v in ex.quadrant_pcts.values())


def test_3d_lesion_bowl_is_curved_and_does_not_raise_lesions() -> None:
    photo = _synthetic_circle_fundus(128)
    probs = np.zeros((2, 128, 128), dtype=np.float32)
    probs[0, 30:50, 30:50] = 0.9
    probs[1, 60:80, 60:80] = 0.9

    fig_off = build_3d_lesion_bowl_figure(
        photo_rgb=photo,
        prob_map=probs,
        pixel_thresholds={"Haemorrhages": 0.2, "Hard Exudates": 0.2},
        show_haemorrhages=False,
        show_hard_exudates=False,
        grid_size=64,
    )
    fig_on = build_3d_lesion_bowl_figure(
        photo_rgb=photo,
        prob_map=probs,
        pixel_thresholds={"Haemorrhages": 0.2, "Hard Exudates": 0.2},
        show_haemorrhages=True,
        show_hard_exudates=True,
        grid_size=64,
    )
    fig_no_model = build_3d_lesion_bowl_figure(photo_rgb=photo, prob_map=None, grid_size=64)

    z_off = np.asarray(fig_off.data[0].z, dtype=np.float64)
    z_on = np.asarray(fig_on.data[0].z, dtype=np.float64)

    # Concave bowl shape: center is deeper than rim.
    assert float(z_off.min()) < -0.30
    assert abs(float(z_off.max())) < 0.05
    # Overlay changes vertex colors only; Z elevation MUST stay identical (no raised lesions).
    assert np.allclose(z_off, z_on)
    assert list(fig_off.data[0].vertexcolor) != list(fig_on.data[0].vertexcolor)
    assert len(fig_no_model.data) == 1


def test_performance_landscape_exact_formula_and_x_axis_score_marker() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_prob = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float64)

    thresholds, weights, z_grid = compute_performance_landscape(
        y_true=y_true,
        y_prob=y_prob,
        n_thresholds=11,  # step 0.1
        n_weights=9,  # step 0.1 from 0.1 to 0.9
    )

    assert np.isclose(thresholds[0], 0.0)
    assert np.isclose(thresholds[-1], 1.0)
    assert np.isclose(weights[0], 0.1)
    assert np.isclose(weights[-1], 0.9)

    # At threshold=0.5: FNR=0.0, FPR=0.0 -> Z=1.0 for every weight y (true peak).
    idx_t05 = int(np.argmin(np.abs(thresholds - 0.5)))
    assert np.allclose(z_grid[:, idx_t05], 1.0)

    # At threshold=0.2: y_pred=[0, 1, 1, 1], FNR=0.0, FPR=0.5 -> Z(0.2, y) = 1 - (1 - y)*0.5.
    idx_t02 = int(np.argmin(np.abs(thresholds - 0.2)))
    for yi, y_val in enumerate(weights):
        expected = 1.0 - (1.0 - y_val) * 0.5
        assert np.isclose(z_grid[yi, idx_t02], expected)

    fig = build_performance_landscape_figure(
        thresholds=thresholds,
        weights=weights,
        z_grid=z_grid,
        app_threshold=0.7783,
        y_true=y_true,
        y_prob=y_prob,
        image_score=0.642,
    )
    assert fig.layout.paper_bgcolor == "#040817"
    score_marker = fig.data[-1]
    assert list(score_marker.x) == [0.642]
    # Marker must stay on the X-axis only (baseline y=0.1, z=0.0), never floating on Z.
    assert list(score_marker.y) == [0.1]
    assert list(score_marker.z) == [0.0]


def test_missing_saved_curve_files_return_none_without_inventing_data(tmp_path: Path) -> None:
    assert load_saved_referral_predictions(tmp_path / "missing_preds.json") is None
    assert (
        load_saved_idrid_pr_curves(
            curves_path=tmp_path / "missing_pr.json",
            fallback_metrics_path=tmp_path / "missing_metrics.json",
        )
        is None
    )

    # Real saved idrid_eval_metrics.json builds the Dice & PR-AUC bar chart cleanly.
    idrid = load_saved_idrid_metrics()
    if idrid is not None:
        bar = build_lesion_bar_figure(idrid)
        assert bar is not None
        assert len(bar.data) == 2

    # When valid PR curves ARE saved, plot them accurately.
    pr_path = tmp_path / "idrid_pr_curves.json"
    pr_path.write_text(
        json.dumps(
            {
                "Haemorrhages": {"recall": [1.0, 0.5, 0.0], "precision": [0.2, 0.6, 1.0], "pr_auc": 0.55},
                "Hard Exudates": {"recall": [1.0, 0.6, 0.0], "precision": [0.3, 0.85, 1.0], "pr_auc": 0.81},
            }
        ),
        encoding="utf-8",
    )
    loaded_pr = load_saved_idrid_pr_curves(curves_path=pr_path, fallback_metrics_path=tmp_path / "none.json")
    assert loaded_pr is not None
    pr_fig = build_lesion_pr_curve_figure(loaded_pr)
    assert pr_fig is not None
    assert len(pr_fig.data) == 2


def test_app_renders_with_offline_plotly_and_survives_missing_lesion_model(
    monkeypatch,
) -> None:
    monkeypatch.setattr("app.DEFAULT_LESION_MODEL_PATH", Path("artifacts/does_not_exist.pt"))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception


def test_export_kaggle_notebook_is_valid_json_and_python_syntax() -> None:
    import ast

    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "export_test_curves_kaggle.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))
