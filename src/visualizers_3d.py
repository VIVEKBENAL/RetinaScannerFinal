"""Offline Plotly visualizers for 3D retinal lesion mapping and test performance landscapes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from PIL import Image
from scipy import ndimage

from src.config import ARTIFACTS_DIR, EVAL_METRICS_PATH

DEFAULT_TEST_PREDICTIONS_PATH = ARTIFACTS_DIR / "test_predictions.json"
DEFAULT_IDRID_METRICS_PATH = ARTIFACTS_DIR / "idrid_eval_metrics.json"
DEFAULT_IDRID_PR_CURVES_PATH = ARTIFACTS_DIR / "idrid_pr_curves.json"

_DEFAULT_PIX_THRESH = {"Haemorrhages": 0.5, "Hard Exudates": 0.5}


@dataclass(frozen=True)
class LesionRegionStats:
    """Connected-component counts, retinal area %, and quadrant distribution for one lesion type."""

    lesion_name: str
    region_count: int
    retina_area_pct: float
    quadrant_pcts: Dict[str, float]


def _estimate_retina_mask(base_rgb: Image.Image, target_hw: Tuple[int, int]) -> np.ndarray:
    """Build boolean mask of non-black fundus area resized to ``target_hw`` (H, W)."""
    th, tw = target_hw
    resized = base_rgb.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)
    mask = np.max(arr, axis=2) > 10
    if not np.any(mask):
        return np.ones((th, tw), dtype=bool)
    return mask


def compute_lesion_summary_stats(
    prob_map: np.ndarray,
    base_rgb: Image.Image,
    pixel_thresholds: Optional[Mapping[str, float]] = None,
) -> Dict[str, LesionRegionStats]:
    """Compute detected regions, retinal area %, and quadrant distribution per lesion type."""
    thresh = dict(pixel_thresholds or _DEFAULT_PIX_THRESH)
    h, w = int(prob_map.shape[1]), int(prob_map.shape[2])
    retina_mask = _estimate_retina_mask(base_rgb, (h, w))
    retina_pixels = max(int(np.sum(retina_mask)), 1)

    cy, cx = h // 2, w // 2
    q_slices = {
        "upper_left": (slice(0, cy), slice(0, cx)),
        "upper_right": (slice(0, cy), slice(cx, w)),
        "lower_left": (slice(cy, h), slice(0, cx)),
        "lower_right": (slice(cy, h), slice(cx, w)),
    }
    structure = np.ones((3, 3), dtype=int)

    stats: Dict[str, LesionRegionStats] = {}
    for idx, name in enumerate(("Haemorrhages", "Hard Exudates")):
        if idx >= prob_map.shape[0]:
            continue
        p = prob_map[idx]
        t_val = float(thresh.get(name, 0.5))
        binary = (p >= t_val) & retina_mask
        _, num_regions = ndimage.label(binary, structure=structure)
        total_lesion_px = int(np.sum(binary))
        area_pct = (float(total_lesion_px) / float(retina_pixels)) * 100.0

        quad_pcts: Dict[str, float] = {}
        for q_name, (ys, xs) in q_slices.items():
            if total_lesion_px > 0:
                q_px = int(np.sum(binary[ys, xs]))
                quad_pcts[q_name] = (float(q_px) / float(total_lesion_px)) * 100.0
            else:
                quad_pcts[q_name] = 0.0

        stats[name] = LesionRegionStats(
            lesion_name=name,
            region_count=int(num_regions),
            retina_area_pct=area_pct,
            quadrant_pcts=quad_pcts,
        )
    return stats


def _resize_prob_channel(prob_2d: np.ndarray, grid_size: int) -> np.ndarray:
    img = Image.fromarray(
        (np.clip(prob_2d, 0.0, 1.0) * 255.0).astype(np.uint8),
        mode="L",
    )
    resized = img.resize((grid_size, grid_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def build_3d_lesion_bowl_figure(
    photo_rgb: Image.Image,
    prob_map: Optional[np.ndarray] = None,
    pixel_thresholds: Optional[Mapping[str, float]] = None,
    show_haemorrhages: bool = True,
    show_hard_exudates: bool = True,
    grid_size: int = 104,
    hover_retina_label: str = "Fundus surface",
    hover_haem_label: str = "Haemorrhages",
    hover_exud_label: str = "Hard exudates",
) -> go.Figure:
    """Map fundus photo and flush lesion estimates onto a curved concave 3D bowl."""
    n = int(max(32, min(grid_size, 144)))
    small_rgb = np.asarray(
        photo_rgb.convert("RGB").resize((n, n), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    xs = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    # Top image row (y_idx=0) maps to +1.0 so the retina keeps upright orientation in 3D.
    ys = np.linspace(1.0, -1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    r2 = xx * xx + yy * yy
    # Pure illustrative curved bowl surface clipped at unit rim; lesions stay on exact same Z.
    zz = 0.36 * (np.minimum(r2, 1.0) - 1.0)

    thresh = dict(pixel_thresholds or _DEFAULT_PIX_THRESH)
    colors = small_rgb.copy()
    haem_mask = np.zeros((n, n), dtype=bool)
    exud_mask = np.zeros((n, n), dtype=bool)

    if prob_map is not None:
        if show_haemorrhages and prob_map.shape[0] >= 1:
            p_he = _resize_prob_channel(prob_map[0], n)
            haem_mask = p_he >= float(thresh.get("Haemorrhages", 0.5))
            alpha_he = 0.72
            colors[haem_mask] = (1.0 - alpha_he) * colors[haem_mask] + alpha_he * np.array(
                [239.0, 68.0, 68.0], dtype=np.float32
            )
        if show_hard_exudates and prob_map.shape[0] >= 2:
            p_ex = _resize_prob_channel(prob_map[1], n)
            exud_mask = p_ex >= float(thresh.get("Hard Exudates", 0.5))
            alpha_ex = 0.78
            colors[exud_mask] = (1.0 - alpha_ex) * colors[exud_mask] + alpha_ex * np.array(
                [250.0, 204.0, 21.0], dtype=np.float32
            )

    colors_u8 = np.clip(np.round(colors), 0, 255).astype(np.uint8)
    flat_rgb = colors_u8.reshape(-1, 3)
    vertex_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in flat_rgb]

    flat_haem = haem_mask.ravel()
    flat_exud = exud_mask.ravel()
    hover_texts: List[str] = []
    for k in range(len(vertex_colors)):
        parts = []
        if flat_haem[k]:
            parts.append(hover_haem_label)
        if flat_exud[k]:
            parts.append(hover_exud_label)
        hover_texts.append(", ".join(parts) if parts else hover_retina_label)

    # Triangulate grid quads only inside the circular retinal disk (r^2 <= 1.02).
    idx_grid = np.arange(n * n, dtype=np.int32).reshape(n, n)
    tl = idx_grid[:-1, :-1]
    tr = idx_grid[:-1, 1:]
    bl = idx_grid[1:, :-1]
    br = idx_grid[1:, 1:]

    inside = r2 <= 1.02
    quad_ok = inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]
    tl_v = tl[quad_ok]
    tr_v = tr[quad_ok]
    bl_v = bl[quad_ok]
    br_v = br[quad_ok]

    tri_i = np.concatenate([tl_v, tr_v])
    tri_j = np.concatenate([bl_v, bl_v])
    tri_k = np.concatenate([tr_v, br_v])

    mesh = go.Mesh3d(
        x=xx.ravel(),
        y=yy.ravel(),
        z=zz.ravel(),
        i=tri_i,
        j=tri_j,
        k=tri_k,
        vertexcolor=vertex_colors,
        hoverinfo="text",
        text=hover_texts,
        lighting=dict(ambient=0.90, diffuse=0.22, specular=0.05, roughness=0.9),
        flatshading=False,
        name=hover_retina_label,
    )

    fig = go.Figure(data=[mesh])
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=4, b=4),
        paper_bgcolor="#ffffff",
        scene=dict(
            bgcolor="#0f172a",
            dragmode="orbit",
            aspectmode="data",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=0.0, y=-1.65, z=1.55), up=dict(x=0.0, y=1.0, z=0.0)),
        ),
    )
    return fig


def load_saved_referral_predictions(
    path: Path = DEFAULT_TEST_PREDICTIONS_PATH,
) -> Optional[Dict[str, Any]]:
    """Load saved per-image referral test labels and probabilities if available on disk."""
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        y_true = np.asarray(raw["y_true"], dtype=np.int64)
        y_prob = np.asarray(raw["y_prob"], dtype=np.float64)
        if y_true.ndim != 1 or y_prob.ndim != 1 or len(y_true) == 0 or len(y_true) != len(y_prob):
            return None
        if int(np.sum(y_true == 1)) == 0 or int(np.sum(y_true == 0)) == 0:
            return None
        return {
            "y_true": y_true,
            "y_prob": y_prob,
            "dataset": str(raw.get("dataset", "APTOS 2019")),
            "test_samples": int(raw.get("test_samples", len(y_true))),
        }
    except Exception:  # noqa: BLE001
        return None


def compute_performance_landscape(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_thresholds: int = 51,
    n_weights: int = 17,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Z(x, y) = 1 - (y * FNR(x) + (1 - y) * FPR(x)) surface without smoothing."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    pos = max(int(np.sum(y_t == 1)), 1)
    neg = max(int(np.sum(y_t == 0)), 1)

    thresholds = np.linspace(0.0, 1.0, n_thresholds, dtype=np.float64)
    weights = np.linspace(0.1, 0.9, n_weights, dtype=np.float64)

    fnr = np.empty(len(thresholds), dtype=np.float64)
    fpr = np.empty(len(thresholds), dtype=np.float64)
    is_pos = y_t == 1
    is_neg = y_t == 0

    for idx, t_val in enumerate(thresholds):
        fnr[idx] = float(np.sum(is_pos & (y_p < t_val))) / float(pos)
        fpr[idx] = float(np.sum(is_neg & (y_p >= t_val))) / float(neg)

    # Rows = weights (y), Columns = thresholds (x).
    z_grid = 1.0 - (weights[:, None] * fnr[None, :] + (1.0 - weights[:, None]) * fpr[None, :])
    return thresholds, weights, z_grid


def build_performance_landscape_figure(
    thresholds: np.ndarray,
    weights: np.ndarray,
    z_grid: np.ndarray,
    app_threshold: float,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    image_score: Optional[float] = None,
    x_label: str = "Decision threshold",
    y_label: str = "Missed-case weight",
    z_label: str = "Score (1 - weighted error)",
    threshold_label: str = "App threshold",
    image_score_label: str = "This image score (X-axis only)",
) -> go.Figure:
    """Render glowing blue spacetime wireframe landscape on dark navy without distorting Z."""
    surface = go.Surface(
        x=thresholds,
        y=weights,
        z=z_grid,
        colorscale=[
            [0.0, "#04091e"],
            [0.5, "#0a2463"],
            [0.82, "#0369a1"],
            [1.0, "#38bdf8"],
        ],
        cmin=float(np.min(z_grid)),
        cmax=float(np.max(z_grid)),
        opacity=0.36,
        showscale=False,
        hovertemplate=(
            f"{x_label}: %{{x:.2f}}<br>"
            f"{y_label}: %{{y:.2f}}<br>"
            f"{z_label}: %{{z:.4f}}<extra></extra>"
        ),
    )

    # Build explicit wireframe ribs colored by Z so grid lines glow brighter toward peak.
    wx: List[Optional[float]] = []
    wy: List[Optional[float]] = []
    wz: List[Optional[float]] = []
    for yi, yv in enumerate(weights):
        wx.extend(thresholds.tolist() + [None])
        wy.extend([float(yv)] * len(thresholds) + [None])
        wz.extend(z_grid[yi, :].tolist() + [None])

    step_x = max(1, len(thresholds) // 25)
    for xi in range(0, len(thresholds), step_x):
        xv = float(thresholds[xi])
        wx.extend([xv] * len(weights) + [None])
        wy.extend(weights.tolist() + [None])
        wz.extend(z_grid[:, xi].tolist() + [None])

    wire_colors = [v if v is not None else float(np.min(z_grid)) for v in wz]
    wireframe = go.Scatter3d(
        x=wx,
        y=wy,
        z=wz,
        mode="lines",
        line=dict(
            color=wire_colors,
            colorscale=[
                [0.0, "#172554"],
                [0.55, "#1d4ed8"],
                [0.82, "#0ea5e9"],
                [0.95, "#38bdf8"],
                [1.0, "#e0f2fe"],
            ],
            cmin=float(np.min(z_grid)),
            cmax=float(np.max(z_grid)),
            width=2.6,
        ),
        hoverinfo="skip",
        showlegend=False,
    )

    # Bright line along the app's actual decision threshold.
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    pos = max(int(np.sum(y_t == 1)), 1)
    neg = max(int(np.sum(y_t == 0)), 1)
    fnr_t = float(np.sum((y_t == 1) & (y_p < app_threshold))) / float(pos)
    fpr_t = float(np.sum((y_t == 0) & (y_p >= app_threshold))) / float(neg)
    z_thresh = 1.0 - (weights * fnr_t + (1.0 - weights) * fpr_t)

    thresh_line = go.Scatter3d(
        x=[float(app_threshold)] * len(weights),
        y=weights.tolist(),
        z=z_thresh.tolist(),
        mode="lines",
        line=dict(color="#f8fafc", width=6),
        name=threshold_label,
        hovertemplate=(
            f"{threshold_label}<br>"
            f"{x_label}: {app_threshold:.4f}<br>"
            f"{y_label}: %{{y:.2f}}<br>"
            f"{z_label}: %{{z:.4f}}<extra></extra>"
        ),
    )

    traces: List[Any] = [surface, wireframe, thresh_line]

    # Current image's score marker strictly on the X-axis only (baseline y=0.1, z=0.0).
    if image_score is not None:
        score_marker = go.Scatter3d(
            x=[float(image_score)],
            y=[0.1],
            z=[0.0],
            mode="markers",
            marker=dict(
                size=7,
                symbol="diamond",
                color="#facc15",
                line=dict(color="#ffffff", width=1.5),
            ),
            name=image_score_label,
            hovertemplate=f"{image_score_label}: {image_score:.3f}<extra></extra>",
        )
        traces.append(score_marker)

    axis_style = dict(
        backgroundcolor="#040817",
        gridcolor="#1e293b",
        zerolinecolor="#334155",
        showbackground=True,
        color="#94a3b8",
        tickfont=dict(color="#cbd5e1", size=10),
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        height=430,
        margin=dict(l=0, r=0, t=8, b=8),
        paper_bgcolor="#040817",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            font=dict(color="#e2e8f0", size=11),
            bgcolor="rgba(4, 8, 23, 0.72)",
        ),
        scene=dict(
            bgcolor="#040817",
            dragmode="orbit",
            aspectmode="cube",
            xaxis=dict(
                title=dict(text=x_label, font=dict(color="#e2e8f0", size=11)),
                range=[0.0, 1.0],
                **axis_style,
            ),
            yaxis=dict(
                title=dict(text=y_label, font=dict(color="#e2e8f0", size=11)),
                range=[0.1, 0.9],
                **axis_style,
            ),
            zaxis=dict(
                title=dict(text=z_label, font=dict(color="#e2e8f0", size=11)),
                range=[0.0, 1.0],
                **axis_style,
            ),
            camera=dict(eye=dict(x=1.45, y=-1.55, z=0.95)),
        ),
    )
    return fig


def load_saved_eval_metrics(path: Path = EVAL_METRICS_PATH) -> Optional[Dict[str, Any]]:
    """Read saved referral test metrics from disk if present."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def load_saved_idrid_metrics(path: Path = DEFAULT_IDRID_METRICS_PATH) -> Optional[Dict[str, Any]]:
    """Read saved IDRiD lesion evaluation metrics from disk if present."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def load_saved_idrid_pr_curves(
    curves_path: Path = DEFAULT_IDRID_PR_CURVES_PATH,
    fallback_metrics_path: Path = DEFAULT_IDRID_METRICS_PATH,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Read saved IDRiD PR curves from ``idrid_pr_curves.json`` or ``idrid_eval_metrics.json``."""
    for cand in (curves_path, fallback_metrics_path):
        if not cand.exists():
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            block = data.get("pr_curves", data) if isinstance(data, dict) else None
            if not isinstance(block, dict):
                continue
            valid: Dict[str, Dict[str, Any]] = {}
            for name in ("Haemorrhages", "Hard Exudates"):
                entry = block.get(name)
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("recall"), list)
                    and isinstance(entry.get("precision"), list)
                    and len(entry["recall"]) >= 2
                    and len(entry["recall"]) == len(entry["precision"])
                ):
                    valid[name] = entry
            if valid:
                return valid
        except Exception:  # noqa: BLE001
            continue
    return None


def build_lesion_bar_figure(
    idrid_metrics: Mapping[str, Any],
    haem_label: str = "Haemorrhages",
    exud_label: str = "Hard exudates",
    dice_label: str = "Dice",
    pr_auc_label: str = "PR-AUC",
    score_label: str = "Score",
) -> Optional[go.Figure]:
    """Build grouped bar chart of measured IDRiD test Dice and PR-AUC scores."""
    tm = idrid_metrics.get("test_metrics")
    if not isinstance(tm, dict):
        return None

    he = tm.get("Haemorrhages")
    ex = tm.get("Hard Exudates")
    if not isinstance(he, dict) or not isinstance(ex, dict):
        return None

    he_dice, he_pr = he.get("dice"), he.get("pr_auc")
    ex_dice, ex_pr = ex.get("dice"), ex.get("pr_auc")
    if any(v is None for v in (he_dice, he_pr, ex_dice, ex_pr)):
        return None

    categories = [haem_label, exud_label]
    fig = go.Figure(
        data=[
            go.Bar(
                name=dice_label,
                x=categories,
                y=[float(he_dice), float(ex_dice)],
                text=[f"{float(he_dice):.4f}", f"{float(ex_dice):.4f}"],
                textposition="outside",
                marker_color="#2563eb",
            ),
            go.Bar(
                name=pr_auc_label,
                x=categories,
                y=[float(he_pr), float(ex_pr)],
                text=[f"{float(he_pr):.4f}", f"{float(ex_pr):.4f}"],
                textposition="outside",
                marker_color="#0ea5e9",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        height=290,
        margin=dict(l=20, r=12, t=34, b=28),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        yaxis=dict(range=[0.0, 1.12], title=score_label, gridcolor="#e5e7eb"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return fig


def build_lesion_pr_curve_figure(
    pr_curves: Mapping[str, Mapping[str, Any]],
    haem_label: str = "Haemorrhages",
    exud_label: str = "Hard exudates",
    recall_label: str = "Recall",
    precision_label: str = "Precision",
) -> Optional[go.Figure]:
    """Plot measured IDRiD test precision-recall curves for haemorrhages and hard exudates."""
    traces: List[go.Scatter] = []
    configs = (
        ("Haemorrhages", haem_label, "#dc2626"),
        ("Hard Exudates", exud_label, "#ca8a04"),
    )
    for key, label, color in configs:
        entry = pr_curves.get(key)
        if not entry:
            continue
        rec = [float(x) for x in entry["recall"]]
        prec = [float(y) for y in entry["precision"]]
        auc = entry.get("pr_auc")
        name = f"{label} (PR-AUC={float(auc):.4f})" if auc is not None else label
        traces.append(
            go.Scatter(
                x=rec,
                y=prec,
                mode="lines",
                name=name,
                line=dict(color=color, width=2.5),
            )
        )
    if not traces:
        return None

    fig = go.Figure(data=traces)
    fig.update_layout(
        height=310,
        margin=dict(l=24, r=12, t=20, b=32),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis=dict(title=recall_label, range=[0.0, 1.0], gridcolor="#e5e7eb"),
        yaxis=dict(title=precision_label, range=[0.0, 1.04], gridcolor="#e5e7eb"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return fig
