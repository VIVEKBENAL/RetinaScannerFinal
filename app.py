"""Interactive Black (#000000), Burgundy (#6D001A), and White (#FFFFFF) Streamlit UI for diabetic retinopathy screening."""

from __future__ import annotations

import base64
import hashlib
import html
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from src.clinical_report import (
    DIABETES_TYPE_CODES,
    LAST_EXAM_CODES,
    SMOKING_CODES,
    SYMPTOM_CODES,
    YES_NO_CODES,
    DetailedReport,
    PatientContext,
    build_detailed_report,
    build_report_pdf_bytes,
)
from src.config import BEST_MODEL_PATH, EVAL_METRICS_PATH, IMAGE_SIZE
from src.i18n import (
    SUPPORTED_LANGUAGES,
    get_language_names,
    t,
    translate_rejection_reason,
)
from src.inference import screen_uploaded_bytes
from src.model import load_checkpoint
from src.preprocess import crop_black_borders, load_rgb_image, pad_to_square
from src.eye_model_3d import eye_model_figure
from src.visualizers_3d import (
    build_lesion_bar_figure,
    build_lesion_pr_curve_figure,
    build_performance_landscape_figure,
    compute_lesion_summary_stats,
    compute_performance_landscape,
    load_saved_eval_metrics,
    load_saved_idrid_metrics,
    load_saved_idrid_pr_curves,
    load_saved_referral_predictions,
)
from src.report_extract import (
    FIELD_SPECS,
    ReportExtractionBundle,
    ReportExtractionError,
    ReportUploadInput,
    apply_selected_fields_to_state,
    extract_reports,
    infer_report_mime_type,
)
from src.voice_ai import (
    VoiceAIError,
    VoiceTurnResult,
    ask_voice_assistant,
    build_sanitized_screening_context,
    build_spoken_results_summary,
    get_bcp47_tag,
    synthesize_speech_bytes,
)

try:
    from src.lesion_model import (
        DEFAULT_LESION_MODEL_PATH,
        load_lesion_checkpoint,
        render_lesion_overlay,
    )
    from src.lesion_train import extract_flagged_lesions, infer_lesion_overlays_from_pil

    _LESION_MODULE_AVAILABLE = True
except ImportError:
    DEFAULT_LESION_MODEL_PATH = None  # type: ignore[assignment]
    _LESION_MODULE_AVAILABLE = False

_INIT_LANG = (
    st.session_state.get("ui_lang", "en")
    if st.session_state.get("ui_lang") in SUPPORTED_LANGUAGES
    else "en"
)

st.set_page_config(
    page_title=t(_INIT_LANG, "app.page_title"),
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


# Black, Burgundy & White brand emblem
_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 38 24" fill="none">
  <path d="M2 12C6.8 4.5 12.2 2 19 2C25.8 2 31.2 4.5 36 12C31.2 19.5 25.8 22 19 22C12.2 22 6.8 19.5 2 12Z" stroke="#FFFFFF" stroke-width="1.6"/>
  <circle cx="19" cy="12" r="5" stroke="#FFFFFF" stroke-width="1.4"/>
  <circle cx="19" cy="12" r="2.2" fill="#6D001A"/>
</svg>"""
_LOGO_URI = _svg_data_uri(_LOGO_SVG)


def _stage_svg_uri(stage_idx: int) -> str:
    """Return Black/Burgundy/White SVG depicting diabetic retinopathy progression."""
    markers = ""
    if stage_idx == 1:
        markers = """
  <circle cx="152" cy="72" r="3.5" fill="#6D001A" stroke="#FFFFFF" stroke-width="0.9"/>
  <circle cx="188" cy="108" r="3.5" fill="#6D001A" stroke="#FFFFFF" stroke-width="0.9"/>
"""
    elif stage_idx == 2:
        markers = """
  <circle cx="144" cy="64" r="6.5" fill="#6D001A" fill-opacity="0.85" stroke="#FFFFFF" stroke-width="1"/>
  <circle cx="176" cy="112" r="7.5" fill="#6D001A" fill-opacity="0.85" stroke="#FFFFFF" stroke-width="1"/>
  <circle cx="222" cy="66" r="5" fill="#FFFFFF" stroke="#6D001A" stroke-width="1.4"/>
  <circle cx="212" cy="104" r="5.5" fill="#6D001A" stroke="#FFFFFF" stroke-width="1"/>
"""
    elif stage_idx == 3:
        markers = """
  <circle cx="164" cy="88" r="24" fill="#6D001A" fill-opacity="0.42" stroke="#FFFFFF" stroke-width="1.2" stroke-dasharray="3 3"/>
  <circle cx="158" cy="82" r="4.5" fill="#FFFFFF" stroke="#6D001A" stroke-width="1.4"/>
  <circle cx="174" cy="94" r="4" fill="#FFFFFF" stroke="#6D001A" stroke-width="1.4"/>
  <circle cx="150" cy="96" r="4" fill="#FFFFFF" stroke="#6D001A" stroke-width="1.4"/>
"""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 175" fill="none">
  <rect x="0.5" y="0.5" width="359" height="174" rx="16" fill="#000000" stroke="#2D2D32"/>
  <circle cx="180" cy="88" r="64" fill="#120408" stroke="#6D001A" stroke-width="1.4"/>
  <circle cx="206" cy="84" r="11" fill="#6D001A" fill-opacity="0.35" stroke="#FFFFFF" stroke-width="1.2"/>
  <path d="M206 84C186 70 164 60 132 58M206 84C184 98 162 112 132 116M206 84C222 70 232 62 240 56M206 84C224 100 234 110 242 118" stroke="#FFFFFF" stroke-opacity="0.65" stroke-width="1.25" stroke-linecap="round"/>
  <circle cx="164" cy="88" r="14" stroke="#FFFFFF" stroke-opacity="0.5" stroke-dasharray="2 3"/>
  {markers}
</svg>"""
    return _svg_data_uri(svg)


def _prepare_original_preview(raw_bytes: bytes, max_edge: int = 900) -> Image.Image:
    """Decode uploaded image once in memory and orient/cap resolution for fast crisp display."""
    with Image.open(BytesIO(raw_bytes)) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        w, h = rgb.size
        long_edge = max(w, h)
        if long_edge > max_edge:
            scale = max_edge / float(long_edge)
            rgb = rgb.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        return rgb.copy()


def _pil_to_data_uri(img: Image.Image) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_demo_fundus_bytes(rejected_mode: bool = False) -> bytes:
    """Create an in-memory synthetic fundus or non-fundus sample for instant live demos."""
    img = Image.new("RGB", (320, 320), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    if rejected_mode:
        # Deliberately blue/dark non-retina photo to demonstrate Step 2 quality rejection.
        draw.rectangle((12, 12, 308, 308), fill=(24, 70, 175))
        for x in range(30, 290, 34):
            draw.rectangle((x, 40, x + 12, 270), fill=(12, 32, 110))
        img = img.filter(ImageFilter.GaussianBlur(radius=4.5))
    else:
        draw.ellipse((20, 20, 300, 300), fill=(182, 86, 36))
        draw.ellipse((128, 138, 168, 178), fill=(236, 186, 98))
        for dy in (-58, -24, 24, 58):
            draw.line(
                [(148, 158), (208, 158 + dy), (274, 158 + int(dy * 1.25))],
                fill=(92, 24, 14),
                width=4,
            )
            draw.line(
                [(148, 158), (92, 158 - dy), (48, 158 - int(dy * 1.2))],
                fill=(92, 24, 14),
                width=4,
            )
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


INTERACTIVE_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500;1,600&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stDeployButton"],
[data-testid="stDecoration"],
header[data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
}

:root {
    --rs-charcoal: #6D001A;
    --rs-charcoal-deep: #4B0012;
    --rs-concrete: #E2E2E6;
    --rs-ash: #4A4A4F;
    --rs-mist: #FFFFFF;
    --rs-mist-card: #FFFFFF;
    --rs-mist-glass: rgba(109, 0, 26, 0.24);
    --rs-obsidian: #000000;
    --rs-on-dark: #FFFFFF;
}

html { scroll-behavior: smooth; }

body, .stApp, .stApp input, .stApp select, .stApp textarea {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--rs-obsidian);
}

.stApp p, .stApp li, .stApp label {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--rs-obsidian);
}

.rs-serif-accent {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-style: italic;
    font-weight: 600;
}

.stApp {
    background-color: var(--rs-mist);
}

.block-container {
    max-width: 1220px;
    padding: 1.15rem 2.2rem 5.5rem 2.2rem;
}

@keyframes rsFadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Sticky Black Top Navigation Bar */
[data-testid="stHorizontalBlock"]:has(.rs-nav-shell) {
    background: var(--rs-obsidian);
    border: 1px solid #242428;
    border-radius: 16px;
    padding: 0.55rem 1.15rem;
    margin-bottom: 2.05rem;
    box-shadow: 0 12px 26px rgba(0, 0, 0, 0.16);
    align-items: center !important;
}

.rs-nav-shell {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
}

.rs-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.rs-brand-logo { width: 32px; height: 22px; display: block; }

.rs-brand-name {
    font-family: 'Manrope', sans-serif !important;
    font-size: 1.05rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--rs-on-dark) !important;
    margin: 0;
}

.rs-nav-links {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    flex-wrap: wrap;
}

.rs-nav-link {
    text-decoration: none !important;
    font-size: 0.85rem;
    font-weight: 600;
    color: #D4D4D8 !important;
    padding: 0.42rem 0.78rem;
    border-radius: 10px;
    transition: background-color 0.2s ease, color 0.2s ease;
}

.rs-nav-link:hover {
    color: var(--rs-on-dark) !important;
    background: rgba(255, 255, 255, 0.12);
}

.rs-nav-cta {
    text-decoration: none !important;
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--rs-on-dark) !important;
    background-color: var(--rs-charcoal);
    border: 1px solid var(--rs-charcoal);
    padding: 0.46rem 1rem;
    border-radius: 10px;
    transition: background-color 0.2s ease, transform 0.2s ease;
}

.rs-nav-cta:hover {
    background-color: var(--rs-charcoal-deep);
    transform: translateY(-1px);
}

/* Inputs & Selectboxes (Clean White & Soft Neutral Surfaces) */
[data-testid="stSelectbox"] label,
[data-testid="stSelectbox"] label p,
[data-testid="stNumberInput"] label,
[data-testid="stNumberInput"] label p,
[data-testid="stMultiSelect"] label,
[data-testid="stMultiSelect"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stToggle"] label,
[data-testid="stToggle"] label p {
    color: var(--rs-obsidian) !important;
    font-weight: 500;
}

[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background-color: #F7F7F8 !important;
    color: var(--rs-obsidian) !important;
    border: 1px solid var(--rs-concrete) !important;
    border-radius: 10px !important;
}

[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    color: var(--rs-obsidian) !important;
    border: 1px solid var(--rs-obsidian) !important;
    border-radius: 12px !important;
}

/* Hero Section */
.rs-eyebrow {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--rs-charcoal);
    margin: 0 0 0.5rem 0;
}

[data-testid="stMarkdownContainer"] h1.rs-hero-title,
h1.rs-hero-title {
    font-family: 'Manrope', sans-serif !important;
    font-size: clamp(2.15rem, 3.6vw, 3.1rem) !important;
    font-weight: 800 !important;
    line-height: 1.08 !important;
    letter-spacing: -0.03em !important;
    color: var(--rs-obsidian) !important;
    margin: 0 0 0.9rem 0 !important;
    animation: rsFadeUp 0.35s ease-out;
}

.rs-hero-lead {
    font-size: 1.02rem;
    line-height: 1.62;
    color: var(--rs-ash);
    margin: 0 0 1.45rem 0;
    max-width: 58ch;
}

.rs-cta-row {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
}

.rs-btn-charcoal {
    display: inline-block;
    text-decoration: none !important;
    background-color: var(--rs-charcoal);
    color: var(--rs-on-dark) !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700;
    font-size: 0.93rem;
    padding: 0.82rem 1.55rem;
    border-radius: 12px;
    border: 1px solid var(--rs-charcoal);
    box-shadow: 0 10px 22px rgba(109, 0, 26, 0.25);
    transition: background-color 0.2s ease, transform 0.2s ease;
}

.rs-btn-charcoal:hover {
    background-color: var(--rs-charcoal-deep);
    transform: translateY(-2px);
}

.rs-btn-outline {
    display: inline-block;
    text-decoration: none !important;
    background-color: #FFFFFF;
    color: var(--rs-obsidian) !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700;
    font-size: 0.93rem;
    padding: 0.82rem 1.45rem;
    border-radius: 12px;
    border: 1.5px solid var(--rs-obsidian);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    transition: background-color 0.2s ease, color 0.2s ease, transform 0.2s ease;
}

.rs-btn-outline:hover {
    background-color: var(--rs-obsidian);
    color: var(--rs-on-dark) !important;
    transform: translateY(-2px);
}

.rs-stat-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
}

.rs-stat-pill {
    background: #F7F7F8;
    border: 1px solid var(--rs-concrete);
    border-top: 3px solid var(--rs-charcoal);
    border-radius: 14px;
    padding: 0.85rem 1rem;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.04);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.rs-stat-pill:hover { transform: translateY(-2px); border-color: var(--rs-charcoal); }

.rs-stat-val {
    font-family: 'Manrope', sans-serif !important;
    font-size: 1.35rem;
    font-weight: 800;
    color: var(--rs-obsidian);
    margin: 0 0 0.12rem 0;
}

.rs-stat-lbl {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--rs-ash);
    margin: 0;
}

/* Pure Black Hero Interactive Stage + Burgundy Glassmorphic Info Cards */
.rs-hero-stage {
    background: var(--rs-obsidian);
    border: 1px solid #26262B;
    border-radius: 20px;
    padding: 1.15rem;
    box-shadow: 0 18px 34px rgba(0, 0, 0, 0.22);
}

.rs-hero-svg { width: 100%; display: block; border-radius: 14px; }

.rs-hero-note-card {
    background: rgba(109, 0, 26, 0.34);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(109, 0, 26, 0.85);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-top: 0.75rem;
}

.rs-hero-note-card p {
    color: var(--rs-on-dark) !important;
    font-size: 0.84rem;
    line-height: 1.45;
    margin: 0;
}

.rs-hero-glass-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.65rem;
}

.rs-glass-mini {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(109, 0, 26, 0.65);
    border-radius: 12px;
    padding: 0.72rem 0.85rem;
}

.rs-glass-mini strong {
    display: block;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--rs-on-dark) !important;
    margin-bottom: 0.2rem;
}

.rs-glass-mini span {
    display: block;
    font-size: 0.74rem;
    line-height: 1.4;
    color: #E4E4E8 !important;
}

/* 4-Step Guide & Live Interactive Screening Journey Bar */
.rs-steps-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 0.85rem 0;
}

.rs-step-card {
    background: #FFFFFF;
    border: 1px solid var(--rs-concrete);
    border-top: 3px solid var(--rs-obsidian);
    border-radius: 16px;
    padding: 1rem 1.05rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.04);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.rs-step-card:hover { transform: translateY(-2px); border-color: var(--rs-charcoal); }

.rs-step-num {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-style: italic;
    font-weight: 600;
    font-size: 1.2rem;
    color: var(--rs-charcoal);
    margin: 0 0 0.25rem 0;
}

.rs-step-card h4 {
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--rs-obsidian);
    margin: 0 0 0.3rem 0;
}

.rs-step-card p {
    font-size: 0.8rem;
    line-height: 1.45;
    color: var(--rs-ash);
    margin: 0;
}

.rs-journey-bar {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.85rem 0 1.25rem 0;
}

.rs-journey-step {
    background: #F7F7F8;
    border: 1px solid var(--rs-concrete);
    border-radius: 12px;
    padding: 0.65rem 0.9rem;
    font-family: 'Manrope', sans-serif !important;
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--rs-ash);
    text-align: center;
    transition: all 0.2s ease;
}

.rs-journey-active {
    background: var(--rs-charcoal);
    border-color: var(--rs-charcoal);
    color: var(--rs-on-dark) !important;
    box-shadow: 0 8px 18px rgba(109, 0, 26, 0.22);
}

.rs-journey-done {
    background: var(--rs-obsidian);
    border-color: var(--rs-obsidian);
    color: var(--rs-on-dark) !important;
}

/* Crisp Editorial Cards & Uploader */
.rs-section-anchor { padding-top: 1.4rem; margin-top: 1.55rem; }

.rs-section-title {
    font-family: 'Manrope', sans-serif !important;
    font-size: clamp(1.45rem, 2.2vw, 1.95rem) !important;
    font-weight: 800 !important;
    letter-spacing: -0.025em;
    color: var(--rs-obsidian);
    margin: 0 0 0.6rem 0;
}

.rs-surface-card {
    background: #FFFFFF;
    border: 1px solid var(--rs-concrete);
    border-radius: 18px;
    padding: 1.45rem 1.65rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.04);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.rs-surface-card:hover { border-color: var(--rs-charcoal); transform: translateY(-2px); }

[data-testid="stFileUploader"] section {
    background-color: #F7F7F8 !important;
    border: 1.5px dashed var(--rs-charcoal) !important;
    border-radius: 16px !important;
    padding: 1.7rem 1.35rem !important;
    color: var(--rs-obsidian) !important;
    box-shadow: none;
}

[data-testid="stFileUploader"] section small,
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: var(--rs-ash) !important;
}

[data-testid="stFileUploaderFile"] {
    background-color: #F7F7F8 !important;
    color: var(--rs-obsidian) !important;
    border-radius: 12px !important;
    border: 1px solid var(--rs-concrete);
}

[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] button p,
[data-testid="stFileUploader"] button span {
    background-color: var(--rs-obsidian) !important;
    color: var(--rs-on-dark) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] button:hover,
[data-testid="stFileUploader"] button:hover p,
[data-testid="stFileUploader"] button:hover span {
    background-color: var(--rs-charcoal) !important;
    color: var(--rs-on-dark) !important;
}

/* Primary & Secondary Streamlit Buttons (background strictly on <button>, never inner span/p) */
[data-testid="stDownloadButton"] button,
[data-testid="stButton"] button[kind="primary"] {
    background-color: var(--rs-charcoal) !important;
    color: var(--rs-on-dark) !important;
    border: 1px solid var(--rs-charcoal) !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    padding: 0.62rem 1.4rem !important;
    box-shadow: 0 8px 18px rgba(109, 0, 26, 0.22) !important;
    transition: all 0.2s ease !important;
}

[data-testid="stDownloadButton"] button p,
[data-testid="stDownloadButton"] button span,
[data-testid="stButton"] button[kind="primary"] p,
[data-testid="stButton"] button[kind="primary"] span,
[data-testid="stButton"] button[kind="secondary"] p,
[data-testid="stButton"] button[kind="secondary"] span {
    background: transparent !important;
    color: inherit !important;
}

[data-testid="stDownloadButton"] button:hover,
[data-testid="stButton"] button[kind="primary"]:hover:not(:disabled) {
    background-color: var(--rs-obsidian) !important;
    border-color: var(--rs-obsidian) !important;
    color: var(--rs-on-dark) !important;
}

[data-testid="stButton"] button[kind="primary"]:disabled {
    background-color: #F7F7F8 !important;
    color: var(--rs-ash) !important;
    border: 1px solid var(--rs-concrete) !important;
    box-shadow: none !important;
}

[data-testid="stButton"] button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: var(--rs-obsidian) !important;
    border: 1.5px solid var(--rs-obsidian) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}

[data-testid="stButton"] button[kind="secondary"]:hover {
    background-color: var(--rs-obsidian) !important;
    color: var(--rs-on-dark) !important;
}

/* Tabs & Segmented Control */
[data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1.5px solid var(--rs-concrete) !important;
}

[data-baseweb="tab"] {
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700 !important;
    color: var(--rs-ash) !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    color: var(--rs-charcoal) !important;
    border-bottom-color: var(--rs-charcoal) !important;
}

/* Results Dashboard */
.rs-dash-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr 0.95fr;
    gap: 1rem;
    margin: 0.85rem 0 1.25rem 0;
    animation: rsFadeUp 0.35s ease-out;
}

.rs-card-charcoal {
    background: var(--rs-charcoal);
    border: 1px solid var(--rs-charcoal);
    border-radius: 18px;
    padding: 1.4rem 1.5rem;
    color: var(--rs-on-dark) !important;
    box-shadow: 0 14px 28px rgba(109, 0, 26, 0.24);
}

.rs-card-charcoal * { color: var(--rs-on-dark) !important; }

.rs-card-obsidian {
    background: var(--rs-obsidian);
    border: 1px solid #26262B;
    border-radius: 18px;
    padding: 1.4rem 1.5rem;
    color: var(--rs-on-dark) !important;
    box-shadow: 0 14px 28px rgba(0, 0, 0, 0.2);
}

.rs-card-obsidian * { color: var(--rs-on-dark) !important; }

.rs-pill-mist {
    display: inline-block;
    background: #FFFFFF;
    color: #000000 !important;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.26rem 0.65rem;
    border-radius: 999px;
}

.rs-pill-charcoal {
    display: inline-block;
    background: var(--rs-charcoal);
    color: var(--rs-on-dark) !important;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.26rem 0.65rem;
    border-radius: 999px;
}

.rs-score-track {
    width: 100%;
    height: 11px;
    border-radius: 999px;
    background: #F7F7F8;
    border: 1px solid var(--rs-concrete);
    overflow: hidden;
    margin: 0.55rem 0;
}

.rs-score-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--rs-charcoal);
}

.rs-urgent-alert {
    background: var(--rs-charcoal);
    color: var(--rs-on-dark) !important;
    border: 2px solid var(--rs-obsidian);
    border-radius: 16px;
    padding: 1.05rem 1.35rem;
    margin: 0.75rem 0 1.25rem 0;
}

.rs-urgent-alert * { color: var(--rs-on-dark) !important; }

/* Black Imaging Chamber (key-scoped to prevent parent background leak) */
.st-key-overview_viewer,
.st-key-lab_viewer {
    background: var(--rs-obsidian) !important;
    border: 1px solid #26262B !important;
    border-radius: 20px !important;
    padding: 1.55rem !important;
    margin: 0.75rem 0 1.25rem 0 !important;
    box-shadow: 0 16px 32px rgba(0, 0, 0, 0.22);
}

.st-key-lab_viewer label,
.st-key-lab_viewer label p,
.st-key-lab_viewer [data-testid="stSlider"] p {
    color: var(--rs-on-dark) !important;
}

.rs-viewer-title {
    font-family: 'Manrope', sans-serif !important;
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--rs-on-dark) !important;
    margin: 0 0 0.2rem 0;
}

.rs-viewer-sub {
    font-size: 0.86rem;
    color: #D4D4D8 !important;
    margin: 0 0 0.9rem 0;
}

.rs-viewer-caption {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--rs-on-dark) !important;
    margin: 0.45rem 0 0 0;
}

/* Lesions & Expanders */
.st-key-lesions_viewer,
.st-key-lab_lesions_viewer,
.st-key-lesions_3d_viewer {
    background: #FFFFFF !important;
    border: 1px solid var(--rs-concrete) !important;
    border-radius: 20px !important;
    padding: 1.5rem !important;
    margin: 0.75rem 0 !important;
}

[data-testid="stMarkdownContainer"] table {
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    border-collapse: collapse;
    font-size: 0.84rem;
    display: table;
}

[data-testid="stPlotlyChart"] {
    max-width: 100% !important;
    overflow: hidden;
}

.st-key-lesions_3d_viewer g.updatemenu-button rect[style*="244"] {
    fill: #2563eb !important;
}

@media (max-width: 640px) {
    .st-key-lesions_viewer,
    .st-key-lab_lesions_viewer,
    .st-key-lesions_3d_viewer {
        padding: 0.95rem !important;
    }
}

.rs-voice-bubble-user {
    background: #F7F7F8;
    border: 1px solid var(--rs-concrete);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    color: var(--rs-obsidian);
    font-size: 0.88rem;
}

.rs-voice-bubble-ai {
    background: var(--rs-obsidian);
    border: 1px solid #26262B;
    border-left: 5px solid var(--rs-charcoal);
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin: 0.35rem 0 0.75rem 0;
    color: var(--rs-on-dark) !important;
    font-size: 0.92rem;
    line-height: 1.55;
}

.rs-voice-bubble-ai * { color: var(--rs-on-dark) !important; }

/* Small Floating Bottom-Right Voice AI Button & Popover Dialog */
.st-key-voice_fab_wrap {
    position: fixed !important;
    bottom: 20px !important;
    right: 24px !important;
    z-index: 9999 !important;
    width: auto !important;
    background: transparent !important;
    margin: 0 !important;
    padding: 0 !important;
}

.st-key-voice_fab_wrap [data-testid="stPopover"] {
    width: auto !important;
}

.st-key-voice_fab_wrap [data-testid="stPopover"] > button {
    background-color: var(--rs-charcoal) !important;
    color: var(--rs-on-dark) !important;
    border: 2px solid var(--rs-obsidian) !important;
    border-radius: 999px !important;
    padding: 0.56rem 1.15rem !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 0.86rem !important;
    font-weight: 700 !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28) !important;
    width: auto !important;
    white-space: nowrap !important;
    transition: transform 0.2s ease, background-color 0.2s ease !important;
}

.st-key-voice_fab_wrap [data-testid="stPopover"] > button:hover {
    background-color: var(--rs-obsidian) !important;
    transform: translateY(-2px) !important;
}

.st-key-voice_fab_wrap [data-testid="stPopover"] > button p,
.st-key-voice_fab_wrap [data-testid="stPopover"] > button span,
.st-key-voice_fab_wrap [data-testid="stPopover"] > button svg {
    background: transparent !important;
    color: var(--rs-on-dark) !important;
    fill: var(--rs-on-dark) !important;
}

div[data-testid="stPopoverBody"] {
    max-width: min(410px, calc(100vw - 28px)) !important;
    max-height: 76vh !important;
    overflow-y: auto !important;
    background-color: #FFFFFF !important;
    border: 1.5px solid var(--rs-obsidian) !important;
    border-radius: 18px !important;
    box-shadow: 0 20px 44px rgba(0, 0, 0, 0.28) !important;
}

div[data-testid="stExpander"] {
    margin-top: 0.85rem;
    background-color: #FFFFFF !important;
    border: 1px solid var(--rs-concrete) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
    color: var(--rs-obsidian) !important;
    font-weight: 700 !important;
}

.rs-review-meta {
    background-color: #F7F7F8;
    border: 1px solid var(--rs-concrete);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    font-size: 0.84rem;
    color: var(--rs-obsidian);
    margin-bottom: 0.5rem;
}

.rs-source-quote {
    font-size: 0.8rem;
    color: var(--rs-ash);
    border-left: 3px solid var(--rs-charcoal);
    padding-left: 0.6rem;
    margin-top: 0.25rem;
}

/* Boundary Gauge */
.rs-boundary-bar {
    position: relative;
    display: flex;
    height: 18px;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--rs-obsidian);
    margin: 1rem 0 0.6rem 0;
}

.rs-zone-clear { background: #FFFFFF; }
.rs-zone-unsure { background: #D4D4D8; }
.rs-zone-refer { background: var(--rs-charcoal); }

.rs-marker-pin {
    position: relative;
    height: 24px;
    margin-bottom: 0.4rem;
}

.rs-pin-badge {
    position: absolute;
    transform: translateX(-50%);
    background: var(--rs-obsidian);
    color: var(--rs-on-dark) !important;
    font-size: 0.74rem;
    font-weight: 800;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    white-space: nowrap;
}

/* Educational Grid & Black Footer */
.rs-learn-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 1.1rem;
}

.rs-learn-card {
    background: #FFFFFF;
    border: 1px solid var(--rs-concrete);
    border-radius: 16px;
    padding: 1.25rem;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.rs-learn-card:hover { transform: translateY(-2px); border-color: var(--rs-charcoal); }

.rs-footer-dark {
    background: var(--rs-obsidian);
    color: var(--rs-on-dark);
    border-radius: 20px;
    padding: 2rem;
    margin-top: 2rem;
    border-top: 4px solid var(--rs-charcoal);
}

.rs-footer-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1.25rem;
}

.rs-footer-col h4 {
    font-family: 'Manrope', sans-serif !important;
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--rs-on-dark) !important;
    margin: 0 0 0.45rem 0;
}

.rs-footer-col p {
    font-size: 0.8rem;
    line-height: 1.5;
    color: #D4D4D8 !important;
    margin: 0;
}

.rs-footer-bottom {
    border-top: 1px solid #2A2A2F;
    margin-top: 1.35rem;
    padding-top: 0.95rem;
    font-size: 0.78rem;
    color: #D4D4D8 !important;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem 1.5rem;
}

@media (max-width: 960px) {
    .rs-dash-grid { grid-template-columns: 1fr; }
    .rs-steps-grid,
    .rs-learn-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .rs-footer-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .rs-journey-bar { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 640px) {
    .block-container { padding: 0.95rem 0.9rem 2.5rem 0.9rem; }
    [data-testid="stCheckbox"] label { align-items: flex-start !important; }
    [data-testid="stCheckbox"] p {
        font-size: 0.82rem;
        line-height: 1.25;
        white-space: normal !important;
        overflow-wrap: break-word;
    }
    [data-testid="stMarkdownContainer"] table { font-size: 0.72rem; }
    [data-testid="stMarkdownContainer"] table th,
    [data-testid="stMarkdownContainer"] table td {
        padding: 0.28rem 0.26rem !important;
        word-break: normal;
        overflow-wrap: normal;
    }
    .rs-stat-strip,
    .rs-steps-grid,
    .rs-hero-glass-grid,
    .rs-learn-grid,
    .rs-footer-grid,
    .rs-journey-bar { grid-template-columns: 1fr; }
}
</style>
"""

DECISION_ACCENTS = {
    "refer": "accent-refer",
    "no_referral": "accent-clear",
    "unsure": "accent-unsure",
}

DECISION_HEADINGS = {
    "refer": (t("en", "decisions.refer"), "accent-refer"),
    "no_referral": (t("en", "decisions.no_referral"), "accent-clear"),
    "unsure": (t("en", "decisions.unsure"), "accent-unsure"),
}

RESULT_NOTE = t("en", "app.disclaimer_line")

_FIELD_LABEL_KEYS: Dict[str, str] = {
    "ctx_age": "form.age_label",
    "ctx_dm_type": "form.diabetes_type_label",
    "ctx_dm_duration": "form.diabetes_duration_label",
    "ctx_hba1c": "form.hba1c_label",
    "ctx_sbp": "form.sbp_label",
    "ctx_dbp": "form.dbp_label",
    "ctx_ldl": "form.ldl_label",
    "ctx_tg": "form.tg_label",
    "ctx_kidney": "form.kidney_label",
    "ctx_pregnancy": "form.pregnancy_label",
    "ctx_smoking": "form.smoking_label",
}


def _is_git_lfs_pointer(path: Path) -> bool:
    """Return True if ``path`` is a small Git LFS text pointer rather than binary weights."""
    try:
        if path.stat().st_size < 1024:
            head = path.read_bytes()[:64]
            return head.startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False
    return False


@st.cache_resource
def _load_model_cached(
    model_path_str: str,
    mtime_ns: int,
    file_size: int,
) -> Optional[Tuple[torch.nn.Module, dict]]:
    del mtime_ns, file_size
    try:
        return load_checkpoint(Path(model_path_str), device="cpu")
    except Exception:  # noqa: BLE001
        return None


def get_loaded_model(model_path_str: str) -> Optional[Tuple[torch.nn.Module, dict]]:
    """Load the trained checkpoint once into memory (safely returns None if absent or LFS pointer)."""
    path = Path(model_path_str)
    if not path.exists() or _is_git_lfs_pointer(path):
        return None
    stat = path.stat()
    return _load_model_cached(model_path_str, stat.st_mtime_ns, stat.st_size)


@st.cache_resource
def _load_lesion_model_cached(
    model_path_str: str,
    mtime_ns: int,
    file_size: int,
) -> Optional[Tuple[torch.nn.Module, dict]]:
    del mtime_ns, file_size
    try:
        return load_lesion_checkpoint(Path(model_path_str), device="cpu")
    except Exception:  # noqa: BLE001
        return None


def get_loaded_lesion_model(model_path_str: str) -> Optional[Tuple[torch.nn.Module, dict]]:
    """Optionally load experimental lesion U-Net; returns None if module or file is missing."""
    if not _LESION_MODULE_AVAILABLE:
        return None
    path = Path(model_path_str)
    if not path.exists() or _is_git_lfs_pointer(path):
        return None
    stat = path.stat()
    return _load_lesion_model_cached(model_path_str, stat.st_mtime_ns, stat.st_size)


def _render_navigation(current_lang: str) -> str:
    """Render sticky pitch-black top navigation bar with logo, links, and language picker."""
    lang_names = get_language_names()
    col_nav, col_lang = st.columns([3.8, 1.05], vertical_alignment="center")
    with col_nav:
        st.markdown(
            f'<div class="rs-nav-shell">'
            f'  <div class="rs-brand">'
            f'    <img src="{_LOGO_URI}" alt="" class="rs-brand-logo" />'
            f'    <span class="rs-brand-name">{html.escape(t(current_lang, "app.title"))}</span>'
            f'  </div>'
            f'  <nav class="rs-nav-links">'
            f'    <a class="rs-nav-link" href="#home">{html.escape(t(current_lang, "app.nav_home"))}</a>'
            f'    <a class="rs-nav-link" href="#about">{html.escape(t(current_lang, "app.nav_about"))}</a>'
            f'    <a class="rs-nav-link" href="#how-it-works">{html.escape(t(current_lang, "app.nav_how"))}</a>'
            f'    <a class="rs-nav-link" href="#learn">{html.escape(t(current_lang, "app.nav_learn"))}</a>'
            f'    <a class="rs-nav-cta" href="#screening">{html.escape(t(current_lang, "app.nav_screen"))}</a>'
            f'  </nav>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_lang:
        selected = st.selectbox(
            t(current_lang, "app.language_label"),
            options=list(SUPPORTED_LANGUAGES),
            index=list(SUPPORTED_LANGUAGES).index(current_lang)
            if current_lang in SUPPORTED_LANGUAGES
            else 0,
            format_func=lambda code: lang_names.get(code, code),
            label_visibility="collapsed",
            key="ui_lang",
        )
    return str(selected)


def _init_and_sync_saved_widgets(lang_switched: bool) -> None:
    """Initialize defaults and re-push canonical codes on language switches."""
    defaults = {
        "ctx_age": None,
        "ctx_dm_type": DIABETES_TYPE_CODES[0],
        "ctx_dm_duration": None,
        "ctx_hba1c": None,
        "ctx_sbp": None,
        "ctx_dbp": None,
        "ctx_ldl": None,
        "ctx_tg": None,
        "ctx_kidney": YES_NO_CODES[0],
        "ctx_pregnancy": YES_NO_CODES[0],
        "ctx_smoking": SMOKING_CODES[0],
        "ctx_symptoms": [],
        "ctx_last_exam": LAST_EXAM_CODES[0],
        "toggle_haemorrhages": True,
        "toggle_hard_exudates": True,
        "toggle_3d_haemorrhages": True,
        "toggle_3d_hard_exudates": True,
    }
    saved = st.session_state.get("_saved_inputs")
    if not isinstance(saved, dict):
        saved = dict(defaults)
        st.session_state["_saved_inputs"] = saved

    for key, default_val in defaults.items():
        if lang_switched and key in saved:
            val = saved[key]
            st.session_state[key] = list(val) if isinstance(val, list) else val
        elif key not in st.session_state:
            st.session_state[key] = (
                list(default_val) if isinstance(default_val, list) else default_val
            )

    if lang_switched:
        for key, val in list(st.session_state.items()):
            if key.startswith(("review_val_", "review_conflict_val_")):
                st.session_state[key] = val


def _save_widget_state(key: str, val: object) -> None:
    saved = st.session_state.setdefault("_saved_inputs", {})
    saved[key] = list(val) if isinstance(val, list) else val


def _field_label(lang: str, field_key: str) -> str:
    return t(lang, _FIELD_LABEL_KEYS.get(field_key, field_key))


def _format_candidate_value(lang: str, field_key: str, value: Any) -> str:
    if field_key == "ctx_dm_type":
        return t(lang, f"options.diabetes_type.{value}")
    if field_key in {"ctx_kidney", "ctx_pregnancy"}:
        return t(lang, f"options.yes_no.{value}")
    if field_key == "ctx_smoking":
        return t(lang, f"options.smoking.{value}")
    return str(value)


def _reset_review_widget_state(
    bundle: ReportExtractionBundle,
    state: Optional[Any] = None,
) -> None:
    """Clear previous review widget keys and seed fresh defaults for the latest extraction."""
    target_state = st.session_state if state is None else state
    for existing_key in list(target_state.keys()):
        if existing_key.startswith(("review_inc_", "review_val_", "review_conflict_")):
            del target_state[existing_key]

    for field_key, items in bundle.grouped.items():
        if field_key in bundle.conflicting_fields:
            target_state[f"review_conflict_{field_key}"] = "__skip__"
            for cand in items:
                target_state[f"review_conflict_val_{field_key}_{cand.candidate_id}"] = cand.value
        else:
            target_state[f"review_inc_{field_key}"] = True
            target_state[f"review_val_{field_key}"] = items[0].value


def _render_review_editor(lang: str, field_key: str, widget_key: str, default_val: Any) -> Any:
    """Render an inline value editor bounded strictly to the allowed range or code list."""
    spec = FIELD_SPECS[field_key]
    label = _field_label(lang, field_key)
    if field_key == "ctx_dm_type":
        codes = list(spec["codes"])
        if widget_key not in st.session_state or st.session_state[widget_key] not in codes:
            st.session_state[widget_key] = default_val if default_val in codes else codes[0]
        return st.selectbox(
            label,
            codes,
            format_func=lambda c: t(lang, f"options.diabetes_type.{c}"),
            label_visibility="collapsed",
            key=widget_key,
        )
    if field_key in {"ctx_kidney", "ctx_pregnancy"}:
        codes = list(spec["codes"])
        if widget_key not in st.session_state or st.session_state[widget_key] not in codes:
            st.session_state[widget_key] = default_val if default_val in codes else codes[0]
        return st.selectbox(
            label,
            codes,
            format_func=lambda c: t(lang, f"options.yes_no.{c}"),
            label_visibility="collapsed",
            key=widget_key,
        )
    if field_key == "ctx_smoking":
        codes = list(spec["codes"])
        if widget_key not in st.session_state or st.session_state[widget_key] not in codes:
            st.session_state[widget_key] = default_val if default_val in codes else codes[0]
        return st.selectbox(
            label,
            codes,
            format_func=lambda c: t(lang, f"options.smoking.{c}"),
            label_visibility="collapsed",
            key=widget_key,
        )

    if spec["kind"] == "int":
        if widget_key not in st.session_state or st.session_state[widget_key] is None:
            st.session_state[widget_key] = int(default_val)
        return st.number_input(
            label,
            min_value=int(spec["min"]),
            max_value=int(spec["max"]),
            step=1,
            label_visibility="collapsed",
            key=widget_key,
        )

    step = 0.5 if field_key == "ctx_dm_duration" else (0.1 if field_key == "ctx_hba1c" else 1.0)
    if widget_key not in st.session_state or st.session_state[widget_key] is None:
        st.session_state[widget_key] = float(default_val)
    return st.number_input(
        label,
        min_value=float(spec["min"]),
        max_value=float(spec["max"]),
        step=step,
        label_visibility="collapsed",
        key=widget_key,
    )


def _on_fill_form_click() -> None:
    """Apply reviewed medical report values to both session_state and _saved_inputs before widget rerun."""
    bundle = st.session_state.get("_report_extract_bundle")
    if not isinstance(bundle, ReportExtractionBundle):
        return

    selected_values: Dict[str, Any] = {}
    for field_key, items in bundle.grouped.items():
        if field_key in bundle.conflicting_fields:
            chosen_id = st.session_state.get(f"review_conflict_{field_key}", "__skip__")
            if not chosen_id or chosen_id == "__skip__":
                continue
            cand_match = next((c for c in items if c.candidate_id == chosen_id), None)
            if cand_match is None:
                continue
            edit_key = f"review_conflict_val_{field_key}_{chosen_id}"
            selected_values[field_key] = st.session_state.get(edit_key, cand_match.value)
        else:
            if not st.session_state.get(f"review_inc_{field_key}", True):
                continue
            val_key = f"review_val_{field_key}"
            selected_values[field_key] = st.session_state.get(val_key, items[0].value)

    applied = apply_selected_fields_to_state(st.session_state, selected_values)
    st.session_state["_reports_fill_status"] = len(applied)
    if applied:
        st.session_state["_expand_clinical_context"] = True


def _render_medical_reports_importer(lang: str) -> None:
    """Render optional multi-report Gemini extraction flow directly above Clinical context."""
    with st.expander(t(lang, "app.reports_expander"), expanded=True):
        st.write(t(lang, "app.reports_intro"))
        st.caption(t(lang, "app.reports_privacy_note"))

        report_files = st.file_uploader(
            t(lang, "app.reports_uploader_label"),
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="medical_reports_uploader",
        )
        consent_ok = st.checkbox(
            t(lang, "app.reports_consent"),
            key="reports_consent_checked",
        )

        read_disabled = not (consent_ok and bool(report_files))
        read_clicked = st.button(
            t(lang, "app.reports_read_btn"),
            key="read_reports_btn",
            type="primary",
            disabled=read_disabled,
        )

        if read_clicked and consent_ok and report_files:
            st.session_state.pop("_reports_extract_error", None)
            st.session_state.pop("_reports_fill_status", None)
            inputs: List[ReportUploadInput] = []
            for f in report_files:
                raw_bytes = f.getvalue()
                mime = infer_report_mime_type(f.name, getattr(f, "type", None))
                if mime is None:
                    continue
                inputs.append(
                    ReportUploadInput(
                        file_name=f.name,
                        mime_type=mime,
                        raw_bytes=raw_bytes,
                    )
                )
            with st.spinner(t(lang, "app.reports_reading_spinner")):
                try:
                    bundle = extract_reports(inputs)
                    st.session_state["_report_extract_bundle"] = bundle
                    _reset_review_widget_state(bundle)
                except ReportExtractionError as exc:
                    st.session_state.pop("_report_extract_bundle", None)
                    st.session_state["_reports_extract_error"] = exc.code

        err_code = st.session_state.get("_reports_extract_error")
        if err_code == "missing_key":
            st.warning(t(lang, "app.reports_err_missing_key"))
        elif err_code == "rate_limited":
            st.warning(t(lang, "app.reports_err_rate_limited"))
        elif err_code:
            st.error(t(lang, "app.reports_err_failed"))

        fill_status = st.session_state.pop("_reports_fill_status", None)
        if isinstance(fill_status, int):
            if fill_status > 0:
                msg = t(lang, "app.reports_filled_success", count=fill_status)
                st.success(msg)
                st.toast(msg)
            else:
                st.info(t(lang, "app.reports_none_selected"))

        bundle = st.session_state.get("_report_extract_bundle")
        if not isinstance(bundle, ReportExtractionBundle):
            return

        for warn in bundle.warnings:
            if warn.kind == "name_mismatch":
                st.warning(
                    t(lang, "app.reports_warn_name_mismatch", names=", ".join(warn.names))
                )
            elif warn.kind == "old_date":
                st.warning(
                    t(
                        lang,
                        "app.reports_warn_old_date",
                        file=warn.file_name,
                        date=warn.report_date or "",
                    )
                )
            elif warn.kind == "missing_date":
                st.warning(t(lang, "app.reports_warn_missing_date", file=warn.file_name))

        if not bundle.candidates:
            st.info(t(lang, "app.reports_no_values"))
            return

        st.markdown(f"**{t(lang, 'app.reports_review_heading')}**")
        st.caption(t(lang, "app.reports_review_hint"))

        for field_key, items in bundle.grouped.items():
            field_title = _field_label(lang, field_key)
            if field_key in bundle.conflicting_fields:
                st.warning(t(lang, "app.reports_conflict_title", field=field_title))
                option_ids = ["__skip__", *[c.candidate_id for c in items]]
                by_id = {c.candidate_id: c for c in items}

                def _fmt_conflict(cid: str, _by_id=by_id) -> str:
                    if cid == "__skip__":
                        return t(lang, "app.reports_conflict_skip")
                    c = _by_id[cid]
                    val_disp = _format_candidate_value(lang, c.field_key, c.value)
                    unit_disp = c.unit or ""
                    date_disp = c.report_date or t(lang, "app.reports_date_missing")
                    return t(
                        lang,
                        "app.reports_conflict_option",
                        value=val_disp,
                        unit=unit_disp,
                        file=c.file_name,
                        date=date_disp,
                    ).replace("  —", " —")

                chosen = st.radio(
                    field_title,
                    options=option_ids,
                    format_func=_fmt_conflict,
                    key=f"review_conflict_{field_key}",
                )
                for c in items:
                    date_disp = c.report_date or t(lang, "app.reports_date_missing")
                    unit_disp = c.unit or "—"
                    conv_html = (
                        f" ({html.escape(t(lang, 'app.reports_converted_note', orig=c.converted_from))})"
                        if c.converted_from
                        else ""
                    )
                    src_html = (
                        f'<div class="rs-source-quote">{html.escape(t(lang, "app.reports_col_source"))}: '
                        f'{html.escape(c.source_line)}</div>'
                        if c.source_line
                        else ""
                    )
                    st.markdown(
                        f'<div class="rs-review-meta">'
                        f'<strong>{html.escape(field_title)}:</strong> {html.escape(_format_candidate_value(lang, c.field_key, c.value))} '
                        f'<span>{html.escape(unit_disp)}</span>{conv_html} · '
                        f'<strong>{html.escape(t(lang, "app.reports_col_date"))}:</strong> {html.escape(date_disp)} · '
                        f'<strong>{html.escape(t(lang, "app.reports_col_file"))}:</strong> {html.escape(c.file_name)}'
                        f'{src_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                if chosen != "__skip__" and chosen in by_id:
                    _render_review_editor(
                        lang,
                        field_key,
                        f"review_conflict_val_{field_key}_{chosen}",
                        by_id[chosen].value,
                    )
            else:
                primary = items[0]
                date_disp = primary.report_date or t(lang, "app.reports_date_missing")
                unit_disp = primary.unit or "—"
                col_inc, col_field, col_val, col_meta = st.columns(
                    [0.7, 1.3, 1.15, 2.0], vertical_alignment="center"
                )
                with col_inc:
                    st.checkbox(
                        t(lang, "app.reports_include"),
                        key=f"review_inc_{field_key}",
                    )
                with col_field:
                    st.markdown(f"**{field_title}**")
                with col_val:
                    _render_review_editor(
                        lang,
                        field_key,
                        f"review_val_{field_key}",
                        primary.value,
                    )
                with col_meta:
                    conv_html = (
                        f" · {html.escape(t(lang, 'app.reports_converted_note', orig=primary.converted_from))}"
                        if primary.converted_from
                        else ""
                    )
                    src_html = (
                        f'<div class="rs-source-quote">{html.escape(t(lang, "app.reports_col_source"))}: '
                        f'{html.escape(primary.source_line)}</div>'
                        if primary.source_line
                        else ""
                    )
                    st.markdown(
                        f'<div class="rs-review-meta">'
                        f'<strong>{html.escape(t(lang, "app.reports_col_unit"))}:</strong> {html.escape(unit_disp)}{conv_html} · '
                        f'<strong>{html.escape(t(lang, "app.reports_col_date"))}:</strong> {html.escape(date_disp)} · '
                        f'<strong>{html.escape(t(lang, "app.reports_col_file"))}:</strong> {html.escape(primary.file_name)}'
                        f'{src_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        st.button(
            t(lang, "app.reports_fill_btn"),
            key="fill_form_btn",
            type="primary",
            on_click=_on_fill_form_click,
        )


def _render_optional_context(lang: str) -> PatientContext:
    """Render optional patient risk-factor inputs using stable widget keys."""
    not_provided_ph = t(lang, "form.not_provided")
    is_expanded = bool(st.session_state.get("_expand_clinical_context", False))
    with st.expander(t(lang, "app.expander_context"), expanded=is_expanded):
        st.caption(t(lang, "app.context_note"))
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            age_val = st.number_input(
                t(lang, "form.age_label"),
                min_value=1,
                max_value=120,
                step=1,
                placeholder=not_provided_ph,
                key="ctx_age",
            )
            diabetes_type = st.selectbox(
                t(lang, "form.diabetes_type_label"),
                DIABETES_TYPE_CODES,
                format_func=lambda c: t(lang, f"options.diabetes_type.{c}"),
                key="ctx_dm_type",
            )
            duration_val = st.number_input(
                t(lang, "form.diabetes_duration_label"),
                min_value=0.0,
                max_value=90.0,
                step=0.5,
                placeholder=not_provided_ph,
                key="ctx_dm_duration",
            )
            hba1c_val = st.number_input(
                t(lang, "form.hba1c_label"),
                min_value=3.0,
                max_value=20.0,
                step=0.1,
                placeholder=not_provided_ph,
                key="ctx_hba1c",
            )
            sbp_val = st.number_input(
                t(lang, "form.sbp_label"),
                min_value=50,
                max_value=280,
                step=1,
                placeholder=not_provided_ph,
                key="ctx_sbp",
            )
            dbp_val = st.number_input(
                t(lang, "form.dbp_label"),
                min_value=30,
                max_value=180,
                step=1,
                placeholder=not_provided_ph,
                key="ctx_dbp",
            )
        with c2:
            ldl_val = st.number_input(
                t(lang, "form.ldl_label"),
                min_value=10.0,
                max_value=500.0,
                step=1.0,
                placeholder=not_provided_ph,
                key="ctx_ldl",
            )
            tg_val = st.number_input(
                t(lang, "form.tg_label"),
                min_value=10.0,
                max_value=3000.0,
                step=5.0,
                placeholder=not_provided_ph,
                key="ctx_tg",
            )
            kidney_disease = st.selectbox(
                t(lang, "form.kidney_label"),
                YES_NO_CODES,
                format_func=lambda c: t(lang, f"options.yes_no.{c}"),
                key="ctx_kidney",
            )
            pregnancy = st.selectbox(
                t(lang, "form.pregnancy_label"),
                YES_NO_CODES,
                format_func=lambda c: t(lang, f"options.yes_no.{c}"),
                key="ctx_pregnancy",
            )
            smoking = st.selectbox(
                t(lang, "form.smoking_label"),
                SMOKING_CODES,
                format_func=lambda c: t(lang, f"options.smoking.{c}"),
                key="ctx_smoking",
            )
            last_eye_exam = st.selectbox(
                t(lang, "form.last_exam_label"),
                LAST_EXAM_CODES,
                format_func=lambda c: t(lang, f"options.last_exam.{c}"),
                key="ctx_last_exam",
            )

        visual_symptoms = st.multiselect(
            t(lang, "form.symptoms_label"),
            SYMPTOM_CODES,
            placeholder=not_provided_ph,
            format_func=lambda c: t(lang, f"options.symptoms.{c}"),
            key="ctx_symptoms",
        )

    for k, v in (
        ("ctx_age", age_val),
        ("ctx_dm_type", diabetes_type),
        ("ctx_dm_duration", duration_val),
        ("ctx_hba1c", hba1c_val),
        ("ctx_sbp", sbp_val),
        ("ctx_dbp", dbp_val),
        ("ctx_ldl", ldl_val),
        ("ctx_tg", tg_val),
        ("ctx_kidney", kidney_disease),
        ("ctx_pregnancy", pregnancy),
        ("ctx_smoking", smoking),
        ("ctx_symptoms", list(visual_symptoms)),
        ("ctx_last_exam", last_eye_exam),
    ):
        _save_widget_state(k, v)

    return PatientContext(
        age_years=int(age_val) if age_val is not None else None,
        diabetes_type=diabetes_type,
        diabetes_duration_years=float(duration_val) if duration_val is not None else None,
        hba1c_pct=float(hba1c_val) if hba1c_val is not None else None,
        systolic_bp=int(sbp_val) if sbp_val is not None else None,
        diastolic_bp=int(dbp_val) if dbp_val is not None else None,
        ldl_mg_dl=float(ldl_val) if ldl_val is not None else None,
        triglycerides_mg_dl=float(tg_val) if tg_val is not None else None,
        kidney_disease=kidney_disease,
        pregnancy=pregnancy,
        smoking=smoking,
        visual_symptoms=tuple(visual_symptoms),
        last_eye_exam=last_eye_exam,
    )


def _render_hero_section(lang: str) -> None:
    """Render clean Black, Burgundy & White editorial Hero with metrics and CTAs."""
    st.markdown('<div id="home"></div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="rs-eyebrow"><span class="rs-serif-accent" style="text-transform:none;font-size:1rem;margin-right:0.45rem;">00</span>{html.escape(t(lang, "app.hero_eyebrow"))}</p>'
        f'<h1 class="rs-hero-title" style="max-width:22ch;">{html.escape(t(lang, "app.hero_headline"))}</h1>'
        f'<p class="rs-hero-lead" style="max-width:68ch;">{html.escape(t(lang, "app.hero_lead"))}</p>'
        f'<div class="rs-cta-row">'
        f'  <a class="rs-btn-charcoal" href="#screening">{html.escape(t(lang, "app.cta_start"))}</a>'
        f'  <a class="rs-btn-outline" href="#learn">{html.escape(t(lang, "app.cta_learn"))}</a>'
        f'</div>'
        f'<div class="rs-stat-strip">'
        f'  <div class="rs-stat-pill"><p class="rs-stat-val">{html.escape(t(lang, "app.hero_stat_1_val"))}</p><p class="rs-stat-lbl">{html.escape(t(lang, "app.hero_stat_1_lbl"))}</p></div>'
        f'  <div class="rs-stat-pill"><p class="rs-stat-val">{html.escape(t(lang, "app.hero_stat_2_val"))}</p><p class="rs-stat-lbl">{html.escape(t(lang, "app.hero_stat_2_lbl"))}</p></div>'
        f'  <div class="rs-stat-pill"><p class="rs-stat-val">{html.escape(t(lang, "app.hero_stat_3_val"))}</p><p class="rs-stat-lbl">{html.escape(t(lang, "app.hero_stat_3_lbl"))}</p></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_about_and_journey(lang: str, step_stage: int) -> None:
    """Render About card, 4-step workflow guide cards, and live active Journey bar."""
    st.markdown(
        f'<div id="about" class="rs-section-anchor">'
        f'  <div class="rs-surface-card">'
        f'    <p class="rs-eyebrow">{html.escape(t(lang, "app.about_eyebrow"))}</p>'
        f'    <h2 class="rs-section-title">{html.escape(t(lang, "app.about_title"))}</h2>'
        f'    <p style="font-size:0.96rem;line-height:1.65;color:#4A4A4F;margin:0 0 0.85rem 0;">{html.escape(t(lang, "app.about_body"))}</p>'
        f'    <span class="rs-pill-charcoal" style="margin-right:0.45rem;">{html.escape(t(lang, "app.about_pill_1"))}</span>'
        f'    <span class="rs-pill-mist" style="border:1px solid #000000;margin-right:0.45rem;">{html.escape(t(lang, "app.about_pill_2"))}</span>'
        f'    <span class="rs-pill-mist" style="border:1px solid #E2E2E6;">{html.escape(t(lang, "app.about_pill_3"))}</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div id="how-it-works" class="rs-section-anchor">'
        f'  <p class="rs-eyebrow">{html.escape(t(lang, "app.steps_heading"))}</p>'
        f'  <div class="rs-steps-grid">'
        f'    <div class="rs-step-card"><p class="rs-step-num">01</p><h4>{html.escape(t(lang, "app.step_1_title"))}</h4><p>{html.escape(t(lang, "app.step_1_desc"))}</p></div>'
        f'    <div class="rs-step-card"><p class="rs-step-num">02</p><h4>{html.escape(t(lang, "app.step_2_title"))}</h4><p>{html.escape(t(lang, "app.step_2_desc"))}</p></div>'
        f'    <div class="rs-step-card"><p class="rs-step-num">03</p><h4>{html.escape(t(lang, "app.step_3_title"))}</h4><p>{html.escape(t(lang, "app.step_3_desc"))}</p></div>'
        f'    <div class="rs-step-card"><p class="rs-step-num">04</p><h4>{html.escape(t(lang, "app.step_4_title"))}</h4><p>{html.escape(t(lang, "app.step_4_desc"))}</p></div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    journey_labels = [
        t(lang, "app.journey_1"),
        t(lang, "app.journey_2"),
        t(lang, "app.journey_3"),
        t(lang, "app.journey_4"),
    ]
    journey_html = []
    for idx, lbl in enumerate(journey_labels, start=1):
        if idx < step_stage:
            cls = "rs-journey-step rs-journey-done"
        elif idx == step_stage:
            cls = "rs-journey-step rs-journey-active"
        else:
            cls = "rs-journey-step"
        journey_html.append(f'<div class="{cls}">{html.escape(lbl)}</div>')
    st.markdown(
        '<div class="rs-journey-bar">' + "".join(journey_html) + "</div>",
        unsafe_allow_html=True,
    )


def _render_swipe_compare_widget(
    photo: Image.Image,
    overlay: Image.Image,
    left_caption: str,
    right_caption: str,
    hint_text: str,
) -> None:
    """Render an interactive HTML/CSS drag-to-swipe comparator between photo and Grad-CAM."""
    left_uri = _pil_to_data_uri(photo)
    right_uri = _pil_to_data_uri(overlay)
    widget_html = f"""
    <div style="font-family:'DM Sans',sans-serif;color:#FFFFFF;background:#000000;padding:4px 0;">
      <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:700;margin-bottom:8px;">
        <span>{html.escape(left_caption)}</span>
        <span style="color:#E4E4E8;font-weight:500;">{html.escape(hint_text)}</span>
        <span>{html.escape(right_caption)}</span>
      </div>
      <div id="cmpWrap" style="position:relative;width:100%;max-width:520px;margin:0 auto;aspect-ratio:1/1;overflow:hidden;border-radius:14px;border:1px solid #2C2C32;user-select:none;">
        <img src="{right_uri}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;" />
        <div id="topPane" style="position:absolute;inset:0;width:50%;overflow:hidden;">
          <img src="{left_uri}" style="width:520px;max-width:none;height:100%;object-fit:contain;background:#000;" id="leftImg"/>
        </div>
        <div id="divider" style="position:absolute;top:0;bottom:0;left:50%;width:3px;background:#6D001A;transform:translateX(-50%);pointer-events:none;">
          <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:#6D001A;color:#FFFFFF;border:2px solid #FFFFFF;border-radius:999px;padding:4px 9px;font-size:11px;font-weight:800;white-space:nowrap;">⇄</div>
        </div>
        <input id="rng" type="range" min="0" max="100" value="50" style="position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0;" />
      </div>
    </div>
    <script>
      const wrap = document.getElementById('cmpWrap');
      const topPane = document.getElementById('topPane');
      const leftImg = document.getElementById('leftImg');
      const div = document.getElementById('divider');
      const rng = document.getElementById('rng');
      function syncWidth() {{
        leftImg.style.width = wrap.clientWidth + 'px';
      }}
      function update() {{
        const v = rng.value + '%';
        topPane.style.width = v;
        div.style.left = v;
      }}
      window.addEventListener('resize', syncWidth);
      rng.addEventListener('input', update);
      syncWidth();
      update();
    </script>
    """
    components.html(widget_html, height=565)


def _get_cached_tts_audio_b64(spoken_text: str, lang: str) -> Optional[str]:
    """Synthesize neural speech bytes in memory once per (lang, text) and cache bounded in session."""
    digest = hashlib.blake2b(spoken_text.encode("utf-8"), digest_size=12).hexdigest()
    cache_key = (lang, digest)
    tts_cache = st.session_state.get("_tts_audio_cache")
    if not isinstance(tts_cache, dict):
        tts_cache = {}
        st.session_state["_tts_audio_cache"] = tts_cache
    if cache_key in tts_cache:
        return tts_cache[cache_key]
    mp3_bytes = synthesize_speech_bytes(spoken_text, lang=lang)
    b64_str = base64.b64encode(mp3_bytes).decode("ascii") if mp3_bytes else None
    if len(tts_cache) >= 8:
        oldest = next(iter(tts_cache))
        tts_cache.pop(oldest, None)
    tts_cache[cache_key] = b64_str
    return b64_str


def _render_web_speech_card(
    spoken_text: str,
    bcp47_tag: str,
    lang: str,
    auto_play: bool = False,
) -> None:
    """Render 8-language neural audio playback with browser Web Speech API fallback."""
    audio_b64 = _get_cached_tts_audio_b64(spoken_text, lang)
    payload_text = json.dumps(spoken_text)
    payload_tag = json.dumps(bcp47_tag)
    payload_auto = "true" if auto_play else "false"
    payload_audio = json.dumps(f"data:audio/mpeg;base64,{audio_b64}" if audio_b64 else "")
    lbl_speak = html.escape(t(lang, "app.voice_speak_btn"))
    lbl_stop = html.escape(t(lang, "app.voice_stop_btn"))
    msg_ready = json.dumps(t(lang, "app.voice_browser_ready"))
    msg_speaking = json.dumps(t(lang, "app.voice_speaking_status"))
    msg_stopped = json.dumps(t(lang, "app.voice_stopped_status"))
    msg_unsup = json.dumps(t(lang, "app.voice_unsupported_status"))
    speech_html = f"""
    <div style="font-family:'DM Sans',sans-serif;background:#000000;color:#FFFFFF;border:1px solid #26262B;border-radius:12px;padding:10px 14px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <button id="rsSpeakBtn" type="button" style="background:#6D001A;color:#FFFFFF;border:1px solid #6D001A;border-radius:8px;padding:6px 14px;font-weight:700;font-size:13px;cursor:pointer;">▶ {lbl_speak}</button>
      <button id="rsStopBtn" type="button" style="background:#1A1A1E;color:#FFFFFF;border:1px solid #4A4A4F;border-radius:8px;padding:6px 12px;font-weight:600;font-size:13px;cursor:pointer;">■ {lbl_stop}</button>
      <span id="rsSpeechStatus" style="font-size:12.5px;color:#E4E4E8;flex:1;min-width:150px;line-height:1.35;"></span>
    </div>
    <script>
      (function() {{
        const audioSrc = {payload_audio};
        const text = {payload_text};
        const langTag = {payload_tag};
        const autoPlay = {payload_auto};
        const msgReady = {msg_ready};
        const msgSpeaking = {msg_speaking};
        const msgStopped = {msg_stopped};
        const msgUnsup = {msg_unsup};
        const statusEl = document.getElementById('rsSpeechStatus');
        const speakBtn = document.getElementById('rsSpeakBtn');
        const stopBtn = document.getElementById('rsStopBtn');

        if (audioSrc) {{
          const audio = new Audio(audioSrc);
          statusEl.textContent = msgReady;
          audio.onplay = function() {{ statusEl.textContent = msgSpeaking; }};
          audio.onended = function() {{ statusEl.textContent = msgReady; }};
          audio.onerror = function() {{ statusEl.textContent = msgUnsup; }};

          function playNeural() {{
            try {{
              audio.pause();
              audio.currentTime = 0;
              const p = audio.play();
              if (p && typeof p.catch === 'function') {{
                p.catch(function() {{ statusEl.textContent = msgReady; }});
              }}
            }} catch (e) {{
              statusEl.textContent = msgReady;
            }}
          }}
          speakBtn.addEventListener('click', playNeural);
          stopBtn.addEventListener('click', function() {{
            try {{ audio.pause(); audio.currentTime = 0; }} catch (e) {{}}
            statusEl.textContent = msgStopped;
          }});
          if (autoPlay) playNeural();
          return;
        }}

        const synth = window.speechSynthesis;
        if (!synth || typeof SpeechSynthesisUtterance === 'undefined') {{
          statusEl.textContent = msgUnsup;
          speakBtn.disabled = true;
          stopBtn.disabled = true;
          return;
        }}
        statusEl.textContent = msgReady;

        function pickVoice(voices, tag) {{
          if (!voices || !voices.length) return null;
          const lower = tag.toLowerCase();
          const prefix = lower.split('-')[0];
          return (
            voices.find(v => (v.lang || '').toLowerCase() === lower) ||
            voices.find(v => (v.lang || '').toLowerCase().startsWith(prefix)) ||
            null
          );
        }}

        function speakWeb() {{
          try {{
            synth.cancel();
            const utt = new SpeechSynthesisUtterance(text);
            utt.lang = langTag;
            utt.rate = 0.96;
            const voice = pickVoice(synth.getVoices(), langTag);
            if (voice) utt.voice = voice;
            utt.onstart = function() {{ statusEl.textContent = msgSpeaking; }};
            utt.onend = function() {{ statusEl.textContent = msgReady; }};
            utt.onerror = function() {{ statusEl.textContent = msgReady; }};
            synth.speak(utt);
          }} catch (e) {{
            statusEl.textContent = msgReady;
          }}
        }}

        speakBtn.addEventListener('click', speakWeb);
        stopBtn.addEventListener('click', function() {{
          try {{ synth.cancel(); }} catch (e) {{}}
          statusEl.textContent = msgStopped;
        }});

        if (autoPlay) {{
          if (synth.getVoices().length) {{
            speakWeb();
          }} else {{
            setTimeout(speakWeb, 150);
          }}
        }}
      }})();
    </script>
    """
    components.html(speech_html, height=84)


def _set_voice_quick_prompt(prompt_text: str) -> None:
    st.session_state["voice_text_input"] = prompt_text


def _render_floating_voice_fab(
    lang: str,
    res: Optional[Any],
    report: Optional[Any],
) -> None:
    """Render compact floating bottom-right Voice AI button with interactive popup Q&A."""
    with st.container(key="voice_fab_wrap"):
        with st.popover(
            f"🎙 {t(lang, 'app.voice_section_title')}",
            type="primary",
            width="content",
        ):
            st.markdown(
                f'<p class="rs-eyebrow" style="margin-bottom:0.2rem;">{html.escape(t(lang, "app.voice_section_eyebrow"))}</p>'
                f'<h4 style="margin:0 0 0.35rem 0;font-size:1.05rem;">{html.escape(t(lang, "app.voice_section_title"))}</h4>',
                unsafe_allow_html=True,
            )
            st.caption(t(lang, "app.voice_intro"))
            st.caption(t(lang, "app.voice_privacy_note"))

            for qkey in ("voice_quick_1", "voice_quick_2", "voice_quick_3"):
                qtext = t(lang, f"app.{qkey}")
                st.button(
                    qtext,
                    key=f"btn_{qkey}",
                    type="secondary",
                    on_click=_set_voice_quick_prompt,
                    args=(qtext,),
                )

            audio_val = st.audio_input(
                t(lang, "app.voice_mic_label"),
                sample_rate=16000,
                key="voice_mic_input",
            )
            typed_q = st.text_input(
                t(lang, "app.voice_text_label"),
                placeholder=t(lang, "app.voice_text_placeholder"),
                key="voice_text_input",
            )
            voice_consent = st.checkbox(
                t(lang, "app.voice_consent"),
                key="voice_consent_checked",
            )
            raw_audio = audio_val.getvalue() if audio_val is not None else None
            has_question = bool(raw_audio) or bool((typed_q or "").strip())
            ask_disabled = not (voice_consent and has_question)

            if st.button(
                t(lang, "app.voice_ask_btn"),
                key="voice_ask_btn",
                type="primary",
                disabled=ask_disabled,
            ):
                st.session_state.pop("_voice_error", None)
                history_pairs = [
                    (turn.heard_transcript, turn.spoken_reply)
                    for turn in st.session_state.get("_voice_history", [])
                    if isinstance(turn, VoiceTurnResult)
                ]
                ctx = build_sanitized_screening_context(lang=lang, res=res, report=report)
                with st.spinner(t(lang, "app.voice_spinner")):
                    try:
                        turn_out = ask_voice_assistant(
                            lang=lang,
                            screening_context=ctx,
                            audio_bytes=raw_audio,
                            audio_mime_type="audio/wav",
                            text_question=typed_q,
                            history=history_pairs,
                        )
                        hist = list(st.session_state.get("_voice_history", []))
                        hist.append(turn_out)
                        st.session_state["_voice_history"] = hist[-3:]
                        st.session_state["_voice_latest_autoplay"] = True
                    except VoiceAIError as exc:
                        st.session_state["_voice_error"] = exc.code

            v_err = st.session_state.get("_voice_error")
            if v_err == "missing_key":
                st.warning(t(lang, "app.voice_err_missing_key"))
            elif v_err == "rate_limited":
                st.warning(t(lang, "app.voice_err_rate_limited"))
            elif v_err:
                st.error(t(lang, "app.voice_err_failed"))

            turns = [
                item
                for item in st.session_state.get("_voice_history", [])
                if isinstance(item, VoiceTurnResult)
            ]
            autoplay_now = bool(st.session_state.pop("_voice_latest_autoplay", False))
            if turns:
                latest = turns[-1]
                if latest.heard_transcript:
                    st.markdown(
                        f'<div class="rs-voice-bubble-user">'
                        f'  <strong>{html.escape(t(lang, "app.voice_heard_label"))}:</strong> '
                        f'  {html.escape(latest.heard_transcript)}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f'<div class="rs-voice-bubble-ai">'
                    f'  <span class="rs-pill-charcoal" style="margin-bottom:0.45rem;">{html.escape(t(lang, "app.voice_reply_label"))}</span><br>'
                    f'  <span>{html.escape(latest.spoken_reply)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                _render_web_speech_card(
                    spoken_text=latest.spoken_reply,
                    bcp47_tag=latest.bcp47_tag,
                    lang=lang,
                    auto_play=autoplay_now,
                )


def _render_detailed_report_expander(report: DetailedReport, lang: str) -> None:
    """Render structured report expander."""
    with st.expander(t(lang, "app.expander_report"), expanded=False):
        st.markdown(
            f"**{t(lang, 'report.sec_ai_ui')}**\n"
            f"- {report.ai_result_label} (`{report.score_text}`)\n"
            f"- {report.score_note}\n\n"
            f"**{t(lang, 'report.sec_quality_ui')}**\n"
            f"- {report.image_quality_text}\n\n"
            f"**{t(lang, 'report.sec_heatmap_ui')}**\n"
            f"- {report.heatmap_text}"
        )

        if report.lesion_findings:
            lesion_lines = "\n".join(f"- {line}" for line in report.lesion_findings)
            st.markdown(f"**{t(lang, 'report.sec_lesions')}**\n{lesion_lines}")

        rf_lines = []
        for rf in report.risk_factors:
            rf_lines.append(
                f"- **{rf.factor}:** `{rf.value}` — {rf.assessment} ({rf.guideline})"
            )
        st.markdown(f"**{t(lang, 'report.sec_risk_ui')}**\n" + "\n".join(rf_lines))

        st.markdown(
            f"**{t(lang, 'report.sec_rec_ui')}**\n"
            f"- **{report.recommendation_title}:** {report.recommendation_text}"
        )

        lim_lines = "\n".join(f"- {item}" for item in report.limitations_items)
        st.markdown(f"**{t(lang, 'report.sec_limits_ui')}**\n{lim_lines}")


def _render_details(threshold_refer: float, threshold_low: float, lang: str) -> None:
    """Render collapsed Details section with thresholds, model info, and limitations."""
    with st.expander(t(lang, "app.expander_details"), expanded=False):
        thresh_refer_line = t(lang, "app.details_thresh_refer", refer=f"{threshold_refer:.4f}")
        thresh_unsure_line = t(
            lang,
            "app.details_thresh_unsure",
            low=f"{threshold_low:.4f}",
            refer=f"{threshold_refer:.4f}",
        )
        thresh_clear_line = t(lang, "app.details_thresh_clear", low=f"{threshold_low:.4f}")
        st.markdown(
            f"**{t(lang, 'app.details_thresholds_title')}**\n"
            f"- {thresh_refer_line}\n"
            f"- {thresh_unsure_line}\n"
            f"- {thresh_clear_line}\n\n"
            f"**{t(lang, 'app.details_model_title')}**\n"
            f"- {t(lang, 'app.details_model_line1')}\n"
            f"- {t(lang, 'app.details_model_line2')}\n\n"
            f"**{t(lang, 'app.details_limits_title')}**\n"
            f"- {t(lang, 'app.details_limit_1')}\n"
            f"- {t(lang, 'app.details_limit_2')}\n"
            f"- {t(lang, 'app.details_limit_3')}"
        )
        if EVAL_METRICS_PATH.exists():
            metrics = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
            tm = metrics.get("test_metrics")
            if isinstance(tm, dict):
                stats_line = t(
                    lang,
                    "app.details_test_stats",
                    sensitivity=tm.get("sensitivity"),
                    specificity=tm.get("specificity"),
                    precision=tm.get("precision"),
                    roc_auc=tm.get("roc_auc"),
                )
                st.markdown(f"**{t(lang, 'app.details_test_title')}**\n- {stats_line}")


def _render_interactive_learn_and_footer(lang: str) -> None:
    """Render interactive Diabetic Retinopathy stage explorer, cards, considerations, and Obsidian footer."""
    st.markdown(
        f'<div id="learn" class="rs-section-anchor">'
        f'  <p class="rs-eyebrow">{html.escape(t(lang, "app.learn_eyebrow"))}</p>'
        f'  <h2 class="rs-section-title">{html.escape(t(lang, "app.learn_title"))}</h2>'
        f'</div>',
        unsafe_allow_html=True,
    )

    stage_options = [0, 1, 2, 3]
    stage_names = {i: t(lang, f"app.learn_stage_{i}") for i in stage_options}
    selected_stage = st.segmented_control(
        t(lang, "app.learn_stage_label"),
        options=stage_options,
        default=0,
        format_func=lambda idx: stage_names[idx],
        key="learn_stage_ctrl",
    )
    if selected_stage is None:
        selected_stage = 0

    col_svg, col_txt = st.columns([1.0, 1.25], gap="large", vertical_alignment="center")
    with col_svg:
        st.markdown(
            f'<img src="{_stage_svg_uri(int(selected_stage))}" alt="" style="width:100%;display:block;border-radius:16px;" />',
            unsafe_allow_html=True,
        )
    with col_txt:
        st.markdown(
            f'<div class="rs-surface-card">'
            f'  <span class="rs-pill-charcoal">{html.escape(stage_names[int(selected_stage)])}</span>'
            f'  <p style="margin:0.75rem 0 0 0;font-size:0.98rem;line-height:1.65;color:#000000;">'
            f'    {html.escape(t(lang, f"app.learn_stage_{int(selected_stage)}_desc"))}'
            f'  </p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="rs-learn-grid">'
        f'  <div class="rs-learn-card"><p class="rs-serif-accent" style="color:#6D001A;font-size:1.3rem;margin:0;">01</p><h4 style="margin:0.25rem 0 0.4rem 0;font-size:1rem;">{html.escape(t(lang, "app.learn_1_t"))}</h4><p style="font-size:0.86rem;line-height:1.5;color:#4A4A4F;margin:0;">{html.escape(t(lang, "app.learn_1_b"))}</p></div>'
        f'  <div class="rs-learn-card"><p class="rs-serif-accent" style="color:#6D001A;font-size:1.3rem;margin:0;">02</p><h4 style="margin:0.25rem 0 0.4rem 0;font-size:1rem;">{html.escape(t(lang, "app.learn_2_t"))}</h4><p style="font-size:0.86rem;line-height:1.5;color:#4A4A4F;margin:0;">{html.escape(t(lang, "app.learn_2_b"))}</p></div>'
        f'  <div class="rs-learn-card"><p class="rs-serif-accent" style="color:#6D001A;font-size:1.3rem;margin:0;">03</p><h4 style="margin:0.25rem 0 0.4rem 0;font-size:1rem;">{html.escape(t(lang, "app.learn_3_t"))}</h4><p style="font-size:0.86rem;line-height:1.5;color:#4A4A4F;margin:0;">{html.escape(t(lang, "app.learn_3_b"))}</p></div>'
        f'  <div class="rs-learn-card"><p class="rs-serif-accent" style="color:#6D001A;font-size:1.3rem;margin:0;">04</p><h4 style="margin:0.25rem 0 0.4rem 0;font-size:1rem;">{html.escape(t(lang, "app.learn_4_t"))}</h4><p style="font-size:0.86rem;line-height:1.5;color:#4A4A4F;margin:0;">{html.escape(t(lang, "app.learn_4_b"))}</p></div>'
        f'  <div class="rs-learn-card"><p class="rs-serif-accent" style="color:#6D001A;font-size:1.3rem;margin:0;">05</p><h4 style="margin:0.25rem 0 0.4rem 0;font-size:1rem;">{html.escape(t(lang, "app.learn_5_t"))}</h4><p style="font-size:0.86rem;line-height:1.5;color:#4A4A4F;margin:0;">{html.escape(t(lang, "app.learn_5_b"))}</p></div>'
        f'  <div class="rs-learn-card"><p class="rs-serif-accent" style="color:#6D001A;font-size:1.3rem;margin:0;">06</p><h4 style="margin:0.25rem 0 0.4rem 0;font-size:1rem;">{html.escape(t(lang, "app.learn_6_t"))}</h4><p style="font-size:0.86rem;line-height:1.5;color:#4A4A4F;margin:0;">{html.escape(t(lang, "app.learn_6_b"))}</p></div>'
        f'</div>'
        f'<div class="rs-surface-card" style="margin-top:1.75rem;border-left:5px solid #6D001A;">'
        f'  <h3 style="margin:0 0 0.55rem 0;font-size:1.05rem;">{html.escape(t(lang, "app.med_consider_title"))}</h3>'
        f'  <ul style="margin:0;padding-left:1.2rem;color:#4A4A4F;font-size:0.88rem;line-height:1.6;">'
        f'    <li>{html.escape(t(lang, "app.med_consider_1"))}</li>'
        f'    <li>{html.escape(t(lang, "app.med_consider_2"))}</li>'
        f'    <li>{html.escape(t(lang, "app.med_consider_3"))}</li>'
        f'    <li>{html.escape(t(lang, "app.med_consider_4"))}</li>'
        f'  </ul>'
        f'</div>'
        f'<div class="rs-footer-dark">'
        f'  <div class="rs-footer-grid">'
        f'    <div class="rs-footer-col"><h4>{html.escape(t(lang, "app.footer_about_t"))}</h4><p>{html.escape(t(lang, "app.footer_about_b"))}</p></div>'
        f'    <div class="rs-footer-col"><h4>{html.escape(t(lang, "app.footer_screen_t"))}</h4><p>{html.escape(t(lang, "app.footer_screen_b"))}</p></div>'
        f'    <div class="rs-footer-col"><h4>{html.escape(t(lang, "app.footer_edu_t"))}</h4><p>{html.escape(t(lang, "app.footer_edu_b"))}</p></div>'
        f'    <div class="rs-footer-col"><h4>{html.escape(t(lang, "app.footer_contact_t"))}</h4><p>{html.escape(t(lang, "app.footer_contact_b"))}</p></div>'
        f'  </div>'
        f'  <div class="rs-footer-bottom">'
        f'    <span><strong>{html.escape(t(lang, "app.notice_label"))}:</strong> {html.escape(t(lang, "app.disclaimer_line"))}</span>'
        f'    <span>{html.escape(t(lang, "app.footer_privacy"))}</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_2d_lesion_viewer(
    photo: Image.Image,
    lesion_probs: Any,
    lesion_pix_thresh: Any,
    lang: str,
    *,
    interactive_toggles: bool = True,
    container_key: str = "lesions_viewer",
) -> None:
    """Render the 2D experimental haemorrhages and hard exudates overlay card."""
    show_he_cur = bool(st.session_state.get("toggle_haemorrhages", True))
    show_ex_cur = bool(st.session_state.get("toggle_hard_exudates", True))
    with st.container(key=container_key):
        col_lesion_img, col_lesion_ctrl = st.columns([1.5, 1.0], gap="large")
        with col_lesion_img:
            if show_he_cur or show_ex_cur:
                lesion_overlay = render_lesion_overlay(
                    base_rgb=photo,
                    prob_map=lesion_probs,
                    show_haemorrhages=show_he_cur,
                    show_hard_exudates=show_ex_cur,
                    pixel_thresholds=lesion_pix_thresh,
                )
                st.image(
                    lesion_overlay,
                    caption=t(lang, "app.caption_lesions"),
                    width="stretch",
                )
            else:
                st.image(
                    photo,
                    caption=t(lang, "app.lesions_off_caption"),
                    width="stretch",
                )
        with col_lesion_ctrl:
            st.markdown(
                f'<h3 style="margin:0 0 0.35rem 0;font-size:1.2rem;font-weight:800;">{html.escape(t(lang, "app.lesions_heading"))}</h3>'
                f'<p style="font-size:0.86rem;color:#4A4A4F;margin:0 0 0.9rem 0;">{html.escape(t(lang, "app.lesions_note"))}</p>',
                unsafe_allow_html=True,
            )
            if interactive_toggles:
                show_he = st.toggle(
                    t(lang, "app.toggle_haemorrhages"),
                    key="toggle_haemorrhages",
                )
                show_ex = st.toggle(
                    t(lang, "app.toggle_hard_exudates"),
                    key="toggle_hard_exudates",
                )
                _save_widget_state("toggle_haemorrhages", show_he)
                _save_widget_state("toggle_hard_exudates", show_ex)

            st.markdown(
                f'<div style="background:#F7F7F8;border:1px solid #E2E2E6;border-radius:12px;padding:0.9rem 1rem;margin-top:0.85rem;">'
                f'  <p class="rs-eyebrow" style="margin-bottom:0.4rem;">{html.escape(t(lang, "app.legend_title"))}</p>'
                f'  <p style="margin:0.25rem 0;font-size:0.86rem;font-weight:600;color:#DC2626;">■ {html.escape(t(lang, "app.legend_haemorrhages"))}</p>'
                f'  <p style="margin:0.25rem 0;font-size:0.86rem;font-weight:600;color:#CA8A04;">■ {html.escape(t(lang, "app.legend_hard_exudates"))}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _mask_from_prob_map(
    prob_map: Any,
    channel_idx: int,
    target_hw: Tuple[int, int],
    threshold: float,
) -> np.ndarray:
    """Resize a probability channel cleanly to ``target_hw`` (H, W) and apply threshold."""
    h, w = target_hw
    if prob_map is None or getattr(prob_map, "shape", (0,))[0] <= channel_idx:
        return np.zeros((h, w), dtype=bool)
    ch = np.asarray(prob_map[channel_idx], dtype=np.float32)
    if ch.shape != (h, w):
        ch_img = Image.fromarray(np.clip(ch, 0.0, 1.0), mode="F").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        ch = np.asarray(ch_img, dtype=np.float32)
    return ch >= float(threshold)


def _render_3d_lesion_view(
    photo: Optional[Image.Image],
    lesion_probs: Any,
    lesion_pix_thresh: Any,
    lang: str,
) -> None:
    """Render illustrative 3D eyeball orientation viewer with detected lesions and summary stats."""
    if photo is None:
        return
    with st.container(key="lesions_3d_viewer"):
        st.markdown(f"**{t(lang, 'vis.section_3d_title')}**")

        if lesion_probs is not None:
            tog3d_1, tog3d_2 = st.columns(2)
            with tog3d_1:
                show_3d_he = st.toggle(
                    t(lang, "vis.toggle_3d_haemorrhages"),
                    key="toggle_3d_haemorrhages",
                )
            with tog3d_2:
                show_3d_ex = st.toggle(
                    t(lang, "vis.toggle_3d_hard_exudates"),
                    key="toggle_3d_hard_exudates",
                )
            _save_widget_state("toggle_3d_haemorrhages", show_3d_he)
            _save_widget_state("toggle_3d_hard_exudates", show_3d_ex)
        else:
            show_3d_he = False
            show_3d_ex = False
            st.caption(t(lang, "vis.lesion_unavailable"))

        img_rgb = np.asarray(photo.convert("RGB"), dtype=np.uint8)
        h, w = img_rgb.shape[:2]
        pix = lesion_pix_thresh if isinstance(lesion_pix_thresh, dict) else {}
        haem_mask = (
            _mask_from_prob_map(lesion_probs, 0, (h, w), float(pix.get("Haemorrhages", 0.5)))
            if (lesion_probs is not None and show_3d_he)
            else np.zeros((h, w), dtype=bool)
        )
        exud_mask = (
            _mask_from_prob_map(lesion_probs, 1, (h, w), float(pix.get("Hard Exudates", 0.5)))
            if (lesion_probs is not None and show_3d_ex)
            else np.zeros((h, w), dtype=bool)
        )

        try:
            fig_3d, _eye_info = eye_model_figure(
                img_rgb=img_rgb,
                haem=haem_mask,
                exud=exud_mask,
                height=560,
            )
            fig_3d.update_layout(
                paper_bgcolor="#05070d",
                margin=dict(l=4, r=4, t=72, b=14),
                font=dict(color="#e2e8f0"),
                legend=dict(
                    orientation="h",
                    y=0,
                    x=0.5,
                    xanchor="center",
                    itemsizing="constant",
                    font=dict(color="#e2e8f0"),
                ),
            )
            if fig_3d.layout.updatemenus:
                fig_3d.layout.updatemenus[0].update(
                    font=dict(color="#f1f5f9", size=10),
                    bgcolor="#0f1b33",
                    bordercolor="#335c9c",
                    pad=dict(t=4, b=6, l=2, r=2),
                )
            st.plotly_chart(
                fig_3d,
                width="stretch",
                theme=None,
                config={"displayModeBar": "hover", "displaylogo": False, "responsive": True},
                key="plotly_3d_eye_model",
            )
        except ValueError:
            st.caption(t(lang, "vis.lesion_unavailable"))

        if lesion_probs is not None:
            stats = compute_lesion_summary_stats(
                prob_map=lesion_probs,
                base_rgb=photo,
                pixel_thresholds=lesion_pix_thresh,
            )
            rows = [
                "| "
                + " | ".join(
                    [
                        t(lang, "vis.table_type"),
                        t(lang, "vis.table_regions"),
                        t(lang, "vis.table_area"),
                        t(lang, "vis.table_quadrants"),
                    ]
                )
                + " |",
                "| --- | ---: | ---: | --- |",
            ]
            name_map = {
                "Haemorrhages": t(lang, "vis.haemorrhages_name"),
                "Hard Exudates": t(lang, "vis.hard_exudates_name"),
            }
            q_ul = t(lang, "vis.quad_ul")
            q_ur = t(lang, "vis.quad_ur")
            q_ll = t(lang, "vis.quad_ll")
            q_lr = t(lang, "vis.quad_lr")
            for key in ("Haemorrhages", "Hard Exudates"):
                st_item = stats.get(key)
                if st_item is None:
                    continue
                qp = st_item.quadrant_pcts
                q_str = (
                    f"{q_ul} {qp['upper_left']:.0f}% · "
                    f"{q_ur} {qp['upper_right']:.0f}% · "
                    f"{q_ll} {qp['lower_left']:.0f}% · "
                    f"{q_lr} {qp['lower_right']:.0f}%"
                )
                rows.append(
                    f"| {name_map[key]} | {st_item.region_count} | {st_item.retina_area_pct:.2f}% | {q_str} |"
                )
            st.markdown("\n".join(rows))

        st.caption(t(lang, "vis.caption_3d_lesion"))


def _render_performance_landscape(
    threshold_refer: float,
    current_score: Optional[float],
    lang: str,
) -> None:
    """Render collapsed Model Performance Landscape & IDRiD test metrics from saved files only."""
    with st.expander(t(lang, "vis.expander_landscape"), expanded=False):
        eval_metrics = load_saved_eval_metrics(EVAL_METRICS_PATH)
        preds = load_saved_referral_predictions()

        dataset_name = preds["dataset"] if preds is not None else "APTOS 2019"
        if preds is not None:
            sample_count: object = preds["test_samples"]
        elif eval_metrics and eval_metrics.get("test_samples") is not None:
            sample_count = eval_metrics["test_samples"]
        else:
            sample_count = "Not yet measured"

        st.markdown(
            f"**{t(lang, 'vis.test_dataset_line', dataset=dataset_name, count=sample_count)}**"
        )

        if preds is not None:
            ts, ws, z_grid = compute_performance_landscape(
                y_true=preds["y_true"],
                y_prob=preds["y_prob"],
            )
            fig_land = build_performance_landscape_figure(
                thresholds=ts,
                weights=ws,
                z_grid=z_grid,
                app_threshold=threshold_refer,
                y_true=preds["y_true"],
                y_prob=preds["y_prob"],
                image_score=current_score,
                x_label=t(lang, "vis.axis_threshold"),
                y_label=t(lang, "vis.axis_weight"),
                z_label=t(lang, "vis.axis_score"),
                threshold_label=t(lang, "vis.trace_threshold", thresh=f"{threshold_refer:.4f}"),
                image_score_label=t(
                    lang,
                    "vis.trace_image_score",
                    score=f"{current_score:.3f}" if current_score is not None else "-",
                ),
            )
            st.plotly_chart(
                fig_land,
                width="stretch",
                theme=None,
                config={"displayModeBar": "hover", "displaylogo": False, "responsive": True},
                key="plotly_perf_landscape",
            )
        else:
            st.markdown(t(lang, "vis.landscape_not_measured"))
            if eval_metrics and isinstance(eval_metrics.get("test_metrics"), dict):
                tm = eval_metrics["test_metrics"]
                st.markdown(
                    t(
                        lang,
                        "vis.saved_operating_point",
                        thresh=f"{float(tm.get('threshold', threshold_refer)):.4f}",
                        sens=tm.get("sensitivity"),
                        spec=tm.get("specificity"),
                        prec=tm.get("precision"),
                        auc=tm.get("roc_auc"),
                    )
                )

        st.caption(t(lang, "vis.caption_landscape"))

        idrid_metrics = load_saved_idrid_metrics()
        if idrid_metrics is not None:
            bar_fig = build_lesion_bar_figure(
                idrid_metrics=idrid_metrics,
                haem_label=t(lang, "vis.haemorrhages_name"),
                exud_label=t(lang, "vis.hard_exudates_name"),
                dice_label=t(lang, "vis.metric_dice"),
                pr_auc_label=t(lang, "vis.metric_pr_auc"),
                score_label=f"{t(lang, 'vis.metric_dice')} / {t(lang, 'vis.metric_pr_auc')}",
            )
            if bar_fig is not None:
                st.markdown(
                    f"**{t(lang, 'vis.lesion_metrics_heading', dataset='IDRiD', count=idrid_metrics.get('official_test_images', 'Not yet measured'))}**"
                )
                st.plotly_chart(
                    bar_fig,
                    width="stretch",
                    config={"displayModeBar": "hover", "displaylogo": False, "responsive": True},
                    key="plotly_idrid_bar",
                )
            else:
                st.markdown(t(lang, "vis.lesion_metrics_not_measured"))
        else:
            st.markdown(t(lang, "vis.lesion_metrics_not_measured"))

        st.markdown(f"**{t(lang, 'vis.pr_curves_heading')}**")
        pr_curves = load_saved_idrid_pr_curves()
        if pr_curves is not None:
            pr_fig = build_lesion_pr_curve_figure(
                pr_curves=pr_curves,
                haem_label=t(lang, "vis.haemorrhages_name"),
                exud_label=t(lang, "vis.hard_exudates_name"),
                recall_label=t(lang, "vis.axis_recall"),
                precision_label=t(lang, "vis.axis_precision"),
            )
            if pr_fig is not None:
                st.plotly_chart(
                    pr_fig,
                    width="stretch",
                    config={"displayModeBar": "hover", "displaylogo": False, "responsive": True},
                    key="plotly_idrid_pr",
                )
            else:
                st.markdown(t(lang, "vis.pr_curves_not_measured"))
        else:
            st.markdown(t(lang, "vis.pr_curves_not_measured"))


def main() -> None:
    st.markdown(INTERACTIVE_THEME_CSS, unsafe_allow_html=True)

    current_lang = st.session_state.get("ui_lang", "en")
    if current_lang not in SUPPORTED_LANGUAGES:
        current_lang = "en"
    lang = _render_navigation(current_lang)

    prev_lang = st.session_state.get("_active_ui_lang", lang)
    lang_switched = lang != prev_lang
    st.session_state["_active_ui_lang"] = lang
    _init_and_sync_saved_widgets(lang_switched=lang_switched)

    loaded = get_loaded_model(str(BEST_MODEL_PATH))
    if loaded is not None:
        model, payload = loaded
        threshold_refer = float(payload.get("threshold_refer", 0.50))
        threshold_low = float(payload.get("threshold_low", 0.35))
        image_size = int(payload.get("image_size", IMAGE_SIZE))
    else:
        model = None
        threshold_refer = 0.50
        threshold_low = 0.35
        image_size = IMAGE_SIZE

    _render_hero_section(lang)

    # Compute current step stage for the live journey indicator
    active_demo = st.session_state.get("_demo_upload")
    # Placeholder rendered after upload; updated dynamically via cached state if already screened
    has_screen_cache = st.session_state.get("_active_screen_cache") is not None
    step_stage = 4 if has_screen_cache else 1
    _render_about_and_journey(lang, step_stage=step_stage)

    # Screening Section
    st.markdown(
        f'<div id="screening" class="rs-section-anchor">'
        f'  <p class="rs-eyebrow">{html.escape(t(lang, "app.screening_eyebrow"))}</p>'
        f'  <h2 class="rs-section-title">{html.escape(t(lang, "app.screening_title"))}</h2>'
        f'  <p style="font-size:0.88rem;color:#4A4A4F;margin:0 0 0.85rem 0;">{html.escape(t(lang, "app.screening_formats"))}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    uploaded = None
    if model is None:
        msg = html.escape(t(lang, "app.model_unavailable", folder=BEST_MODEL_PATH.parent.name))
        st.markdown(
            f'<div class="rs-card-obsidian">'
            f'  <h3 style="margin:0 0 0.35rem 0;font-size:1.05rem;">! {html.escape(t(lang, "app.notice_label"))}</h3>'
            f'  <p style="margin:0;">{msg}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        uploaded = st.file_uploader(
            "fundus_photo_uploader",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            label_visibility="collapsed",
            key="fundus_uploader",
        )
        # Instant interactive demo bar so users can explore the real model immediately
        st.caption(t(lang, "app.demo_title"))
        d1, d2, d3 = st.columns([1.2, 1.2, 0.9], gap="small")
        with d1:
            if st.button(t(lang, "app.demo_btn_fundus"), key="demo_fundus_btn", type="secondary"):
                st.session_state["_demo_upload"] = (
                    "demo_fundus.png",
                    _make_demo_fundus_bytes(rejected_mode=False),
                )
        with d2:
            if st.button(t(lang, "app.demo_btn_reject"), key="demo_reject_btn", type="secondary"):
                st.session_state["_demo_upload"] = (
                    "demo_non_retina.png",
                    _make_demo_fundus_bytes(rejected_mode=True),
                )
        with d3:
            if active_demo is not None and st.button(
                t(lang, "app.demo_btn_clear"), key="demo_clear_btn", type="secondary"
            ):
                st.session_state.pop("_demo_upload", None)
                st.session_state.pop("_active_screen_cache", None)
                st.session_state.pop("_active_pdf_cache", None)
                st.session_state.pop("_voice_summary_active", None)
                st.rerun()

    # Optional Medical Reports Extractor directly above Clinical context (optional)
    _render_medical_reports_importer(lang)
    patient_ctx = _render_optional_context(lang)

    report: Optional[DetailedReport] = None
    accepted_res = None

    # Determine active image source (real upload takes priority over synthetic demo)
    raw_bytes: Optional[bytes] = None
    cache_key: Optional[Tuple[Any, ...]] = None
    is_demo = False
    if uploaded is not None:
        st.session_state.pop("_demo_upload", None)
        raw_bytes = uploaded.getvalue()
        digest = hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()
        cache_key = ("real", uploaded.file_id, uploaded.name, len(raw_bytes), digest)
    elif isinstance(st.session_state.get("_demo_upload"), tuple):
        demo_name, demo_bytes = st.session_state["_demo_upload"]
        raw_bytes = demo_bytes
        digest = hashlib.blake2b(demo_bytes, digest_size=16).hexdigest()
        cache_key = ("demo", demo_name, len(demo_bytes), digest)
        is_demo = True

    if model is not None:
        if raw_bytes is None or cache_key is None:
            st.session_state.pop("_active_screen_cache", None)
            st.session_state.pop("_active_pdf_cache", None)
            st.session_state.pop("_voice_summary_active", None)
        else:
            if is_demo:
                st.markdown(
                    f'<span class="rs-pill-charcoal" style="margin-top:0.5rem;">{html.escape(t(lang, "app.demo_badge"))}</span>',
                    unsafe_allow_html=True,
                )

            # Permanent slot before branch keeps widget indices constant so st.tabs never resets
            status_slot = st.empty()
            cached = st.session_state.get("_active_screen_cache")
            if cached is not None and cached.get("key") == cache_key:
                res = cached["res"]
                orig_preview: Optional[Image.Image] = cached.get("orig_preview")
                lesion_probs = cached["lesion_probs"]
                flagged_lesions: List[Tuple[str, float, float]] = cached["flagged_lesions"]
                lesion_pix_thresh = cached["lesion_pix_thresh"]
            else:
                # Primary Step 2 QA + Step 3 EfficientNet-B0 + Grad-CAM runs in <0.5s cleanly
                with status_slot.status(t(lang, "app.spinner_screening"), expanded=False) as status_box:
                    res = screen_uploaded_bytes(
                        raw_bytes=raw_bytes,
                        model=model,
                        threshold_refer=threshold_refer,
                        threshold_low=threshold_low,
                        image_size=image_size,
                        device="cpu",
                    )
                    orig_preview = None
                    if res.accepted:
                        try:
                            orig_preview = _prepare_original_preview(raw_bytes)
                        except Exception:  # noqa: BLE001
                            orig_preview = res.processed_image
                    lesion_probs = None
                    flagged_lesions = []
                    lesion_pix_thresh = None
                    if res.accepted and res.processed_image is not None:
                        lesion_bundle = (
                            get_loaded_lesion_model(str(DEFAULT_LESION_MODEL_PATH))
                            if DEFAULT_LESION_MODEL_PATH is not None
                            else None
                        )
                        if lesion_bundle is not None:
                            lesion_model, lesion_payload = lesion_bundle
                            lesion_pix_thresh = lesion_payload.get(
                                "pixel_thresholds", {"Haemorrhages": 0.5, "Hard Exudates": 0.5}
                            )
                            lesion_area_thresh = lesion_payload.get(
                                "area_thresholds", {"Haemorrhages": 0.0005, "Hard Exudates": 0.0005}
                            )
                            highres_cropped = pad_to_square(crop_black_borders(load_rgb_image(raw_bytes)))
                            lesion_probs, _ = infer_lesion_overlays_from_pil(
                                model=lesion_model,
                                image=highres_cropped,
                                pixel_thresholds=lesion_pix_thresh,
                                area_thresholds=lesion_area_thresh,
                                patch_size=int(lesion_payload.get("patch_size", 512)),
                                max_long_edge=int(lesion_payload.get("max_long_edge", 1536)),
                                device="cpu",
                            )
                            flagged_lesions = extract_flagged_lesions(
                                prob_map=lesion_probs,
                                pixel_thresholds=lesion_pix_thresh,
                                area_thresholds=lesion_area_thresh,
                            )
                    status_box.update(
                        label=t(lang, "app.qa_passed_title")
                        if res.accepted
                        else t(lang, "app.qa_failed_title"),
                        state="complete" if res.accepted else "error",
                    )

                st.session_state["_active_screen_cache"] = {
                    "key": cache_key,
                    "res": res,
                    "orig_preview": orig_preview,
                    "lesion_probs": lesion_probs,
                    "flagged_lesions": flagged_lesions,
                    "lesion_pix_thresh": lesion_pix_thresh,
                }

            disclaimer_html = html.escape(t(lang, "app.disclaimer_line"))
            notice_label_html = html.escape(t(lang, "app.notice_label"))

            if not res.accepted:
                err_prefix = html.escape(t(lang, "errors.prefix"))
                err_body = html.escape(
                    translate_rejection_reason(lang, res.error_message or "", res.quality)
                )
                st.markdown(
                    f'<div class="rs-card-obsidian" style="margin:1.25rem 0;">'
                    f'  <span class="rs-pill-mist">! {html.escape(t(lang, "app.badge_rejected"))}</span>'
                    f'  <h3 style="margin:0.65rem 0 0.35rem 0;font-size:1.15rem;">{html.escape(t(lang, "app.qa_failed_title"))}</h3>'
                    f'  <p style="margin:0 0 0.45rem 0;font-weight:600;">{err_prefix} {err_body}</p>'
                    f'  <p style="margin:0 0 0.5rem 0;font-size:0.86rem;">{html.escape(t(lang, "app.qa_retry_hint"))}</p>'
                    f'  <p style="margin:0;font-size:0.82rem;opacity:0.85;"><strong>{notice_label_html}:</strong> {disclaimer_html}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                assert res.probability is not None
                accepted_res = res
                heading = html.escape(t(lang, f"decisions.{res.risk_band}"))
                badge_map = {
                    "refer": ("!", t(lang, "app.badge_refer")),
                    "no_referral": ("✓", t(lang, "app.badge_no_referral")),
                    "unsure": ("◆", t(lang, "app.badge_unsure")),
                }
                symbol, badge_txt = badge_map.get(res.risk_band, ("◆", t(lang, "app.badge_unsure")))
                hero_card_cls = "rs-card-charcoal" if res.risk_band == "refer" else "rs-card-obsidian"
                unsure_extra = (
                    f'<p style="margin:0.2rem 0 0 0;font-size:0.86rem;font-weight:600;">'
                    f'{html.escape(t(lang, "app.unsure_sublabel"))}</p>'
                    if res.risk_band == "unsure"
                    else ""
                )
                score_val = float(res.probability)
                score_pct = int(round(score_val * 100))
                score_line = html.escape(t(lang, "app.score_line", score=f"{score_val:.3f}"))
                score_help = html.escape(t(lang, "app.score_help", score=f"{score_val:.3f}"))

                lesion_findings = [
                    t(
                        lang,
                        "report.lesion_flagged",
                        lesion=t(lang, f"report.lesion_name_{lesion_key}"),
                        area_pct=f"{area_pct:.2f}",
                        peak=f"{peak:.2f}",
                    )
                    for lesion_key, area_pct, peak in flagged_lesions
                ]
                report = build_detailed_report(
                    res,
                    patient_ctx,
                    lesion_findings=lesion_findings,
                    lang=lang,
                )

                q = res.quality
                qa_line = (
                    t(
                        lang,
                        "app.qa_metrics_line",
                        width=q.width,
                        height=q.height,
                        brightness=f"{q.brightness:.1f}",
                        blur_score=f"{q.blur_score:.1f}",
                        ratio=f"{q.red_blue_ratio:.2f}",
                    )
                    if q is not None
                    else ""
                )

                st.markdown(
                    f'<h3 class="rs-section-title" style="margin-top:1rem;">{html.escape(t(lang, "app.dash_heading"))}</h3>',
                    unsafe_allow_html=True,
                )

                tab_overview, tab_visual, tab_boundary, tab_risk = st.tabs(
                    [
                        t(lang, "app.tab_overview"),
                        t(lang, "app.tab_visual_lab"),
                        t(lang, "app.tab_boundary"),
                        t(lang, "app.tab_risk"),
                    ]
                )

                orig_display = orig_preview if orig_preview is not None else res.processed_image

                with tab_overview:
                    st.markdown(
                        f'<div class="rs-dash-grid">'
                        f'  <div class="{hero_card_cls}">'
                        f'    <p style="font-size:0.72rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;margin:0 0 0.4rem 0;opacity:0.85;">{html.escape(t(lang, "app.dash_category_lbl"))}</p>'
                        f'    <span class="rs-pill-mist">{symbol} {html.escape(badge_txt)}</span>'
                        f'    <h2 style="font-size:clamp(1.5rem,2.2vw,2rem);font-weight:800;margin:0.35rem 0 0.25rem 0;">{heading}</h2>'
                        f'    {unsure_extra}'
                        f'    <p style="margin:0.65rem 0 0 0;font-size:0.8rem;opacity:0.9;"><strong>{notice_label_html}:</strong> {disclaimer_html}</p>'
                        f'  </div>'
                        f'  <div class="rs-surface-card">'
                        f'    <p class="rs-eyebrow" style="margin-bottom:0.3rem;">{html.escape(t(lang, "app.dash_confidence_lbl"))}</p>'
                        f'    <p style="font-size:1.35rem;font-weight:800;margin:0.15rem 0;color:#000000;">{score_line}</p>'
                        f'    <div class="rs-score-track"><div class="rs-score-fill" style="width:{score_pct}%;"></div></div>'
                        f'    <p style="font-size:0.8rem;line-height:1.45;color:#4A4A4F;margin:0;">{score_help}</p>'
                        f'  </div>'
                        f'  <div class="rs-surface-card">'
                        f'    <p class="rs-eyebrow" style="margin-bottom:0.3rem;">{html.escape(t(lang, "app.dash_quality_lbl"))}</p>'
                        f'    <p style="font-size:1.05rem;font-weight:700;margin:0.2rem 0 0.45rem 0;color:#000000;">✓ {html.escape(t(lang, "app.qa_passed_title"))}</p>'
                        f'    <p style="font-size:0.8rem;line-height:1.45;color:#4A4A4F;margin:0;">{html.escape(qa_line)}</p>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # Always show Original Retinal Image + Grad-CAM Heatmap View side-by-side right in Overview!
                    if orig_display is not None and res.gradcam_overlay is not None:
                        with st.container(key="overview_viewer"):
                            st.markdown(
                                f'<p class="rs-viewer-title">{html.escape(t(lang, "app.viewer_heading"))}</p>'
                                f'<p class="rs-viewer-sub">{html.escape(t(lang, "app.gradcam_explain"))}</p>',
                                unsafe_allow_html=True,
                            )
                            o_col1, o_col2 = st.columns(2, gap="large")
                            with o_col1:
                                st.image(orig_display, width="stretch")
                                st.markdown(
                                    f'<p class="rs-viewer-caption">{html.escape(t(lang, "app.original_photo_label"))}</p>',
                                    unsafe_allow_html=True,
                                )
                            with o_col2:
                                st.image(res.gradcam_overlay, width="stretch")
                                st.markdown(
                                    f'<p class="rs-viewer-caption">{html.escape(t(lang, "app.gradcam_heatmap_label"))}</p>',
                                    unsafe_allow_html=True,
                                )

                    if report.urgent_red_flags:
                        st.markdown(
                            f'<div class="rs-urgent-alert">'
                            f'  <span class="rs-pill-mist" style="margin-bottom:0.4rem;">! URGENT</span><br>'
                            f'  <strong>{html.escape(report.recommendation_title)}:</strong> '
                            f'  <span>{html.escape(report.recommendation_text)}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    if lesion_probs is not None and res.processed_image is not None:
                        _render_2d_lesion_viewer(
                            photo=res.processed_image,
                            lesion_probs=lesion_probs,
                            lesion_pix_thresh=lesion_pix_thresh,
                            lang=lang,
                            interactive_toggles=True,
                            container_key="lesions_viewer",
                        )

                    _render_3d_lesion_view(
                        photo=res.processed_image,
                        lesion_probs=lesion_probs,
                        lesion_pix_thresh=lesion_pix_thresh,
                        lang=lang,
                    )
                    _render_performance_landscape(
                        threshold_refer=threshold_refer,
                        current_score=res.probability,
                        lang=lang,
                    )

                    st.markdown(
                        f'<div class="rs-surface-card" style="margin-bottom:1rem;">'
                        f'  <p class="rs-eyebrow" style="margin-bottom:0.3rem;">{html.escape(t(lang, "app.dash_summary_lbl"))}</p>'
                        f'  <p style="font-size:1rem;font-weight:700;margin:0 0 0.7rem 0;color:#000000;">{html.escape(report.ai_result_label)} ({html.escape(report.score_text)})</p>'
                        f'  <p class="rs-eyebrow" style="margin-bottom:0.3rem;">{html.escape(t(lang, "app.dash_next_lbl"))}</p>'
                        f'  <p style="font-size:0.95rem;font-weight:700;margin:0 0 0.25rem 0;color:#000000;">{html.escape(report.recommendation_title)}</p>'
                        f'  <p style="font-size:0.88rem;line-height:1.55;color:#4A4A4F;margin:0;">{html.escape(report.recommendation_text)}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    if st.button(
                        t(lang, "app.voice_summary_btn"),
                        key="voice_summary_btn",
                        type="secondary",
                    ):
                        st.session_state["_voice_summary_active"] = True
                        st.session_state["_voice_summary_autoplay"] = True
                    if st.session_state.get("_voice_summary_active"):
                        summary_spoken = build_spoken_results_summary(
                            lang=lang,
                            decision_heading=t(lang, f"decisions.{res.risk_band}"),
                            score_val=score_val,
                            recommendation_title=report.recommendation_title,
                            recommendation_text=report.recommendation_text,
                            urgent_red_flags=bool(report.urgent_red_flags),
                        )
                        _render_web_speech_card(
                            spoken_text=summary_spoken,
                            bcp47_tag=get_bcp47_tag(lang),
                            lang=lang,
                            auto_play=bool(st.session_state.pop("_voice_summary_autoplay", False)),
                        )

                with tab_visual:
                    with st.container(key="lab_viewer"):
                        st.markdown(
                            f'<p class="rs-viewer-title">{html.escape(t(lang, "app.viewer_heading"))}</p>'
                            f'<p class="rs-viewer-sub">{html.escape(t(lang, "app.gradcam_explain"))}</p>',
                            unsafe_allow_html=True,
                        )
                        mode_labels = {
                            "split": t(lang, "app.viewer_mode_split"),
                            "swipe": t(lang, "app.viewer_mode_swipe"),
                            "blend": t(lang, "app.viewer_mode_blend"),
                        }
                        v_mode = (
                            st.segmented_control(
                                t(lang, "app.viewer_mode_label"),
                                options=["split", "swipe", "blend"],
                                default="split",
                                format_func=lambda m: mode_labels[m],
                                key="visual_lab_mode",
                            )
                            or "split"
                        )

                        if v_mode == "split":
                            col1, col2 = st.columns(2, gap="large")
                            with col1:
                                st.image(orig_display, width="stretch")
                                st.markdown(
                                    f'<p class="rs-viewer-caption">{html.escape(t(lang, "app.original_photo_label"))}</p>',
                                    unsafe_allow_html=True,
                                )
                            with col2:
                                st.image(res.gradcam_overlay, width="stretch")
                                st.markdown(
                                    f'<p class="rs-viewer-caption">{html.escape(t(lang, "app.gradcam_heatmap_label"))}</p>',
                                    unsafe_allow_html=True,
                                )
                        elif v_mode == "swipe" and res.processed_image is not None and res.gradcam_overlay is not None:
                            _render_swipe_compare_widget(
                                photo=res.processed_image,
                                overlay=res.gradcam_overlay,
                                left_caption=t(lang, "app.caption_photo"),
                                right_caption=t(lang, "app.caption_attention"),
                                hint_text=t(lang, "app.viewer_swipe_hint"),
                            )
                        elif res.processed_image is not None and res.gradcam_overlay is not None:
                            alpha_pct = st.slider(
                                t(lang, "app.viewer_blend_slider"),
                                min_value=0,
                                max_value=100,
                                value=65,
                                step=5,
                                key="gradcam_blend_slider",
                            )
                            blended = Image.blend(
                                res.processed_image.convert("RGB"),
                                res.gradcam_overlay.convert("RGB"),
                                alpha=alpha_pct / 100.0,
                            )
                            st.image(blended, width="stretch")
                            st.markdown(
                                f'<p class="rs-viewer-caption">{html.escape(t(lang, "app.caption_attention"))} ({alpha_pct}%)</p>',
                                unsafe_allow_html=True,
                            )

                    lesion_bundle = (
                        get_loaded_lesion_model(str(DEFAULT_LESION_MODEL_PATH))
                        if DEFAULT_LESION_MODEL_PATH is not None
                        else None
                    )
                    if lesion_bundle is not None and res.processed_image is not None:
                        if lesion_probs is None:
                            st.markdown(
                                f'<div class="rs-surface-card" style="margin-top:0.75rem;">'
                                f'  <h4 style="margin:0 0 0.25rem 0;font-size:1.05rem;">{html.escape(t(lang, "app.lesions_heading"))}</h4>'
                                f'  <p style="font-size:0.86rem;color:#4A4A4F;margin:0 0 0.5rem 0;">{html.escape(t(lang, "app.lesion_scan_desc"))}</p>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            if st.button(
                                t(lang, "app.lesion_scan_btn"),
                                key="run_lesion_scan_btn",
                                type="primary",
                            ):
                                with st.spinner(t(lang, "app.spinner_lesions")):
                                    lesion_model, lesion_payload = lesion_bundle
                                    pix_t = lesion_payload.get(
                                        "pixel_thresholds", {"Haemorrhages": 0.5, "Hard Exudates": 0.5}
                                    )
                                    area_t = lesion_payload.get(
                                        "area_thresholds",
                                        {"Haemorrhages": 0.0005, "Hard Exudates": 0.0005},
                                    )
                                    highres_cropped = pad_to_square(
                                        crop_black_borders(load_rgb_image(raw_bytes))
                                    )
                                    probs_out, _ = infer_lesion_overlays_from_pil(
                                        model=lesion_model,
                                        image=highres_cropped,
                                        pixel_thresholds=pix_t,
                                        area_thresholds=area_t,
                                        patch_size=int(lesion_payload.get("patch_size", 512)),
                                        max_long_edge=int(lesion_payload.get("max_long_edge", 1536)),
                                        device="cpu",
                                    )
                                    flagged_out = extract_flagged_lesions(
                                        prob_map=probs_out,
                                        pixel_thresholds=pix_t,
                                        area_thresholds=area_t,
                                    )
                                    st.session_state["_active_screen_cache"]["lesion_probs"] = probs_out
                                    st.session_state["_active_screen_cache"]["flagged_lesions"] = flagged_out
                                    st.session_state["_active_screen_cache"]["lesion_pix_thresh"] = pix_t
                                    st.rerun()
                        else:
                            _render_2d_lesion_viewer(
                                photo=res.processed_image,
                                lesion_probs=lesion_probs,
                                lesion_pix_thresh=lesion_pix_thresh,
                                lang=lang,
                                interactive_toggles=False,
                                container_key="lab_lesions_viewer",
                            )

                with tab_boundary:
                    low_pct = round(threshold_low * 100.0, 2)
                    unsure_pct = round(max(0.0, (threshold_refer - threshold_low) * 100.0), 2)
                    refer_pct = round(max(0.0, (1.0 - threshold_refer) * 100.0), 2)
                    pin_pct = max(3.0, min(97.0, score_val * 100.0))
                    st.markdown(
                        f'<div class="rs-surface-card">'
                        f'  <h3 style="margin:0 0 0.35rem 0;font-size:1.15rem;">{html.escape(t(lang, "app.boundary_title"))}</h3>'
                        f'  <p style="font-size:0.88rem;color:#4A4A4F;margin:0 0 1rem 0;">{html.escape(t(lang, "app.boundary_note"))}</p>'
                        f'  <div class="rs-marker-pin"><span class="rs-pin-badge" style="left:{pin_pct:.1f}%;">{score_line}</span></div>'
                        f'  <div class="rs-boundary-bar">'
                        f'    <div class="rs-zone-clear" style="width:{low_pct}%;"></div>'
                        f'    <div class="rs-zone-unsure" style="width:{unsure_pct}%;"></div>'
                        f'    <div class="rs-zone-refer" style="width:{refer_pct}%;"></div>'
                        f'  </div>'
                        f'  <div style="display:flex;justify-content:space-between;font-size:0.8rem;font-weight:600;color:#000000;flex-wrap:wrap;gap:0.4rem;">'
                        f'    <span>{html.escape(t(lang, "app.details_thresh_clear", low=f"{threshold_low:.4f}"))}</span>'
                        f'    <span>{html.escape(t(lang, "app.details_thresh_unsure", low=f"{threshold_low:.4f}", refer=f"{threshold_refer:.4f}"))}</span>'
                        f'    <span style="color:#6D001A;">{html.escape(t(lang, "app.details_thresh_refer", refer=f"{threshold_refer:.4f}"))}</span>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                with tab_risk:
                    not_prov = t(lang, "form.not_provided")
                    provided_rfs = [rf for rf in report.risk_factors if rf.value != not_prov]
                    if not provided_rfs:
                        st.info(t(lang, "app.risk_no_data"))
                    else:
                        for rf in provided_rfs:
                            st.markdown(
                                f'<div class="rs-surface-card" style="margin-bottom:0.65rem;padding:1rem 1.2rem;">'
                                f'  <span class="rs-pill-charcoal">{html.escape(rf.factor)}</span> '
                                f'  <strong style="margin-left:0.5rem;color:#000000;">{html.escape(rf.value)}</strong>'
                                f'  <p style="margin:0.45rem 0 0 0;font-size:0.86rem;color:#4A4A4F;">{html.escape(rf.assessment)} ({html.escape(rf.guideline)})</p>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    # Actions Section
    st.markdown(
        f'<p class="rs-eyebrow" style="margin-top:1.75rem;">{html.escape(t(lang, "app.actions_heading"))}</p>',
        unsafe_allow_html=True,
    )
    if report is not None and accepted_res is not None:
        _render_detailed_report_expander(report=report, lang=lang)
        _render_details(threshold_refer=threshold_refer, threshold_low=threshold_low, lang=lang)

        pdf_cache_key = (
            cache_key,
            lang,
            repr(patient_ctx),
            tuple(report.lesion_findings),
        )
        pdf_cache = st.session_state.get("_active_pdf_cache")
        if pdf_cache is not None and pdf_cache.get("key") == pdf_cache_key:
            pdf_bytes = pdf_cache["bytes"]
        else:
            pdf_bytes = build_report_pdf_bytes(
                report=report,
                photo=accepted_res.processed_image,
                heatmap_overlay=accepted_res.gradcam_overlay,
                lang=lang,
            )
            st.session_state["_active_pdf_cache"] = {
                "key": pdf_cache_key,
                "bytes": pdf_bytes,
            }
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label=t(lang, "app.download_pdf"),
            data=pdf_bytes,
            file_name=t(lang, "app.pdf_filename"),
            mime="application/pdf",
            type="primary",
            key="download_report_pdf",
        )
    else:
        _render_details(threshold_refer=threshold_refer, threshold_low=threshold_low, lang=lang)

    _render_interactive_learn_and_footer(lang)
    _render_floating_voice_fab(lang=lang, res=accepted_res, report=report)


if __name__ == "__main__":
    main()
