"""Tests for local JSON i18n parity, English fallback, Noto PDF shaping, and UI persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.clinical_report import (
    PatientContext,
    build_detailed_report,
    build_report_pdf_bytes,
)
from src.i18n import (
    FONT_FAMILY_FOR_LANG,
    LOCALES_DIR,
    SUPPORTED_LANGUAGES,
    flatten_keys,
    get_language_names,
    load_locale,
    t,
    translate_rejection_reason,
)
from src.inference import ScreeningResult
from src.preprocess import QualityCheckResult

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def _extract_placeholders(text: str) -> set[str]:
    return set(_PLACEHOLDER_RE.findall(text))


def _flatten_values(data: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_values(v, full))
        else:
            out[full] = str(v)
    return out


def test_all_locale_files_have_identical_keys_and_placeholders() -> None:
    assert len(SUPPORTED_LANGUAGES) == 8
    en_data = load_locale("en")
    en_keys = flatten_keys(en_data)
    en_vals = _flatten_values(en_data)

    for lang in SUPPORTED_LANGUAGES:
        path = LOCALES_DIR / f"{lang}.json"
        assert path.exists(), f"Missing locale file: {path}"
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["meta"]["code"] == lang
        assert flatten_keys(raw) == en_keys, f"Key mismatch in {lang}.json"

        vals = _flatten_values(raw)
        for key, en_val in en_vals.items():
            assert vals[key].strip() != "", f"Empty translation for {lang}.{key}"
            assert _extract_placeholders(vals[key]) == _extract_placeholders(
                en_val
            ), f"Placeholder mismatch for {lang}.{key}"


def test_native_script_language_names() -> None:
    names = get_language_names()
    assert names == {
        "en": "English",
        "hi": "हिन्दी",
        "kn": "ಕನ್ನಡ",
        "ta": "தமிழ்",
        "te": "తెలుగు",
        "ml": "മലയാളം",
        "mr": "मराठी",
        "bn": "বাংলা",
    }


def test_fallback_to_english_for_missing_key_or_unknown_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert t("xx_unknown", "app.title") == t("en", "app.title")
    assert t("hi", "nonexistent.nested.key") == "nonexistent.nested.key"

    load_locale.cache_clear()
    en_disclaimer = load_locale("en")["app"]["disclaimer_line"]

    orig_load = load_locale

    def patched_load(lang: str) -> dict:
        data = json.loads(json.dumps(orig_load(lang)))
        if lang == "hi":
            data["app"].pop("disclaimer_line", None)
        return data

    monkeypatch.setattr("src.i18n.load_locale", patched_load)
    try:
        assert t("hi", "app.disclaimer_line") == en_disclaimer
    finally:
        load_locale.cache_clear()


def test_safety_critical_keys_translated_for_all_indian_languages() -> None:
    critical_keys = [
        "decisions.refer",
        "decisions.no_referral",
        "decisions.unsure",
        "app.disclaimer_line",
        "errors.not_retina",
        "report.rec_urgent_title",
        "report.rec_urgent_body",
        "report.score_note",
    ]
    for lang in SUPPORTED_LANGUAGES:
        if lang == "en":
            continue
        for key in critical_keys:
            val = t(lang, key, symptoms="test")
            assert val != t("en", key, symptoms="test"), f"{lang}.{key} fell back to English!"


def test_rejection_messages_translated_across_languages() -> None:
    q = QualityCheckResult(
        accepted=False,
        width=640,
        height=640,
        brightness=80.0,
        blur_score=100.0,
        red_blue_ratio=1.05,
        reason="Non-retina photo",
    )
    for lang in SUPPORTED_LANGUAGES:
        msg = translate_rejection_reason(
            lang,
            "Image does not resemble a retinal fundus photo (insufficient retinal red/orange tones or bright center glare). Ordinary phone photos of the eye are rejected.",
            q,
        )
        assert msg == t(lang, "errors.not_retina")

        small_msg = translate_rejection_reason(
            lang,
            "Image resolution (100x100) is below minimum 200x200.",
            QualityCheckResult(
                accepted=False,
                reason="small",
                width=100,
                height=100,
                brightness=80.0,
                blur_score=100.0,
                red_blue_ratio=1.5,
            ),
        )
        assert "100x100" in small_msg


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_pdf_report_embeds_noto_fonts_and_renders_nonblank_for_all_languages(lang: str) -> None:
    q = QualityCheckResult(
        accepted=True,
        reason="OK",
        width=512,
        height=512,
        brightness=95.4,
        blur_score=142.3,
        red_blue_ratio=1.84,
    )
    screening = ScreeningResult(
        accepted=True,
        quality=q,
        decision_label="Refer to eye doctor",
        risk_band="refer",
        probability=0.812,
        processed_image=Image.new("RGB", (224, 224), color=(140, 60, 40)),
        gradcam_overlay=Image.new("RGB", (224, 224), color=(190, 90, 50)),
        error_message="",
    )
    ctx = PatientContext(
        age_years=58,
        diabetes_type="type_2",
        diabetes_duration_years=12.0,
        hba1c_pct=9.2,
        systolic_bp=146,
        diastolic_bp=92,
        ldl_mg_dl=115.0,
        triglycerides_mg_dl=190.0,
        kidney_disease="yes",
        pregnancy="no",
        smoking="former",
        visual_symptoms=("sudden_vision_loss",),
        last_eye_exam="gt_2_years",
    )
    lesion_findings = [
        t(
            lang,
            "report.lesion_flagged",
            lesion=t(lang, "report.lesion_name_haemorrhages"),
            area_pct="1.45",
            peak="0.72",
        )
    ]
    report = build_detailed_report(
        screening=screening,
        context=ctx,
        lesion_findings=lesion_findings,
        lang=lang,
    )
    pdf_bytes = build_report_pdf_bytes(
        report=report,
        photo=screening.processed_image,
        heatmap_overlay=screening.gradcam_overlay,
        lang=lang,
    )
    assert pdf_bytes.startswith(b"%PDF-")

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        assert doc.page_count >= 1
        fonts = doc[0].get_fonts()
        font_names = " ".join(str(f[3]) for f in fonts)
        expected_family = FONT_FAMILY_FOR_LANG[lang]
        assert expected_family in font_names, (
            f"Expected Noto font {expected_family} in PDF fonts for {lang}, got {font_names}"
        )
        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            for block in page.get_text("blocks"):
                x0, _, x1, _, text, *_ = block
                if text.strip():
                    assert x0 >= 15.0, f"{lang} page {page_idx} left overflow: {x0}"
                    assert x1 <= page.rect.width - 15.0, (
                        f"{lang} page {page_idx} right clipping: x1={x1:.1f} vs {page.rect.width:.1f}"
                    )
            for block in page.get_text("dict")["blocks"]:
                if "lines" not in block:
                    continue
                block_text = " ".join(
                    sp["text"] for ln in block["lines"] for sp in ln["spans"]
                )
                for line in block["lines"]:
                    sizes = {round(sp["size"], 2) for sp in line["spans"]}
                    if len(sizes) > 1:
                        raise AssertionError(f"{lang} mixed span sizes within one line: {sizes}")
                if "1.45%" in block_text:
                    lesion_sizes = {
                        round(sp["size"], 2)
                        for ln in block["lines"]
                        for sp in ln["spans"]
                    }
                    assert lesion_sizes == {9.5}, (
                        f"{lang} lesion paragraph leaked font size on page {page_idx}: {lesion_sizes}"
                    )
        pix = doc[0].get_pixmap(dpi=120)
        arr = np.frombuffer(pix.samples, dtype=np.uint8)
        assert float(arr.std()) > 5.0, f"Rendered PDF page looks blank for {lang}"
        assert report.urgent_red_flags
    finally:
        doc.close()


def test_app_language_switch_preserves_language_and_patient_inputs() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception

    lang_sb = next(sb for sb in at.selectbox if sb.key == "ui_lang")
    assert lang_sb.value == "en"
    assert lang_sb.options == list(get_language_names().values())

    # Set optional patient values before switching language
    age_input = next(ni for ni in at.number_input if ni.key == "ctx_age")
    hba1c_input = next(ni for ni in at.number_input if ni.key == "ctx_hba1c")
    dm_sb = next(sb for sb in at.selectbox if sb.key == "ctx_dm_type")
    sym_ms = next(ms for ms in at.multiselect if ms.key == "ctx_symptoms")

    age_input.set_value(54)
    hba1c_input.set_value(8.7)
    dm_sb.set_value("type_2")
    sym_ms.set_value(["sudden_vision_loss"])
    at.run(timeout=20)

    for target_lang in ("hi", "kn", "ta", "bn"):
        next(sb for sb in at.selectbox if sb.key == "ui_lang").set_value(target_lang)
        at.run(timeout=20)
        assert not at.exception
        assert next(sb for sb in at.selectbox if sb.key == "ui_lang").value == target_lang
        assert next(ni for ni in at.number_input if ni.key == "ctx_age").value == 54
        assert next(ni for ni in at.number_input if ni.key == "ctx_hba1c").value == pytest.approx(8.7)
        assert next(sb for sb in at.selectbox if sb.key == "ctx_dm_type").value == "type_2"
        assert next(ms for ms in at.multiselect if ms.key == "ctx_symptoms").value == [
            "sudden_vision_loss"
        ]
        rendered = "\n".join(el.value for el in at.markdown)
        assert t(target_lang, "app.title") in rendered
