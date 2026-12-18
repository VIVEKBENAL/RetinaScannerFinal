"""Stage 1: Rule-based detailed clinical screening report and multilingual in-memory PDF export."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import List, Optional, Sequence, Tuple

from fpdf import FPDF
from PIL import Image

from src.i18n import FONT_FAMILY_FOR_LANG, FONTS_DIR, t
from src.inference import ScreeningResult

RED_FLAG_SYMPTOMS: Tuple[str, ...] = (
    "Sudden vision loss",
    "New floaters",
    "Flashes of light",
    "Curtain or shadow over vision",
)

RED_FLAG_CODES: Tuple[str, ...] = (
    "sudden_vision_loss",
    "new_floaters",
    "flashes",
    "curtain",
)

SYMPTOM_CODES: Tuple[str, ...] = (
    "none_reported",
    *RED_FLAG_CODES,
    "gradual_blur",
)

DIABETES_TYPE_CODES: Tuple[str, ...] = (
    "not_provided",
    "type_1",
    "type_2",
    "gestational",
    "other",
)
YES_NO_CODES: Tuple[str, ...] = ("not_provided", "no", "yes")
SMOKING_CODES: Tuple[str, ...] = ("not_provided", "never", "former", "current")
LAST_EXAM_CODES: Tuple[str, ...] = (
    "not_provided",
    "within_12m",
    "1_2_years",
    "gt_2_years",
    "never",
)

# Backwards-compatible English label tuples kept for callers/tests.
DIABETES_TYPE_OPTIONS: Tuple[str, ...] = ("Not provided", "Type 1", "Type 2", "Gestational", "Other")
YES_NO_UNKNOWN_OPTIONS: Tuple[str, ...] = ("Not provided", "No", "Yes")
SMOKING_OPTIONS: Tuple[str, ...] = ("Not provided", "Never", "Former", "Current")
LAST_EXAM_OPTIONS: Tuple[str, ...] = (
    "Not provided",
    "Within 12 months",
    "1-2 years ago",
    "> 2 years ago",
    "Never",
)
ALL_SYMPTOM_OPTIONS: Tuple[str, ...] = (
    "None reported",
    *RED_FLAG_SYMPTOMS,
    "Gradual blurred or fluctuating vision",
)


@dataclass(frozen=True)
class PatientContext:
    """Optional patient systemic risk factors and visual symptoms (never persisted)."""

    age_years: Optional[int] = None
    diabetes_type: Optional[str] = None
    diabetes_duration_years: Optional[float] = None
    hba1c_pct: Optional[float] = None
    systolic_bp: Optional[int] = None
    diastolic_bp: Optional[int] = None
    ldl_mg_dl: Optional[float] = None
    triglycerides_mg_dl: Optional[float] = None
    kidney_disease: Optional[str] = None
    pregnancy: Optional[str] = None
    smoking: Optional[str] = None
    visual_symptoms: Tuple[str, ...] = ()
    last_eye_exam: Optional[str] = None


@dataclass(frozen=True)
class RiskFactorEntry:
    """Single rule-based systemic risk factor line item with guideline reference."""

    factor: str
    value: str
    assessment: str
    guideline: str


@dataclass(frozen=True)
class DetailedReport:
    """Structured fixed-rule clinical screening report built in memory."""

    ai_result_label: str
    score_text: str
    score_note: str
    image_quality_text: str
    heatmap_text: str
    risk_factors: Tuple[RiskFactorEntry, ...]
    urgent_red_flags: Tuple[str, ...]
    recommendation_title: str
    recommendation_text: str
    limitations_items: Tuple[str, ...]
    lesion_findings: Tuple[str, ...] = ()


def _normalize_code(raw: Optional[str], aliases: dict[str, str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned == "":
        return None
    low = cleaned.lower()
    if low in {"not provided", "not_provided"}:
        return None
    if cleaned in aliases.values():
        return cleaned
    return aliases.get(low, cleaned)


def _norm_diabetes_type(raw: Optional[str]) -> Optional[str]:
    return _normalize_code(
        raw,
        {
            "type 1": "type_1",
            "type 2": "type_2",
            "gestational": "gestational",
            "other": "other",
        },
    )


def _norm_yes_no(raw: Optional[str]) -> Optional[str]:
    return _normalize_code(raw, {"no": "no", "yes": "yes"})


def _norm_smoking(raw: Optional[str]) -> Optional[str]:
    return _normalize_code(raw, {"never": "never", "former": "former", "current": "current"})


def _norm_last_exam(raw: Optional[str]) -> Optional[str]:
    return _normalize_code(
        raw,
        {
            "within 12 months": "within_12m",
            "1-2 years ago": "1_2_years",
            "> 2 years ago": "gt_2_years",
            "never": "never",
        },
    )


def _norm_symptom(raw: str) -> str:
    low = raw.strip().lower()
    mapping = {
        "none reported": "none_reported",
        "sudden vision loss": "sudden_vision_loss",
        "new floaters": "new_floaters",
        "flashes of light": "flashes",
        "curtain or shadow over vision": "curtain",
        "gradual blurred or fluctuating vision": "gradual_blur",
    }
    if low in SYMPTOM_CODES:
        return low
    return mapping.get(low, raw.strip())


def _map_ai_result(risk_band: str, lang: str) -> str:
    key_map = {
        "refer": "report.ai_refer",
        "no_referral": "report.ai_no_referral",
        "unsure": "report.ai_unsure",
    }
    return t(lang, key_map.get(risk_band, "report.ai_unsure"))


def _assess_age(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    val = t(lang, "report.rf_age_val", age=ctx.age_years) if ctx.age_years is not None else t(lang, "form.not_provided")
    assessment = (
        t(lang, "report.rf_age_present", age=ctx.age_years)
        if ctx.age_years is not None
        else t(lang, "report.rf_age_missing")
    )
    return RiskFactorEntry(
        factor=t(lang, "report.rf_age_name"),
        value=val,
        assessment=assessment,
        guideline=t(lang, "report.rf_age_guide"),
    )


def _assess_diabetes_type_and_duration(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    dtype = _norm_diabetes_type(ctx.diabetes_type)
    dur = ctx.diabetes_duration_years

    if dtype is None and dur is None:
        value = t(lang, "form.not_provided")
        assessment = t(lang, "report.rf_dm_both_missing")
    else:
        type_str = (
            t(lang, f"options.diabetes_type.{dtype}")
            if dtype is not None
            else t(lang, "report.rf_dm_type_missing")
        )
        dur_str = (
            t(lang, "report.rf_dm_dur_val", duration=f"{dur:g}")
            if dur is not None
            else t(lang, "report.rf_dm_dur_missing")
        )
        value = t(lang, "report.rf_dm_pair", dtype=type_str, duration=dur_str)

        if dtype == "gestational":
            assessment = t(lang, "report.rf_dm_gestational")
        elif dtype == "type_1":
            if dur is None:
                assessment = t(lang, "report.rf_dm_t1_dur_missing")
            elif dur >= 5.0:
                assessment = t(lang, "report.rf_dm_t1_ge5")
            else:
                assessment = t(lang, "report.rf_dm_t1_lt5")
        elif dtype == "type_2":
            if dur is not None and dur >= 10.0:
                assessment = t(lang, "report.rf_dm_t2_ge10")
            else:
                assessment = t(lang, "report.rf_dm_t2_general")
        else:
            if dur is not None and dur >= 5.0:
                assessment = t(lang, "report.rf_dm_other_ge5")
            else:
                assessment = t(lang, "report.rf_dm_partial")

    return RiskFactorEntry(
        factor=t(lang, "report.rf_dm_name"),
        value=value,
        assessment=assessment,
        guideline=t(lang, "report.rf_dm_guide"),
    )


def _assess_hba1c(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    if ctx.hba1c_pct is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_hba1c_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_hba1c_missing"),
            guideline=t(lang, "report.rf_hba1c_guide"),
        )

    hba1c = ctx.hba1c_pct
    val = f"{hba1c:.1f}%"
    if hba1c < 7.0:
        assessment = t(lang, "report.rf_hba1c_lt7")
    elif hba1c < 9.0:
        assessment = t(lang, "report.rf_hba1c_7_9")
    else:
        assessment = t(lang, "report.rf_hba1c_ge9")

    return RiskFactorEntry(
        factor=t(lang, "report.rf_hba1c_name"),
        value=val,
        assessment=assessment,
        guideline=t(lang, "report.rf_hba1c_guide"),
    )


def _assess_blood_pressure(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    sbp, dbp = ctx.systolic_bp, ctx.diastolic_bp
    if sbp is None and dbp is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_bp_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_bp_missing"),
            guideline=t(lang, "report.rf_bp_guide"),
        )

    np_txt = t(lang, "form.not_provided")
    sbp_txt = str(sbp) if sbp is not None else np_txt
    dbp_txt = str(dbp) if dbp is not None else np_txt
    val = t(lang, "report.rf_bp_pair", sbp=sbp_txt, dbp=dbp_txt)

    if (sbp is not None and sbp >= 140) or (dbp is not None and dbp >= 90):
        assessment = t(lang, "report.rf_bp_s2")
    elif (sbp is not None and sbp >= 130) or (dbp is not None and dbp >= 80):
        assessment = t(lang, "report.rf_bp_s1")
    elif sbp is not None and dbp is not None:
        assessment = t(lang, "report.rf_bp_ok")
    else:
        assessment = t(lang, "report.rf_bp_partial")

    return RiskFactorEntry(
        factor=t(lang, "report.rf_bp_name"),
        value=val,
        assessment=assessment,
        guideline=t(lang, "report.rf_bp_guide"),
    )


def _assess_lipids(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    ldl, tg = ctx.ldl_mg_dl, ctx.triglycerides_mg_dl
    if ldl is None and tg is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_lipids_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_lipids_missing"),
            guideline=t(lang, "report.rf_lipids_guide"),
        )

    parts = []
    notes = []
    if ldl is not None:
        parts.append(t(lang, "report.rf_ldl_val", ldl=f"{ldl:.0f}"))
        if ldl >= 100.0:
            notes.append(t(lang, "report.rf_ldl_ge100"))
        elif ldl >= 70.0:
            notes.append(t(lang, "report.rf_ldl_70_99"))
        else:
            notes.append(t(lang, "report.rf_ldl_lt70"))
    else:
        parts.append(t(lang, "report.rf_ldl_missing"))

    if tg is not None:
        parts.append(t(lang, "report.rf_tg_val", tg=f"{tg:.0f}"))
        if tg >= 500.0:
            notes.append(t(lang, "report.rf_tg_ge500"))
        elif tg >= 150.0:
            notes.append(t(lang, "report.rf_tg_ge150"))
        else:
            notes.append(t(lang, "report.rf_tg_lt150"))
    else:
        parts.append(t(lang, "report.rf_tg_missing"))

    return RiskFactorEntry(
        factor=t(lang, "report.rf_lipids_name"),
        value="; ".join(parts),
        assessment="; ".join(notes) + ".",
        guideline=t(lang, "report.rf_lipids_guide"),
    )


def _assess_kidney_disease(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    kd = _norm_yes_no(ctx.kidney_disease)
    if kd is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_kidney_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_kidney_missing"),
            guideline=t(lang, "report.rf_kidney_guide"),
        )
    assessment = (
        t(lang, "report.rf_kidney_yes") if kd == "yes" else t(lang, "report.rf_kidney_no")
    )
    return RiskFactorEntry(
        factor=t(lang, "report.rf_kidney_name"),
        value=t(lang, f"options.yes_no.{kd}"),
        assessment=assessment,
        guideline=t(lang, "report.rf_kidney_guide"),
    )


def _assess_pregnancy(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    preg = _norm_yes_no(ctx.pregnancy)
    dtype = _norm_diabetes_type(ctx.diabetes_type)
    if preg is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_preg_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_preg_missing"),
            guideline=t(lang, "report.rf_preg_guide"),
        )
    if preg == "yes":
        assessment = (
            t(lang, "report.rf_preg_gestational")
            if dtype == "gestational"
            else t(lang, "report.rf_preg_yes")
        )
    else:
        assessment = t(lang, "report.rf_preg_no")

    return RiskFactorEntry(
        factor=t(lang, "report.rf_preg_name"),
        value=t(lang, f"options.yes_no.{preg}"),
        assessment=assessment,
        guideline=t(lang, "report.rf_preg_guide"),
    )


def _assess_smoking(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    smk = _norm_smoking(ctx.smoking)
    if smk is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_smoke_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_smoke_missing"),
            guideline=t(lang, "report.rf_smoke_guide"),
        )
    key_map = {
        "current": "report.rf_smoke_current",
        "former": "report.rf_smoke_former",
        "never": "report.rf_smoke_never",
    }
    return RiskFactorEntry(
        factor=t(lang, "report.rf_smoke_name"),
        value=t(lang, f"options.smoking.{smk}"),
        assessment=t(lang, key_map[smk]),
        guideline=t(lang, "report.rf_smoke_guide"),
    )


def _assess_visual_symptoms(ctx: PatientContext, lang: str) -> Tuple[RiskFactorEntry, Tuple[str, ...]]:
    codes = tuple(_norm_symptom(s) for s in ctx.visual_symptoms if s)
    red_flag_codes = tuple(c for c in codes if c in RED_FLAG_CODES)
    red_flag_labels = tuple(t(lang, f"options.symptoms.{c}") for c in red_flag_codes)

    if not codes:
        value = t(lang, "form.not_provided")
        assessment = t(lang, "report.rf_sym_missing")
    elif "none_reported" in codes and len(codes) == 1:
        value = t(lang, "options.symptoms.none_reported")
        assessment = t(lang, "report.rf_sym_none")
    else:
        selected = [
            t(lang, f"options.symptoms.{c}") if c in SYMPTOM_CODES else c
            for c in codes
            if c != "none_reported"
        ]
        value = ", ".join(selected) if selected else t(lang, "options.symptoms.none_reported")
        if red_flag_labels:
            assessment = t(lang, "report.rf_sym_urgent", symptoms=", ".join(red_flag_labels))
        else:
            assessment = t(lang, "report.rf_sym_nonurgent")

    entry = RiskFactorEntry(
        factor=t(lang, "report.rf_sym_name"),
        value=value,
        assessment=assessment,
        guideline=t(lang, "report.rf_sym_guide"),
    )
    return entry, red_flag_labels


def _assess_last_eye_exam(ctx: PatientContext, lang: str) -> RiskFactorEntry:
    exam = _norm_last_exam(ctx.last_eye_exam)
    if exam is None:
        return RiskFactorEntry(
            factor=t(lang, "report.rf_exam_name"),
            value=t(lang, "form.not_provided"),
            assessment=t(lang, "report.rf_exam_missing"),
            guideline=t(lang, "report.rf_exam_guide"),
        )
    exam_label = t(lang, f"options.last_exam.{exam}")
    if exam == "within_12m":
        assessment = t(lang, "report.rf_exam_12m")
    elif exam == "1_2_years":
        assessment = t(lang, "report.rf_exam_1_2y")
    else:
        assessment = t(lang, "report.rf_exam_overdue", exam=exam_label)

    return RiskFactorEntry(
        factor=t(lang, "report.rf_exam_name"),
        value=exam_label,
        assessment=assessment,
        guideline=t(lang, "report.rf_exam_guide"),
    )


def build_detailed_report(
    screening: ScreeningResult,
    context: PatientContext,
    lesion_findings: Optional[Sequence[str]] = None,
    lang: str = "en",
) -> DetailedReport:
    """Build a deterministic, rule-based medical screening report in the selected language."""
    if not screening.accepted or screening.probability is None or screening.quality is None:
        raise ValueError("Detailed report can only be built for an accepted fundus screening result.")

    ai_label = _map_ai_result(screening.risk_band, lang)
    score_text = t(lang, "report.score_text", score=f"{screening.probability:.3f}")
    score_note = t(lang, "report.score_note")

    q = screening.quality
    quality_text = t(
        lang,
        "report.quality_text",
        width=q.width,
        height=q.height,
        brightness=f"{q.brightness:.1f}",
        blur_score=f"{q.blur_score:.1f}",
        ratio=f"{q.red_blue_ratio:.2f}",
    )
    heatmap_text = t(lang, "report.heatmap_text")

    symptoms_entry, red_flags = _assess_visual_symptoms(context, lang)
    risk_factors = (
        _assess_age(context, lang),
        _assess_diabetes_type_and_duration(context, lang),
        _assess_hba1c(context, lang),
        _assess_blood_pressure(context, lang),
        _assess_lipids(context, lang),
        _assess_kidney_disease(context, lang),
        _assess_pregnancy(context, lang),
        _assess_smoking(context, lang),
        symptoms_entry,
        _assess_last_eye_exam(context, lang),
    )

    dtype = _norm_diabetes_type(context.diabetes_type)
    preg = _norm_yes_no(context.pregnancy)
    exam = _norm_last_exam(context.last_eye_exam)
    kd = _norm_yes_no(context.kidney_disease)

    if red_flags:
        rec_title = t(lang, "report.rec_urgent_title")
        rec_text = t(lang, "report.rec_urgent_body", symptoms=", ".join(red_flags))
    elif screening.risk_band == "refer":
        rec_title = t(lang, "report.rec_refer_title")
        modifiers: List[str] = []
        if preg == "yes" and dtype != "gestational":
            modifiers.append(t(lang, "report.mod_pregnancy"))
        if kd == "yes":
            modifiers.append(t(lang, "report.mod_kidney"))
        if context.hba1c_pct is not None and context.hba1c_pct >= 9.0:
            modifiers.append(t(lang, "report.mod_hba1c"))
        mod_note = (
            t(lang, "report.rec_refer_priority_note", modifiers=", ".join(modifiers))
            if modifiers
            else ""
        )
        rec_text = t(lang, "report.rec_refer_body") + mod_note
    elif screening.risk_band == "unsure":
        rec_title = t(lang, "report.rec_unsure_title")
        rec_text = t(lang, "report.rec_unsure_body")
    else:
        if preg == "yes" and dtype != "gestational":
            rec_title = t(lang, "report.rec_preg_title")
            rec_text = t(lang, "report.rec_preg_body")
        elif exam in {"gt_2_years", "never"}:
            rec_title = t(lang, "report.rec_overdue_title")
            rec_text = t(lang, "report.rec_overdue_body")
        else:
            rec_title = t(lang, "report.rec_routine_title")
            rec_text = t(lang, "report.rec_routine_body")

    limitations = (
        t(lang, "report.limit_1"),
        t(lang, "report.limit_2"),
        t(lang, "report.limit_3"),
        t(lang, "report.limit_4"),
        t(lang, "report.limit_5"),
    )
    clean_lesions = tuple(item.strip() for item in (lesion_findings or ()) if item.strip())

    return DetailedReport(
        ai_result_label=ai_label,
        score_text=score_text,
        score_note=score_note,
        image_quality_text=quality_text,
        heatmap_text=heatmap_text,
        risk_factors=risk_factors,
        urgent_red_flags=red_flags,
        recommendation_title=rec_title,
        recommendation_text=rec_text,
        limitations_items=limitations,
        lesion_findings=clean_lesions,
    )


def _pdf_safe(text: str) -> str:
    """Fallback ASCII sanitizer used only if Noto TTF fonts are unavailable."""
    replacements = {
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b2": "^2",
        "\u00d7": "x",
        "\u2022": "-",
    }
    out = text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _configure_pdf_fonts(pdf: FPDF, lang: str) -> tuple[str, bool]:
    """Register Noto TTF fonts + HarfBuzz shaping for Indian scripts and Latin fallback."""
    primary = FONT_FAMILY_FOR_LANG.get(lang, "NotoSans")
    latin_reg = FONTS_DIR / "NotoSans-Regular.ttf"
    latin_bold = FONTS_DIR / "NotoSans-Bold.ttf"
    pri_reg = FONTS_DIR / f"{primary}-Regular.ttf"
    pri_bold = FONTS_DIR / f"{primary}-Bold.ttf"

    if latin_reg.exists() and latin_bold.exists() and pri_reg.exists() and pri_bold.exists():
        pdf.set_text_shaping(use_shaping_engine=True)
        pdf.add_font("NotoSans", "", str(latin_reg))
        pdf.add_font("NotoSans", "B", str(latin_bold))
        if primary != "NotoSans":
            pdf.add_font(primary, "", str(pri_reg))
            pdf.add_font(primary, "B", str(pri_bold))
            pdf.set_fallback_fonts(["NotoSans"])
        return primary, True

    return "Helvetica", False


def build_report_pdf_bytes(
    report: DetailedReport,
    photo: Optional[Image.Image] = None,
    heatmap_overlay: Optional[Image.Image] = None,
    lang: str = "en",
) -> bytes:
    """Render DetailedReport and optional images into PDF bytes in memory with Noto fonts."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    font_family, unicode_ready = _configure_pdf_fonts(pdf, lang)
    prep = (lambda s: s) if unicode_ready else _pdf_safe

    def write_para(line_h: float, text: str) -> None:
        pdf.multi_cell(
            usable_w,
            line_h,
            prep(text),
            new_x="LMARGIN",
            new_y="NEXT",
            align="L",
        )

    # Keep text_color at default black (0) to avoid fpdf2's q/Q graphics-state save/restore
    # wrapping each multi_cell line and accidentally popping font changes mid-paragraph.
    pdf.set_text_color(0)

    # Header
    pdf.set_font(font_family, style="B", size=15)
    write_para(8.0, t(lang, "report.pdf_title"))
    pdf.set_font(font_family, size=9)
    write_para(4.8, t(lang, "report.pdf_subtitle"))
    pdf.ln(3)

    def section_heading(title: str) -> None:
        pdf.set_font(font_family, style="B", size=11)
        write_para(6.5, title)
        pdf.set_draw_color(220, 224, 230)
        y = pdf.get_y()
        pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
        pdf.ln(2)

    # 1. AI Result
    section_heading(t(lang, "report.sec_ai_pdf"))
    pdf.set_font(font_family, style="B", size=10.5)
    write_para(5.5, report.ai_result_label)
    pdf.set_font(font_family, size=9.5)
    write_para(5.0, f"{report.score_text}. {report.score_note}")
    pdf.ln(2)

    # 2. Image Quality
    section_heading(t(lang, "report.sec_quality_pdf"))
    pdf.set_font(font_family, size=9.5)
    write_para(5.0, report.image_quality_text)
    pdf.ln(2)

    # 3. Heatmap
    section_heading(t(lang, "report.sec_heatmap_pdf"))
    pdf.set_font(font_family, size=9.5)
    write_para(5.0, report.heatmap_text)
    if photo is not None and heatmap_overlay is not None:
        img_w = 50.0
        gap = 8.0
        if pdf.get_y() + img_w + 14 > pdf.h - pdf.b_margin:
            pdf.add_page()
        y_img = pdf.get_y() + 2
        x_left = pdf.l_margin

        photo_buf = BytesIO()
        photo.save(photo_buf, format="PNG")
        photo_buf.seek(0)
        pdf.image(photo_buf, x=x_left, y=y_img, w=img_w, h=img_w)

        heat_buf = BytesIO()
        heatmap_overlay.save(heat_buf, format="PNG")
        heat_buf.seek(0)
        pdf.image(heat_buf, x=x_left + img_w + gap, y=y_img, w=img_w, h=img_w)

        pdf.set_y(y_img + img_w + 1.5)
        pdf.set_font(font_family, size=8.5)
        pdf.cell(img_w, 4.5, prep(t(lang, "app.caption_photo")))
        pdf.cell(gap, 4.5, "")
        pdf.cell(img_w, 4.5, prep(t(lang, "app.caption_attention")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    if report.lesion_findings:
        section_heading(t(lang, "report.sec_lesions"))
        pdf.set_font(font_family, size=9.5)
        for item in report.lesion_findings:
            write_para(5.0, f"- {item}")
        pdf.ln(2)

    # 4. Systemic Risk Factors
    section_heading(t(lang, "report.sec_risk_pdf"))
    ass_prefix = t(lang, "report.rf_assessment_prefix")
    guide_prefix = t(lang, "report.rf_guideline_prefix")
    for rf in report.risk_factors:
        pdf.set_font(font_family, style="B", size=9.5)
        write_para(4.8, f"{rf.factor}: {rf.value}")
        pdf.set_font(font_family, size=9)
        write_para(4.6, f"{ass_prefix} {rf.assessment}")
        pdf.set_font(font_family, size=8.5)
        write_para(4.4, f"{guide_prefix} {rf.guideline}")
        pdf.ln(1.3)

    # 5. Recommendation
    section_heading(t(lang, "report.sec_rec_pdf"))
    pdf.set_font(font_family, style="B", size=10)
    if report.urgent_red_flags:
        write_para(5.4, f"[!] {report.recommendation_title}")
    else:
        write_para(5.4, report.recommendation_title)
    pdf.set_font(font_family, size=9.5)
    write_para(5.0, report.recommendation_text)
    pdf.ln(2)

    # 6. Limitations
    section_heading(t(lang, "report.sec_limits_pdf"))
    pdf.set_font(font_family, size=9)
    for item in report.limitations_items:
        write_para(4.8, f"- {item}")

    return bytes(pdf.output())
