"""Unit tests for Stage 1 rule-based clinical report and in-memory PDF export."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.clinical_report import (
    RED_FLAG_SYMPTOMS,
    PatientContext,
    build_detailed_report,
    build_report_pdf_bytes,
)
from src.inference import ScreeningResult
from src.preprocess import QualityCheckResult


def _dummy_screening(risk_band: str = "no_referral", prob: float = 0.25) -> ScreeningResult:
    img = Image.new("RGB", (224, 224), (160, 80, 40))
    return ScreeningResult(
        accepted=True,
        quality=QualityCheckResult(
            accepted=True,
            reason="ok",
            width=1024,
            height=1024,
            brightness=115.0,
            blur_score=48.0,
            red_blue_ratio=2.4,
        ),
        decision_label="No referable signs detected" if risk_band == "no_referral" else "Refer to eye doctor",
        risk_band=risk_band,
        probability=prob,
        processed_image=img,
        gradcam_overlay=img,
    )


def test_missing_context_fields_default_to_not_provided() -> None:
    report = build_detailed_report(_dummy_screening("no_referral", 0.25), PatientContext())
    assert report.ai_result_label == "Referable diabetic retinopathy not suspected"
    assert "not a calibrated clinical probability" in report.score_note.lower()
    assert len(report.risk_factors) == 10
    for rf in report.risk_factors:
        assert rf.value == "Not provided"
        assert rf.guideline


def test_ai_result_terminology_mapping() -> None:
    r_ref = build_detailed_report(_dummy_screening("refer", 0.85), PatientContext())
    r_uns = build_detailed_report(_dummy_screening("unsure", 0.62), PatientContext())
    r_clr = build_detailed_report(_dummy_screening("no_referral", 0.20), PatientContext())

    assert r_ref.ai_result_label == "Referable diabetic retinopathy suspected"
    assert r_uns.ai_result_label == "Indeterminate"
    assert r_clr.ai_result_label == "Referable diabetic retinopathy not suspected"


def test_red_flag_symptoms_force_urgent_same_day_override_even_when_ai_clear() -> None:
    for symptom in RED_FLAG_SYMPTOMS:
        ctx = PatientContext(visual_symptoms=(symptom,))
        report = build_detailed_report(_dummy_screening("no_referral", 0.10), ctx)
        assert symptom in report.urgent_red_flags
        assert "urgent same-day" in report.recommendation_title.lower()
        assert "regardless of the ai screening result" in report.recommendation_text.lower()


def test_systemic_risk_factor_cutoffs_and_guidelines() -> None:
    ctx = PatientContext(
        age_years=54,
        diabetes_type="Type 2",
        diabetes_duration_years=12.0,
        hba1c_pct=9.4,
        systolic_bp=146,
        diastolic_bp=92,
        ldl_mg_dl=128.0,
        triglycerides_mg_dl=210.0,
        kidney_disease="Yes",
        pregnancy="Yes",
        smoking="Current",
        visual_symptoms=("None reported",),
        last_eye_exam="> 2 years ago",
    )
    report = build_detailed_report(_dummy_screening("refer", 0.88), ctx)
    by_name = {rf.factor: rf for rf in report.risk_factors}

    assert by_name["Age"].value == "54 years"
    assert "ADA" in by_name["HbA1c"].guideline
    assert "9.0%" in by_name["HbA1c"].assessment
    assert "140/90" in by_name["Blood pressure"].assessment
    assert "100 mg/dL" in by_name["Lipids"].assessment
    assert "KDIGO" in by_name["Kidney disease"].guideline
    assert "first trimester" in by_name["Pregnancy"].assessment.lower()
    assert "cessation" in by_name["Smoking"].assessment.lower()
    assert "overdue" in by_name["Last eye exam"].assessment.lower()


def test_pdf_export_runs_in_memory_without_disk_writes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    screening = _dummy_screening("unsure", 0.64)
    ctx = PatientContext(hba1c_pct=8.2, systolic_bp=135, diastolic_bp=84)
    report = build_detailed_report(screening, ctx)

    pdf_bytes = build_report_pdf_bytes(
        report=report,
        photo=screening.processed_image,
        heatmap_overlay=screening.gradcam_overlay,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500
    assert list(tmp_path.iterdir()) == []
