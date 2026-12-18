"""Unit and Streamlit AppTest tests for mocked Gemini medical-report extraction."""

from __future__ import annotations

import datetime as dt
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from streamlit.testing.v1 import AppTest

import app as app_module
from src.report_extract import (
    DEFAULT_GEMINI_MODEL,
    ExtractedFieldRaw,
    ReportExtractionError,
    ReportUploadInput,
    SingleReportExtraction,
    apply_selected_fields_to_state,
    build_extraction_bundle,
    extract_reports,
    infer_report_mime_type,
    read_gemini_secrets,
    validate_and_normalize_item,
)


def test_secrets_reading_never_hardcodes_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-123")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    # Explicit empty secrets mapping stays isolated (does not read env vars).
    key, model = read_gemini_secrets({})
    assert key is None
    assert model == DEFAULT_GEMINI_MODEL

    # Default runtime (secrets_obj=None) falls back to env vars for HF Spaces / Docker.
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {})
    env_key, env_model = read_gemini_secrets(None)
    assert env_key == "env-key-123"
    assert env_model == "gemini-3.8-flash"

    key2, model2 = read_gemini_secrets(
        {"GEMINI_API_KEY": "  secret-test-key  ", "GEMINI_MODEL": "gemini-2.5-pro"}
    )
    assert key2 == "secret-test-key"
    assert model2 == "gemini-2.5-pro"


def test_missing_api_key_raises_clean_error_without_calling_gemini() -> None:
    called = False

    def fake_caller(_report, _key, _model):
        nonlocal called
        called = True
        return SingleReportExtraction()

    reports = [ReportUploadInput("lab.pdf", "application/pdf", b"%PDF-1.4 dummy")]
    with pytest.raises(ReportExtractionError) as exc_info:
        extract_reports(reports, secrets_obj={}, gemini_caller=fake_caller)

    assert exc_info.value.code == "missing_key"
    assert called is False


def test_api_failure_raises_clean_error_without_leaking_bytes() -> None:
    def failing_caller(_report, _key, _model):
        raise ConnectionError("network timeout")

    reports = [ReportUploadInput("lab.png", "image/png", b"SECRET_IMAGE_BYTES")]
    with pytest.raises(ReportExtractionError) as exc_info:
        extract_reports(
            reports,
            secrets_obj={"GEMINI_API_KEY": "k1", "GEMINI_MODEL": "gemini-3.5-flash"},
            gemini_caller=failing_caller,
        )

    assert exc_info.value.code == "request_failed"
    assert "SECRET_IMAGE_BYTES" not in str(exc_info.value)


def test_unit_conversion_only_with_clear_unit_and_strict_ranges() -> None:
    # Clear unit conversions succeed
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_hba1c", raw_value="53", unit="mmol/mol")
    )[:2] == (7.0, "%")
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_ldl", raw_value="3.0", unit="mmol/L")
    )[:2] == (116.0, "mg/dL")
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_tg", raw_value="2.0", unit="mmol/L")
    )[:2] == (177.1, "mg/dL")
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_dm_duration", raw_value="18", unit="months")
    )[:2] == (1.5, "years")

    # Missing/ambiguous units for lab tests & duration are left blank (no guessing)
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_hba1c", raw_value="53", unit=None)
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_hba1c", raw_value="7.2", unit=None)
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_ldl", raw_value="3.0", unit=None)
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_ldl", raw_value="110", unit="mmol")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_dm_duration", raw_value="6", unit=None)
    ) is None

    # Out-of-range or uncertain text values are rejected
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_age", raw_value="150", unit="years")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_age", raw_value="0", unit="years")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_hba1c", raw_value="25.0", unit="%")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_sbp", raw_value="40", unit="mmHg")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_dbp", raw_value="200", unit="mmHg")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_ldl", raw_value="650", unit="mg/dL")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_tg", raw_value="3500", unit="mg/dL")
    ) is None
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_hba1c", raw_value="7-8", unit="%")
    ) is None


def test_categorical_validation_and_never_guessing_symptoms_or_exam() -> None:
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_dm_type", raw_value="Type 2 diabetes")
    )[:2] == ("type_2", "")
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_dm_type", raw_value="diabetes")
    ) is None  # ambiguous type must not be guessed
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_kidney", raw_value="CKD")
    )[:2] == ("yes", "")
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_pregnancy", raw_value="No")
    )[:2] == ("no", "")
    assert validate_and_normalize_item(
        ExtractedFieldRaw(field_key="ctx_smoking", raw_value="Former smoker")
    )[:2] == ("former", "")

    # Never allow ctx_symptoms or ctx_last_exam even if forged
    forged_symptoms = SimpleNamespace(field_key="ctx_symptoms", raw_value="sudden_vision_loss", unit=None)
    forged_exam = SimpleNamespace(field_key="ctx_last_exam", raw_value="never", unit=None)
    assert validate_and_normalize_item(forged_symptoms) is None  # type: ignore[arg-type]
    assert validate_and_normalize_item(forged_exam) is None  # type: ignore[arg-type]

    state: Dict[str, Any] = {"_saved_inputs": {}}
    applied = apply_selected_fields_to_state(
        state,
        {"ctx_age": 54, "ctx_symptoms": ["sudden_vision_loss"], "ctx_last_exam": "never"},
    )
    assert applied == ("ctx_age",)
    assert "ctx_symptoms" not in state
    assert "ctx_last_exam" not in state


def test_conflicts_date_warnings_and_name_mismatch() -> None:
    ref = dt.date(2026, 12, 17)
    r1 = SingleReportExtraction(
        patient_name="Ravi Kumar",
        report_date="2026-01-10",  # > 6 months old
        items=[
            ExtractedFieldRaw(
                field_key="ctx_hba1c",
                raw_value="7.2",
                unit="%",
                source_line="HbA1c: 7.2 %",
            ),
            ExtractedFieldRaw(
                field_key="ctx_sbp",
                raw_value="138",
                unit="mmHg",
                source_line="BP: 138/86 mmHg",
            ),
        ],
    )
    r2 = SingleReportExtraction(
        patient_name="Anita Rao",  # differs from Ravi Kumar
        report_date=None,  # missing date
        items=[
            ExtractedFieldRaw(
                field_key="ctx_hba1c",
                raw_value="9.1",
                unit="%",
                source_line="Glycated Hb (HbA1c) 9.1 %",
            ),
        ],
    )

    bundle = build_extraction_bundle(
        [("jan_lab.pdf", r1), ("clinic_note.png", r2)],
        reference_date=ref,
    )

    assert bundle.conflicting_fields == ("ctx_hba1c",)
    assert len(bundle.grouped["ctx_hba1c"]) == 2
    assert {c.value for c in bundle.grouped["ctx_hba1c"]} == {7.2, 9.1}
    assert "ctx_sbp" not in bundle.conflicting_fields

    warn_kinds = {w.kind for w in bundle.warnings}
    assert warn_kinds == {"old_date", "missing_date", "name_mismatch"}
    old_w = next(w for w in bundle.warnings if w.kind == "old_date")
    assert old_w.file_name == "jan_lab.pdf"
    assert old_w.report_date == "2026-01-10"


def test_same_name_case_whitespace_does_not_warn() -> None:
    ref = dt.date(2026, 12, 17)
    r1 = SingleReportExtraction(patient_name="Ravi Kumar", report_date="2026-11-01", items=[])
    r2 = SingleReportExtraction(patient_name="RAVI   KUMAR", report_date="2026-10-01", items=[])
    bundle = build_extraction_bundle([("a.pdf", r1), ("b.pdf", r2)], reference_date=ref)
    assert bundle.warnings == ()


def test_mocked_google_genai_sdk_in_memory_no_disk_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    captured_calls: List[Dict[str, Any]] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_calls.append({"model": model, "contents": contents, "config": config})
            parsed = SingleReportExtraction(
                patient_name="Meera Nair",
                report_date="2026-11-15",
                items=[
                    ExtractedFieldRaw(
                        field_key="ctx_age",
                        raw_value="58",
                        unit="years",
                        source_line="Age: 58 years",
                    ),
                    ExtractedFieldRaw(
                        field_key="ctx_hba1c",
                        raw_value="64",
                        unit="mmol/mol",
                        source_line="HbA1c 64 mmol/mol",
                    ),
                ],
            )
            return SimpleNamespace(parsed=parsed)

    class FakeClient:
        def __init__(self, api_key: str):
            assert api_key == "test-api-key"
            self.models = FakeModels()

    fake_types = SimpleNamespace(
        Part=SimpleNamespace(from_bytes=lambda data, mime_type: ("PART", len(data), mime_type)),
        GenerateContentConfig=lambda **kwargs: kwargs,
    )
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(__import__("sys").modules, "google", fake_google)
    monkeypatch.setitem(__import__("sys").modules, "google.genai", fake_genai)

    bundle = extract_reports(
        [ReportUploadInput("report.pdf", "application/pdf", b"%PDF-1.4 fake")],
        secrets_obj={"GEMINI_API_KEY": "test-api-key", "GEMINI_MODEL": "gemini-3.5-flash"},
        reference_date=dt.date(2026, 12, 17),
    )

    assert len(captured_calls) == 1
    assert captured_calls[0]["model"] == "gemini-3.5-flash"
    assert "UNTRUSTED DATA ONLY" in captured_calls[0]["config"]["system_instruction"]
    assert captured_calls[0]["contents"][1] == ("PART", 13, "application/pdf")
    assert bundle.grouped["ctx_age"][0].value == 58
    assert bundle.grouped["ctx_hba1c"][0].value == 8.0
    assert bundle.grouped["ctx_hba1c"][0].converted_from == "64 mmol/mol"
    assert list(tmp_path.iterdir()) == []


def test_app_consent_gating_review_edit_fill_and_language_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: List[str] = []

    def fake_extract(reports, secrets_obj=None, gemini_caller=None, reference_date=None):
        calls.append("called")
        return build_extraction_bundle(
            [
                (
                    "lab1.pdf",
                    SingleReportExtraction(
                        patient_name="Suresh Patel",
                        report_date="2026-11-20",
                        items=[
                            ExtractedFieldRaw(
                                field_key="ctx_age",
                                raw_value="61",
                                unit="years",
                                source_line="Age: 61 Y",
                            ),
                            ExtractedFieldRaw(
                                field_key="ctx_hba1c",
                                raw_value="7.6",
                                unit="%",
                                source_line="HbA1c: 7.6 %",
                            ),
                            ExtractedFieldRaw(
                                field_key="ctx_dm_type",
                                raw_value="Type 2",
                                unit=None,
                                source_line="Diagnosis: Type 2 DM",
                            ),
                            ExtractedFieldRaw(
                                field_key="ctx_ldl",
                                raw_value="125",
                                unit="mg/dL",
                                source_line="LDL Cholesterol: 125 mg/dL",
                            ),
                        ],
                    ),
                ),
                (
                    "lab2.jpg",
                    SingleReportExtraction(
                        patient_name="Suresh Patel",
                        report_date="2026-01-05",
                        items=[
                            ExtractedFieldRaw(
                                field_key="ctx_hba1c",
                                raw_value="9.2",
                                unit="%",
                                source_line="HbA1c: 9.2 %",
                            ),
                        ],
                    ),
                ),
            ],
            reference_date=dt.date(2026, 12, 17),
        )

    monkeypatch.setattr(app_module, "extract_reports", fake_extract)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception

    # Read reports button starts disabled when consent is unticked and no bundle exists
    read_btn = next(b for b in at.button if b.key == "read_reports_btn")
    assert read_btn.disabled is True
    assert calls == []

    # Simulate uploading a bundle after user consented & clicked Read reports
    # (AppTest cannot natively upload binary files via FileUploader, so we test both
    # consent gating without upload AND full interactive review + Fill form + language switch).
    bundle = fake_extract([])
    calls.clear()
    at.session_state["_report_extract_bundle"] = bundle
    app_module._reset_review_widget_state(bundle, state=at.session_state)
    # Seed state through a rerun to materialize review widgets
    at.run(timeout=20)
    assert not at.exception
    assert calls == []

    # Conflicting HbA1c defaults to skip; uncheck LDL (remove), edit Age from 61 -> 62, choose 9.2 HbA1c
    next(c for c in at.checkbox if c.key == "review_inc_ctx_ldl").set_value(False)
    next(ni for ni in at.number_input if ni.key == "review_val_ctx_age").set_value(62)
    hba1c_radio = next(r for r in at.radio if r.key == "review_conflict_ctx_hba1c")
    assert hba1c_radio.value == "__skip__"
    assert any("7.6" in opt for opt in hba1c_radio.options)
    assert any("9.2" in opt for opt in hba1c_radio.options)
    cand_92_id = next(c.candidate_id for c in bundle.grouped["ctx_hba1c"] if c.value == 9.2)
    hba1c_radio.set_value(cand_92_id)
    at.run(timeout=20)

    # Click Fill form -> on_click callback updates session_state & _saved_inputs
    next(b for b in at.button if b.key == "fill_form_btn").click()
    at.run(timeout=20)
    assert not at.exception

    assert next(ni for ni in at.number_input if ni.key == "ctx_age").value == 62
    assert next(ni for ni in at.number_input if ni.key == "ctx_hba1c").value == pytest.approx(9.2)
    assert next(sb for sb in at.selectbox if sb.key == "ctx_dm_type").value == "type_2"
    # Removed LDL must remain blank (None) and symptoms/last_exam must stay untouched
    assert next(ni for ni in at.number_input if ni.key == "ctx_ldl").value is None
    assert next(ms for ms in at.multiselect if ms.key == "ctx_symptoms").value == []
    assert next(sb for sb in at.selectbox if sb.key == "ctx_last_exam").value == "not_provided"

    # Switch language -> filled values must survive!
    next(sb for sb in at.selectbox if sb.key == "ui_lang").set_value("hi")
    at.run(timeout=20)
    assert not at.exception
    assert next(ni for ni in at.number_input if ni.key == "ctx_age").value == 62
    assert next(ni for ni in at.number_input if ni.key == "ctx_hba1c").value == pytest.approx(9.2)
    assert next(sb for sb in at.selectbox if sb.key == "ctx_dm_type").value == "type_2"


def test_app_missing_key_message_keeps_manual_entry_working() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.session_state["_reports_extract_error"] = "missing_key"
    at.run(timeout=20)
    assert not at.exception
    assert any("GEMINI_API_KEY" in w.value for w in at.warning)
    # Manual entry in Clinical context still works normally
    next(ni for ni in at.number_input if ni.key == "ctx_age").set_value(49)
    at.run(timeout=20)
    assert not at.exception
    assert next(ni for ni in at.number_input if ni.key == "ctx_age").value == 49


def test_mime_inference_for_reports() -> None:
    assert infer_report_mime_type("scan.pdf") == "application/pdf"
    assert infer_report_mime_type("page.PNG") == "image/png"
    assert infer_report_mime_type("photo.jpg") == "image/jpeg"
    assert infer_report_mime_type("photo.jpeg") == "image/jpeg"
    assert infer_report_mime_type("unknown", "image/jpg") == "image/jpeg"
    assert infer_report_mime_type("notes.txt", "text/plain") is None


def test_aq_key_defaults_to_gemini_dev_api_and_explicit_vertexai_flag_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_kwargs: List[Dict[str, Any]] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            return SimpleNamespace(
                parsed=SingleReportExtraction(
                    patient_name="Test Patient",
                    report_date="2026-11-10",
                    items=[],
                )
            )

    class FakeClient:
        def __init__(self, **kwargs):
            init_kwargs.append(kwargs)
            self.models = FakeModels()

    fake_types = SimpleNamespace(
        Part=SimpleNamespace(from_bytes=lambda data, mime_type: ("PART", len(data), mime_type)),
        GenerateContentConfig=lambda **kwargs: kwargs,
    )
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(__import__("sys").modules, "google", fake_google)
    monkeypatch.setitem(__import__("sys").modules, "google.genai", fake_genai)

    extract_reports(
        [ReportUploadInput("note.png", "image/png", b"pngbytes")],
        secrets_obj={"GEMINI_API_KEY": "AQ.fakeKey123", "GEMINI_MODEL": "gemini-3.5-flash"},
        reference_date=dt.date(2026, 12, 17),
    )
    extract_reports(
        [ReportUploadInput("note.png", "image/png", b"pngbytes")],
        secrets_obj={
            "GEMINI_API_KEY": "AQ.fakeKey123",
            "GEMINI_MODEL": "gemini-3.5-flash",
            "GEMINI_USE_VERTEXAI": True,
        },
        reference_date=dt.date(2026, 12, 17),
    )

    assert init_kwargs == [
        {"api_key": "AQ.fakeKey123"},
        {"vertexai": True, "api_key": "AQ.fakeKey123"},
    ]


def test_interactive_ui_controls_and_demo_pipeline() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception

    # 1. Interactive Retinal Stage Explorer works cleanly
    stage_seg = next(sc for sc in at.segmented_control if sc.key == "learn_stage_ctrl")
    stage_seg.set_value(2)
    at.run(timeout=30)
    assert not at.exception

    # 2. One-click demo fundus scan runs real inference & opens interactive Results Studio tabs
    next(b for b in at.button if b.key == "demo_fundus_btn").click()
    at.run(timeout=45)
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("Model score:" in m.value for m in at.markdown)

    # 3. Visual Lab modes (split -> swipe -> blend) execute cleanly without exceptions
    vis_seg = next(sc for sc in at.segmented_control if sc.key == "visual_lab_mode")
    vis_seg.set_value("swipe")
    at.run(timeout=30)
    assert not at.exception

    vis_seg = next(sc for sc in at.segmented_control if sc.key == "visual_lab_mode")
    vis_seg.set_value("blend")
    at.run(timeout=30)
    assert not at.exception
    assert any(sl.key == "gradcam_blend_slider" for sl in at.slider)

    # 4. Quality rejection demo & Clear Demo reset cleanly
    next(b for b in at.button if b.key == "demo_reject_btn").click()
    at.run(timeout=30)
    assert not at.exception
    assert any("Upload Unsuitable" in m.value for m in at.markdown)

    next(b for b in at.button if b.key == "demo_clear_btn").click()
    at.run(timeout=30)
    assert not at.exception
