"""Unit and Streamlit AppTest verification for in-memory multilingual Voice AI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src.i18n import SUPPORTED_LANGUAGES
from src.report_extract import generate_content_with_fallback
from src.voice_ai import (
    EDGE_TTS_VOICES,
    VoiceAIError,
    VoiceAIResponse,
    ask_voice_assistant,
    build_sanitized_screening_context,
    build_spoken_results_summary,
    get_bcp47_tag,
    synthesize_speech_bytes,
)


def test_bcp47_tags_cover_all_supported_languages() -> None:
    for lang in SUPPORTED_LANGUAGES:
        tag = get_bcp47_tag(lang)
        assert isinstance(tag, str) and "-" in tag
    assert get_bcp47_tag("unknown") == "en-IN"


def test_spoken_results_summary_includes_decision_score_and_disclaimer() -> None:
    en_sum = build_spoken_results_summary(
        lang="en",
        decision_heading="Refer",
        score_val=0.842,
        recommendation_title="Prompt ophthalmology review advised",
        recommendation_text="Book an eye exam soon.",
        urgent_red_flags=False,
    )
    assert "Refer" in en_sum
    assert "0.842" in en_sum
    assert "not a diagnosis" in en_sum.lower()

    hi_sum = build_spoken_results_summary(
        lang="hi",
        decision_heading="डॉक्टर को दिखाएँ",
        score_val=0.610,
        recommendation_title="नेत्र जांच आवश्यक",
        recommendation_text="शीघ्र जांच कराएँ।",
        urgent_red_flags=True,
    )
    assert "0.610" in hi_sum


def test_voice_assistant_requires_api_key_and_masks_sdk_errors() -> None:
    ctx = build_sanitized_screening_context(lang="en")
    with pytest.raises(VoiceAIError) as missing_exc:
        ask_voice_assistant(
            lang="en",
            screening_context=ctx,
            text_question="What does my score mean?",
            secrets_obj={},
        )
    assert missing_exc.value.code == "missing_key"

    def broken_caller(_prompt, _key, _model, _audio, _mime):
        raise TimeoutError("SECRET_WAV_BYTES timeout")

    with pytest.raises(VoiceAIError) as fail_exc:
        ask_voice_assistant(
            lang="en",
            screening_context=ctx,
            audio_bytes=b"SECRET_WAV_BYTES",
            secrets_obj={"GEMINI_API_KEY": "k-test", "GEMINI_MODEL": "gemini-3.5-flash"},
            gemini_caller=broken_caller,
        )
    assert fail_exc.value.code == "request_failed"
    assert "SECRET_WAV_BYTES" not in str(fail_exc.value)


def test_voice_assistant_audio_and_sanitized_context() -> None:
    mock_res = SimpleNamespace(
        accepted=True,
        risk_band="unsure",
        probability=0.587,
        quality=SimpleNamespace(width=640, height=640, brightness=115.2, blur_score=312.5),
    )
    mock_report = SimpleNamespace(
        urgent_red_flags=False,
        recommendation_title="Repeat photo or eye exam",
        recommendation_text="Borderline score; schedule an eye exam.",
        lesion_findings=(),
        risk_factors=(SimpleNamespace(factor="Patient Name", value="Not provided", assessment="N/A"),),
    )
    ctx = build_sanitized_screening_context(lang="kn", res=mock_res, report=mock_report)
    assert ctx["screened"] is True
    assert ctx["model_score"] == 0.587
    assert ctx["decision_band"] == "unsure"

    captured = {}

    def fake_caller(prompt_text, api_key, model_name, audio_bytes, audio_mime_type):
        captured["prompt"] = prompt_text
        captured["audio"] = audio_bytes
        captured["mime"] = audio_mime_type
        return VoiceAIResponse(
            heard_transcript="ನನ್ನ ಸ್ಕೋರ್ ಅರ್ಥವೇನು?",
            spoken_reply="**മാതൃക സ്കോർ** 0.587 ആണ്. ഇത് രോഗനിർണയമല്ല.",
            safety_flag=False,
        )

    out = ask_voice_assistant(
        lang="kn",
        screening_context=ctx,
        audio_bytes=b"RIFFfakewav",
        audio_mime_type="audio/wav",
        secrets_obj={"GEMINI_API_KEY": "k-test", "GEMINI_MODEL": "gemini-3.5-flash"},
        gemini_caller=fake_caller,
    )
    assert captured["audio"] == b"RIFFfakewav"
    assert captured["mime"] == "audio/wav"
    assert "**" not in out.spoken_reply
    assert out.bcp47_tag == "kn-IN"


def test_app_voice_ai_consent_gate_quick_prompt_and_read_aloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.voice_ai as voice_mod

    called = {"count": 0}

    def fake_ask_voice(**kwargs):
        called["count"] += 1
        return voice_mod.VoiceTurnResult(
            heard_transcript=kwargs.get("text_question") or "",
            spoken_reply="Screening scores assist eye triage and are not a medical diagnosis.",
            safety_flag=False,
            lang_code=kwargs.get("lang", "en"),
            bcp47_tag="en-IN",
        )

    monkeypatch.setattr(voice_mod, "ask_voice_assistant", fake_ask_voice)
    monkeypatch.setattr(voice_mod, "synthesize_speech_bytes", lambda _txt, lang="en": b"ID3fakemp3")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception

    ask_btn = next(b for b in at.button if b.key == "voice_ask_btn")
    assert ask_btn.disabled is True
    assert called["count"] == 0

    next(b for b in at.button if b.key == "btn_voice_quick_1").click()
    at.run(timeout=30)
    assert not at.exception

    next(c for c in at.checkbox if c.key == "voice_consent_checked").check()
    at.run(timeout=30)
    ask_btn = next(b for b in at.button if b.key == "voice_ask_btn")
    assert ask_btn.disabled is False
    ask_btn.click()
    at.run(timeout=30)
    assert not at.exception
    assert called["count"] == 1
    assert any("Screening scores assist eye triage" in m.value for m in at.markdown)

    # Demo fundus scan -> Overview Read Results Aloud button works cleanly
    next(b for b in at.button if b.key == "demo_fundus_btn").click()
    at.run(timeout=30)
    assert not at.exception
    summary_btn = next(b for b in at.button if b.key == "voice_summary_btn")
    summary_btn.click()
    at.run(timeout=30)
    assert not at.exception
    assert at.session_state["_voice_summary_active"] is True


def test_gemini_fallback_handles_429_and_edge_voices_cover_all_languages() -> None:
    assert set(EDGE_TTS_VOICES.keys()) == set(SUPPORTED_LANGUAGES)
    assert synthesize_speech_bytes("   ", "kn") is None

    tried: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            tried.append(model)
            if model == "gemini-3.5-flash":
                raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")
            return SimpleNamespace(text="ok")

    fake_client = SimpleNamespace(models=FakeModels())
    fake_types = SimpleNamespace(
        ThinkingConfig=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
    )
    out = generate_content_with_fallback(
        client=fake_client,
        model_name="gemini-3.5-flash",
        contents=["hello"],
        config_kwargs={"temperature": 0.0},
        types_module=fake_types,
    )
    assert out.text == "ok"
    assert tried[0] == "gemini-3.5-flash"
    assert "gemini-3.8-flash" in tried
