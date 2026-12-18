"""Local JSON-based internationalization helper for 8 screening UI languages."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.config import PROJECT_ROOT
from src.preprocess import QualityCheckResult

LOCALES_DIR = PROJECT_ROOT / "locales"
FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

SUPPORTED_LANGUAGES: Tuple[str, ...] = (
    "en",
    "hi",
    "kn",
    "ta",
    "te",
    "ml",
    "mr",
    "bn",
)

FONT_FAMILY_FOR_LANG: Dict[str, str] = {
    "en": "NotoSans",
    "hi": "NotoSansDevanagari",
    "mr": "NotoSansDevanagari",
    "kn": "NotoSansKannada",
    "ta": "NotoSansTamil",
    "te": "NotoSansTelugu",
    "ml": "NotoSansMalayalam",
    "bn": "NotoSansBengali",
}


@lru_cache(maxsize=16)
def load_locale(lang: str) -> Dict[str, Any]:
    """Load locale JSON dictionary from disk once."""
    code = lang if lang in SUPPORTED_LANGUAGES else "en"
    path = LOCALES_DIR / f"{code}.json"
    if not path.exists():
        path = LOCALES_DIR / "en.json"
    return json.loads(path.read_text(encoding="utf-8"))


def get_language_names() -> Dict[str, str]:
    """Return mapping of language code -> native script display name."""
    names: Dict[str, str] = {}
    for code in SUPPORTED_LANGUAGES:
        data = load_locale(code)
        names[code] = str(data.get("meta", {}).get("native_name", code))
    return names


def _lookup_nested(data: Dict[str, Any], dotted_key: str) -> Optional[str]:
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, str) and cur != "":
        return cur
    return None


def t(lang: str, dotted_key: str, **kwargs: Any) -> str:
    """Translate ``dotted_key`` into ``lang``, falling back cleanly to English if missing."""
    val = _lookup_nested(load_locale(lang), dotted_key)
    if val is None:
        val = _lookup_nested(load_locale("en"), dotted_key)
    if val is None:
        return dotted_key
    if kwargs:
        try:
            return val.format(**kwargs)
        except KeyError:
            return val
    return val


def flatten_keys(data: Dict[str, Any], prefix: str = "") -> set[str]:
    """Return all dotted leaf keys in a locale dictionary."""
    keys: set[str] = set()
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            keys |= flatten_keys(v, full)
        else:
            keys.add(full)
    return keys


def translate_rejection_reason(
    lang: str,
    raw_error_message: str,
    quality: Optional[QualityCheckResult],
) -> str:
    """Map unmodified quality-check error messages to translated user text."""
    msg = raw_error_message.lower()
    if "could not read" in msg:
        return t(lang, "errors.unreadable")
    if "resolution" in msg or "too small" in msg:
        w = quality.width if quality is not None else 0
        h = quality.height if quality is not None else 0
        return t(lang, "errors.too_small", width=w, height=h)
    if "mostly black" in msg:
        return t(lang, "errors.mostly_black")
    if "too dark" in msg:
        return t(lang, "errors.too_dark")
    if "blurry" in msg:
        return t(lang, "errors.too_blurry")
    if "fundus" in msg or "retinal" in msg:
        return t(lang, "errors.not_retina")
    return raw_error_message
