"""Text cleaning, lookup normalization, and deterministic ITRANS-to-Kannada grounding."""

from __future__ import annotations

import html
import re
import unicodedata

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HANDLE_PATTERN = re.compile(r"@\w+")
ELONGATED_PATTERN = re.compile(r"(.)\1{2,}")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Apply HTML unescaping, NFKC normalization, noise stripping, and char-run capping."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", html.unescape(text))
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = HANDLE_PATTERN.sub(" ", cleaned)
    cleaned = ELONGATED_PATTERN.sub(r"\1\1", cleaned)
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def normalize_lookup(text: object) -> str:
    """Normalize text for exact string-match lookup (distinct from model preprocessing)."""
    return WHITESPACE_PATTERN.sub(" ", str(text).lower().strip())


def transliterate_to_kannada(text: object) -> str:
    """Deterministically map Romanized text to Kannada script via ITRANS rules."""
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    cleaned = clean_text(text)
    if not cleaned:
        return ""
    try:
        return transliterate(cleaned, sanscript.ITRANS, sanscript.KANNADA)
    except Exception:
        return cleaned


def dual_script(text: object) -> tuple[str, str]:
    """Return forward (`cleaned [SEP] kannada`) and reverse dual-script input strings."""
    cleaned = clean_text(text)
    kannada = transliterate_to_kannada(cleaned) if cleaned else ""
    return f"{cleaned} [SEP] {kannada}", f"{kannada} [SEP] {cleaned}"
