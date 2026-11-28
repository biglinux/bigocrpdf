"""Validation helpers for searchable PDF text extraction."""

from dataclasses import dataclass
from typing import Literal

# Past these shares of its characters, extracted text has lost its glyphs.
MAX_SUSPICIOUS_RATIO = 0.03
MAX_NONPRINT_RATIO = 0.02


@dataclass
class PdfOcrValidation:
    """Result of validating extracted searchable PDF text."""

    extracted_chars: int
    suspicious_ratio: float
    ok: bool
    reason: str = ""


@dataclass
class TextLayerQuality:
    """Trust classification for existing native PDF text."""

    status: Literal["absent", "rejected", "trusted"]
    chars: int = 0
    fffd_ratio: float = 0.0
    nonprint_ratio: float = 0.0
    suspicious_ratio: float = 0.0
    reason: str = ""


def classify_text_layer(text: str, page_area_pts: float = 0.0) -> TextLayerQuality:
    stripped = text.strip()
    if not stripped:
        return TextLayerQuality("absent", reason="empty")

    chars = len(stripped)
    if chars < 10:
        return TextLayerQuality("rejected", chars=chars, reason="too_few_chars")

    fffd_ratio = stripped.count("�") / chars
    nonprint = nonprint_ratio(stripped)
    suspicious = suspicious_glyph_ratio(stripped)
    if fffd_ratio > 0.01:
        return TextLayerQuality(
            "rejected",
            chars=chars,
            fffd_ratio=fffd_ratio,
            nonprint_ratio=nonprint,
            suspicious_ratio=suspicious,
            reason="fffd_ratio",
        )
    if nonprint > MAX_NONPRINT_RATIO:
        return TextLayerQuality(
            "rejected",
            chars=chars,
            fffd_ratio=fffd_ratio,
            nonprint_ratio=nonprint,
            suspicious_ratio=suspicious,
            reason="nonprint_ratio",
        )
    if suspicious > MAX_SUSPICIOUS_RATIO:
        return TextLayerQuality(
            "rejected",
            chars=chars,
            fffd_ratio=fffd_ratio,
            nonprint_ratio=nonprint,
            suspicious_ratio=suspicious,
            reason="suspicious_glyph_loss",
        )

    if page_area_pts > 0:
        chars_per_1000_pts = chars / max(page_area_pts / 1000.0, 1.0)
        if chars_per_1000_pts > 15:
            return TextLayerQuality(
                "rejected",
                chars=chars,
                fffd_ratio=fffd_ratio,
                nonprint_ratio=nonprint,
                suspicious_ratio=suspicious,
                reason="implausible_text_density",
            )

    return TextLayerQuality(
        "trusted",
        chars=chars,
        fffd_ratio=fffd_ratio,
        nonprint_ratio=nonprint,
        suspicious_ratio=suspicious,
    )


def validate_searchable_pdf_text(text: str) -> PdfOcrValidation:
    """Validate that extracted PDF text is present and not mostly glyph loss."""
    total = len(text.strip())
    if total == 0:
        return PdfOcrValidation(0, 1.0, False, "empty extracted text")

    ratio = suspicious_glyph_ratio(text)
    if ratio > MAX_SUSPICIOUS_RATIO:
        return PdfOcrValidation(total, ratio, False, "suspicious glyph loss")
    return PdfOcrValidation(total, ratio, True)


def suspicious_glyph_ratio(text: str) -> float:
    """The share of ``text`` that stands for glyphs the extraction lost."""
    suspicious = sum(1 for char in text if char in "�□")
    question_runs = text.count("???")
    return (suspicious + question_runs * 3) / max(len(text.strip()), 1)


def nonprint_ratio(text: str) -> float:
    """The share of ``text`` in control characters other than line breaks and tabs."""
    return sum(1 for char in text if ord(char) < 32 and char not in "\n\r\t") / max(len(text), 1)
