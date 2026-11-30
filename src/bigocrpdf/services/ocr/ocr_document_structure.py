"""Build structured OCR document lines from the OCR worker's regions."""

from __future__ import annotations

from collections.abc import Sequence

from bigocrpdf.services.ocr.config import OcrLine, OCRResult, OcrWord

WORD_GAP_PX = 6.0


def build_ocr_lines_from_results(text_results: list[OCRResult]) -> list[OcrLine]:
    """Convert OCR regions into positioned lines and words."""
    lines: list[OcrLine] = []
    sorted_results = sorted(
        enumerate(text_results),
        key=lambda indexed_result: ocr_result_sort_key(*indexed_result),
    )
    for reading_order, (_index, result) in enumerate(sorted_results):
        text = result.text.strip()
        if not text:
            continue
        bbox = ocr_result_bbox(result)
        words = _ocr_words_from_result(result, bbox)
        lines.append(
            OcrLine(
                text=text,
                bbox=bbox,
                words=words,
                reading_order=reading_order,
                source="ocr",
            )
        )
    return lines


def ocr_result_sort_key(original_index: int, result: OCRResult) -> tuple[float, float, int]:
    """Reading order of an OCR region: top, then left, then the order the engine gave."""
    bbox = ocr_result_bbox(result)
    if not bbox:
        return (0.0, 0.0, original_index)
    return (bbox[1], bbox[0], original_index)


def ocr_result_bbox(result: OCRResult) -> list[float]:
    """``[left, top, right, bottom]`` around the region's polygon, or empty without one."""
    if not result.box:
        return []
    points = [(float(point[0]), float(point[1])) for point in result.box if len(point) >= 2]
    if not points:
        return []
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def spread_by_characters(
    texts: Sequence[str], gaps_after: Sequence[float], left: float, width: float
) -> list[tuple[float, float]]:
    """Left edge and width of each text laid across *width* in proportion to its characters.

    The engine reports one box per line; each word gets the share its characters
    take, after the gaps between words. The last gap is not used.
    """
    available_width = max(width - sum(gaps_after[:-1]), float(len(texts)))
    total_chars = max(sum(len(text) for text in texts), 1)
    cursor = left
    spans: list[tuple[float, float]] = []
    for text, gap_after in zip(texts, gaps_after, strict=True):
        text_width = max(1.0, available_width * len(text) / total_chars)
        spans.append((cursor, text_width))
        cursor += text_width + gap_after
    return spans


def _ocr_words_from_result(result: OCRResult, bbox: list[float]) -> list[OcrWord]:
    tokens = result.text.strip().split()
    if not tokens:
        return []
    if not bbox:
        return [OcrWord(token, [], result.confidence) for token in tokens]

    left, top, right, bottom = bbox
    spans = spread_by_characters(tokens, [WORD_GAP_PX] * len(tokens), left, right - left)
    return [
        OcrWord(text=token, bbox=[x, top, x + width, bottom], confidence=result.confidence)
        for token, (x, width) in zip(tokens, spans, strict=True)
    ]
