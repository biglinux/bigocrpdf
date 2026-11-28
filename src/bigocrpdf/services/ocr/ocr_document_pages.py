"""Recording an OCR'd page into the canonical document.

``OcrDocument`` is the single source of truth for everything downstream: the
structured OCR JSON a caller may ask for, the structured TXT/Markdown/ODT
exports, the average confidence the interface reports, and every per-region
field in a benchmark record.

The mixed-content and embedded-image pipelines record their pages here. A
pipeline that counts its regions without recording them reports a confidence
of exactly zero, exports through the ``pdftotext`` fallback instead of its own
OCR geometry, and is invisible to the zero-region regression gate.
"""

from bigocrpdf.services.ocr.config import (
    OcrPage,
    OCRResult,
    ProcessingStats,
)
from bigocrpdf.services.ocr.ocr_document_structure import (
    build_ocr_lines_from_results,
)


def record_ocr_page(
    stats: ProcessingStats,
    page_num: int,
    ocr_results: list[OCRResult],
    image_size_px: tuple[int, int],
    dpi: int,
    *,
    text_layer_quality: str = "ocr",
    diagnostics: dict | None = None,
) -> None:
    """Append one OCR'd page to the document, and count its regions.

    Counting happens here too so a caller cannot record the page and forget the
    tally, or the reverse.

    Args:
        image_size_px: Size of the image the OCR boxes were measured on, which
            is what the coordinates in ``ocr_results`` are relative to.
    """
    stats.total_text_regions += len(ocr_results)
    stats.ocr_document.append_page(
        OcrPage(
            page_index=page_num,
            width_px=int(image_size_px[0]),
            height_px=int(image_size_px[1]),
            dpi=int(dpi or 300),
            text_results=list(ocr_results),
            lines=build_ocr_lines_from_results(list(ocr_results)),
            text_layer_quality=text_layer_quality if ocr_results else "absent",
            diagnostics=diagnostics or {},
        )
    )


def drawn_dpi(
    image_size_px: tuple[int, int], drawn_size_pt: tuple[float, float], fallback: int
) -> int:
    """The resolution of an image where the page draws it: its pixels over
    the points they span, the longer sides matched so a quarter turn counts
    alike; ``fallback`` when the drawn size is unknown."""
    longer_pt = max(drawn_size_pt)
    if longer_pt <= 0 or min(image_size_px) <= 0:
        return fallback
    return max(1, round(72 * max(image_size_px) / longer_pt))


def average_confidence(stats: ProcessingStats) -> float:
    """Mean confidence over every region in the document.

    Derived from the recorded pages rather than accumulated by each pipeline,
    so a pipeline that forgets to accumulate cannot report zero.
    """
    confidences = [
        result.confidence for page in stats.ocr_document.pages for result in page.text_results
    ]
    return sum(confidences) / len(confidences) if confidences else 0.0
