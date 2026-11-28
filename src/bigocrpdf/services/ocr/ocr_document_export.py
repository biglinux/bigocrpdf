"""Export structured OCR documents through the shared document pipeline."""

from __future__ import annotations

import threading
from copy import deepcopy
from dataclasses import dataclass, fields
from statistics import median
from typing import Any

from bigocrpdf.services.ocr.config import (
    DocElement,
    OcrDocument,
    OcrLayoutBlock,
    OcrLine,
    OcrPage,
    OCRResult,
    OcrWord,
)
from bigocrpdf.services.ocr.ocr_document_structure import (
    WORD_GAP_PX,
    ocr_result_bbox,
    ocr_result_sort_key,
    spread_by_characters,
)
from bigocrpdf.utils.odf_builder import ExportCancelled, create_odf
from bigocrpdf.utils.tsv_odf_converter import (
    _build_front_matter,
    _page_size_cm,
    create_markdown,
    create_text,
    fix_cross_page_breaks,
    process_page,
)
from bigocrpdf.utils.tsv_parser import Word

_FORM_FIELD_GAP_PT = 120.0
_SYNTHETIC_WORD_HEIGHT = 12.0
_SYNTHETIC_WORD_WIDTH = 8.0
_SYNTHETIC_LINE_GAP = 18.0


@dataclass(frozen=True)
class _OcrToken:
    text: str
    gap_after: float = WORD_GAP_PX


def ocr_document_to_pages_elements(document: OcrDocument) -> list[list[DocElement]]:
    """Convert canonical OCR output into structured document elements."""
    pages_elements: list[list[DocElement]] = []
    for page in _sorted_pages(document):
        elements = _page_elements(page)
        _apply_horizontal_alignment(page, elements)
        pages_elements.append(elements)
    return fix_cross_page_breaks(pages_elements)


def enrich_ocr_document_layout(document: OcrDocument) -> None:
    """Populate layout blocks for pages that only have OCR lines/results."""
    for page in _sorted_pages(document):
        if page.layout_blocks:
            continue
        page.layout_blocks = _layout_blocks_from_elements(_page_elements_without_blocks(page))


def convert_ocr_document_to_text(document: OcrDocument) -> str:
    """Convert a structured OCR document to formatted plain text."""
    return create_text(ocr_document_to_pages_elements(document))


def convert_ocr_document_to_markdown(
    document: OcrDocument,
    source_path: str | None = None,
    include_front_matter: bool = False,
    cancel_event: threading.Event | None = None,
) -> str:
    """Convert a structured OCR document to Markdown."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelled
    pages_elements = ocr_document_to_pages_elements(document)
    body = create_markdown(pages_elements)
    if include_front_matter:
        source = source_path or "ocr-document"
        return "\n".join(_build_front_matter(source, len(pages_elements))) + body
    return body


def convert_ocr_document_to_odf(
    document: OcrDocument,
    odf_path: str,
    cancel_event: threading.Event | None = None,
) -> str:
    """Convert a structured OCR document to an ODT file."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelled
    create_odf(
        ocr_document_to_pages_elements(document),
        odf_path,
        page_sizes_cm=_odf_page_sizes_cm(document) or None,
        body_font_size_pt=_odf_body_font_size_pt(document),
        cancel_event=cancel_event,
    )
    return odf_path


def _odf_page_sizes_cm(document: OcrDocument) -> list[tuple[float, float]]:
    """Each page's real size, as the PDF route keeps it; a page without a
    size takes the first sized page's, A4 when none has one."""
    sizes: list[tuple[float, float] | None] = [
        _page_size_cm(page.width_px / page.dpi * 72, page.height_px / page.dpi * 72)
        if min(page.width_px, page.height_px, page.dpi) > 0
        else None
        for page in _sorted_pages(document)
    ]
    fallback = next((size for size in sizes if size is not None), (21.0, 29.7))
    return [fallback if size is None else size for size in sizes]


def _odf_body_font_size_pt(document: OcrDocument) -> float:
    """Estimate editable body typography from OCR line geometry."""
    line_sizes = [
        (float(line.bbox[3]) - float(line.bbox[1])) * 72.0 / page.dpi
        for page in _sorted_pages(document)
        if page.dpi > 0
        for line in page.lines
        if len(line.bbox) >= 4 and float(line.bbox[3]) > float(line.bbox[1])
    ]
    result_sizes = [
        (max(point[1] for point in result.box) - min(point[1] for point in result.box))
        * 72.0
        / page.dpi
        for page in _sorted_pages(document)
        if page.dpi > 0
        for result in page.text_results
        if len(result.box) >= 2 and all(len(point) >= 2 for point in result.box)
    ]
    sizes = line_sizes or result_sizes
    return min(max(median(sizes), 6.5), 10.5) if sizes else 9.0


def _page_words(text_results: list[OCRResult], scale: float) -> list[Word]:
    sorted_results = [
        result
        for _original_index, result in sorted(
            enumerate(text_results),
            key=lambda indexed_result: ocr_result_sort_key(*indexed_result),
        )
    ]
    words: list[Word] = []
    for line_index, result in enumerate(sorted_results):
        words.extend(_ocr_result_words(result, line_index * _SYNTHETIC_LINE_GAP, scale))
    return words


def _sorted_pages(document: OcrDocument) -> list[OcrPage]:
    return sorted(document.pages, key=lambda ocr_page: ocr_page.page_index)


def _page_elements(page: OcrPage) -> list[DocElement]:
    if page.layout_blocks:
        return _layout_blocks_to_elements(page.layout_blocks)
    return _page_elements_without_blocks(page)


def _points_per_pixel(page: OcrPage) -> float:
    """The scale from the page's pixels to the points the layout analysis is
    tuned for, as ``pdftotext -tsv`` reports them."""
    return 72.0 / page.dpi if page.dpi > 0 else 1.0


def _page_elements_without_blocks(page: OcrPage) -> list[DocElement]:
    scale = _points_per_pixel(page)
    words = _page_structured_words(page.lines, scale)
    if not words:
        words = _page_words(page.text_results, scale)
    if words:
        elements = process_page(words)
        # Block tops stay in the page's pixels, as its lines and records hold them.
        for element in elements:
            element.y_top /= scale
        return elements
    if page.native_text.strip():
        return _native_text_elements(page.native_text)
    return []


def _apply_horizontal_alignment(page: OcrPage, elements: list[DocElement]) -> None:
    """Recover centered/right-aligned blocks from positioned OCR lines."""
    if page.width_px <= 0 or not page.lines:
        return
    ordered = sorted(elements, key=lambda element: element.y_top)
    for index, element in enumerate(ordered):
        if element.kind == "table":
            continue
        next_top = ordered[index + 1].y_top if index + 1 < len(ordered) else float("inf")
        block_lines = [
            line
            for line in page.lines
            if len(line.bbox) >= 4
            and _bbox_top(line.bbox) >= element.y_top - 2
            and _bbox_top(line.bbox) < next_top - 2
        ]
        if not block_lines:
            continue
        left = min(_bbox_left(line.bbox) for line in block_lines)
        right = max(float(line.bbox[2]) for line in block_lines)
        width = right - left
        center_delta = abs((left + right) / 2 - page.width_px / 2)
        if width < page.width_px * 0.8 and center_delta <= page.width_px * 0.08:
            element.text_align = "center"
        elif right >= page.width_px * 0.92 and left >= page.width_px * 0.35:
            element.text_align = "end"


def _block_fields(block: OcrLayoutBlock) -> dict[str, Any]:
    """The layout block fields of `block`, copied so the two records share no list."""
    return {item.name: deepcopy(getattr(block, item.name)) for item in fields(OcrLayoutBlock)}


def _layout_blocks_from_elements(elements: list[DocElement]) -> list[OcrLayoutBlock]:
    return [
        OcrLayoutBlock(**{**_block_fields(element), "reading_order": index})
        for index, element in enumerate(elements)
    ]


def _layout_blocks_to_elements(blocks: list[OcrLayoutBlock]) -> list[DocElement]:
    return [
        DocElement(**_block_fields(block))
        for block in sorted(blocks, key=lambda item: (item.reading_order, item.y_top))
    ]


def _page_structured_words(lines: list[OcrLine], scale: float) -> list[Word]:
    words: list[Word] = []
    for fallback_top, line in enumerate(
        sorted(
            lines,
            key=lambda item: (item.reading_order, _bbox_top(item.bbox), _bbox_left(item.bbox)),
        )
    ):
        if line.words:
            for word in line.words:
                words.extend(
                    _structured_word_to_words(word, fallback_top * _SYNTHETIC_LINE_GAP, scale)
                )
        elif line.text.strip():
            result = OCRResult(line.text, _box_from_bbox(line.bbox), 0.0)
            words.extend(_ocr_result_words(result, fallback_top * _SYNTHETIC_LINE_GAP, scale))
    return words


def _structured_word_to_words(word: OcrWord, fallback_top: float, scale: float) -> list[Word]:
    text = word.text.strip()
    if not text:
        return []
    tokens = _split_form_tokens(text)
    if not tokens:
        return []
    if not word.bbox:
        return _synthetic_words(tokens, fallback_top)

    left, top, right, bottom = (float(value) for value in word.bbox)
    return _words_across(tokens, left, top, max(right - left, 1.0), max(bottom - top, 1.0), scale)


def _bbox_left(bbox: list[float]) -> float:
    return float(bbox[0]) if len(bbox) >= 1 else 0.0


def _bbox_top(bbox: list[float]) -> float:
    return float(bbox[1]) if len(bbox) >= 2 else 0.0


def _box_from_bbox(bbox: list[float]) -> list[list[float]]:
    if len(bbox) < 4:
        return []
    left, top, right, bottom = [float(value) for value in bbox[:4]]
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _ocr_result_words(result: OCRResult, fallback_top: float, scale: float) -> list[Word]:
    text = result.text.strip()
    if not text:
        return []
    tokens = _split_form_tokens(text)
    if not tokens:
        return []

    bbox = ocr_result_bbox(result)
    if not bbox:
        return _synthetic_words(tokens, fallback_top)

    left, top, right, bottom = bbox
    return _words_across(tokens, left, top, right - left, max(bottom - top, 1.0), scale)


def _words_across(
    tokens: list[_OcrToken],
    left: float,
    top: float,
    width: float,
    height: float,
    scale: float,
) -> list[Word]:
    """The tokens spread across a box of the page's pixels, as words in points.

    The gaps between tokens are points: a form field's gap must pass the
    analysis's two-column threshold at any resolution.
    """
    spans = spread_by_characters(
        [token.text for token in tokens],
        [token.gap_after for token in tokens],
        left * scale,
        width * scale,
    )
    return [
        Word(token.text, x, top * scale, token_width, height * scale)
        for token, (x, token_width) in zip(tokens, spans, strict=True)
    ]


def _split_form_tokens(text: str) -> list[_OcrToken]:
    tokens: list[_OcrToken] = []
    for raw_token in text.split():
        tokens.extend(_split_form_token(raw_token))
    return tokens


def _split_form_token(raw_token: str) -> list[_OcrToken]:
    if not raw_token:
        return []

    token_parts: list[_OcrToken] = []
    cursor = 0
    for index, char in enumerate(raw_token):
        if not _is_form_separator(raw_token, index):
            continue
        separator_end = index + 1
        while separator_end < len(raw_token) and raw_token[separator_end] == char:
            separator_end += 1
        before = raw_token[cursor:separator_end]
        if before:
            token_parts.append(_OcrToken(before, _FORM_FIELD_GAP_PT))
        cursor = separator_end
    if cursor < len(raw_token):
        token_parts.append(_OcrToken(raw_token[cursor:]))
    return token_parts or [_OcrToken(raw_token)]


def _is_form_separator(token: str, index: int) -> bool:
    """Whether this colon separates a form label from its value.

    ``Nome: Ana`` is a label and a value; ``https://onr.org.br`` and ``14:30``
    are one thing each. Splitting them corrupts the text: a URL would be cut
    into ``https`` and ``//example.org/...``, and the export would lose the
    address a reader needs to follow.
    """
    if token[index] != ":":
        return False
    if token[index + 1 : index + 3] == "//":
        return False
    if _looks_like_time(token, index):
        return False
    has_label = index > 0 and any(character.isalnum() for character in token[:index])
    has_value = index + 1 < len(token) and any(
        character.isalnum() for character in token[index + 1 :]
    )
    return has_label and has_value


def _looks_like_time(token: str, index: int) -> bool:
    """A colon between digits joins them: 14:30, 08:15:42."""
    before = token[index - 1] if index > 0 else ""
    after = token[index + 1] if index + 1 < len(token) else ""
    return before.isdigit() and after.isdigit()


def _synthetic_words(tokens: list[_OcrToken], top: float) -> list[Word]:
    cursor = 0.0
    words: list[Word] = []
    for token in tokens:
        width = max(float(len(token.text)) * _SYNTHETIC_WORD_WIDTH, 1.0)
        words.append(Word(token.text, cursor, top, width, _SYNTHETIC_WORD_HEIGHT))
        cursor += width + token.gap_after
    return words


def _native_text_elements(native_text: str) -> list[DocElement]:
    raw_lines = [line.rstrip() for line in native_text.splitlines() if line.strip()]
    text = " ".join(line.strip() for line in raw_lines).strip()
    if not text:
        return []
    return [DocElement("paragraph", text, raw_lines=raw_lines)]
