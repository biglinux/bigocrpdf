"""Spread Page Detector

Detects book spreads (two pages scanned as one image) and splits
OCR data into separate logical pages for export.

A spread is detected when OCR boxes cluster into two distinct groups
separated by a clear vertical gap near the horizontal center.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import replace

from bigocrpdf.services.ocr.config import OCRBoxData
from bigocrpdf.utils.logger import logger

# Minimum gap (as percentage of page width) between left and right columns
# to consider a page as a spread.  Typical book gutters are 5-15% of width.
_MIN_GAP_PCT = 4.0

# The split point must be within this range of the page center (percentage).
# E.g. 15 means the gap must be between 35% and 65% of page width.
_CENTER_TOLERANCE_PCT = 15.0


def detect_and_split_spreads(
    ocr_boxes: list[OCRBoxData],
) -> tuple[list[OCRBoxData], dict[int, tuple[int, int]]]:
    """Detect spread pages and split OCR boxes into logical pages.

    For each physical page, analyzes the X-coordinate distribution of boxes.
    If a clear vertical gap is found near the center, the page is split into
    two logical pages (left and right).

    Args:
        ocr_boxes: List of OCRBoxData objects with x (0-100%), page_num, etc.

    Returns:
        Tuple of:
        - New list of OCRBoxData with remapped page_num and adjusted x coordinates
        - Mapping dict: {original_page_num: (left_logical_num, right_logical_num)}
          Only contains entries for pages that were actually split.
    """
    if not ocr_boxes:
        return ocr_boxes, {}

    pages = _group_boxes_by_page(ocr_boxes)
    split_map = _build_spread_split_map(pages)

    if not split_map:
        return ocr_boxes, {}

    logger.info(
        f"Spread detection: {len(split_map)} spread pages found (pages {sorted(split_map.keys())})"
    )

    new_boxes = []
    logical_num = 1

    for orig_pn in sorted(pages.keys()):
        page_boxes = pages[orig_pn]

        if orig_pn in split_map:
            left_num, right_num = split_map[orig_pn]
            new_boxes.extend(_remap_split_page_boxes(page_boxes, left_num, right_num))
            logical_num = right_num + 1
        else:
            new_boxes.extend(_remap_unsplit_page_boxes(page_boxes, logical_num))
            logical_num += 1

    return new_boxes, split_map


def split_text_by_spreads(
    extracted_text: str,
    ocr_boxes: list[OCRBoxData],
    split_map: dict[int, tuple[int, int]],
) -> str:
    """Re-arrange extracted text splitting spreads into separate logical pages.

    Uses the OCR box positions to determine which text belongs to the
    left or right half of each spread page.

    Args:
        extracted_text: Original extracted text (page chunks separated by \\n\\n)
        ocr_boxes: Original (unsplit) OCR boxes
        split_map: Mapping from detect_and_split_spreads

    Returns:
        Reformatted text with spread pages split, or ``extracted_text`` as it
        is when it holds words no box does: a page without OCR boxes, typed
        or blank, has no other place in the rebuilt text.
    """
    if not split_map or not ocr_boxes:
        return extracted_text
    box_words = Counter(word for box in ocr_boxes for word in box.text.split())
    if Counter(extracted_text.split()) - box_words:
        logger.info("Spread pages left joined: the text holds words no OCR box does")
        return extracted_text

    pages = _group_boxes_by_page(ocr_boxes)
    logical_pages: dict[int, list[str]] = {}
    logical_num = 1

    for orig_pn in sorted(pages.keys()):
        page_boxes = pages[orig_pn]

        if orig_pn in split_map:
            left_num, right_num = split_map[orig_pn]
            left_texts, right_texts = _split_page_texts(page_boxes)
            logical_pages[left_num] = left_texts
            logical_pages[right_num] = right_texts
            logical_num = right_num + 1
        else:
            logical_pages[logical_num] = _sorted_page_texts(page_boxes)
            logical_num += 1

    # Assemble final text
    parts = []
    for ln in sorted(logical_pages.keys()):
        texts = logical_pages[ln]
        if texts:
            parts.append("\n".join(texts))

    return "\n\n".join(parts)


def _group_boxes_by_page(ocr_boxes: list[OCRBoxData]) -> dict[int, list[OCRBoxData]]:
    pages: dict[int, list[OCRBoxData]] = {}
    for box in ocr_boxes:
        pages.setdefault(box.page_num, []).append(box)
    return pages


def _build_spread_split_map(pages: dict[int, list[OCRBoxData]]) -> dict[int, tuple[int, int]]:
    split_map: dict[int, tuple[int, int]] = {}
    logical_num = 1

    for orig_pn in sorted(pages.keys()):
        if _find_center_gap(pages[orig_pn]) is not None:
            split_map[orig_pn] = (logical_num, logical_num + 1)
            logical_num += 2
        else:
            logical_num += 1

    return split_map


def _remap_split_page_boxes(
    page_boxes: list[OCRBoxData], left_num: int, right_num: int
) -> list[OCRBoxData]:
    gap = _find_center_gap(page_boxes)
    if gap is None:
        return _remap_unsplit_page_boxes(page_boxes, left_num)

    return [_remap_box_for_split_page(box, gap, left_num, right_num) for box in page_boxes]


def _remap_box_for_split_page(
    box: OCRBoxData, gap: float, left_num: int, right_num: int
) -> OCRBoxData:
    if box.x_percent + box.width_percent / 2 < gap:
        scale = 100.0 / gap if gap > 0 else 1.0
        return replace(
            box,
            page_num=left_num,
            x_percent=box.x_percent * scale,
            width_percent=box.width_percent * scale,
        )
    right_width = 100.0 - gap
    scale = 100.0 / right_width if right_width > 0 else 1.0
    return replace(
        box,
        page_num=right_num,
        x_percent=(box.x_percent - gap) * scale,
        width_percent=box.width_percent * scale,
    )


def _remap_unsplit_page_boxes(page_boxes: list[OCRBoxData], logical_num: int) -> list[OCRBoxData]:
    return [replace(box, page_num=logical_num) for box in page_boxes]


def _split_page_texts(page_boxes: list[OCRBoxData]) -> tuple[list[str], list[str]]:
    gap = _find_center_gap(page_boxes)
    if gap is None:
        return _sorted_page_texts(page_boxes), []

    left_items = []
    right_items = []
    for box in page_boxes:
        target = left_items if box.x_percent + box.width_percent / 2 < gap else right_items
        target.append((box.y_percent, box.text))

    return _texts_sorted_by_y(left_items), _texts_sorted_by_y(right_items)


def _sorted_page_texts(page_boxes: list[OCRBoxData]) -> list[str]:
    items = [(box.y_percent, box.text) for box in page_boxes]
    return _texts_sorted_by_y(items)


def _texts_sorted_by_y(items: list[tuple[float, str]]) -> list[str]:
    items.sort(key=lambda item: item[0])
    return [text for _, text in items]


def _find_center_gap(boxes: list[OCRBoxData]) -> float | None:
    """Find a clear vertical gap near the center of the page.

    Analyzes the X-coordinate distribution of OCR boxes to find a gap
    that separates left and right halves.

    Args:
        boxes: OCR boxes for a single page (x in 0-100%)

    Returns:
        Gap center position (percentage), or None if no spread detected
    """
    if len(boxes) < 4:
        return None

    intervals = sorted((box.x_percent, box.x_percent + box.width_percent) for box in boxes)
    centers = sorted((start + end) / 2 for start, end in intervals)

    occupied = []
    for start, end in intervals:
        if occupied and start <= occupied[-1][1]:
            occupied[-1] = (occupied[-1][0], max(occupied[-1][1], end))
        else:
            occupied.append((start, end))

    best_gap = 0.0
    best_pos = 0.0
    center_lo = 50.0 - _CENTER_TOLERANCE_PCT
    center_hi = 50.0 + _CENTER_TOLERANCE_PCT

    for left, right in itertools.pairwise(occupied):
        gap_size = right[0] - left[1]
        gap_mid = (left[1] + right[0]) / 2

        if center_lo <= gap_mid <= center_hi and gap_size > best_gap:
            best_gap = gap_size
            best_pos = gap_mid

    if best_gap < _MIN_GAP_PCT:
        return None

    left_count = sum(1 for center in centers if center < best_pos)
    right_count = len(centers) - left_count
    if left_count < 2 or right_count < 2:
        return None

    return best_pos
