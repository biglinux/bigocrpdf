"""Geometry helpers for rendering OCR text layers."""

import contextlib
from pathlib import Path

import pikepdf

from bigocrpdf.services.ocr.pdf_extractor import form_to_read
from bigocrpdf.services.ocr.pdf_image_analysis import (
    ImageTurn,
    _image_bounds_from_ctm,
    _image_turn_from_ctm,
    _multiply_ctm,
)
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import open_pdf

ImageRect = tuple[float, float, float, float]
ImagePlacement = tuple[ImageRect, ImageTurn]
# (pixel count, image object id, matrix the image is drawn with)
_ImageDraw = tuple[int, tuple[int, int], list[float]]

_IDENTITY = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def _extract_image_placements_from_pdf(
    pdf_path: Path,
    page_count: int | None = None,
) -> list[ImagePlacement | None]:
    """Extract where and how each page draws its main image, in page order,
    with one PDF open.

    The rectangle is (x, y, width, height) in PDF points from the page's
    bottom-left corner, where the largest image XObject is drawn. The turn
    maps the image's stored pixels to how that drawing shows them, before
    /Rotate.
    ``page_count`` fixes the output length; missing pages, pages without an
    image and per-page parse failures produce ``None``.
    """
    expected_pages = max(0, page_count) if page_count is not None else None
    if expected_pages == 0:
        return []

    try:
        with open_pdf(pdf_path) as pdf:
            result_count = len(pdf.pages) if expected_pages is None else expected_pages
            placements: list[ImagePlacement | None] = []
            for page_index in range(result_count):
                page_num = page_index + 1
                if page_index >= len(pdf.pages):
                    placements.append(None)
                    continue
                try:
                    placements.append(_extract_image_placement(pdf.pages[page_index], page_num))
                except (pikepdf.PikepdfError, ValueError, TypeError):
                    logger.debug(
                        f"Failed to extract image placement for page {page_num}", exc_info=True
                    )
                    placements.append(None)
            return placements
    except (pikepdf.PikepdfError, OSError):
        logger.debug("Failed to open PDF for image placement extraction", exc_info=True)
        return [None] * (expected_pages or 0)


def _extract_image_placement(page: pikepdf.Page, page_num: int) -> ImagePlacement | None:
    """Use the image with the most pixels, as the extractor does, at the
    largest rectangle it is drawn into."""
    draws: list[_ImageDraw] = []
    _collect_image_draws(page, page.get("/Resources"), _IDENTITY, draws, set(), 0)
    if not draws:
        return None

    target = max(draws, key=lambda draw: draw[0])[1]
    largest: ImagePlacement | None = None
    for _, image_id, ctm in draws:
        if image_id != target:
            continue
        rect = _image_rect_from_ctm(page, ctm, page_num)
        if rect is not None and (
            largest is None or rect[2] * rect[3] > largest[0][2] * largest[0][3]
        ):
            largest = rect, _image_turn_from_ctm(ctm)
    return largest


def _collect_image_draws(
    content: pikepdf.Page | pikepdf.Object,
    resources: object,
    ctm: list[float],
    draws: list[_ImageDraw],
    read_forms: set[tuple[int, int]],
    depth: int,
) -> None:
    """Record every image drawn by ``content`` and the forms it draws.

    Each form is read once per page and at most ``form_to_read``'s depth
    deep: that ends self-drawing forms and bounds the work a crafted PDF can
    demand. A cm, form matrix or image size that is no number is skipped, as
    the mixed pipeline's walker skips it.
    """
    xobjects = resources.get("/XObject") if isinstance(resources, pikepdf.Dictionary) else None
    ctm_stack: list[list[float]] = []
    for instruction in pikepdf.parse_content_stream(content):
        operands, op = list(instruction.operands), str(instruction.operator)
        if op == "q":
            ctm_stack.append(ctm)
        elif op == "Q" and ctm_stack:
            ctm = ctm_stack.pop()
        elif op == "cm" and len(operands) >= 6:
            with contextlib.suppress(TypeError, ValueError):
                ctm = _multiply_ctm([float(operands[i]) for i in range(6)], ctm)
        elif op == "Do" and operands:
            drawn = form_to_read(resources, operands, read_forms, depth)
            if drawn is not None:
                form, form_resources = drawn
                try:
                    matrix = [float(value) for value in form.get("/Matrix", _IDENTITY)]
                except (TypeError, ValueError):
                    continue
                _collect_image_draws(
                    form, form_resources, _multiply_ctm(matrix, ctm), draws, read_forms, depth + 1
                )
                continue
            image = (
                xobjects.get(str(operands[0])) if isinstance(xobjects, pikepdf.Dictionary) else None
            )
            if not isinstance(image, pikepdf.Stream) or image.get("/Subtype") != "/Image":
                continue
            try:
                pixels = int(image.get("/Width", 0)) * int(image.get("/Height", 0))
            except (TypeError, ValueError):
                continue
            draws.append((pixels, image.objgen, ctm))


def _image_rect_from_ctm(
    page: pikepdf.Page,
    ctm: list[float],
    page_num: int,
) -> ImageRect | None:
    rect = _image_bounds_from_ctm(ctm)
    if _image_rect_is_decorative(page, rect[2], rect[3], page_num):
        return None
    return rect


def _image_rect_is_decorative(
    page: pikepdf.Page, width: float, height: float, page_num: int
) -> bool:
    mediabox = page.get("/MediaBox")
    if not mediabox:
        return False
    page_width = float(mediabox[2]) - float(mediabox[0])
    page_height = float(mediabox[3]) - float(mediabox[1])
    if page_width <= 0 or page_height <= 0:
        return False

    coverage = (width * height) / (page_width * page_height)
    if coverage >= 0.25:
        return False
    logger.debug(
        f"Page {page_num}: largest image {width:.1f}×{height:.1f} "
        f"covers only {coverage:.1%} of page — ignoring"
    )
    return True


def _processed_page_dimensions(
    result: dict,
    page_info: dict,
    proc_w: int,
    proc_h: int,
) -> tuple[float, float]:
    mediabox = page_info.get("mediabox")
    if not mediabox:
        return float(proc_w), float(proc_h)

    mediabox_width = float(mediabox[2]) - float(mediabox[0])
    mediabox_height = float(mediabox[3]) - float(mediabox[1])
    page_rotation = page_info.get("rotation", 0)
    prerotated = result.get("image_prerotated", False)
    orientation_angle = result.get("orientation_angle", 0)
    should_swap = (prerotated and page_rotation in (90, 270)) or orientation_angle in (90, 270)
    if should_swap:
        return mediabox_height, mediabox_width
    return mediabox_width, mediabox_height


def _turn_unit_square(s: float, t: float, degrees: int) -> tuple[float, float]:
    """A point of the unit square, y growing down, after the square turns
    ``degrees`` clockwise, as cv2.rotate turns an image."""
    if degrees == 90:
        return 1 - t, s
    if degrees == 180:
        return 1 - s, 1 - t
    if degrees == 270:
        return t, 1 - s
    return s, t


def redrawn_page_map(
    result: dict,
    page_info: dict,
    page_rendered: bool,
    page_size: tuple[float, float],
) -> pikepdf.Matrix | None:
    """The affine map from the original page's user space onto the page drawn
    from the processed image across ``page_size``, or None when dewarp,
    perspective or deskew moved the pixels, which no affine map follows.

    The worker's image shows the page's image rectangle (the whole MediaBox
    for a render) as displayed; it turns that by the orientation found,
    trims the borders, and the page may draw the result upside down.
    """
    mediabox = page_info.get("mediabox")
    if result["geometry_applied"] or not mediabox:
        return None
    x0, y0, x1, y1 = (float(value) for value in mediabox)
    image_rect = None if page_rendered else page_info.get("image_rect")
    left, bottom, width, height = image_rect or (x0, y0, x1 - x0, y1 - y0)
    display_turn = result["original_pdf_rotation"] if result["image_prerotated"] else 0
    upside_down = result.get("image_upside_down", False)
    # The stored image keeps the worker's turn; the reading that won the other
    # way up counts the 180 degrees the page draws it with.
    stored_turn = (result["orientation_angle"] + (180 if upside_down else 0)) % 360
    page_width, page_height = page_size

    def redrawn(x: float, y: float) -> tuple[float, float]:
        s, t = (x - left) / width, (bottom + height - y) / height
        s, t = _turn_unit_square(s, t, display_turn)
        s, t = _turn_unit_square(s, t, stored_turn)
        if result.get("crop_applied"):
            offset_x, offset_y = result["crop_offset_px"]
            full_width, full_height = result["crop_original_size_px"]
            s = (s * full_width - offset_x) / result["proc_w"]
            t = (t * full_height - offset_y) / result["proc_h"]
        if upside_down:
            s, t = _turn_unit_square(s, t, 180)
        return s * page_width, (1 - t) * page_height

    origin_x, origin_y = redrawn(0, 0)
    unit_x, unit_y = redrawn(1, 0), redrawn(0, 1)
    return pikepdf.Matrix(
        unit_x[0] - origin_x,
        unit_x[1] - origin_y,
        unit_y[0] - origin_x,
        unit_y[1] - origin_y,
        origin_x,
        origin_y,
    )
