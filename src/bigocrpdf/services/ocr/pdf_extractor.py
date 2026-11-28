import contextlib
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import pikepdf

from bigocrpdf.constants import PDF_TOOL_TIMEOUT_SECS
from bigocrpdf.services.ocr.pdf_image_analysis import (
    ImagePosition,
    PdfImageInfo,
    _get_page_xobjects,
    extract_image_positions,
    parse_pdfimages_list,
)
from bigocrpdf.services.ocr.pdf_page_geometry import (
    extract_content_streams,
    get_page_image_encodings,
    load_image_with_exif_rotation,
    merge_page_fonts,
)
from bigocrpdf.services.ocr.pdf_validation import classify_text_layer
from bigocrpdf.services.ocr.resource_manager import select_render_dpi_for_page
from bigocrpdf.utils.i18n import _
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import is_regular_file, open_jpeg_within, run_confined

__all__ = [
    "ImagePosition",
    "PDFImageExtractor",
    "PdfImageInfo",
    "_get_page_xobjects",
    "extract_content_streams",
    "extract_image_positions",
    "get_page_image_encodings",
    "get_pages_with_native_text",
    "has_native_text",
    "has_trusted_native_text",
    "load_image_with_exif_rotation",
    "merge_page_fonts",
    "page_has_ocr_text",
    "parse_pdfimages_list",
]


def _page_has_visible_text(page: pikepdf.Page) -> bool:
    """Check if a page has visible non-OCR text."""
    text_state = _page_text_state(page)
    return text_state[0]


def _page_has_invisible_ocr_text(page: pikepdf.Page) -> bool:
    text_state = _page_text_state(page)
    return text_state[1]


def _page_text_state(page: pikepdf.Page) -> tuple[bool, bool]:
    """Return ``(has_visible_text, has_invisible_ocr_text)`` for one page."""
    try:
        state = _scan_page_text(page)
    except pikepdf.PdfError:
        return _page_text_state_from_raw(page)
    return state.has_visible_text, state.has_invisible_ocr_text


# Operators that show text (ISO 32000-2, 9.4.3).
TEXT_SHOW_OPERATORS = frozenset({"Tj", "TJ", "'", '"'})
# A form drawing forms this deep is malformed or built to exhaust the reader.
_MAX_FORM_DEPTH = 16


@dataclass
class _PageTextScanState:
    has_visible_text: bool = False
    has_invisible_ocr_text: bool = False
    text_shows: int = 0
    fonts: set[str] = field(default_factory=set)
    graphics_state_is_invisible: bool = False
    in_text: bool = False
    text_block_is_invisible: bool = False
    invisible_stack: list[bool] = field(default_factory=list)


def _scan_page_text_ops(ops: list[Any]) -> tuple[bool, bool]:
    state = _PageTextScanState()
    for operands, operator in ops:
        _update_page_text_scan_state(state, operands, str(operator))
    return state.has_visible_text, state.has_invisible_ocr_text


def _scan_page_text(page: pikepdf.Page) -> _PageTextScanState:
    """The text a page shows, its own content and the forms it draws."""
    state = _PageTextScanState()
    _scan_drawing_text(page, page.obj.get("/Resources"), state, set(), 0)
    return state


def _scan_drawing_text(
    drawing: pikepdf.Page | pikepdf.Stream,
    resources: object,
    state: _PageTextScanState,
    read_forms: set[tuple[int, int]],
    depth: int,
) -> None:
    """Scan a page or form, and each form it draws once per page, as drawn
    inside q/Q with the graphics state at the Do."""
    for instruction in pikepdf.parse_content_stream(drawing):
        operands, op = list(instruction.operands), str(instruction.operator)
        drawn = form_to_read(resources, operands, read_forms, depth) if op == "Do" else None
        if drawn is None:
            _update_page_text_scan_state(state, operands, op)
        else:
            form, form_resources = drawn
            _update_page_text_scan_state(state, [], "q")
            _scan_drawing_text(form, form_resources, state, read_forms, depth + 1)
            _update_page_text_scan_state(state, [], "Q")


def form_to_read(
    resources: object, operands: list, read_forms: set[tuple[int, int]], depth: int
) -> tuple[pikepdf.Stream, object] | None:
    """The form a Do with ``operands`` draws, and the resources it draws with,
    when a walk of one page reads it: once, at most _MAX_FORM_DEPTH forms
    deep. ``depth`` counts the forms around the Do; ``read_forms`` records it."""
    xobjects = resources.get("/XObject") if isinstance(resources, pikepdf.Dictionary) else None
    form = _drawn_form(xobjects, operands)
    if form is None or form.objgen in read_forms or depth >= _MAX_FORM_DEPTH:
        return None
    read_forms.add(form.objgen)
    # A form without its own resources uses those of what draws it.
    return form, form.get("/Resources", resources)


def _drawn_form(xobjects: object, operands: list) -> pikepdf.Stream | None:
    """The form XObject a Do draws, or None for an image or a missing name."""
    if not isinstance(xobjects, pikepdf.Dictionary) or not operands:
        return None
    xobject = xobjects.get(str(operands[0]))
    if isinstance(xobject, pikepdf.Stream) and xobject.get("/Subtype") == pikepdf.Name.Form:
        return xobject
    return None


def _update_page_text_scan_state(
    state: _PageTextScanState,
    operands: list,
    op: str,
) -> None:
    if op == "q":
        state.invisible_stack.append(state.graphics_state_is_invisible)
        return
    if op == "Q":
        state.graphics_state_is_invisible = (
            state.invisible_stack.pop() if state.invisible_stack else False
        )
        return
    if op == "gs" and is_ocr_invisible_graphics_state(operands):
        state.graphics_state_is_invisible = True
        return
    if op == "Tf" and operands:
        state.fonts.add(str(operands[0]))
        return
    if op == "BT":
        state.in_text = True
        state.text_block_is_invisible = state.graphics_state_is_invisible
        return
    if op == "ET":
        state.in_text = False
        state.text_block_is_invisible = False
        return
    if op == "Tr" and state.in_text and operands:
        state.text_block_is_invisible = (
            state.graphics_state_is_invisible or is_invisible_render_mode(operands)
        )
        return
    if op in TEXT_SHOW_OPERATORS and state.in_text:
        _record_page_text_operator(state)


def _record_page_text_operator(state: _PageTextScanState) -> None:
    state.text_shows += 1
    if state.text_block_is_invisible:
        state.has_invisible_ocr_text = True
    else:
        state.has_visible_text = True


# The graphics state our text layer sets; another producer's OCR layer uses text render mode 3.
OCR_INVISIBLE_GRAPHICS_STATE = "/GSOcrInvisible"
_INVISIBLE_TEXT_MARK = re.compile(
    rb"\b3\s+Tr\b|" + re.escape(OCR_INVISIBLE_GRAPHICS_STATE.encode())
)


def is_ocr_invisible_graphics_state(operands: list) -> bool:
    return bool(operands) and str(operands[0]) == OCR_INVISIBLE_GRAPHICS_STATE


def is_invisible_render_mode(operands: list) -> bool:
    """Whether ``Tr`` operands select render mode 3; a non-numeric operand counts as visible."""
    return bool(operands) and operands[0] == 3


def may_hold_invisible_text(raw_content: bytes) -> bool:
    """Whether a raw content stream may draw invisible text: a quick filter before parsing it."""
    return _INVISIBLE_TEXT_MARK.search(raw_content) is not None


def _page_text_state_from_raw(page: pikepdf.Page) -> tuple[bool, bool]:
    has_visible_text = False
    has_invisible_ocr_text = False
    for raw in _page_raw_content_streams(page):
        text = raw.decode("latin-1", errors="ignore")
        has_invisible_ocr_text = has_invisible_ocr_text or may_hold_invisible_text(raw)
        for match in re.finditer(r"BT\b(.*?)ET\b", text, re.DOTALL):
            block = match.group(1)
            if re.search(r"\bTj\b|\bTJ\b", block) and not re.search(r"\b3\s+Tr\b", block):
                has_visible_text = has_visible_text or OCR_INVISIBLE_GRAPHICS_STATE not in text
    return has_visible_text, has_invisible_ocr_text


def _page_raw_content_streams(page: pikepdf.Page) -> list[bytes]:
    contents = page.get("/Contents")
    if not contents:
        return []

    raw_parts: list[bytes] = []
    streams = list(contents) if isinstance(contents, pikepdf.Array) else [contents]
    for stream in streams:
        try:
            raw_parts.append(stream.read_bytes())
        except pikepdf.PdfError:
            # A stream qpdf cannot decode holds no text this check could read.
            continue
    return raw_parts


def _bounded_page_range(
    total_pages: int,
    page_range: tuple[int, int] | None,
) -> tuple[int, int]:
    if not page_range:
        return 1, total_pages
    start_page, end_page = page_range
    return max(1, start_page), min(total_pages, end_page)


def clear_extraction_dir(output_dir: Path) -> None:
    """Remove the files an extraction left in *output_dir*; a file already gone is fine."""
    for file_path in output_dir.glob("*"):
        with contextlib.suppress(OSError):
            file_path.unlink()


def _cleanup_pdfimages_objects(output_dir: Path) -> None:
    for file_path in output_dir.glob("obj-*"):
        try:
            file_path.unlink()
        except OSError:
            pass


def _page_dimensions_and_text_pages(
    pdf_path: Path,
    start_page: int,
    end_page: int,
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    page_dimensions: dict[int, tuple[float, float]] = {}
    text_rich_pages: set[int] = set()
    with pikepdf.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            if not start_page <= page_num <= end_page:
                continue
            if hasattr(page, "mediabox") and page.mediabox:
                page_dimensions[page_num] = _page_dimensions(page)
            if _page_has_substantial_vector_text(page):
                text_rich_pages.add(page_num)
    return page_dimensions, text_rich_pages


def _page_dimensions(page: pikepdf.Page) -> tuple[float, float]:
    user_unit = float(page.get("/UserUnit", 1))
    if not math.isfinite(user_unit) or user_unit <= 0:
        raise ValueError("PDF page has an invalid UserUnit")
    return (
        abs(float(page.mediabox[2]) - float(page.mediabox[0])) * user_unit,
        abs(float(page.mediabox[3]) - float(page.mediabox[1])) * user_unit,
    )


def _page_has_substantial_vector_text(page: pikepdf.Page) -> bool:
    """Whether the page shows text at least 20 times in two fonts or more."""
    try:
        state = _scan_page_text(page)
    except pikepdf.PdfError:
        return False
    return state.text_shows >= 20 and len(state.fonts) >= 2


def _append_fallback_or_skip_text_page(
    current_page: int,
    text_rich_pages: set[int],
    fallback_pages: list[int],
    reason: str,
) -> None:
    if current_page in text_rich_pages:
        logger.info(f"Page {current_page}: {reason} but has vector text, skipping OCR")
        return
    fallback_pages.append(current_page)
    logger.info(f"Page {current_page}: {reason} found, will render with pdftoppm")


class _PageImage(NamedTuple):
    """One image entry from ``pdfimages -list``, with where it lands on the page."""

    index: int
    width: int
    height: int
    x_ppi: float
    y_ppi: float

    def page_coverage(self, page_dim: tuple[float, float]) -> tuple[float, float] | None:
        """Fraction of the page width and height this image occupies.

        ``pdfimages`` reports the placement resolution, so dividing the pixel
        count by it recovers the size the image is drawn at, in inches.
        """
        if self.x_ppi <= 0 or self.y_ppi <= 0 or page_dim[0] <= 0 or page_dim[1] <= 0:
            return None
        drawn_w_pts = self.width / self.x_ppi * 72.0
        drawn_h_pts = self.height / self.y_ppi * 72.0
        return drawn_w_pts / page_dim[0], drawn_h_pts / page_dim[1]


# An image drawn across at least this much of the page is the page's scan, not
# an illustration sitting on it.
_FULL_PAGE_COVERAGE = 0.9


def _small_page_image_reason(
    page_dim: tuple[float, float] | None,
    image: _PageImage,
) -> str | None:
    """Explain why an embedded image cannot stand in for the whole page.

    The test is geometric, not by pixel count: when the image is drawn across
    the page it already holds every pixel the source has, and re-rendering
    could only interpolate it larger.  Photo and scan PDFs commonly place such
    an image at 72 ppi, which any resolution-based test misreads as low quality.
    """
    if not page_dim:
        return None
    coverage = image.page_coverage(page_dim)
    if coverage is None:
        return None
    width_ratio, height_ratio = coverage
    if width_ratio >= _FULL_PAGE_COVERAGE and height_ratio >= _FULL_PAGE_COVERAGE:
        return None
    return f"covers {width_ratio:.0%}w x {height_ratio:.0%}h of the page"


# pdfimages -list types that draw through another image: an explicit mask, a
# soft mask, or a stencil (/ImageMask) painting the fill color.
_LAYER_IMAGE_TYPES = frozenset({"mask", "smask", "stencil"})


def _add_pdfimages_mapping_line(
    line: str,
    mapping: dict[int, list[_PageImage]],
    layers: dict[int, list[_PageImage]],
) -> None:
    # Trailing fields are counted from the end because the "object" column
    # holds two tokens for regular images but one for inline ones.
    parts = line.split()
    if len(parts) < 15:
        return
    try:
        page_num = int(parts[0])
        image = _PageImage(
            index=int(parts[1]),
            width=int(parts[3]),
            height=int(parts[4]),
            x_ppi=float(parts[-4]),
            y_ppi=float(parts[-3]),
        )
    except ValueError:
        return

    if parts[2] == "image":
        mapping.setdefault(page_num, []).append(image)
    elif parts[2] in _LAYER_IMAGE_TYPES:
        layers.setdefault(page_num, []).append(image)


def has_native_text(pdf_path: Path) -> bool:
    """
    Check if a PDF has native (non-OCR) visible text content.

    Opens the PDF with pikepdf and checks whether any page contains
    visible text blocks (not invisible OCR with render mode 3).
    This correctly distinguishes:
    - Image-only PDFs (scanned documents, or images + invisible OCR) → False
    - Mixed content PDFs (real typeset text + images) → True

    Args:
        pdf_path: Path to the PDF file

    Returns:
        True if the PDF has visible native text content
    """
    try:
        with pikepdf.open(pdf_path) as pdf:
            for page in pdf.pages:
                if _page_has_visible_text(page):
                    return True
        return False
    except (pikepdf.PikepdfError, OSError):
        logger.warning("Could not check for native text", exc_info=True)
        return False


def extract_native_text_for_quality(pdf_path: Path) -> str:
    """Extract native PDF text for trust classification."""
    try:
        result = run_confined(
            ["pdftotext", "-layout", os.path.abspath(pdf_path), "-"],
            read=[pdf_path],
            timeout=60,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        logger.warning(f"Could not extract native text for quality check: {exc}")
        return ""
    if result.returncode != 0:
        logger.warning(f"Native text extraction failed: {result.stderr.strip()}")
        return ""
    return result.stdout


def has_trusted_native_text(pdf_path: Path) -> bool:
    """Return True when the native text layer is extractable and not lossy."""
    extracted = extract_native_text_for_quality(pdf_path)
    quality = classify_text_layer(extracted)
    if quality.status != "trusted":
        logger.info(f"Native text layer rejected: {quality.reason}")
        return False
    return True


def get_pages_with_native_text(pdf_path: Path, total_pages: int) -> set[int]:
    """Detect which pages have native (non-OCR) visible text content.

    Uses pikepdf to identify pages that contain visible text blocks
    (not invisible OCR with render mode 3), so they can be preserved
    as-is during OCR.

    Args:
        pdf_path: Path to the PDF file
        total_pages: Total number of pages

    Returns:
        Set of 1-based page numbers that have visible native text
    """
    pages_with_text: set[int] = set()
    try:
        with pikepdf.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                if page_num > total_pages:
                    break
                if _page_has_visible_text(page):
                    pages_with_text.add(page_num)
    except (pikepdf.PikepdfError, OSError):
        logger.warning("Could not detect native text pages", exc_info=True)
    return pages_with_text


def page_has_ocr_text(page: pikepdf.Page) -> bool:
    """Check if a PDF page has invisible OCR text."""
    return _page_has_invisible_ocr_text(page)


@dataclass
class Extraction:
    """What one ``PDFImageExtractor.extract`` call produced.

    ``images[i]`` is page ``start + i``'s image, or None. The page sets hold
    1-indexed page numbers of that call only.
    """

    images: list[Path | None]
    # Rendered with pdftoppm, rotation already applied.
    rendered_pages: set[int] = field(default_factory=set)
    # Rendered because their own image is too large to decode.
    oversized_pages: set[int] = field(default_factory=set)
    # With image masks (DjVu-like foreground/background layers).
    masked_pages: set[int] = field(default_factory=set)
    # Pages no image could be had for, with the cause.
    unreadable_pages: dict[int, str] = field(default_factory=dict)


class PDFImageExtractor:
    """Native PDF image extraction without re-encoding.

    Uses pdfimages -all to extract images directly from PDFs.
    This is more efficient than rendering pages with pdftoppm because:
    - No re-encoding of images (preserves original quality)
    - No upscaling of low-DPI content
    - Much faster and uses less memory

    Falls back to pdftoppm for formats that OpenCV/PIL cannot read
    (JBIG2, CCITT fax), which are common in scanned document PDFs.
    """

    # Extensions that OpenCV and PIL cannot read natively
    _UNSUPPORTED_EXTENSIONS = frozenset({".jb2e", ".ccitt"})
    # pdfimages -all writes a CCITT image's decode parameters and a JBIG2
    # image's globals beside the image, under the same number.
    _SIDECAR_EXTENSIONS = frozenset({".params", ".jb2g"})

    def __init__(
        self,
        dpi: int | None = None,
        max_render_megapixels: float = 45,
        max_image_megapixels: float = 0,
    ):
        # pdfimages extracts at native resolution; dpi applies only to pages
        # that have to be rendered with pdftoppm.
        self.dpi = dpi
        self.max_render_megapixels = max_render_megapixels
        self.max_image_megapixels = max_image_megapixels

    def extract(
        self,
        pdf_path: Path,
        output_dir: Path,
        page_range: tuple[int, int] | None = None,
        skip_pages: set[int] | None = None,
    ) -> Extraction:
        """Extract native images from PDF ensuring correct page mapping.

        When page_range is provided, only images from those pages are
        extracted (using pdfimages -f/-l flags), significantly reducing
        disk usage for large documents.

        For images stored in formats that OpenCV/PIL cannot decode
        (JBIG2, CCITT), falls back to pdftoppm page rendering.

        Args:
            pdf_path: Path to the PDF file.
            output_dir: Directory to extract images to.
            page_range: Optional (start, end) 1-indexed page range.
            skip_pages: Optional set of 1-indexed page numbers to skip entirely.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        with pikepdf.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)

        start_page, end_page = _bounded_page_range(total_pages, page_range)
        num_pages_to_process = end_page - start_page + 1
        image_mapping, layers = self._get_image_mapping(pdf_path, page_range)
        extraction = Extraction([None] * num_pages_to_process)

        clear_extraction_dir(output_dir)
        self._run_pdfimages_extract(pdf_path, output_dir, start_page, end_page, page_range)
        _skip = skip_pages or set()
        fallback_pages: list[int] = []
        page_dimensions, text_rich_pages = _page_dimensions_and_text_pages(
            pdf_path, start_page, end_page
        )

        for i in range(num_pages_to_process):
            current_page = start_page + i
            if current_page in _skip:
                continue
            self._process_extracted_page(
                current_page,
                i,
                output_dir,
                image_mapping,
                page_dimensions,
                text_rich_pages,
                fallback_pages,
                extraction,
            )

        _cleanup_pdfimages_objects(output_dir)
        if fallback_pages:
            self._render_fallback_pages(
                pdf_path,
                output_dir,
                fallback_pages,
                extraction,
                start_page,
                page_dimensions,
            )

        # A layer drawn across a page image can hold the text that image lacks;
        # a small one, such as a stamp, leaves the image readable.
        extraction.masked_pages = {
            page
            for page, page_layers in layers.items()
            if page in image_mapping
            and any(
                _small_page_image_reason(page_dimensions.get(page), layer) is None
                for layer in page_layers
            )
        }
        return extraction

    def _run_pdfimages_extract(
        self,
        pdf_path: Path,
        output_dir: Path,
        start_page: int,
        end_page: int,
        page_range: tuple[int, int] | None,
    ) -> None:
        logger.info(f"Extracting images from PDF pages {start_page}-{end_page} using pdfimages...")
        cmd = ["pdfimages"]
        if page_range:
            cmd.extend(["-f", str(start_page), "-l", str(end_page)])
        output_dir = Path(os.path.abspath(output_dir))
        cmd.extend(["-all", os.path.abspath(pdf_path), str(output_dir / "obj")])

        try:
            run_confined(
                cmd, read=[pdf_path], write=[output_dir], timeout=PDF_TOOL_TIMEOUT_SECS, check=True
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"Failed to extract images: {e}") from e

    def _process_extracted_page(
        self,
        current_page: int,
        result_index: int,
        output_dir: Path,
        image_mapping: dict[int, list[_PageImage]],
        page_dimensions: dict[int, tuple[float, float]],
        text_rich_pages: set[int],
        fallback_pages: list[int],
        extraction: Extraction,
    ) -> None:
        img_entries = image_mapping.get(current_page, [])
        if not img_entries:
            _append_fallback_or_skip_text_page(
                current_page, text_rich_pages, fallback_pages, "no images"
            )
            return

        largest = max(img_entries, key=lambda image: image.width * image.height)
        megapixels = largest.width * largest.height / 1_000_000
        if 0 < self.max_image_megapixels < megapixels and not self._decodes_reduced(
            output_dir, largest
        ):
            # Decoding it would take gigabytes; poppler renders it in budget.
            fallback_pages.append(current_page)
            extraction.oversized_pages.add(current_page)
            logger.info(
                f"Page {current_page}: image is {megapixels:.0f} MP, over "
                f"{self.max_image_megapixels:g} MP, will render with pdftoppm"
            )
            return

        image_choice = self._best_readable_image(output_dir, img_entries)
        if image_choice is None:
            _append_fallback_or_skip_text_page(
                current_page, text_rich_pages, fallback_pages, "no readable images"
            )
            return

        valid_img_path, best_image = image_choice
        reason = _small_page_image_reason(page_dimensions.get(current_page), best_image)
        if reason is not None:
            size = f"{best_image.width}x{best_image.height}"
            if current_page in text_rich_pages:
                logger.info(
                    f"Page {current_page}: partial image {size} "
                    f"({reason}) but has vector text, skipping OCR"
                )
            else:
                fallback_pages.append(current_page)
                logger.info(
                    f"Page {current_page}: largest image {size} "
                    f"insufficient ({reason}), will render with pdftoppm"
                )
            return

        dest = output_dir / f"page_{current_page}{valid_img_path.suffix}"
        if not dest.exists():
            valid_img_path.rename(dest)
            extraction.images[result_index] = dest

    def _decodes_reduced(self, output_dir: Path, image: _PageImage) -> bool:
        """Whether ``image``'s file opens to decode at a reduced JPEG scale
        within the render budget, as ``load_image_with_exif_rotation`` opens
        it, so its page takes the normal path."""
        found = self._find_file_for_index(output_dir, image.index)
        if found is None:
            return False
        try:
            opened, _scale = open_jpeg_within(
                found,
                self.max_image_megapixels * 1_000_000,
                self.max_render_megapixels * 1_000_000,
            )
        except (ValueError, SyntaxError, OSError):
            return False
        opened.close()
        logger.info(
            f"Image {image.width}x{image.height} is over "
            f"{self.max_image_megapixels:g} MP; it decodes at a reduced JPEG scale"
        )
        return True

    def _best_readable_image(
        self,
        output_dir: Path,
        img_entries: list[_PageImage],
    ) -> tuple[Path, _PageImage] | None:
        for image in sorted(img_entries, key=lambda e: e.width * e.height, reverse=True):
            found = self._find_file_for_index(output_dir, image.index)
            if found and found.suffix.lower() not in self._UNSUPPORTED_EXTENSIONS:
                return found, image
        return None

    def _render_fallback_pages(
        self,
        pdf_path: Path,
        output_dir: Path,
        pages: list[int],
        extraction: Extraction,
        start_page: int,
        page_dimensions: dict[int, tuple[float, float]],
    ) -> None:
        """Render specific pages via pdftoppm when pdfimages produces unreadable formats.

        Uses pdftoppm to render each page to PNG at the configured DPI.
        Multiple pages are rendered in parallel via threads.
        """
        import os as _os
        from concurrent.futures import ThreadPoolExecutor, as_completed

        preferred_dpi = int(self.dpi or 300)
        unrenderable = _("the page could not be rendered")
        max_render_workers = min(len(pages), len(_os.sched_getaffinity(0)))

        def _render_one(page_num: int) -> tuple[int, Path | None, str]:
            width_pts, height_pts = page_dimensions.get(page_num, (0.0, 0.0))
            try:
                render_dpi = select_render_dpi_for_page(
                    width_pts,
                    height_pts,
                    preferred_dpi,
                    self.max_render_megapixels,
                )
            except ValueError as e:
                logger.error(f"Page {page_num}: {e}")
                return page_num, None, unrenderable
            if render_dpi != preferred_dpi:
                logger.info(
                    f"Page {page_num}: reducing pdftoppm render DPI "
                    f"{preferred_dpi} -> {render_dpi} to stay under "
                    f"{self.max_render_megapixels:.1f} MP"
                )
            prefix = os.path.join(os.path.abspath(output_dir), f"render_{page_num}")
            cmd = [
                "pdftoppm",
                "-f",
                str(page_num),
                "-l",
                str(page_num),
                "-r",
                str(render_dpi),
                "-png",
                "-singlefile",
                os.path.abspath(pdf_path),
                prefix,
            ]
            try:
                run_confined(
                    cmd,
                    read=[pdf_path],
                    write=[output_dir],
                    timeout=PDF_TOOL_TIMEOUT_SECS,
                    check=True,
                )
            except subprocess.TimeoutExpired:
                logger.error(f"pdftoppm fallback timed out for page {page_num}")
                return page_num, None, unrenderable
            except subprocess.CalledProcessError as e:
                logger.error(f"pdftoppm fallback failed for page {page_num}: {e.stderr}")
                return page_num, None, unrenderable

            rendered = Path(f"{prefix}.png")
            if is_regular_file(rendered):
                dest = output_dir / f"page_{page_num}.png"
                rendered.rename(dest)
                logger.info(f"Page {page_num}: rendered via pdftoppm ({dest.name})")
                return page_num, dest, ""
            logger.warning(f"pdftoppm produced no output for page {page_num}")
            return page_num, None, unrenderable

        with ThreadPoolExecutor(max_workers=max_render_workers) as tp:
            for page_num, dest, cause in (
                fut.result() for fut in as_completed({tp.submit(_render_one, p): p for p in pages})
            ):
                if dest is None:
                    extraction.unreadable_pages[page_num] = cause
                else:
                    idx = page_num - start_page
                    if 0 <= idx < len(extraction.images):
                        extraction.images[idx] = dest
                        extraction.rendered_pages.add(page_num)

    def _get_image_mapping(
        self,
        pdf_path: Path,
        page_range: tuple[int, int] | None = None,
    ) -> tuple[dict[int, list[_PageImage]], dict[int, list[_PageImage]]]:
        """Map page numbers to image info using pdfimages -list.

        When page_range is provided, uses -f/-l flags so that image
        indices match the files produced by a corresponding pdfimages -all
        call with the same range.

        Also returns each page's masks, soft masks and stencils. A page drawn
        through one typically uses DjVu-like foreground/background layer
        separation, where the extracted background lacks the text the layer
        paints; such a page is read from a pdftoppm render of the composite.

        Returns:
            Dict mapping page_num -> list of _PageImage, and page_num -> its
            layers; both empty when pdfimages fails.
        """
        cmd = ["pdfimages", "-list"]
        if page_range:
            cmd.extend(["-f", str(page_range[0]), "-l", str(page_range[1])])
        cmd.append(os.path.abspath(pdf_path))
        try:
            result = run_confined(cmd, read=[pdf_path], timeout=PDF_TOOL_TIMEOUT_SECS, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return {}, {}

        mapping: dict[int, list[_PageImage]] = {}
        layers: dict[int, list[_PageImage]] = {}
        lines = result.stdout.splitlines()
        start_parsing = False
        for line in lines:
            if line.startswith("---"):
                start_parsing = True
                continue
            if not start_parsing:
                continue

            _add_pdfimages_mapping_line(line, mapping, layers)
        return mapping, layers

    def _find_file_for_index(self, output_dir: Path, idx: int) -> Path | None:
        for pattern in (f"obj-{idx:03d}.*", f"obj-{idx:04d}.*"):
            for path in output_dir.glob(pattern):
                if path.suffix.lower() not in self._SIDECAR_EXTENSIONS and is_regular_file(path):
                    return path
        return None
