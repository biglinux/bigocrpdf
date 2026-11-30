"""PDF image position and pdfimages metadata analysis."""

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pikepdf

from bigocrpdf.constants import PDF_TOOL_TIMEOUT_SECS
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import run_confined

# (mirrored, degrees): mirror left-right, then turn clockwise.
ImageTurn = tuple[bool, int]


@dataclass
class ImagePosition:
    """Position and metadata of an image within a PDF page."""

    name: str  # Resource name (e.g. /Im1)
    page_num: int  # 1-based page number
    x: float  # X coordinate (PDF points)
    y: float  # Y coordinate (PDF points)
    width: float  # Display width (PDF points)
    height: float  # Display height (PDF points)
    # How the drawing shows the stored pixels (_image_turn_from_ctm).
    turn: ImageTurn = (False, 0)

    @property
    def drawn(self) -> pikepdf.Rectangle:
        """Where the page draws the image, in its user space."""
        return pikepdf.Rectangle(self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass(frozen=True)
class PdfResourceMetrics:
    """Page dimensions needed to enforce OCR resource limits."""

    page_dimensions: tuple[tuple[float, float], ...]

    @property
    def total_pages(self) -> int:
        return len(self.page_dimensions)


def inspect_pdf_resource_metrics(
    pdf_path: Path | str,
    *,
    max_pages: int = 0,
) -> PdfResourceMetrics:
    """Read each page's size in points, refusing invalid page boxes."""
    page_dimensions: list[tuple[float, float]] = []

    with pikepdf.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        if max_pages > 0 and total_pages > max_pages:
            raise ValueError(f"PDF has {total_pages} pages; configured limit is {max_pages}")

        for page_num, page in enumerate(pdf.pages, 1):
            mediabox = page.mediabox
            try:
                user_unit = float(page.get("/UserUnit", 1))
                width_pts = abs(float(mediabox[2]) - float(mediabox[0])) * user_unit
                height_pts = abs(float(mediabox[3]) - float(mediabox[1])) * user_unit
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Page {page_num} has invalid dimensions") from exc
            if (
                not math.isfinite(user_unit)
                or user_unit <= 0
                or not math.isfinite(width_pts)
                or not math.isfinite(height_pts)
                or width_pts <= 0
                or height_pts <= 0
            ):
                raise ValueError(f"Page {page_num} has invalid dimensions")
            page_dimensions.append((width_pts, height_pts))

    return PdfResourceMetrics(tuple(page_dimensions))


def _multiply_ctm(current: list[float], m: list[float]) -> list[float]:
    """Multiply two 3x3 affine matrices (stored as 6 elements)."""
    a1, b1, c1, d1, e1, f1 = current
    a2, b2, c2, d2, e2, f2 = m
    return [
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    ]


def _image_bounds_from_ctm(ctm: list[float]) -> tuple[float, float, float, float]:
    """(x, y, width, height) of the box holding the unit square ``ctm`` draws
    an image into, whatever it turns or mirrors."""
    a, b, c, d, e, f = ctm
    xs = [e, a + e, c + e, a + c + e]
    ys = [f, b + f, d + f, b + d + f]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _image_turn_from_ctm(ctm: list[float]) -> ImageTurn:
    """The unit square puts the first stored row at its top, so a negative
    scale or a quarter-turn in the matrix shows the pixels turned or mirrored
    while pdfimages extracts them as stored."""
    a, b, c, d = ctm[:4]
    mirrored = a * d - b * c < 0
    # Where the image's top-to-bottom axis points on the page, y growing down.
    down_x, down_y = -c, d
    if abs(down_y) >= abs(down_x):
        return mirrored, 0 if down_y >= 0 else 180
    return mirrored, 90 if down_x < 0 else 270


def _get_page_xobjects(page) -> dict[str, dict]:
    """Return {name: {width, height, obj}} for image XObjects on a page.

    ``obj`` is the PDF object number, used to correlate each image with its
    ``pdfimages -list`` entry (whose "object" column carries the same number).
    """
    xobjects = {}
    if "/Resources" not in page or "/XObject" not in page.Resources:
        return xobjects
    entries = page.Resources.XObject
    if not isinstance(entries, pikepdf.Dictionary):
        return xobjects
    for name, xobj in entries.items():
        if not isinstance(xobj, pikepdf.Stream) or xobj.get("/Subtype") != "/Image":
            continue
        try:
            width = int(xobj.get("/Width", 0))
            height = int(xobj.get("/Height", 0))
        except TypeError:
            # A size that is no number: no image any reader can place.
            continue
        xobjects[str(name)] = {"width": width, "height": height, "obj": int(xobj.objgen[0])}
    return xobjects


def _parse_page_images(commands, xobjects, page_num) -> list[ImagePosition]:
    """Parse content stream commands and return ImagePosition list."""
    identity = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    ctm_stack: list[list[float]] = []
    ctm = list(identity)
    positions: list[ImagePosition] = []

    for operands, operator in commands:
        op = str(operator)
        if op == "q":
            ctm_stack.append(list(ctm))
        elif op == "Q":
            if ctm_stack:
                ctm = ctm_stack.pop()
        elif op == "cm" and len(operands) == 6:
            try:
                m = [float(x) for x in operands]
                ctm = _multiply_ctm(m, ctm)
            except (ValueError, TypeError):
                pass
        elif op == "Do" and len(operands) == 1:
            img_name = str(operands[0])
            if img_name in xobjects:
                x, y, width, height = _image_bounds_from_ctm(ctm)
                positions.append(
                    ImagePosition(
                        name=img_name,
                        page_num=page_num,
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                        turn=_image_turn_from_ctm(ctm),
                    )
                )
                logger.debug(
                    f"Found image {img_name} on page {page_num}: "
                    f"pos=({x:.1f}, {y:.1f}), size={width:.1f}x{height:.1f}"
                )

    return positions


def page_image_positions(page: pikepdf.Page, page_num: int) -> list[ImagePosition]:
    """Where page ``page_num`` (1-based) draws each of its image XObjects;
    none when its content cannot be parsed."""
    xobjects = _get_page_xobjects(page)
    if not xobjects:
        return []
    try:
        commands = pikepdf.parse_content_stream(page)
    except pikepdf.PdfError as e:
        logger.debug(f"Failed to parse content stream for page {page_num}: {e}")
        return []
    return _parse_page_images(commands, xobjects, page_num)


def extract_image_positions(pdf_path: Path) -> dict[int, list[ImagePosition]]:
    """Extract positions and metadata of all images in a PDF."""
    with pikepdf.open(pdf_path) as pdf:
        return {
            page_num: page_positions
            for page_num, page in enumerate(pdf.pages, 1)
            if (page_positions := page_image_positions(page, page_num))
        }


# An image drawn across at least this much of the page is the page's scan, not
# an illustration sitting on it.
FULL_PAGE_COVERAGE = 0.9

# pdfimages -list types that draw through another image: an explicit mask, a
# soft mask or a stencil (/ImageMask) painting the fill color. An 8-bit soft
# mask counts too: a mixed-raster scan can hold its text in one.
_LAYER_IMAGE_TYPES = frozenset({"mask", "smask", "stencil"})


class ListedImage(NamedTuple):
    """One entry of ``pdfimages -list``, with where it lands on the page."""

    page: int
    index: int
    kind: str  # image, mask, smask or stencil
    width: int
    height: int
    color: str
    encoding: str
    x_ppi: float
    y_ppi: float
    object_number: int | None  # None for an inline image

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

    def covers_page(self, page_dim: tuple[float, float] | None) -> bool:
        """Whether it is drawn across the page; an unknown placement or page
        size counts as across."""
        if page_dim is None:
            return True
        coverage = self.page_coverage(page_dim)
        if coverage is None:
            return True
        # Drawn turned a quarter, its width spans the page's height.
        turned = self.page_coverage((page_dim[1], page_dim[0]))
        return max(min(coverage), min(turned or coverage)) >= FULL_PAGE_COVERAGE


def parse_pdfimages_line(line: str) -> ListedImage | None:
    """One ``pdfimages -list`` entry, or None for a line that is not one."""
    # Trailing fields are counted from the end because the "object" column
    # holds two tokens for regular images but one for inline ones.
    parts = line.split()
    if len(parts) < 14:
        return None
    try:
        return ListedImage(
            page=int(parts[0]),
            index=int(parts[1]),
            kind=parts[2],
            width=int(parts[3]),
            height=int(parts[4]),
            color=parts[5],
            encoding=parts[8].lower(),
            x_ppi=float(parts[-4]),
            y_ppi=float(parts[-3]),
            object_number=int(parts[10]) if parts[10].isdigit() else None,
        )
    except ValueError:
        return None


def list_pdf_images(pdf_path: Path, page_range: tuple[int, int] | None = None) -> list[ListedImage]:
    """The entries ``pdfimages -list`` gives for the PDF, of the pages in
    ``page_range`` when one is given; none when pdfimages fails."""
    cmd = ["pdfimages", "-list"]
    if page_range:
        cmd.extend(["-f", str(page_range[0]), "-l", str(page_range[1])])
    cmd.append(os.path.abspath(pdf_path))
    try:
        result = run_confined(cmd, read=[pdf_path], timeout=PDF_TOOL_TIMEOUT_SECS, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"pdfimages -list failed: {exc}")
        return []
    entries = result.stdout.splitlines()[2:]  # a header line and a rule
    return [image for line in entries if (image := parse_pdfimages_line(line)) is not None]


def page_size_points(page: pikepdf.Page) -> tuple[float, float]:
    """The page's MediaBox width and height in points, /UserUnit applied."""
    user_unit = float(page.get("/UserUnit", 1))
    if not math.isfinite(user_unit) or user_unit <= 0:
        raise ValueError("PDF page has an invalid UserUnit")
    return (
        abs(float(page.mediabox[2]) - float(page.mediabox[0])) * user_unit,
        abs(float(page.mediabox[3]) - float(page.mediabox[1])) * user_unit,
    )


def layered_pages(
    images: list[ListedImage], page_sizes: dict[int, tuple[float, float]]
) -> set[int]:
    """Pages a mask, soft mask or stencil is drawn across.

    Such a page is typically a mixed-raster scan whose background image lacks
    the text the layer paints, so it is read from a render of the composite.
    A small layer, such as a stamp or a logo's transparency, leaves the
    page's images readable as stored.
    """
    return {
        image.page
        for image in images
        if image.kind in _LAYER_IMAGE_TYPES and image.covers_page(page_sizes.get(image.page))
    }


def parse_pdfimages_list(
    pdf_path: Path,
) -> tuple[dict[int, list[ListedImage]], set[int]]:
    """Per-page images of ``pdfimages -list``, and the pages only a render shows.

    Returns:
        A tuple of (mapping, render_only_pages) where *mapping* is
        ``{page_num: [ListedImage, …]}`` of the images and stencils a page
        draws (a 1-bit scan can be a stencil inside a form), without masks and
        soft masks, and *render_only_pages* the pages whose images only a
        render shows: those a layer is drawn across (``layered_pages``) or
        with a Separation or DeviceN image, which the image decoder does not
        read.
    """
    images = list_pdf_images(pdf_path)
    with pikepdf.open(pdf_path) as pdf:
        page_sizes = {
            page_num: page_size_points(page) for page_num, page in enumerate(pdf.pages, 1)
        }
    mapping: dict[int, list[ListedImage]] = {}
    for image in images:
        if image.kind in ("image", "stencil"):
            mapping.setdefault(image.page, []).append(image)
    spot_color_pages = {image.page for image in images if image.color in ("sep", "devn")}
    return mapping, layered_pages(images, page_sizes) | spot_color_pages
