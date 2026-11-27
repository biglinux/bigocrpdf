"""PDF image position and pdfimages metadata analysis."""

import math
import os
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path

import pikepdf
from PIL import Image

from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import run_confined

# Filters PIL decodes from a header that states the size, or that decode to
# the declared size.
_SIZED_FILTERS = frozenset({"/DCTDecode", "/JPXDecode", "/CCITTFaxDecode", "/JBIG2Decode"})
# Filters whose output is at most 64 times their input, RunLength's ratio.
_BOUNDED_FILTERS = frozenset({"/ASCIIHexDecode", "/ASCII85Decode", "/RunLengthDecode"})
_ASCII_FILTERS = frozenset({"/ASCIIHexDecode", "/ASCII85Decode"})
_COLOR_COMPONENTS = {
    "/DeviceGray": 1,
    "/CalGray": 1,
    "/Indexed": 1,
    "/Separation": 1,
    "/DeviceRGB": 3,
    "/CalRGB": 3,
    "/Lab": 3,
    "/DeviceCMYK": 4,
}
_INFLATE_CHUNK = 1 << 20
# Real ICC profiles, palettes and JBIG2 symbol dictionaries stay far below this.
_MAX_SIDE_STREAM_BYTES = 16 << 20


def open_pdf_image(xobject: pikepdf.Stream, max_pixels: float) -> Image.Image | None:
    """The image XObject as PIL, or None when it decodes past ``max_pixels``.

    pikepdf inflates a stream whole before PIL sees it, and a few megabytes of
    Flate can inflate to gigabytes whatever /Width and /Height say, so the
    image, its masks and the streams its color space and JBIG2 globals hold
    are inflated first with a bound. A JPEG or JPEG 2000 stream carries its
    own size, which PIL reads from the header before decoding. Raises what
    pikepdf raises for an image it cannot read.
    """
    for stream in (xobject, xobject.get("/SMask"), xobject.get("/Mask")):
        if isinstance(stream, pikepdf.Stream) and not _decodes_within(stream, max_pixels):
            return None
    for stream in _side_streams(xobject):
        if not _filters_decode_within(stream, _MAX_SIDE_STREAM_BYTES):
            return None
    image = pikepdf.PdfImage(xobject).as_pil_image()
    if image.width * image.height > max_pixels:
        image.close()
        return None
    return image


def _decodes_within(stream: pikepdf.Stream, max_pixels: float) -> bool:
    """Whether the stream declares at most ``max_pixels`` and decodes to no
    more than its declared samples, or 64 times them through RunLength."""
    width = int(stream.get("/Width", 0))
    height = int(stream.get("/Height", 0))
    if width * height > max_pixels:
        return False
    if stream.get("/ImageMask", False):
        components, bits = 1, 1
    else:
        components = _color_components(stream.get("/ColorSpace"))
        bits = int(stream.get("/BitsPerComponent", 8))
    # A PNG predictor adds one byte to each row.
    return _filters_decode_within(stream, height * (math.ceil(width * components * bits / 8) + 1))


def _side_streams(xobject: pikepdf.Stream) -> list[pikepdf.Stream]:
    """The streams pikepdf reads whole beside the samples: ICC profiles and
    palettes in the color space, and JBIG2 globals."""
    streams = _color_space_streams(xobject.get("/ColorSpace"), 0)
    parms = xobject.get("/DecodeParms")
    for entry in parms if isinstance(parms, pikepdf.Array) else [parms]:
        if isinstance(entry, pikepdf.Dictionary):
            jbig2_globals = entry.get("/JBIG2Globals")
            if isinstance(jbig2_globals, pikepdf.Stream):
                streams.append(jbig2_globals)
    return streams


def _color_space_streams(color_space, depth: int) -> list[pikepdf.Stream]:
    if isinstance(color_space, pikepdf.Stream):
        return [color_space]
    # [/Indexed [/ICCBased profile] hival lookup] nests two arrays; the depth
    # also stops an array that contains itself.
    if isinstance(color_space, pikepdf.Array) and depth < 2:
        return [stream for item in color_space for stream in _color_space_streams(item, depth + 1)]
    return []


def _filters_decode_within(stream: pikepdf.Stream, limit: int) -> bool:
    """Whether the stream's filters decode it to at most ``limit`` bytes, or
    64 times that through RunLength."""
    filters = stream.get("/Filter")
    if filters is None:
        names = []
    elif isinstance(filters, pikepdf.Array):
        names = [str(name) for name in filters]
    else:
        names = [str(filters)]
    # ReportLab writes its JPEGs as ASCII85 text, which decodes to fewer bytes.
    if not names or (names[-1] in _SIZED_FILTERS and set(names[:-1]) <= _ASCII_FILTERS):
        return True
    if names == ["/FlateDecode"]:
        return _inflates_within(stream.read_raw_bytes(), limit)
    if set(names) <= _BOUNDED_FILTERS:
        return len(stream.read_raw_bytes()) <= limit
    # LZW, or Flate after another filter: no bound short of decoding it whole.
    return False


def _color_components(color_space) -> int:
    if isinstance(color_space, pikepdf.Array) and len(color_space) > 0:
        family = str(color_space[0])
        if family == "/ICCBased":
            return int(color_space[1].get("/N", 4))
        if family == "/DeviceN":
            return len(color_space[1])
        return _COLOR_COMPONENTS.get(family, 4)
    # An image mask's colour space is absent, and DeviceGray is what it means.
    if color_space is None:
        return 1
    return _COLOR_COMPONENTS.get(str(color_space), 4)


def _inflates_within(raw: bytes, limit: int) -> bool:
    inflater = zlib.decompressobj()
    size = 0
    try:
        while raw:
            size += len(inflater.decompress(raw, _INFLATE_CHUNK))
            if size > limit:
                return False
            raw = inflater.unconsumed_tail
    except zlib.error:
        # qpdf stops at the same corrupt byte, after no more than this.
        pass
    return True


@dataclass
class ImagePosition:
    """Position and metadata of an image within a PDF page."""

    name: str  # Resource name (e.g. /Im1)
    page_num: int  # 1-based page number
    x: float  # X coordinate (PDF points)
    y: float  # Y coordinate (PDF points)
    width: float  # Display width (PDF points)
    height: float  # Display height (PDF points)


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
                a, b, c, d, e, f = ctm
                width = (a * a + b * b) ** 0.5
                height = (c * c + d * d) ** 0.5
                x = e
                y = f - height if d < 0 else f
                positions.append(
                    ImagePosition(
                        name=img_name,
                        page_num=page_num,
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                    )
                )
                logger.debug(
                    f"Found image {img_name} on page {page_num}: "
                    f"pos=({x:.1f}, {y:.1f}), size={width:.1f}x{height:.1f}"
                )

    return positions


def extract_image_positions(pdf_path: Path) -> dict[int, list[ImagePosition]]:
    """Extract positions and metadata of all images in a PDF."""
    positions: dict[int, list[ImagePosition]] = {}

    with pikepdf.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            xobjects = _get_page_xobjects(page)
            if not xobjects:
                continue

            try:
                commands = pikepdf.parse_content_stream(page)
            except pikepdf.PdfError as e:
                logger.debug(f"Failed to parse content stream for page {page_num}: {e}")
                continue

            page_positions = _parse_page_images(commands, xobjects, page_num)
            if page_positions:
                positions[page_num] = page_positions

    return positions


@dataclass
class PdfImageInfo:
    """Metadata for a single image entry from ``pdfimages -list``."""

    idx: int
    img_type: str
    width: int
    height: int
    comp_size: int  # compressed size in bytes (from pdfimages -list "size" column)
    object_id: int = 0  # PDF object number (from pdfimages -list "object" column)


def _parse_size_field(s: str) -> int:
    """Parse a size field like '249K', '5411B', '1.2M' into bytes."""
    s = s.strip()
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    if s.endswith("M"):
        return int(float(s[:-1]) * 1024 * 1024)
    if s.endswith("G"):
        return int(float(s[:-1]) * 1024 * 1024 * 1024)
    if s.endswith("B"):
        return int(float(s[:-1]))
    try:
        return int(float(s))
    except ValueError:
        return 0


def parse_pdfimages_list(
    pdf_path: Path,
) -> tuple[dict[int, list[PdfImageInfo]], set[int]]:
    """Parse ``pdfimages -list`` and return per-page image info.

    Returns:
        A tuple of (mapping, masked_pages) where *mapping* is
        ``{page_num: [PdfImageInfo, …]}`` (masks/smasks excluded)
        and *masked_pages* is the set of pages that have JBIG2 mask
        entries (DjVu-like FG/BG layers).
    """
    try:
        result = run_confined(
            ["pdfimages", "-list", os.path.abspath(pdf_path)], read=[pdf_path], timeout=60
        )
        if result.returncode != 0:
            return {}, set()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"pdfimages -list failed: {exc}")
        return {}, set()

    mapping: dict[int, list[PdfImageInfo]] = {}
    masked_pages: set[int] = set()
    for line in result.stdout.splitlines()[2:]:  # skip header lines
        parts = line.split()
        if len(parts) < 14:
            continue
        try:
            page_num = int(parts[0])
            img_idx = int(parts[1])
            img_type = parts[2]
            width = int(parts[3])
            height = int(parts[4])
            # Standard column layout (0-indexed):
            # page num type width height color comp bpc enc interp object ID x-ppi y-ppi size ratio
            # "object" (PDF object number) is at 10, "size" at 14.
            object_id = int(parts[10])
            comp_size = _parse_size_field(parts[14])
        except (ValueError, IndexError):
            continue
        if img_type in ("mask", "smask"):
            masked_pages.add(page_num)
            continue
        info = PdfImageInfo(
            idx=img_idx,
            img_type=img_type,
            width=width,
            height=height,
            comp_size=comp_size,
            object_id=object_id,
        )
        mapping.setdefault(page_num, []).append(info)
    return mapping, masked_pages


def match_positions_to_images(
    positions: list[ImagePosition],
    infos: list[PdfImageInfo],
    obj_by_name: dict[str, int],
    dims_by_name: dict[str, tuple[int, int]],
) -> list[tuple[ImagePosition, "PdfImageInfo | None"]]:
    """Pair each image position with the extracted image it actually belongs to.

    Each ``ImagePosition`` is the *display* rectangle of one image on the page;
    each ``PdfImageInfo`` describes one *extracted* image file.  They must be
    paired by identity, not by sort order: pairing the largest extracted image
    with whichever position comes first in the content stream crams a full-page
    scan's OCR text into, e.g., a 75 pt logo box, scrambling the text layer.

    Matching uses PDF object identity first, allowing one extracted image to be
    reused when the same XObject is drawn more than once. Dimension fallback is
    greedy and uses each remaining ``PdfImageInfo`` at most once.
    A position with no match yields ``None`` so the caller can fall back.
    """
    remaining = list(infos)
    result: list[tuple[ImagePosition, PdfImageInfo | None]] = []

    def _take(pred) -> "PdfImageInfo | None":
        for i, info in enumerate(remaining):
            if pred(info):
                return remaining.pop(i)
        return None

    for pos in positions:
        obj = obj_by_name.get(pos.name)
        match = None
        if obj:
            match = next((info for info in infos if info.object_id == obj), None)
            if match is not None:
                remaining = [info for info in remaining if info is not match]
        if match is None:
            dims = dims_by_name.get(pos.name)
            if dims:
                match = _take(lambda info, d=dims: (info.width, info.height) == d)
        result.append((pos, match))
    return result
