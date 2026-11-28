"""Post-processing optimizer for bilevel (1-bit) PDF images.

After the pipeline assembles the output PDF (via ReportLab + merge),
this module re-encodes suitable images with JBIG2 or CCITT Group 4
for dramatically smaller file sizes on scanned document pages.

Typical savings: 50-75% on text-heavy scanned pages vs JPEG/PNG.
"""

import logging
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
import pikepdf
from pikepdf import Dictionary, Name, Stream
from PIL import Image

from bigocrpdf.services.ocr.bilevel_analysis import (
    binarize,
)
from bigocrpdf.services.ocr.jbig2_encoder import (
    encode_ccitt_g4,
    encode_jbig2,
    jbig2enc_available,
)
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.utils.decoding_child import as_page_mode
from bigocrpdf.utils.pdf_utils import open_pdf

logger = logging.getLogger(__name__)

# A redrawn fax page is gray: a pixel this far from gray is a colored mark,
# and a few hundred of them on an A4 page are a stamp or a signature.
_INK_CHROMA = 48
_MAX_COLOR_SHARE = 0.00005
# Tones between these are neither ink nor paper; past the edges of strokes,
# an area of them as large as a small logo is a photo or a gray mark.
_BLACK = 64
_WHITE = 192
_MAX_GRAY_SHARE = 0.0005


def optimize_bilevel_images(
    pdf_path: Path,
    bilevel_pages: set[int],
    max_pixels: float,
    force_bilevel: bool = False,
    cancel_event: threading.Event | None = None,
) -> int:
    """Re-encode suitable page images as JBIG2 or CCITT G4.

    Opens the PDF, inspects each page's images, and replaces
    JPEG/PNG streams with JBIG2 (preferred) or CCITT G4 (fallback)
    when the image is suitable for bilevel compression.

    Args:
        pdf_path: Path to PDF to optimize (modified in-place).
        bilevel_pages: Pages, numbered from 1, whose images to re-encode.
        max_pixels: Largest image decoded; larger ones are kept as they are.
        force_bilevel: Re-encode the images of every page.
        cancel_event: Set to stop the work, the image being decoded too,
            with InterruptedError; the file is left as it was.

    Returns:
        Number of pages with an image optimized.
    """
    if not pdf_path.exists():
        return 0

    has_jbig2 = jbig2enc_available()
    if not has_jbig2:
        logger.info(
            "jbig2enc not found — using CCITT G4 fallback (install jbig2enc for better compression)"
        )

    optimized_pages: set[int] = set()

    try:
        with (
            open_pdf(pdf_path, allow_overwriting_input=True) as pdf,
            PdfImageDecoder(cancel_event) as decoder,
        ):
            for page_idx, page in enumerate(pdf.pages):
                page_num = page_idx + 1

                xobjects = _get_page_xobjects(page)
                if not xobjects:
                    continue

                for key in list(xobjects.keys()):
                    result = _try_optimize_image(
                        pdf,
                        decoder,
                        xobjects,
                        key,
                        page_num,
                        bilevel_pages,
                        max_pixels,
                        force_bilevel,
                        has_jbig2,
                    )
                    if result:
                        optimized_pages.add(page_num)

            if optimized_pages:
                pdf.save(
                    str(pdf_path),
                    compress_streams=True,
                    object_stream_mode=pikepdf.ObjectStreamMode.generate,
                )
                logger.info(f"Optimized bilevel images on {len(optimized_pages)} pages")

    except InterruptedError:
        raise
    except (pikepdf.PikepdfError, OSError):
        logger.exception("Bilevel optimization failed")
        return 0

    return len(optimized_pages)


def _get_page_xobjects(page: pikepdf.Page) -> pikepdf.Dictionary | None:
    """Extract XObject dictionary from a page, or None.

    Returns the actual pikepdf Dictionary reference so mutations
    apply to the PDF in memory.
    """
    try:
        resources = page.get("/Resources")
        if resources is None:
            return None
        xobjects = resources.get("/XObject")
        return xobjects if isinstance(xobjects, pikepdf.Dictionary) and xobjects else None
    except (pikepdf.PdfError, AttributeError, TypeError):
        return None


def _try_optimize_image(
    pdf: pikepdf.Pdf,
    decoder: PdfImageDecoder,
    xobjects: pikepdf.Dictionary,
    key: str,
    page_num: int,
    bilevel_pages: set[int],
    max_pixels: float,
    force_bilevel: bool,
    has_jbig2: bool,
) -> bool:
    """Try to optimize a single image XObject to bilevel encoding.

    Returns True if image was successfully optimized.
    """
    try:
        obj = _candidate_image_stream(xobjects, key)
        if obj is None:
            return False
        if not _should_optimize_image(obj, page_num, bilevel_pages, force_bilevel):
            return False

        binary = _extract_binary_image(decoder, obj, max_pixels, force_bilevel)
        return _embed_best_bilevel_encoding(pdf, xobjects, key, page_num, binary, has_jbig2)

    except InterruptedError:
        raise
    # TypeError is a size that is no number.
    except (
        pikepdf.PikepdfError,
        OSError,
        TypeError,
        ValueError,
        subprocess.SubprocessError,
    ):
        logger.debug(f"Could not optimize image {key} on page {page_num}", exc_info=True)

    return False


def _candidate_image_stream(
    xobjects: pikepdf.Dictionary,
    key: str,
) -> pikepdf.Stream | None:
    """Return an image XObject stream eligible for inspection."""
    obj = xobjects[key]
    if not isinstance(obj, pikepdf.Stream):
        return None
    if obj.get("/Subtype") != Name.Image:
        return None
    if obj.get("/Filter") in (Name.JBIG2Decode, Name.CCITTFaxDecode):
        return None
    # The replacement is an opaque gray image: it carries no mask, no /Decode
    # and no stencil mask's meaning.
    if any(name in obj for name in ("/SMask", "/Mask", "/Decode", "/ImageMask")):
        return None
    return obj


def _should_optimize_image(
    obj: pikepdf.Stream,
    page_num: int,
    bilevel_pages: set[int],
    force_bilevel: bool,
) -> bool:
    """Return whether an image should be converted to bilevel output."""
    from bigocrpdf.constants import MIN_IMAGE_DIMENSION_PX

    width = int(obj.get("/Width", 0))
    height = int(obj.get("/Height", 0))
    if width < MIN_IMAGE_DIMENSION_PX or height < MIN_IMAGE_DIMENSION_PX:
        return False

    return force_bilevel or page_num in bilevel_pages


def _extract_binary_image(
    decoder: PdfImageDecoder, obj: pikepdf.Stream, max_pixels: float, force_bilevel: bool
) -> np.ndarray | None:
    """Extract and binarize a PDF image stream; None for an image that is not
    near-bilevel, unless ``force_bilevel``."""
    pil_img = decoder.open(obj, max_pixels)
    if pil_img is None:
        return None
    with pil_img, as_page_mode(pil_img) as page, page.convert("L") as gray:
        pixels = np.array(gray)
        if not force_bilevel and not _near_bilevel(page, pixels):
            logger.info("Keeping an image with color or gray areas as it is")
            return None
        return binarize(pixels)


def _near_bilevel(page: Image.Image, gray: np.ndarray) -> bool:
    """Whether a page image is black ink on white, as a fax page drawn again
    is: no colored mark, and gray only on the edges of strokes."""
    if page.mode == "RGB":
        rgb = np.asarray(page)
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        if np.count_nonzero(chroma > _INK_CHROMA) > gray.size * _MAX_COLOR_SHARE:
            return False
    mid_tones = ((gray > _BLACK) & (gray < _WHITE)).astype(np.uint8)
    # Antialiased edges are a pixel or two wide; a gray area outlasts the erosion.
    areas = cv2.erode(mid_tones, np.ones((5, 5), np.uint8))
    return bool(np.count_nonzero(areas) <= gray.size * _MAX_GRAY_SHARE)


def _embed_best_bilevel_encoding(
    pdf: pikepdf.Pdf,
    xobjects: pikepdf.Dictionary,
    key: str,
    page_num: int,
    binary: np.ndarray | None,
    has_jbig2: bool,
) -> bool:
    """Embed a binary image using JBIG2 when available, otherwise CCITT G4."""
    if binary is None:
        return False
    h, w = binary.shape

    if has_jbig2:
        jbig2_data = encode_jbig2(binary)
        if jbig2_data is not None:
            _embed_jbig2(pdf, xobjects, key, jbig2_data, w, h)
            logger.debug(f"Page {page_num} image {key}: JBIG2 {len(jbig2_data)} bytes")
            return True

    ccitt_result = encode_ccitt_g4(binary)
    if ccitt_result is None:
        return False
    ccitt_data, cw, ch = ccitt_result
    _embed_ccitt(pdf, xobjects, key, ccitt_data, cw, ch)
    logger.debug(f"Page {page_num} image {key}: CCITT G4 {len(ccitt_data)} bytes")
    return True


def _embed_jbig2(
    pdf: pikepdf.Pdf,
    xobjects: pikepdf.Dictionary,
    key: str,
    jbig2_data: bytes,
    width: int,
    height: int,
) -> None:
    """Replace an image XObject with JBIG2-encoded data."""
    new_img = Stream(pdf, jbig2_data)
    new_img["/Type"] = Name.XObject
    new_img["/Subtype"] = Name.Image
    new_img["/Width"] = width
    new_img["/Height"] = height
    new_img["/BitsPerComponent"] = 1
    new_img["/ColorSpace"] = Name.DeviceGray
    new_img["/Filter"] = Name.JBIG2Decode
    xobjects[key] = new_img


def _embed_ccitt(
    pdf: pikepdf.Pdf,
    xobjects: pikepdf.Dictionary,
    key: str,
    ccitt_data: bytes,
    width: int,
    height: int,
) -> None:
    """Replace an image XObject with CCITT Group 4 encoded data."""
    new_img = Stream(pdf, ccitt_data)
    new_img["/Type"] = Name.XObject
    new_img["/Subtype"] = Name.Image
    new_img["/Width"] = width
    new_img["/Height"] = height
    new_img["/BitsPerComponent"] = 1
    new_img["/ColorSpace"] = Name.DeviceGray
    new_img["/Filter"] = Name.CCITTFaxDecode
    new_img["/DecodeParms"] = Dictionary(
        {
            "/K": -1,
            "/Columns": width,
            "/Rows": height,
            # Pillow's Group 4 TIFF encoder stores the foreground as 1.
            # Tell PDF readers about that polarity or the page is rendered
            # with black and white inverted.
            "/BlackIs1": True,
        }
    )

    xobjects[key] = new_img
