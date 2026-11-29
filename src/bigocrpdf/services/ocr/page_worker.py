"""
Page-level worker functions for parallel PDF processing.

These functions run in the processes of a forkserver ProcessPoolExecutor,
which preprocess the page images. OCR runs in the job's one persistent
worker, so the models are loaded once.
"""

import logging
import os
import select
import signal
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from bigocrpdf.services.ocr.config import OCRConfig
from bigocrpdf.services.ocr.pdf_extractor import load_image_with_exif_rotation
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.services.ocr.pdf_page_geometry import render_page_for_ocr
from bigocrpdf.services.ocr.ppocr_native import OCR_IMAGE_SUFFIX, Detector
from bigocrpdf.services.ocr.preprocess_enhance import apply_independent_effects
from bigocrpdf.services.ocr.preprocess_orientation import correct_orientation, detect_orientation
from bigocrpdf.services.ocr.preprocessor import ImagePreprocessor
from bigocrpdf.utils.decoding_child import as_page_mode
from bigocrpdf.utils.logger import DEFAULT_LOG_FORMAT
from bigocrpdf.utils.pdf_utils import open_image_header

logger = logging.getLogger(__name__)

# One per pool process: it starts on the first page that needs it, and its
# worker exits with the process when its input closes.
_detector = Detector()
# Likewise for the decoding process of the JPEG and JPEG 2000 streams.
_decoder = PdfImageDecoder()
# The streams ``pdfimages -all`` writes as the PDF stores them, by the name it
# gives them; it writes every other image in an encoding of its own.
_STORED_FILTERS = {".jpg": "/DCTDecode", ".jp2": "/JPXDecode"}

_IJG_LUMA_BASE = [
    16,
    11,
    10,
    16,
    24,
    40,
    51,
    61,
    12,
    12,
    14,
    19,
    26,
    58,
    60,
    55,
    14,
    13,
    16,
    24,
    40,
    57,
    69,
    56,
    14,
    17,
    22,
    29,
    51,
    87,
    80,
    62,
    18,
    22,
    37,
    56,
    68,
    109,
    103,
    77,
    24,
    35,
    55,
    64,
    81,
    104,
    113,
    92,
    49,
    64,
    78,
    87,
    103,
    121,
    120,
    101,
    72,
    92,
    95,
    98,
    112,
    100,
    103,
    99,
]


def _write_cv_image(
    output_path: str,
    image: np.ndarray,
    parameters: list[int] | None = None,
) -> None:
    """Write an image and raise when OpenCV reports an encoder failure."""
    written = (
        cv2.imwrite(output_path, image, parameters)
        if parameters is not None
        else cv2.imwrite(output_path, image)
    )
    if not written:
        raise OSError(f"OpenCV could not write image: {output_path}")


def _exit_with(pid: int) -> None:
    try:
        pidfd = os.pidfd_open(pid)
    except ProcessLookupError:
        os._exit(1)
    select.select([pidfd], [], [])
    os._exit(1)


def worker_init(log_level: int, parent_pid: int) -> None:
    """Initializer for ProcessPoolExecutor worker processes.

    Called once per worker process at startup. Performs:
    - Exit when the process that started the pool dies; a forkserver worker
      is not its child and otherwise blocks on its call queue forever
    - Ignore SIGINT so only the main process handles Ctrl+C
    - Set low CPU priority (nice 19) to avoid impacting the desktop
    - Configure logging at the parent's level; a forkserver child starts
      without the parent's handlers
    """
    threading.Thread(target=_exit_with, args=(parent_pid,), daemon=True).start()

    # Let the main process handle keyboard interrupts
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Lower CPU priority so OCR processing doesn't starve the UI
    try:
        os.nice(19)
    except OSError:
        pass  # nice() may fail in some containerised environments

    logging.basicConfig(level=log_level, format=DEFAULT_LOG_FORMAT)


def detect_image_quality(img_path: str) -> int:
    """Detect JPEG quality from quantization tables using IJG algorithm.

    Uses the Independent JPEG Group (IJG) quality formula to reverse-map
    quantization tables back to the original quality setting (1-100).
    This gives precise results for standard JPEG encoders.

    Args:
        img_path: Path to the image file

    Returns:
        Detected quality (1-100) or 0 if not detectable
    """
    try:
        with open_image_header(img_path) as img:
            if quality := _detect_jpeg_quality_from_tables(img):
                return quality
            return _lossless_or_default_quality(img.format)

    except (OSError, ValueError):
        logger.debug("Could not detect image quality", exc_info=True)
    return 0  # Not detectable


def _detect_jpeg_quality_from_tables(img: Image.Image) -> int:
    qtables = getattr(img, "quantization", None)
    if not qtables:
        return 0

    first_table = next(iter(qtables.values())) if isinstance(qtables, dict) else qtables[0]
    scaling_factors = [
        (actual * 100.0) / base
        for actual, base in zip(first_table, _IJG_LUMA_BASE, strict=False)
        if base > 0 and actual > 0
    ]
    if not scaling_factors:
        return 0

    avg_scaling = _median(scaling_factors)
    if avg_scaling < 100:
        quality = round((200 - avg_scaling) / 2)
    else:
        quality = round(5000.0 / avg_scaling)
    return max(1, min(100, quality))


def _median(values: list[float]) -> float:
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2 == 0:
        return (sorted_values[mid - 1] + sorted_values[mid]) / 2
    return sorted_values[mid]


def _lossless_or_default_quality(img_format: str | None) -> int:
    if img_format == "PNG":
        return 100
    if img_format == "WEBP":
        return 85
    if img_format in ("JPEG2000", "J2K"):
        return 95
    return 0


def detect_original_format(img_path: str) -> str:
    """Detect the original image format from file content.

    Uses PIL to determine the actual format regardless of file extension.

    Args:
        img_path: Path to the image file

    Returns:
        Format string: 'jpeg', 'png', 'webp', 'jp2', 'tiff', or 'unknown'
    """
    try:
        with open_image_header(img_path) as img:
            fmt = (img.format or "").upper()
            format_map = {
                "JPEG": "jpeg",
                "JPG": "jpeg",
                "PNG": "png",
                "WEBP": "webp",
                "JPEG2000": "jp2",
                "J2K": "jp2",
                "TIFF": "tiff",
                "PPM": "ppm",
                "PBM": "ppm",
                "PGM": "ppm",
            }
            return format_map.get(fmt, "unknown")
    except (OSError, ValueError):
        logger.debug("Could not detect image format", exc_info=True)
    return "unknown"


_CLOCKWISE_TURNS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def turn_image(image: np.ndarray, turn: tuple[bool, int]) -> np.ndarray:
    """``image`` mirrored left-right when ``turn`` says so, then turned its
    degrees clockwise. ``(mirrored, d if mirrored else -d)`` undoes ``(mirrored, d)``."""
    mirrored, degrees = turn
    if mirrored:
        image = cv2.flip(image, 1)
    rotation = _CLOCKWISE_TURNS.get(degrees % 360)
    return image if rotation is None else cv2.rotate(image, rotation)


def _apply_pdf_rotation(
    original_img: np.ndarray,
    page_num: int,
    pdf_rotation: int,
    image_turn: tuple[bool, int],
) -> tuple[np.ndarray, int, int, bool]:
    """Turn the image, read as stored, as the page shows it: the turn of its
    drawing matrix, then /Rotate.

    Returns:
        Tuple of (rotated_image, orig_h, orig_w, image_prerotated).
    """
    orig_h, orig_w = original_img.shape[:2]
    mirrored, image_degrees = image_turn
    if pdf_rotation == 0 and image_turn == (False, 0):
        return original_img, orig_h, orig_w, False

    effective_rotation = (pdf_rotation + image_degrees) % 360
    original_img = turn_image(original_img, (mirrored, effective_rotation))
    if effective_rotation != 0:
        orig_h, orig_w = original_img.shape[:2]
        logger.info(
            f"Page {page_num}: Applied effective rotation {effective_rotation}° → {orig_w}×{orig_h}"
        )

    logger.info(
        f"Page {page_num}: Image is display-oriented "
        f"(pdf_rotation={pdf_rotation}°, image_turn={image_degrees}°, mirrored={mirrored})"
    )
    return original_img, orig_h, orig_w, True


def _page_jpeg_quality(img_path: str, config: OCRConfig) -> int:
    """JPEG quality of a page drawn from its processed image.

    Keep Original encodes a PNG, JPEG 2000 or TIFF source at 95 and a JPEG at
    its own quality, at least 75: re-encoding a low-quality JPEG at that
    quality adds new artifacts on top of the old ones.
    """
    quality = config.image_export_quality
    if config.image_export_format != "original":
        return quality
    source_format = detect_original_format(img_path)
    if source_format == "unknown":
        source_format = {".png": "png", ".jp2": "jp2"}.get(Path(img_path).suffix.lower(), "")
    if source_format in ("png", "jp2", "tiff"):
        return 95
    if config.auto_detect_quality:
        detected_quality = detect_image_quality(img_path)
        if detected_quality > 0:
            quality = max(detected_quality, 75)
    return quality or 85


def _save_page_jpeg(
    processed_img: np.ndarray,
    quality: int,
    scratch_dir: Path | str | None = None,
) -> str:
    """Write the page image the PDF draws: reportlab embeds a JPEG as it is.

    Returns:
        Path to the saved temporary file.
    """
    fd, temp_out = tempfile.mkstemp(suffix=".jpg", dir=scratch_dir)
    os.close(fd)
    try:
        _write_cv_image(temp_out, processed_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return temp_out
    except BaseException:
        Path(temp_out).unlink(missing_ok=True)
        raise


def _missing_image_path_result(page_num: int) -> dict[str, Any]:
    return {
        "page_num": page_num,
        "success": False,
        "skipped": True,
        "error": "No image path provided",
    }


def _create_page_preprocessor(
    config: OCRConfig, args: dict[str, Any], page_num: int
) -> ImagePreprocessor:
    preprocessor = ImagePreprocessor(config, _detector)
    probmap_max_side = args.get("probmap_max_side", 0)
    if probmap_max_side > 0:
        preprocessor.probmap_max_side = probmap_max_side

    logger.info(
        f"Page {page_num} config: "
        f"scanner={config.enable_scanner_effect}, "
        f"perspective={config.enable_perspective_correction}, "
        f"deskew={config.enable_deskew}, orientation={config.enable_orientation_detection}, "
        f"preprocessing={config.enable_preprocessing}"
    )
    return preprocessor


def _load_page_source_image(img_path: str, config: OCRConfig) -> np.ndarray | None:
    """The page's image in BGR: a JPEG or JPEG 2000 stream from the PDF read as
    stored through ``PdfImageDecoder``, any other file pdfimages or pdftoppm wrote."""
    stored = _STORED_FILTERS.get(Path(img_path).suffix.lower())
    if stored is None:
        return load_image_with_exif_rotation(
            Path(img_path), config.max_image_megapixels, config.max_render_megapixels
        )
    source = _decoder.open_stored(
        Path(img_path).read_bytes(),
        stored,
        config.max_image_megapixels * 1_000_000,
        config.max_render_megapixels * 1_000_000,
    )
    if source is None:
        return None
    with source, as_page_mode(source) as page, page.convert("RGB") as rgb:
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _replace_with_rendered_source(
    original_img: np.ndarray,
    args: dict[str, Any],
    page_num: int,
) -> tuple[np.ndarray, str | None]:
    if not args.get("use_rendered_source", False):
        return original_img, None

    input_pdf = args.get("input_pdf")
    if not input_pdf:
        return original_img, None

    config: OCRConfig = args["config"]
    rendered_source_path = render_page_for_ocr(
        input_pdf,
        page_num,
        config.fallback_render_dpi,
        config.max_render_megapixels,
        args["scratch_dir"],
    )
    if not rendered_source_path:
        return original_img, None

    rendered_img = cv2.imread(rendered_source_path, cv2.IMREAD_COLOR)
    if rendered_img is None:
        _cleanup_rendered_source(rendered_source_path)
        return original_img, None

    logger.info(
        f"Page {page_num}: using pdftoppm-rendered source "
        f"({rendered_img.shape[1]}x{rendered_img.shape[0]}) "
        f"instead of extracted BG layer"
    )
    return rendered_img, rendered_source_path


def _orient_page_image(
    original_img: np.ndarray,
    page_num: int,
    pdf_rotation: int,
    has_rendered_source: bool,
    args: dict[str, Any],
    preprocessor: ImagePreprocessor,
) -> tuple[np.ndarray, int, bool, int, int]:
    image_turn: tuple[bool, int] = args.get("image_turn", (False, 0))
    if args.get("page_rendered", False) or has_rendered_source:
        orig_h, orig_w = original_img.shape[:2]
        image_prerotated = pdf_rotation != 0
    else:
        original_img, orig_h, orig_w, image_prerotated = _apply_pdf_rotation(
            original_img, page_num, pdf_rotation, image_turn
        )

    # The PDF states how the page is turned, or the page keeps its geometry.
    if pdf_rotation != 0 or image_turn != (False, 0) or args.get("skip_geometric", False):
        return original_img, 0, image_prerotated, orig_h, orig_w

    orientation_angle = detect_orientation(original_img, preprocessor.config)
    if orientation_angle != 0:
        original_img = correct_orientation(original_img, orientation_angle)
        orig_h, orig_w = original_img.shape[:2]
    return original_img, orientation_angle, image_prerotated, orig_h, orig_w


def _preprocess_page_image(
    original_img: np.ndarray,
    args: dict[str, Any],
    preprocessor: ImagePreprocessor,
) -> np.ndarray:
    if args.get("skip_geometric", False):
        preprocessor.geometry_applied = False
        return original_img
    return preprocessor.process(original_img)


def _save_ocr_image(processed_img: np.ndarray, scratch_dir: Path | str | None = None) -> str:
    """Write the OCR input: the page's geometry without its appearance effects."""
    fd_ocr, temp_ocr = tempfile.mkstemp(suffix=OCR_IMAGE_SUFFIX, dir=scratch_dir)
    os.close(fd_ocr)
    try:
        _write_cv_image(temp_ocr, processed_img)
        return temp_ocr
    except BaseException:
        Path(temp_ocr).unlink(missing_ok=True)
        raise


def _page_success_result(
    page_num: int,
    args: dict[str, Any],
    orientation_angle: int,
    image_prerotated: bool,
    pdf_rotation: int,
    orig_h: int,
    orig_w: int,
    processed_img: np.ndarray,
    preprocessor: ImagePreprocessor,
) -> dict[str, Any]:
    """The page's geometry; the caller adds its mode and the image paths."""
    return {
        "page_num": page_num,
        "orientation_angle": orientation_angle,
        "image_prerotated": image_prerotated,
        "original_pdf_rotation": pdf_rotation,
        "orig_h": orig_h,
        "orig_w": orig_w,
        "proc_h": processed_img.shape[0],
        "proc_w": processed_img.shape[1],
        "original_encoding": args.get("original_encoding", ""),
        "geometry_applied": preprocessor.geometry_applied,
        "crop_applied": preprocessor.crop_applied,
        "crop_offset_px": preprocessor.crop_offset_px,
        "crop_original_size_px": preprocessor.crop_original_size_px,
        "preprocess_trace": preprocessor.trace.as_dict(),
        "success": True,
    }


def page_is_standalone(result: dict[str, Any], config: OCRConfig, force_overlay: bool) -> bool:
    """Whether the PDF page is drawn from the processed image (standalone),
    or keeps its original image with the OCR text laid over it (overlay).

    ``result`` holds the page's sizes in pixels before and after
    preprocessing, what moved its pixels and whether they are a page render. The scanner effect never makes a
    page standalone: re-encoding a low-quality JPEG loses detail and breaks the
    layers of a mixed-raster page. The vintage look does, since it exists only
    to be shown.
    """
    # force_overlay keeps the original composite of a masked or oversized
    # page, unless a geometric correction moved the pixels: no inverse
    # transform brings the OCR coordinates back to the original image. A
    # render of the whole page, lacking nothing, takes the vintage look.
    if force_overlay and not result["geometry_applied"]:
        return bool(config.enable_vintage_look and result.get("rendered_source"))

    orig_h, orig_w = result["orig_h"], result["orig_w"]
    proc_h, proc_w = result["proc_h"], result["proc_w"]
    total_size = orig_h + orig_w
    dim_change = abs(orig_h - proc_h) + abs(orig_w - proc_w)
    change_ratio = dim_change / total_size if total_size > 0 else 0
    # Perspective, dewarp and deskew can move every pixel and keep the size:
    # geometry_applied alone puts the OCR text in the processed image's frame.
    geometry_changed = (
        change_ratio > 0.05
        or result["orientation_angle"] != 0
        or (result["image_prerotated"] and result["original_pdf_rotation"] != 0)
        or result["geometry_applied"]
    )
    page_num = result["page_num"]
    if geometry_changed:
        logger.info(
            f"Page {page_num}: geometry/coordinate change "
            f"({orig_w}x{orig_h} → {proc_w}x{proc_h}, "
            f"{change_ratio:.1%}), using processed image in PDF"
        )
        return True
    if config.enable_vintage_look:
        logger.debug(f"Page {page_num}: using processed image (vintage look)")
        return True
    export_format = config.image_export_format
    if export_format not in ("original", ""):
        logger.debug(f"Page {page_num}: using processed image (export format: {export_format})")
        return True
    return False


def _cleanup_rendered_source(rendered_source_path: str | None) -> None:
    if not rendered_source_path:
        return
    try:
        os.unlink(rendered_source_path)
    except OSError:
        pass


def _cleanup_owned_page_outputs(*paths: str | None) -> None:
    for path in paths:
        if not path:
            continue
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


def process_page(args: dict[str, Any]) -> dict[str, Any]:
    """Worker function for parallel page processing.

    Must be at module level for pickling with ProcessPoolExecutor.

    Args:
        args: Dictionary with page_num, img_path, config, pdf_rotation

    Returns:
        Dictionary with processing results or error info
    """
    rendered_source_path: str | None = None
    temp_out: str | None = None
    temp_ocr: str | None = None
    ownership_transferred = False
    try:
        page_num = args["page_num"]
        img_path = args["img_path"]
        config = args["config"]

        if img_path is None:
            return _missing_image_path_result(page_num)

        preprocessor = _create_page_preprocessor(config, args, page_num)
        original_img = _load_page_source_image(img_path, config)
        if original_img is None:
            logger.warning(f"Page {page_num}: could not read {img_path}")
            return {
                "page_num": page_num,
                "error": "the page image could not be decoded",
                "undecodable": True,
            }

        original_img, rendered_source_path = _replace_with_rendered_source(
            original_img,
            args,
            page_num,
        )

        pdf_rotation = args.get("pdf_rotation", 0)
        original_img, orientation_angle, image_prerotated, orig_h, orig_w = _orient_page_image(
            original_img,
            page_num,
            pdf_rotation,
            bool(rendered_source_path),
            args,
            preprocessor,
        )
        processed_img = _preprocess_page_image(original_img, args, preprocessor)
        result = _page_success_result(
            page_num,
            args,
            orientation_angle,
            image_prerotated,
            pdf_rotation,
            orig_h,
            orig_w,
            processed_img,
            preprocessor,
        )
        result["rendered_source"] = rendered_source_path is not None
        result["standalone"] = page_is_standalone(result, config, args.get("force_overlay", False))

        scratch_dir = args.get("scratch_dir")
        # An overlay page keeps its original image: only a standalone page is drawn.
        if result["standalone"]:
            temp_out = _save_page_jpeg(
                apply_independent_effects(processed_img, config),
                _page_jpeg_quality(img_path, config),
                scratch_dir,
            )
        temp_ocr = _save_ocr_image(processed_img, scratch_dir)
        result["temp_out_path"] = temp_out
        result["temp_ocr_path"] = temp_ocr

        del original_img, processed_img

        ownership_transferred = True
        return result

    except Exception as e:  # noqa: BLE001  # the worker hands every failure, traceback included, to its parent
        import traceback

        return {
            "page_num": args.get("page_num", -1),
            "error": str(e),
            "traceback": traceback.format_exc(),
            "success": False,
        }
    finally:
        _cleanup_rendered_source(rendered_source_path)
        if not ownership_transferred:
            _cleanup_owned_page_outputs(temp_out, temp_ocr)
