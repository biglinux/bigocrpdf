"""OCR command implementation for the BigOcrPdf CLI."""

import argparse
import contextlib
import logging
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bigocrpdf.cli_parser import _document_pages
from bigocrpdf.cli_terminal import terminal_safe
from bigocrpdf.utils.i18n import _, ngettext
from bigocrpdf.utils.temp_manager import staging_directory

if TYPE_CHECKING:
    from bigocrpdf.services.ocr.config import OCRConfig, OcrDocument


def _cmd_ocr(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'ocr' command."""
    config = _build_ocr_config(args)
    pages = None if args.pages is None else _document_pages(args.pages, args.input)
    page_range, page_set = _ocr_page_selection(pages)
    if args.dewarp_only:
        return _run_dewarp_only(args, config, page_range, logger, page_set=page_set)
    return _run_full_ocr(args, config, page_range, logger, page_set=page_set)


def _build_ocr_config(args: argparse.Namespace) -> "OCRConfig":
    """Build OCRConfig from parsed CLI arguments."""
    from bigocrpdf.services.ocr.config import OCRConfig

    scanner_enabled = True  # default
    if args.no_scanner:
        scanner_enabled = False
    elif args.scanner:
        scanner_enabled = True

    # The OCR-input enhancements run under one switch; the vintage look is an
    # appearance effect and needs none.
    enable_preprocessing = any(
        [
            args.auto_contrast,
            args.auto_brightness,
            args.denoise,
            args.border_clean,
        ]
    )

    return OCRConfig(
        dpi=args.dpi,
        workers=args.workers,
        pdf_mode=args.pdf_mode,
        # Geometric
        enable_baseline_dewarp=not args.no_dewarp,
        enable_deskew=not args.no_deskew,
        enable_perspective_correction=not args.no_perspective,
        enable_orientation_detection=not args.no_orientation,
        # Enhancements
        enable_scanner_effect=scanner_enabled,
        enable_preprocessing=enable_preprocessing,
        enable_auto_contrast=args.auto_contrast,
        enable_auto_brightness=args.auto_brightness,
        enable_denoise=args.denoise,
        enable_border_clean=args.border_clean,
        enable_vintage_look=args.vintage or args.vintage_bw,
        vintage_bw=args.vintage_bw,
        # Output
        convert_to_pdfa=args.pdfa,
        page_layout=args.page_layout,
        image_export_format=args.image_format,
        image_export_quality=args.image_quality,
        detection_full_resolution=args.full_resolution,
        use_gpu=args.gpu,
        # Behavior
        replace_existing_ocr=args.replace_existing_ocr,
        force_full_ocr=args.force_full_ocr,
    )


def _ocr_page_selection(
    pages_list: list[int] | None,
) -> tuple[tuple[int, int] | None, set[int] | None]:
    """Turn the selected pages into an extraction range and optional sparse page set."""
    page_range = None
    page_set = None
    if pages_list:
        if len(pages_list) == 1:
            page_range = (pages_list[0], pages_list[0])
        elif pages_list:
            # Check if continuous range
            if pages_list == list(range(pages_list[0], pages_list[-1] + 1)):
                page_range = (pages_list[0], pages_list[-1])
            else:
                page_set = set(pages_list)
                page_range = (min(pages_list), max(pages_list))
    return page_range, page_set


def _load_pdf_page_rotations(input_path: Path) -> list[int]:
    """Return each page /Rotate value normalized to 0, 90, 180, or 270."""
    from bigocrpdf.services.ocr.rotation import extract_page_rotations

    return [page.original_pdf_rotation for page in extract_page_rotations(input_path)]


def _effective_dewarp_page_range(
    page_range: tuple[int, int] | None,
    page_set: set[int] | None,
) -> tuple[int, int] | None:
    """Return the extraction range needed for dewarp-only processing."""
    return (min(page_set), max(page_set)) if page_set else page_range


def _load_dewarp_image(img_path: Path, page_num: int, rotation: int, logger) -> Any:
    """Load an extracted page image and turn it by the page's /Rotate ``rotation``."""
    import cv2
    import numpy as np
    from PIL import Image as PILImage

    from bigocrpdf.utils.pdf_utils import open_image

    with open_image(img_path) as pil_img:
        max_pixels = 200_000_000  # ~200 MP ≈ ~600 MB at 3 bytes/px
        w, h = pil_img.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            logger.warning(
                f"Page {page_num}: image {w}×{h} too large, downsampling to {new_w}×{new_h}"
            )
            pil_img.thumbnail((new_w, new_h), PILImage.Resampling.LANCZOS)

        if pil_img.mode == "RGB":
            rgb = np.array(pil_img)
        else:
            with pil_img.convert("RGB") as converted:
                rgb = np.array(converted)

    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    rotations = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if rotation in rotations:
        img = cv2.rotate(img, rotations[rotation])
        logger.info(f"Page {page_num}: applied /Rotate={rotation}°")
    return img


def _save_dewarp_images(
    img,
    page_num: int,
    save_dir: Path,
    preprocessor,
    logger: logging.Logger,
) -> None:
    """Save original and preprocessed debug images for one page."""
    import cv2

    logger.info(f"Page {page_num}: {img.shape[1]}×{img.shape[0]} px")

    orig_path = save_dir / f"page_{page_num:02d}_original.png"
    if not cv2.imwrite(str(orig_path), img):
        raise OSError(f"Failed to save image: {orig_path}")
    logger.info(f"  Saved original: {orig_path}")

    t0 = time.perf_counter()
    processed = preprocessor.process(img)
    elapsed = time.perf_counter() - t0

    proc_path = save_dir / f"page_{page_num:02d}_processed.png"
    if not cv2.imwrite(str(proc_path), processed):
        raise OSError(f"Failed to save image: {proc_path}")
    logger.info(f"  Saved processed: {proc_path} ({elapsed:.2f}s)")

    if img.shape != processed.shape:
        logger.info(
            f"  Geometry: {img.shape[1]}×{img.shape[0]} → {processed.shape[1]}×{processed.shape[0]}"
        )


def _run_dewarp_only(
    args: argparse.Namespace,
    config: "OCRConfig",
    page_range: tuple[int, int] | None,
    logger: logging.Logger,
    page_set: set[int] | None = None,
) -> int:
    """Run only preprocessing (dewarp/deskew) and save images; fails when
    no requested page gave an image."""
    from bigocrpdf.services.ocr.backend import failed_pages_message
    from bigocrpdf.services.ocr.pdf_extractor import PDFImageExtractor
    from bigocrpdf.services.ocr.ppocr_native import Detector
    from bigocrpdf.services.ocr.preprocessor import ImagePreprocessor

    extractor = PDFImageExtractor(
        config.dpi, config.max_render_megapixels, config.max_image_megapixels
    )
    detector = Detector()
    preprocessor = ImagePreprocessor(config, detector)

    page_rotations = _load_pdf_page_rotations(args.input)
    effective_range = _effective_dewarp_page_range(page_range, page_set)

    with tempfile.TemporaryDirectory() as tmp, contextlib.closing(detector):
        tmp_path = Path(tmp)
        logger.info(f"Extracting images from {args.input}...")
        extraction = extractor.extract(args.input, tmp_path, page_range=effective_range)

        saved = 0
        save_dir: Path | None = None
        for i, img_path in enumerate(extraction.images):
            if img_path is None:
                continue
            page_num = (effective_range[0] if effective_range else 1) + i

            if page_set and page_num not in page_set:
                continue

            # A page pdftoppm rendered has its /Rotate applied already.
            rotation = 0 if page_num in extraction.rendered_pages else page_rotations[page_num - 1]
            img = _load_dewarp_image(img_path, page_num, rotation, logger)
            # Made with the first image, so a run that saves none leaves no folder.
            if save_dir is None:
                if args.save_preprocessed:
                    save_dir = Path(args.save_preprocessed)
                    save_dir.mkdir(parents=True, exist_ok=True)
                else:
                    save_dir = Path(tempfile.mkdtemp(prefix="bigocrpdf_debug_"))
            _save_dewarp_images(img, page_num, save_dir, preprocessor, logger)
            saved += 1

    unreadable = {
        page: cause
        for page, cause in extraction.unreadable_pages.items()
        if not page_set or page in page_set
    }
    if unreadable:
        logger.warning(failed_pages_message(unreadable))
    if not saved:
        logger.error("No page image to preprocess")
        return 1
    logger.info(f"Preprocessed images saved to {save_dir}")
    return 0


def _run_full_ocr(
    args: argparse.Namespace,
    config: "OCRConfig",
    page_range: tuple[int, int] | None,
    logger: logging.Logger,
    page_set: set[int] | None = None,
) -> int:
    """Run the full OCR pipeline."""
    from bigocrpdf.services.ocr.backend import (
        ProfessionalPDFOCR,
        failed_pages_message,
        skipped_pages_message,
    )
    from bigocrpdf.services.ocr.ocr_document_io import (
        complete_ocr_document,
        publish_ocr_pdfs,
    )

    ocr = ProfessionalPDFOCR(config)

    def progress_cb(current: int, total: int, message: str) -> None:
        print(f"\r[{current}/{total}] {terminal_safe(message)}", end="", flush=True)

    logger.info(f"Processing {args.input} → {args.output}")
    logger.info(
        f"Config: dpi={config.dpi}, workers={config.workers}, "
        f"dewarp={config.enable_baseline_dewarp}, deskew={config.enable_deskew}, "
        f"perspective={config.enable_perspective_correction}, "
        f"scanner={config.enable_scanner_effect}, "
        f"replace_ocr={config.replace_existing_ocr}, "
        f"force_full={config.force_full_ocr}"
    )

    t0 = time.perf_counter()
    try:
        requested_output = Path(args.output)
        requested_output.parent.mkdir(parents=True, exist_ok=True)
        structured_document = None
        with staging_directory(requested_output.parent, ".bigocr_ocr_") as staging_name:
            staging_dir = Path(staging_name)
            staged_output = staging_dir / requested_output.name
            input_pdf = args.input
            selected_pages = None
            if page_set:
                selected_pages = sorted(page_set)
            elif page_range:
                selected_pages = list(range(page_range[0], page_range[1] + 1))

            if selected_pages:
                input_pdf = _prepare_selected_pages(
                    args.input,
                    staging_dir / "selected-pages.pdf",
                    selected_pages,
                )
                logger.info("Selected pages: %s", args.pages)

            stats = ocr.process(
                input_pdf,
                staged_output,
                progress_callback=progress_cb,
            )
            if stats.split_output_files:
                published_outputs = publish_ocr_pdfs(
                    [
                        (Path(part), requested_output.parent / Path(part).name)
                        for part in stats.split_output_files
                    ],
                    overwrite=True,
                    family_root=requested_output,
                    source=Path(args.input),
                )
                stats.split_output_files = [str(path) for path in published_outputs]
            else:
                structured_document = complete_ocr_document(
                    stats.ocr_document,
                    pages_total=stats.pages_total,
                    pages_processed=stats.pages_processed,
                )
                published_outputs = publish_ocr_pdfs(
                    [(staged_output, requested_output)],
                    overwrite=True,
                    family_root=requested_output,
                    source=Path(args.input),
                )
        elapsed = time.perf_counter() - t0
        print()  # newline after progress

        pages = stats.pages_processed
        confidence = stats.average_confidence
        logger.info(f"Done: {pages} pages, {confidence:.1%} avg confidence, {elapsed:.1f}s total")
        if stats.failed_pages:
            logger.warning(failed_pages_message(stats.failed_pages))
        if stats.skipped_pages:
            logger.info(skipped_pages_message(stats.skipped_pages))
        for note in stats.output_notes:
            logger.log(logging.WARNING if note.missing else logging.INFO, note.text)
        if args.sidecar_json is not None and not _write_requested_sidecar_json(
            args.sidecar_json,
            published_outputs,
            structured_document,
            logger,
        ):
            return 1
        return 0

    except Exception as error:
        elapsed = time.perf_counter() - t0
        print()
        logger.error(_("Failed after {seconds:.1f}s: {error}").format(seconds=elapsed, error=error))
        logger.debug("OCR failure", exc_info=True)
        return 1


def _write_requested_sidecar_json(
    requested_path: str,
    published_outputs: list[Path],
    document: "OcrDocument | None",
    logger: logging.Logger,
) -> bool:
    """Write the structured OCR JSON the user asked for, or say why it cannot be
    and answer False.

    ``requested_path`` is empty when ``--sidecar-json`` was given without a
    destination, which means the default name beside the output PDF.
    """
    from bigocrpdf.services.ocr.ocr_document_io import (
        ocr_document_json_path,
        write_ocr_document_json,
    )

    if len(published_outputs) != 1:
        logger.error(
            ngettext(
                "--sidecar-json needs one output PDF; the size limit produced {count} part "
                "and structured OCR does not map onto it",
                "--sidecar-json needs one output PDF; the size limit produced {count} parts "
                "and structured OCR does not map onto them",
                len(published_outputs),
            ).format(count=len(published_outputs))
        )
        return False
    if document is None:
        logger.error(
            _(
                "--sidecar-json produced nothing: structured OCR does not cover every "
                "page of the output"
            )
        )
        return False
    published_pdf = published_outputs[0]
    json_path = Path(requested_path) if requested_path else ocr_document_json_path(published_pdf)
    try:
        write_ocr_document_json(document, published_pdf, json_path)
    except (OSError, ValueError) as error:
        # The published PDF stays; only the exit status reports the missing JSON.
        logger.error(_("--sidecar-json not written: {error}").format(error=error))
        return False
    logger.info("Saved structured OCR JSON: %s", json_path)
    print(_("Saved: {path}").format(path=terminal_safe(json_path)))
    return True


def _prepare_selected_pages(input_pdf: Path, output_pdf: Path, pages: list[int]) -> Path:
    """Return a PDF containing exactly the requested 1-indexed pages."""
    import pikepdf

    from bigocrpdf.utils.pdf_utils import open_pdf

    with open_pdf(input_pdf) as source:
        total_pages = len(source.pages)
        invalid_pages = [page for page in pages if page > total_pages]
        if invalid_pages:
            raise ValueError(
                f"Page {invalid_pages[0]} is out of range; document has {total_pages} pages"
            )
        if pages == list(range(1, total_pages + 1)):
            return input_pdf

        with pikepdf.Pdf.new() as selected:
            for page in pages:
                selected.pages.append(source.pages[page - 1])
            selected.docinfo.update(selected.copy_foreign(source.docinfo))
            selected.save(output_pdf)
    return output_pdf
