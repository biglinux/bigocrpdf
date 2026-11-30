"""Embedded-image OCR helpers for the PDF pipeline."""

from pathlib import Path

import cv2
import numpy as np
import pikepdf

from bigocrpdf.constants import MIN_TEXT_BOX_HEIGHT_PX, MIN_TEXT_BOX_WIDTH_PX
from bigocrpdf.services.ocr.config import OCRBoxData, OCRResult, ProcessingStats
from bigocrpdf.services.ocr.job_host import OCRJobHost
from bigocrpdf.services.ocr.ocr_document_pages import record_ocr_page
from bigocrpdf.services.ocr.ocr_document_structure import build_ocr_lines_from_results
from bigocrpdf.services.ocr.ocr_postprocess import read_refined
from bigocrpdf.services.ocr.ocr_runtime_diagnostics import (
    record_ocr_runtime_diagnostics,
)
from bigocrpdf.services.ocr.page_worker import turn_image
from bigocrpdf.services.ocr.pdf_assembly import (
    DisplayFrame,
    append_text_to_page,
    create_text_layer_commands,
    in_display_frame,
    page_display_frame,
    strip_invisible_text,
)
from bigocrpdf.services.ocr.pdf_extractor import ImagePosition, extract_image_positions
from bigocrpdf.services.ocr.pipeline_mixed_content import (
    PageReadStart,
    _prefer_native_text,
    keeps_ocr_layer,
    record_image_failure,
)
from bigocrpdf.services.ocr.ppocr_native import (
    OCR_IMAGE_SUFFIX,
    ProtocolError,
    ReadError,
    Worker,
    ocr_results,
    temp_file,
)
from bigocrpdf.services.ocr.preprocess_enhance import apply_independent_effects
from bigocrpdf.utils.decoding_child import as_page_mode
from bigocrpdf.utils.i18n import _
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import open_pdf


class BackendEmbeddedImagePipelineMixin(OCRJobHost):
    """OCR images embedded inside otherwise native-text PDF pages."""

    def _decode_xobject(self, xobj, xobj_name: str) -> np.ndarray | None:
        """A PDF image XObject's pixels in BGR as stored, or None when they
        cannot be decoded within the configured size and the decoder's limits."""
        source = self.image_decoder.open(xobj, self.config.max_image_megapixels * 1_000_000)
        if source is None:
            logger.warning(
                f"Skipping {xobj_name}: it cannot be decoded within "
                f"{self.config.max_image_megapixels:g} MP and the decoder's limits"
            )
            return None
        with source, as_page_mode(source) as page, page.convert("RGB") as rgb:
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

    def _ocr_page_embedded_images(
        self,
        img_positions,
        xobjects,
        frame: DisplayFrame,
        ocr_worker: Worker,
        stats,
        page_num,
    ) -> list[str]:
        """OCR all embedded images in one page; return text commands laid out in ``frame``."""
        text_commands: list[str] = []
        readable = [
            img_pos
            for img_pos in img_positions
            if min(img_pos.width, img_pos.height) >= 15
            and img_pos.name in xobjects
            and not _too_few_pixels(xobjects[img_pos.name])
        ]
        for number, img_pos in enumerate(readable, 1):
            img_array = self._decode_xobject(xobjects[img_pos.name], img_pos.name)
            if img_array is None:
                record_image_failure(
                    stats,
                    page_num,
                    (number, len(readable)),
                    _("Unsupported or corrupted image file."),
                )
                continue
            img_array = turn_image(img_array, _displayed_turn(img_pos, frame))
            image_results = self._ocr_via_persistent(
                img_array, ocr_worker, stats, page_num, (number, len(readable))
            )
            if not image_results:
                continue
            img_h, img_w = img_array.shape[:2]
            rect = _displayed_rect(img_pos, frame)
            text_commands += create_text_layer_commands(
                image_results,
                rect.llx,
                rect.lly,
                rect.height,
                rect.width / img_w,
                rect.height / img_h,
            )
            _record_image_text(
                stats, page_num, image_results, rect, (img_w, img_h), frame, self.config.dpi
            )
            logger.debug(
                f"Page {page_num}: OCR'd {img_pos.name} ({len(image_results)} text regions)"
            )
        return text_commands

    def _ocr_native_text_page_images(
        self,
        merged_pdf_path: Path,
        native_text_pages: set[int],
        stats: ProcessingStats,
        progress_callback=None,
    ) -> None:
        image_positions = extract_image_positions(merged_pdf_path)

        # Filter to only native text pages that have images
        pages_to_process = {
            p: imgs for p, imgs in image_positions.items() if p in native_text_pages and imgs
        }

        if not pages_to_process:
            logger.info("No images found in native text pages, skipping")
            return

        total_images = sum(len(imgs) for imgs in pages_to_process.values())
        logger.info(
            f"OCR'ing {total_images} images in {len(pages_to_process)} "
            f"native text pages: {sorted(pages_to_process.keys())}"
        )

        ocr_worker = self._start_ocr_worker()
        try:
            kernel_tier = ocr_worker.wait_ready()
            record_ocr_runtime_diagnostics(
                stats,
                self.config,
                kernel_tier,
                ocr_worker,
                1,
            )
            with open_pdf(merged_pdf_path, allow_overwriting_input=True) as pdf:
                self._ocr_native_text_page_image_overlays(
                    pdf, pages_to_process, ocr_worker, stats, progress_callback
                )
                pdf.save(merged_pdf_path)
        finally:
            ocr_worker.close()

        logger.info(f"Native text page image OCR complete ({total_images} images)")

    def _ocr_native_text_page_image_overlays(
        self,
        pdf,
        pages_to_process: dict,
        ocr_worker: Worker,
        stats: ProcessingStats,
        progress_callback,
    ) -> None:
        pages_done = 0
        total_native = len(pages_to_process)
        for page_num, img_positions in sorted(pages_to_process.items()):
            if page_num > len(pdf.pages):
                continue
            if progress_callback:
                pct = 87 + int(8 * pages_done / total_native)
                progress_callback(
                    pct,
                    100,
                    _("Processing page {0}/{1}...").format(pages_done + 1, total_native),
                )
            pages_done += 1
            page = pdf.pages[page_num - 1]
            xobjects = (
                page.Resources.XObject
                if "/Resources" in page and "/XObject" in page.Resources
                else {}
            )
            frame = page_display_frame(page)
            start = PageReadStart.of(stats, page_num)
            page_text_commands = self._ocr_page_embedded_images(
                img_positions, xobjects, frame, ocr_worker, stats, page_num
            )
            # The merge kept this page whole, its earlier OCR layer included.
            if keeps_ocr_layer(page, page_num, stats, start) or not page_text_commands:
                continue
            strip_invisible_text(page, pdf)
            append_text_to_page(pdf, page, in_display_frame(frame, page_text_commands))

    @staticmethod
    def _ocr_via_persistent(
        image: np.ndarray,
        ocr_worker: Worker,
        stats: ProcessingStats,
        page_num: int,
        image_of: tuple[int, int] = (1, 1),
    ) -> list[OCRResult]:
        """The text lines on an image, read by the job's persistent worker.

        An image it could not read marks its page as failed, naming it by
        ``image_of``: its number and the count of the page's images large
        enough to read.
        """
        try:
            with temp_file(OCR_IMAGE_SUFFIX) as image_path:
                if not cv2.imwrite(image_path, image):
                    raise ReadError(f"OpenCV could not write {image_path}")
                return ocr_results(read_refined(ocr_worker.recognize, image_path))
        except (ReadError, ProtocolError) as exc:
            logger.error(f"Page {page_num}: {exc}")
            record_image_failure(stats, page_num, image_of, exc)
            return []

    def _ocr_image_in_page(
        self,
        img_pos: ImagePosition,
        source_pdf: Path | None,
        page: "pikepdf.Page",
        page_num: int,
        frame: DisplayFrame,
        stats: ProcessingStats,
        ocr_worker: Worker,
        skip_preprocessing: bool = False,
        image_of: tuple[int, int] = (1, 1),
    ) -> list[str]:
        """OCR one image the page draws; return its text commands laid out in ``frame``.

        The image is read as the page shows it, /Rotate included. Where the
        page states the same words, ``source_pdf``, the file ``page`` was read
        from, gives their exact text.
        """
        try:
            xobj = page.Resources.XObject[img_pos.name]
        except (AttributeError, KeyError):
            xobj = None
        if not isinstance(xobj, pikepdf.Stream):
            logger.warning(f"Page {page_num}: its resources hold no image {img_pos.name}")
            # Unread, it keeps an earlier OCR layer over it as a refused image does.
            record_image_failure(
                stats, page_num, image_of, _("Unsupported or corrupted image file.")
            )
            return []
        # An XObject several draws share is enhanced once, at the first draw
        # it gives text; every draw reads it as stored.
        enhanced = self._original_images.get(xobj.objgen)
        img = self._decode_xobject(xobj, img_pos.name)
        if img is None:
            record_image_failure(
                stats, page_num, image_of, _("Unsupported or corrupted image file.")
            )
            return []
        mirrored, degrees = _displayed_turn(img_pos, frame)
        img = turn_image(img, (mirrored, degrees))
        if skip_preprocessing:
            processed_img = img
        else:
            processed_img = self.preprocessor.process(img, cancel_check=self._raise_if_cancelled)
        geometry_kept = skip_preprocessing or not (
            self.preprocessor.geometry_applied or self.preprocessor.crop_applied
        )
        if enhanced is None and not geometry_kept and not _jpeg_can_replace(xobj, False):
            # The page keeps drawing the stored pixels: read the text where they show it.
            processed_img = img
        image_results = self._ocr_via_persistent(
            processed_img, ocr_worker, stats, page_num, image_of
        )
        if not image_results:
            logger.debug(f"No text found in image at ({img_pos.x}, {img_pos.y})")
            return []

        img_h, img_w = processed_img.shape[:2]
        rect = _displayed_rect(img_pos, frame)
        scale_x = rect.width / img_w
        scale_y = rect.height / img_h

        if source_pdf is not None:
            image_results, _stated = _prefer_native_text(
                source_pdf,
                page,
                page_num,
                image_results,
                (img_w, img_h),
                (rect.llx, rect.lly, rect.width, rect.height),
            )

        text_commands = create_text_layer_commands(
            image_results, rect.llx, rect.lly, rect.height, scale_x, scale_y
        )
        # An earlier OCR layer a page keeps stays over the pixels it was read
        # from: the page draws the copy only once it takes the copy's text.
        if text_commands and not skip_preprocessing and enhanced is None:
            enhanced = self._enhanced_copy(
                xobj,
                img_pos.name,
                turn_image(
                    apply_independent_effects(processed_img, self.config),
                    (mirrored, degrees if mirrored else -degrees),
                ),
                geometry_kept=geometry_kept,
            )
            if enhanced is not None:
                self._original_images[xobj.objgen] = enhanced
        _record_image_text(
            stats, page_num, image_results, rect, (img_w, img_h), frame, self.config.dpi
        )
        self._record_positioned_ocr_boxes(
            image_results, rect, scale_x, scale_y, frame, page_num, stats
        )
        logger.debug(f"Read {len(image_results)} text regions in {img_pos.name}")
        return text_commands

    @staticmethod
    def _record_positioned_ocr_boxes(
        ocr_results: list[OCRResult],
        rect: pikepdf.Rectangle,
        scale_x: float,
        scale_y: float,
        frame: DisplayFrame,
        page_num: int,
        stats: ProcessingStats,
    ) -> None:
        for result in ocr_results:
            xs = [p[0] for p in result.box]
            ys = [p[1] for p in result.box]
            box_x = min(xs) * scale_x + rect.llx
            # Pixel rows count down from the image's top; the frame's y counts up.
            box_top = frame.height - rect.ury + min(ys) * scale_y
            box_w = (max(xs) - min(xs)) * scale_x
            stats.ocr_boxes.append(
                OCRBoxData(
                    text=result.text,
                    x_percent=(box_x / frame.width) * 100 if frame.width > 0 else 0,
                    y_percent=(box_top / frame.height) * 100 if frame.height > 0 else 0,
                    width_percent=(box_w / frame.width) * 100 if frame.width > 0 else 0,
                    page_num=page_num,
                )
            )

    @staticmethod
    def _enhanced_copy(
        xobj: pikepdf.Stream, img_name: str, img_array: np.ndarray, *, geometry_kept: bool
    ) -> pikepdf.Object | None:
        """A new image XObject drawing ``img_array`` where ``xobj`` draws its
        stored pixels, or None when the JPEG would not be drawn as the
        original was (``_jpeg_can_replace``)."""
        import io

        from PIL import Image

        h, w = img_array.shape[:2]
        same_pixels = geometry_kept and (h, w) == (int(xobj.Height), int(xobj.Width))
        if not _jpeg_can_replace(xobj, same_pixels):
            logger.debug(f"Keeping {img_name}: its masks or decoding do not carry over")
            return None
        is_gray = len(img_array.shape) == 2

        if is_gray:
            pil_img = Image.fromarray(img_array, mode="L")
            colorspace = pikepdf.Name.DeviceGray
        else:
            pil_img = Image.fromarray(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB))
            colorspace = pikepdf.Name.DeviceRGB

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=95)

        enhanced = xobj.copy()
        enhanced.write(buf.getvalue(), filter=pikepdf.Name.DCTDecode)
        enhanced[pikepdf.Name.Width] = w
        enhanced[pikepdf.Name.Height] = h
        enhanced[pikepdf.Name.ColorSpace] = colorspace
        enhanced[pikepdf.Name.BitsPerComponent] = 8
        # The decoder applied /Decode to the samples it decoded, and a zero
        # /SMaskInData describes the JPEG 2000 data just replaced.
        for key in (pikepdf.Name.Decode, pikepdf.Name.SMaskInData):
            if key in enhanced:
                del enhanced[key]
        return enhanced


def _record_image_text(
    stats: ProcessingStats,
    page_num: int,
    image_results: list[OCRResult],
    rect: pikepdf.Rectangle,
    image_size: tuple[int, int],
    frame: DisplayFrame,
    dpi: int,
) -> None:
    """Record the text read from one image the page shows over ``rect`` in
    the page's one OcrPage, each box where the page shows it, in pixels of
    the page at ``dpi`` from its top-left corner.

    Several images on one page are one page of OCR: duplicate page_index
    entries would break the structured OCR output and every per-page metric.
    """
    px = dpi / 72 * frame.user_unit
    scale_x = rect.width / image_size[0] * px
    scale_y = rect.height / image_size[1] * px
    left, top = rect.llx * px, (frame.height - rect.ury) * px
    in_page = [
        OCRResult(
            result.text,
            [[left + x * scale_x, top + y * scale_y] for x, y in result.box],
            result.confidence,
        )
        for result in image_results
    ]
    pages = stats.ocr_document.pages
    if pages and pages[-1].page_index == page_num:
        pages[-1].text_results += in_page
        pages[-1].lines = build_ocr_lines_from_results(pages[-1].text_results)
        stats.total_text_regions += len(in_page)
        return
    page_size = (round(frame.width * px), round(frame.height * px))
    record_ocr_page(stats, page_num, in_page, page_size, dpi)


def _displayed_turn(img_pos: ImagePosition, frame: DisplayFrame) -> tuple[bool, int]:
    """How the page, /Rotate included, shows the image's stored pixels."""
    mirrored, degrees = img_pos.turn
    return mirrored, (degrees + frame.rotation) % 360


def _displayed_rect(img_pos: ImagePosition, frame: DisplayFrame) -> pikepdf.Rectangle:
    """Where the page shows the image, in ``frame``."""
    return frame.to_user.inverse().transform(img_pos.drawn)


def _too_few_pixels(xobj: pikepdf.Stream) -> bool:
    """Whether an image is stored too small to hold readable text; a size that
    is not a number is left for the decoder to refuse."""
    try:
        px_w, px_h = int(xobj.get("/Width", 0)), int(xobj.get("/Height", 0))
    except (TypeError, ValueError):
        return False
    return px_w < MIN_TEXT_BOX_WIDTH_PX or px_h < MIN_TEXT_BOX_HEIGHT_PX


def _jpeg_can_replace(xobj: pikepdf.Stream, same_pixels: bool) -> bool:
    """Whether an 8-bit JPEG of the extracted image draws like ``xobj``.

    A stencil mask is painted in the fill color, a color key names colors the
    enhancement changes, a soft mask with /Matte holds colors premultiplied
    in the image's color space, and a JPEG 2000 with /SMaskInData carries its
    transparency in the data a JPEG would replace. The decoder returns a CMYK
    JPEG and a JPEG 2000 as stored, without their /Decode. A mask image covers
    the image's square, so it stays aligned only over the same pixels.
    """
    soft_mask = xobj.get(pikepdf.Name.SMask)
    if (
        xobj.get(pikepdf.Name.ImageMask, False)
        or isinstance(xobj.get(pikepdf.Name.Mask), pikepdf.Array)
        or (isinstance(soft_mask, pikepdf.Stream) and pikepdf.Name.Matte in soft_mask)
        or xobj.get(pikepdf.Name.SMaskInData, 0) != 0
    ):
        return False
    filters = xobj.get(pikepdf.Name.Filter)
    stored_as_is = {pikepdf.Name.DCTDecode, pikepdf.Name.JPXDecode} & set(
        filters if isinstance(filters, pikepdf.Array) else [filters]
    )
    if stored_as_is and pikepdf.Name.Decode in xobj:
        return False
    masked = pikepdf.Name.SMask in xobj or pikepdf.Name.Mask in xobj
    return same_pixels or not masked
