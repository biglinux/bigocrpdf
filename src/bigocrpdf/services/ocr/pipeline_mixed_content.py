"""Mixed-content PDF processing mixin: PDFs with both text and images."""

import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pikepdf

from bigocrpdf.constants import MIN_IMAGE_BOX_SIZE_PX
from bigocrpdf.services.ocr.config import OutputNote, ProcessingStats
from bigocrpdf.services.ocr.job_host import OCRJobHost
from bigocrpdf.services.ocr.native_text_verification import (
    extract_native_text_spans,
    verify_ocr_results_with_native_spans,
)
from bigocrpdf.services.ocr.ocr_document_pages import (
    average_confidence,
    record_ocr_page,
)
from bigocrpdf.services.ocr.ocr_runtime_diagnostics import (
    record_ocr_runtime_diagnostics,
)
from bigocrpdf.services.ocr.pdf_assembly import (
    DisplayFrame,
    append_text_to_page,
    create_text_layer_commands,
    in_display_frame,
    page_display_frame,
    remove_pdfa_claim,
    strip_invisible_text,
)
from bigocrpdf.services.ocr.pdf_extractor import (
    ImagePosition,
    extract_image_positions,
    page_has_ocr_text,
    parse_pdfimages_list,
)
from bigocrpdf.services.ocr.pdf_page_geometry import render_page_for_ocr
from bigocrpdf.services.ocr.pipeline_mixed_content_pages import (
    _mixed_progress_bands,
    _mixed_render_candidates,
    _reflow_text,
    omitted_pages,
)
from bigocrpdf.services.ocr.ppocr_native import Worker, temp_file
from bigocrpdf.services.ocr.rotation import (
    PageRotation,
    apply_editor_changes,
    apply_editor_modifications,
)
from bigocrpdf.utils.i18n import _
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import run_confined
from bigocrpdf.utils.temp_manager import reserve_output_pdf, staging_directory


def record_image_failure(
    stats: ProcessingStats, page_num: int, image_of: tuple[int, int], cause: object
) -> None:
    """Mark the page failed because image ``number`` of its ``count`` images
    large enough to read, ``image_of``, could not be read. On a page with
    several the cause names each failed one: the others keep their text."""
    number, count = image_of
    if count > 1:
        cause = _("image {number} of {count}: {cause}").format(
            number=number, count=count, cause=cause
        )
    earlier = stats.failed_pages.get(page_num)
    stats.failed_pages[page_num] = f"{earlier}; {cause}" if earlier else str(cause)


class PageReadStart(NamedTuple):
    """The stats of a job as they stood before one page's images were read."""

    failure: str | None
    ocr_pages: int
    ocr_boxes: int
    text_regions: int

    @classmethod
    def of(cls, stats: ProcessingStats, page_num: int) -> "PageReadStart":
        return cls(
            stats.failed_pages.get(page_num),
            len(stats.ocr_document.pages),
            len(stats.ocr_boxes),
            stats.total_text_regions,
        )


def keeps_ocr_layer(page, page_num: int, stats: ProcessingStats, start: PageReadStart) -> bool:
    """Whether the page keeps its earlier OCR layer whole and takes no new
    text from its images: it has one, and an image failed since ``start``.
    A layer is replaced only by the reading of every image under it.

    A page that keeps it drops the records of its images' reading, so the
    stats hold the text the PDF holds.
    """
    if stats.failed_pages.get(page_num) == start.failure or not page_has_ocr_text(page):
        return False
    logger.info(f"Page {page_num}: an image could not be read; its OCR layer stays")
    del stats.ocr_document.pages[start.ocr_pages :]
    del stats.ocr_boxes[start.ocr_boxes :]
    stats.total_text_regions = start.text_regions
    return True


def _restore_image(image: pikepdf.Stream, original: pikepdf.Object) -> None:
    """Put back the stream and keys of an image written back in place."""
    # The stored bytes go back as they are, encoded by the /Filter set below.
    image.write(original.read_raw_bytes())
    for key in set(image.keys()) - set(original.keys()):
        del image[key]
    for key, value in original.items():
        if key != "/Length":
            image[key] = value


def _apply_page_modifications(pdf: pikepdf.Pdf, page_modifications: list[dict] | None) -> None:
    """Apply the editor's rotations and removals to every page of ``pdf``."""
    rotations = [PageRotation(page_number=n) for n in range(1, len(pdf.pages) + 1)]
    apply_editor_changes(pdf, apply_editor_modifications(rotations, page_modifications))


# The page attributes a page tree node passes down to its pages (ISO 32000-1, 7.7.3.4).
_INHERITED_PAGE_KEYS = ("/Resources", "/MediaBox", "/CropBox", "/Rotate")


def _save_visible_text_page(page: pikepdf.Page, path: Path) -> None:
    """Save ``page`` alone to ``path``, shown as in its document, without the
    invisible text an earlier OCR pass left on it."""
    # Appending copies the page's own entries alone, so those it inherits
    # are set on it for the copy and taken off again.
    inherited = {
        key: value
        for key in _INHERITED_PAGE_KEYS
        if key not in page.obj and (value := _inherited_page_attribute(page, key)) is not None
    }
    with pikepdf.new() as scratch:
        try:
            for key, value in inherited.items():
                page.obj[key] = value
            scratch.pages.append(page)
        finally:
            for key in inherited:
                del page.obj[key]
        strip_invisible_text(scratch.pages[0], scratch)
        scratch.save(path, stream_decode_level=pikepdf.StreamDecodeLevel.none)


def _inherited_page_attribute(page: pikepdf.Page, key: str) -> pikepdf.Object | None:
    """The page's ``key``, its own or its nearest ancestor's, or None.

    kept: rotation.inherited_rotation walks the same /Parent chain for a
    /Rotate it also reads as a number.
    """
    node = page.obj
    seen: set[tuple[int, int]] = set()
    while isinstance(node, pikepdf.Dictionary):
        if key in node:
            return node[key]
        # A /Parent chain that loops ends at the first node seen again.
        if node.is_indirect:
            if node.objgen in seen:
                return None
            seen.add(node.objgen)
        node = node.get("/Parent")
    return None


def _prefer_native_text(
    source_pdf: Path,
    page: pikepdf.Page,
    page_num: int,
    ocr_results: list,
    image_size_px: tuple[int, int],
    source_rect_pts: tuple[float, float, float, float] | None = None,
) -> list:
    """Give each OCR region the native text underneath it, where they agree.

    A mixed-content page keeps its own text and gets its images OCR'd on top,
    so wherever an image carries words the page already states, the same text
    exists twice: once exact, once as OCR read it.

    Where the two agree, the native reading replaces the OCR region because it
    is exact: OCR drops characters the native layer has, such as the tail of a
    long URL. Regions without an agreeing native counterpart keep their OCR
    text.

    ``page`` is page ``page_num`` of ``source_pdf``. When it carries an
    earlier OCR layer, which the new reading replaces, only its visible text
    is compared: pdftotext would read that layer as the page's own.
    """
    try:
        if page_has_ocr_text(page):
            with temp_file(".pdf") as visible_page:
                _save_visible_text_page(page, Path(visible_page))
                spans = extract_native_text_spans(
                    Path(visible_page), 1, image_size_px, source_rect_pts=source_rect_pts
                )
        else:
            spans = extract_native_text_spans(
                source_pdf, page_num, image_size_px, source_rect_pts=source_rect_pts
            )
        if not spans:
            return ocr_results
        verified, accepted = verify_ocr_results_with_native_spans(ocr_results, spans)
        if accepted:
            logger.info(
                f"Page {page_num}: {accepted}/{len(ocr_results)} OCR region(s) "
                "replaced with the exact native text underneath"
            )
        return verified
    except (pikepdf.PikepdfError, OSError, subprocess.SubprocessError, ValueError):
        # Reading the native layer is an improvement, never a requirement.
        logger.debug(f"Page {page_num}: native text comparison unavailable", exc_info=True)
        return ocr_results


class MixedContentMixin(OCRJobHost):
    """Mixin providing mixed-content PDF processing (text + image pages)."""

    def _run_mixed_ocr_pass(
        self,
        input_pdf: Path,
        pdf,
        temp_dir: str,
        image_positions: dict,
        render_candidates: set[int],
        excluded_pages: set[int],
        stats: ProcessingStats,
        ocr_worker: Worker,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> None:
        positioned_image_positions = {
            page_num: imgs
            for page_num, imgs in image_positions.items()
            if page_num not in render_candidates
        }
        render_pages = render_candidates - excluded_pages
        render_band, pos_band = _mixed_progress_bands(render_pages, positioned_image_positions)

        if render_pages:
            self._ocr_rendered_pages(
                input_pdf,
                pdf,
                sorted(render_pages),
                stats,
                ocr_worker,
                progress_callback,
                temp_dir=temp_dir,
                progress_start=5,
                progress_band=render_band,
            )

        self._ocr_image_pages(
            pdf,
            positioned_image_positions,
            sum(len(imgs) for imgs in positioned_image_positions.values()),
            stats,
            ocr_worker,
            progress_callback,
            excluded_pages=excluded_pages,
            progress_start=5 + render_band,
            progress_band=pos_band,
        )

    def _process_mixed_content_pdf(
        self,
        input_pdf: Path,
        output_pdf: Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> ProcessingStats:
        """Process mixed content PDF (text + images)."""
        start_time = time.time()
        assembled_pdf = reserve_output_pdf(output_pdf.parent, "processing")
        try:
            stats = self._assemble_mixed_content_pdf(input_pdf, assembled_pdf, progress_callback)
            split_parts = self._finalize_output(assembled_pdf, output_pdf, stats, progress_callback)
        finally:
            assembled_pdf.unlink(missing_ok=True)
        stats.split_output_files = [str(part) for part in split_parts]

        self._calculate_final_stats(stats, start_time)
        # Set after the shared step, which divides an accumulated *sum* by the
        # region count. This pipeline never accumulated that sum, so every
        # mixed-content document reported a confidence of exactly zero; the
        # value here is already a mean and must not be divided again.
        stats.average_confidence = average_confidence(stats)

        if progress_callback:
            progress_callback(100, 100, _("Done!"))

        logger.info(f"Mixed content processing complete in {stats.processing_time_seconds:.1f}s")
        logger.info(f"Pages: {stats.pages_processed}, Text regions: {stats.total_text_regions}")
        return stats

    def _assemble_mixed_content_pdf(
        self,
        input_pdf: Path,
        assembled_pdf: Path,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> ProcessingStats:
        """Write the OCR'd PDF the output is finalized from, with the editor's changes."""
        import shutil

        stats = ProcessingStats()

        if progress_callback:
            progress_callback(0, 100, _("Analyzing PDF structure..."))

        image_positions = extract_image_positions(input_pdf)
        pdfimages_map, render_only_pages = parse_pdfimages_list(input_pdf)

        page_modifications = self.config.page_modifications
        if not image_positions and not pdfimages_map:
            logger.info("No images found in PDF. Copying original.")
            with pikepdf.open(input_pdf) as source_pdf:
                stats.pages_total = len(source_pdf.pages)
                if page_modifications:
                    _apply_page_modifications(source_pdf, page_modifications)
                    remove_pdfa_claim(source_pdf)
                    source_pdf.save(assembled_pdf)
                stats.pages_processed = len(source_pdf.pages)
            if not page_modifications:
                shutil.copy2(input_pdf, assembled_pdf)
            stats.output_notes.append(
                OutputNote(_("No images were found to read; the file keeps its own text."), False)
            )
            stats.full_text = self._extract_native_text(assembled_pdf).strip()
            return stats

        missed_pages = set(pdfimages_map.keys()) - set(image_positions.keys())
        with pikepdf.open(input_pdf) as pdf_scan:
            total_pages = len(pdf_scan.pages)
            render_candidates = _mixed_render_candidates(
                pdf_scan,
                image_positions,
                pdfimages_map,
                render_only_pages,
                self.config.max_image_megapixels,
            )
        stats.pages_total = total_pages

        total_images = sum(len(imgs) for imgs in image_positions.values())
        logger.info(
            f"Found {total_images} positioned image(s) across "
            f"{len(image_positions)} page(s), "
            f"{len(missed_pages)} unpositioned, "
            f"{len(render_only_pages)} only a render shows, "
            f"{len(render_candidates)} page(s) to render"
        )

        excluded_pages = omitted_pages(page_modifications)

        with staging_directory(Path(tempfile.gettempdir()), "bigocrpdf_mixed_") as temp_dir:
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
                with pikepdf.open(input_pdf, allow_overwriting_input=True) as pdf:
                    self._run_mixed_ocr_pass(
                        input_pdf,
                        pdf,
                        temp_dir,
                        image_positions,
                        render_candidates,
                        excluded_pages,
                        stats,
                        ocr_worker,
                        progress_callback,
                    )
                    self._raise_if_cancelled()

                    _apply_page_modifications(pdf, page_modifications)

                    if progress_callback:
                        progress_callback(90, 100, _("Saving PDF..."))
                    stats.pages_processed = len(pdf.pages)
                    remove_pdfa_claim(pdf)
                    pdf.save(assembled_pdf)
            finally:
                ocr_worker.close()
                self._original_images.clear()

        # Each page's own text and the OCR layers added to it, in page order.
        stats.full_text = self._extract_native_text(assembled_pdf).strip()
        return stats

    def _ocr_image_pages(
        self,
        pdf,
        image_positions: dict,
        total_images: int,
        stats: ProcessingStats,
        ocr_worker: Worker,
        progress_callback: Callable[[int, int, str], None] | None,
        excluded_pages: set[int] | None = None,
        progress_start: int = 10,
        progress_band: int = 80,
    ) -> None:
        """OCR all image-bearing pages, modifying the PDF in place."""
        enhance = self.config.enhance_embedded_images
        logger.info(f"Mixed content: enhance_embedded_images={enhance}")
        processed_images = 0
        _excluded = excluded_pages or set()

        for page_num in sorted(image_positions.keys()):
            processed_images += self._ocr_positioned_image_page(
                pdf,
                page_num,
                image_positions[page_num],
                processed_images,
                total_images,
                stats,
                ocr_worker,
                progress_callback,
                _excluded,
                progress_start,
                progress_band,
            )

    def _ocr_positioned_image_page(
        self,
        pdf,
        page_num: int,
        page_imgs: list[ImagePosition],
        processed_images: int,
        total_images: int,
        stats: ProcessingStats,
        ocr_worker: Worker,
        progress_callback: Callable[[int, int, str], None] | None,
        excluded_pages: set[int],
        progress_start: int,
        progress_band: int,
    ) -> int:
        self._raise_if_cancelled()
        if page_num in excluded_pages:
            logger.info(f"Page {page_num}: excluded from OCR, skipping ({len(page_imgs)} image(s))")
            return 0

        page = pdf.pages[page_num - 1]
        if not self._should_read_page(page, page_num, f"{len(page_imgs)} image(s)", stats):
            return 0
        if progress_callback:
            progress_callback(
                progress_start + int(progress_band * processed_images / max(total_images, 1)),
                100,
                _("OCR page {0}...").format(page_num),
            )

        frame = page_display_frame(page)
        start = PageReadStart.of(stats, page_num)
        written_back = set(self._original_images)
        text_commands, read = self._ocr_positioned_images(
            pdf, page, page_num, frame, page_imgs, stats, ocr_worker
        )
        if keeps_ocr_layer(page, page_num, stats, start):
            for objgen in set(self._original_images) - written_back:
                _restore_image(pdf.get_object(objgen), self._original_images.pop(objgen))
            return read
        self._add_page_text(pdf, page, page_num, frame, text_commands)
        return read

    def _should_read_page(self, page, page_num: int, what: str, stats: ProcessingStats) -> bool:
        """Whether to OCR the page: one with an OCR layer only when replacing it.

        ``what`` names the page's OCR source in the log.
        """
        if self.config.replace_existing_ocr or not page_has_ocr_text(page):
            return True
        logger.info(f"Page {page_num}: already has OCR text layer, skipping ({what})")
        stats.skipped_pages.add(page_num)
        return False

    @staticmethod
    def _add_page_text(
        pdf, page, page_num: int, frame: DisplayFrame, text_commands: list[str]
    ) -> None:
        """Lay the page's new text over it, laid out in ``frame``, in place of
        its whole earlier OCR layer.

        The layer goes only once the new text exists, so a page whose render
        could not be read keeps it.
        """
        if not text_commands:
            return
        if page_has_ocr_text(page):
            stripped = strip_invisible_text(page, pdf)
            logger.info(f"Page {page_num}: replaced {stripped} old OCR text block(s)")
        append_text_to_page(pdf, page, in_display_frame(frame, text_commands))

    def _ocr_positioned_images(
        self,
        pdf,
        page,
        page_num: int,
        frame: DisplayFrame,
        page_imgs: list[ImagePosition],
        stats: ProcessingStats,
        ocr_worker: Worker,
    ) -> tuple[list[str], int]:
        """The text commands read from the page's images, laid out in
        ``frame``, and the count of images they came from."""
        # A smaller one is likely an icon or a decoration.
        located = [
            img_pos
            for img_pos in page_imgs
            if min(img_pos.width, img_pos.height) >= MIN_IMAGE_BOX_SIZE_PX
        ]
        text_commands: list[str] = []
        read = 0
        for number, img_pos in enumerate(located, 1):
            try:
                image_commands = self._ocr_image_in_page(
                    img_pos,
                    pdf,
                    page,
                    page_num,
                    frame,
                    stats,
                    ocr_worker,
                    skip_preprocessing=not self.config.enhance_embedded_images,
                    image_of=(number, len(located)),
                )
            except InterruptedError:
                raise
            except Exception as e:
                logger.exception(f"Error processing image {img_pos.name} on page {page_num}")
                record_image_failure(stats, page_num, (number, len(located)), e)
                continue
            if image_commands:
                text_commands += image_commands
                read += 1
        return text_commands, read

    def _ocr_rendered_pages(
        self,
        input_pdf: Path,
        pdf: "pikepdf.Pdf",
        page_nums: list[int],
        stats: ProcessingStats,
        ocr_worker: Worker,
        progress_callback: Callable[[int, int, str], None] | None,
        temp_dir: str,
        progress_start: int = 5,
        progress_band: int = 80,
    ) -> None:
        """Render missed pages with pdftoppm and OCR the result.

        For pages whose images are inside nested Form XObjects (invisible
        to ``extract_image_positions``), we render the composited page at
        configured fallback DPI and add OCR text as an overlay.
        """

        render_dir = Path(temp_dir) / "rendered"
        render_dir.mkdir(exist_ok=True)

        for render_idx, page_num in enumerate(page_nums):
            self._ocr_rendered_page(
                input_pdf,
                pdf,
                page_num,
                render_idx,
                len(page_nums),
                render_dir,
                stats,
                ocr_worker,
                progress_callback,
                progress_start,
                progress_band,
            )

    def _ocr_rendered_page(
        self,
        input_pdf: Path,
        pdf,
        page_num: int,
        render_idx: int,
        total_render_pages: int,
        render_dir: Path,
        stats: ProcessingStats,
        ocr_worker: Worker,
        progress_callback: Callable[[int, int, str], None] | None,
        progress_start: int,
        progress_band: int,
    ) -> None:
        import cv2

        self._raise_if_cancelled()
        if page_num < 1 or page_num > len(pdf.pages):
            return
        page = pdf.pages[page_num - 1]
        if not self._should_read_page(page, page_num, "rendered", stats):
            return
        if progress_callback:
            progress_callback(
                progress_start + int(progress_band * render_idx / max(total_render_pages, 1)),
                100,
                _("OCR page {0} (rendered)...").format(page_num),
            )

        rendered_path = render_page_for_ocr(
            input_pdf,
            page_num,
            self.config.fallback_render_dpi,
            self.config.max_render_megapixels,
            render_dir,
        )
        img = None if rendered_path is None else cv2.imread(rendered_path)
        if rendered_path is not None:
            Path(rendered_path).unlink(missing_ok=True)
        if img is None:
            logger.warning(f"Page {page_num}: could not render the page for OCR")
            stats.failed_pages[page_num] = _("the page could not be rendered")
            return

        ocr_results = self._ocr_via_persistent(img, ocr_worker, stats, page_num)
        if not ocr_results:
            logger.debug(f"Page {page_num}: rendered — no OCR text found")
            return

        ocr_results = _prefer_native_text(
            input_pdf, page, page_num, ocr_results, (img.shape[1], img.shape[0])
        )
        self._append_rendered_page_ocr(pdf, page, page_num, img, ocr_results, stats)

    def _append_rendered_page_ocr(
        self,
        pdf,
        page,
        page_num: int,
        img,
        ocr_results,
        stats: ProcessingStats,
    ) -> None:
        # pdftoppm renders the MediaBox as the page is shown, /Rotate included.
        frame = page_display_frame(page)
        img_h, img_w = img.shape[:2]
        text_commands = create_text_layer_commands(
            ocr_results,
            0.0,
            0.0,
            frame.height,
            frame.width / img_w,
            frame.height / img_h,
        )
        self._add_page_text(pdf, page, page_num, frame, text_commands)
        record_ocr_page(
            stats,
            page_num,
            ocr_results,
            (img_w, img_h),
            self.config.dpi,
        )
        logger.info(f"Page {page_num}: rendered OCR — {len(ocr_results)} text regions")

    @staticmethod
    def _extract_native_text(input_pdf: Path, pages: set[int] | None = None) -> str:
        """Extract existing text from PDF using pdftotext.

        Uses plain mode (no -layout) for cleaner text flow, then
        post-processes with conservative reflow for mid-sentence joins.
        """
        try:
            result = run_confined(
                ["pdftotext", os.path.abspath(input_pdf), "-"], read=[input_pdf], timeout=60
            )
            if result.returncode != 0:
                return ""
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning(f"Could not extract native text: {e}")
            return ""

        text = result.stdout

        if pages is not None:
            selected = [
                pt for i, pt in enumerate(text.split("\f")) if (i + 1) in pages and pt.strip()
            ]
            if not selected:
                return ""
            text = "\f".join(selected)

        text = text.replace("\f", "\n\n")
        text = _reflow_text(text)
        return text
