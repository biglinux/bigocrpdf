"""PDF Processing Pipeline Mixin for ProfessionalPDFOCR."""

import io
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pikepdf

from bigocrpdf.services.ocr.backend_embedded_image_pipeline import (
    BackendEmbeddedImagePipelineMixin,
)
from bigocrpdf.services.ocr.backend_text_layer_geometry import (
    _extract_image_placements_from_pdf,
)
from bigocrpdf.services.ocr.config import OutputNote, ProcessingStats
from bigocrpdf.services.ocr.jbig2_encoder import jbig2enc_available
from bigocrpdf.services.ocr.ocr_document_pages import average_confidence
from bigocrpdf.services.ocr.pdf_assembly import (
    PageAction,
    PagePlan,
    convert_to_pdfa,
    merge_text_layer,
    remove_pdfa_claim,
)
from bigocrpdf.services.ocr.pdf_extractor import (
    get_page_image_encodings,
    get_pages_with_native_text,
)
from bigocrpdf.services.ocr.pipeline_chunked_ocr import ChunkedOCRMixin
from bigocrpdf.services.ocr.pipeline_mixed_content import MixedContentMixin
from bigocrpdf.services.ocr.rotation import (
    apply_editor_modifications as apply_editor_mods_to_rotations,
)
from bigocrpdf.services.ocr.rotation import (
    apply_final_rotation_to_pdf,
    extract_page_rotations,
)
from bigocrpdf.services.pdf_operations import page_groups_within_size
from bigocrpdf.utils.i18n import _, ngettext
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import open_pdf
from bigocrpdf.utils.temp_manager import reserve_output_pdf, staging_directory

# Catalog entries that address the source's pages, by reference or by index,
# and the tagged-PDF claim, which needs the page-bound structure tree.
_PAGE_BOUND_CATALOG_KEYS = frozenset(
    {
        "/Type",
        "/Pages",
        "/Outlines",
        "/Names",
        "/Dests",
        "/OpenAction",
        "/PageLabels",
        "/Threads",
        "/AcroForm",
        "/StructTreeRoot",
        "/MarkInfo",
    }
)


def _copy_document_properties(source: pikepdf.Pdf, part: pikepdf.Pdf) -> None:
    """Give a split part the source's info and every catalog entry not bound to its pages.

    Those carry the PDF/A claim (XMP), output intents, optional content,
    language and viewer settings.
    """
    shared = pikepdf.Dictionary(
        {key: value for key, value in source.Root.items() if key not in _PAGE_BOUND_CATALOG_KEYS}
    )
    for key, value in part.copy_foreign(source.make_indirect(shared)).items():
        part.Root[key] = value
    part.trailer.Info = part.copy_foreign(source.make_indirect(source.docinfo))


class BackendPipelineMixin(BackendEmbeddedImagePipelineMixin, ChunkedOCRMixin, MixedContentMixin):
    """Mixin providing PDF processing pipeline methods."""

    def _process_image_only_pdf(
        self,
        input_pdf: Path,
        output_pdf: Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> ProcessingStats:
        """Process a PDF where pages are just images (scanned).

        Architecture (memory-optimized):
        - A forkserver process pool for image preprocessing
        - One persistent OCR worker, so one copy of the models
        - Chunked extraction to minimize disk usage
        """
        from bigocrpdf.services.ocr.resource_manager import (
            compute_pipeline_config,
            detect_resources,
        )

        res_profile = detect_resources()
        pipe_cfg = compute_pipeline_config(res_profile, self.config.workers)

        logger.info(f"Processing image-only PDF: {input_pdf}")

        try:
            os.nice(19)
            logger.debug("Main process priority set to nice=19")
        except OSError:
            pass

        stats = ProcessingStats()
        start_time = time.time()

        output_dir = output_pdf.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        images_temp_dir = staging_directory(Path(tempfile.gettempdir()), "bigocrpdf_imgs_")
        merged_pdf: Path | None = None
        text_layer_pdf: Path | None = None

        try:
            images_dir = Path(images_temp_dir.name) / "chunk_imgs"
            images_dir.mkdir()
            worker_scratch_dir = Path(images_temp_dir.name) / "page_workers"
            worker_scratch_dir.mkdir()

            merged_pdf = reserve_output_pdf(output_dir, "processing")
            text_layer_pdf = reserve_output_pdf(output_dir, "textlayer")

            # Phase 1: Analyze PDF metadata
            ctx = self._analyze_pdf_metadata(input_pdf, stats, progress_callback)
            if ctx["total_pages"] == 0:
                return stats

            # Phase 2: Chunked extraction + preprocessing + OCR
            self._run_chunked_ocr_pipeline(
                input_pdf,
                text_layer_pdf,
                images_dir,
                worker_scratch_dir,
                ctx,
                pipe_cfg,
                res_profile,
                stats,
                progress_callback,
            )

            # Phase 3: Merge, post-process, finalize
            self._post_process_pdf(
                input_pdf, output_pdf, merged_pdf, text_layer_pdf, ctx, stats, progress_callback
            )

        except InterruptedError:
            logger.info("Processing cancelled by user")
            raise
        except Exception as e:
            logger.error(f"Error in image-only PDF processing: {e}")
            raise
        finally:
            try:
                images_temp_dir.cleanup()
            except OSError as error:
                logger.warning("Could not fully clean OCR scratch directory: %s", error)
            for temp_pdf in (merged_pdf, text_layer_pdf):
                try:
                    if temp_pdf is not None and temp_pdf.exists():
                        temp_pdf.unlink()
                except OSError:
                    pass

        self._calculate_final_stats(stats, start_time)

        if progress_callback:
            progress_callback(100, 100, _("Done!"))

        logger.info(f"Processing complete in {stats.processing_time_seconds:.1f}s")
        logger.info(
            f"Pages: {stats.pages_processed}, "
            f"Text regions: {stats.total_text_regions}, "
            f"Avg confidence: {stats.average_confidence:.2%}"
        )

        return stats

    def _analyze_pdf_metadata(
        self,
        input_pdf: Path,
        stats: ProcessingStats,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> dict[str, Any]:
        """Phase 1: Extract rotations, detect native text, and image encodings."""
        if progress_callback:
            progress_callback(0, 100, _("Analyzing PDF..."))

        page_rotations = extract_page_rotations(input_pdf)
        if self.config.page_modifications:
            page_rotations = apply_editor_mods_to_rotations(
                page_rotations, self.config.page_modifications
            )

        total_pages = len(page_rotations)
        stats.pages_total = total_pages

        placements = _extract_image_placements_from_pdf(input_pdf, page_count=total_pages)
        all_rotation_dicts = []
        for rot, placement in zip(page_rotations, placements, strict=True):
            image_rect = None
            if placement is not None:
                image_rect, rot.image_turn = placement
            all_rotation_dicts.append(
                {
                    "rotation": rot.original_pdf_rotation,
                    "mediabox": rot.mediabox,
                    "page_rotation": rot,
                    "image_rect": image_rect,
                }
            )
        native_text_pages: set[int] = set()
        if self.config.force_full_ocr:
            native_text_pages = get_pages_with_native_text(input_pdf, total_pages)
            if native_text_pages:
                logger.info(
                    f"PDF has {len(native_text_pages)} page(s) with native text "
                    f"that will be preserved: {sorted(native_text_pages)}"
                )

        page_encodings = get_page_image_encodings(input_pdf)
        bilevel_encs = {p for p, e in page_encodings.items() if e in ("jbig2", "ccitt")}
        if bilevel_encs:
            logger.info(
                f"Detected bilevel encoding on {len(bilevel_encs)} page(s): {sorted(bilevel_encs)}"
            )

        return {
            "total_pages": total_pages,
            "page_rotations": page_rotations,
            "all_rotation_dicts": all_rotation_dicts,
            "native_text_pages": native_text_pages,
            "page_encodings": page_encodings,
        }

    def _post_process_pdf(
        self,
        input_pdf: Path,
        output_pdf: Path,
        merged_pdf: Path,
        text_layer_pdf: Path,
        ctx: dict[str, Any],
        stats: ProcessingStats,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> None:
        """Phase 3: Merge text layer, bilevel optimize, apply editor mods, finalize."""
        page_rotations = ctx["page_rotations"]
        native_text_pages = ctx["native_text_pages"]
        page_plans = self._page_plans
        page_result_encodings = self._page_original_encodings

        # Merge text layer with original
        if progress_callback:
            progress_callback(85, 100, _("Merging text layer..."))

        stats.failed_pages.update(
            merge_text_layer(input_pdf, text_layer_pdf, merged_pdf, page_plans)
        )

        # OCR images within native text pages (editor-merged files)
        self._process_native_text_pages(merged_pdf, native_text_pages, stats, progress_callback)

        # Before the editor's deletions: the encodings and plans are numbered
        # by input page, as the merged PDF's pages are until then.
        self._optimize_bilevel_pages(
            merged_pdf, page_result_encodings, page_plans, stats, progress_callback
        )

        # Apply editor modifications
        start_page = 1
        if self.config.page_range:
            start_page = self.config.page_range[0]

        if self.config.page_modifications:
            apply_final_rotation_to_pdf(merged_pdf, page_rotations, start_page)

        split_parts = self._finalize_output(merged_pdf, output_pdf, stats, progress_callback)
        if split_parts:
            stats.split_output_files = [str(p) for p in split_parts]

    def _process_native_text_pages(
        self,
        merged_pdf: Path,
        native_text_pages: set[int],
        stats: ProcessingStats,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> None:
        if not native_text_pages or not merged_pdf.exists():
            return
        if progress_callback:
            progress_callback(87, 100, _("Processing text page images..."))
        self._ocr_native_text_page_images(merged_pdf, native_text_pages, stats, progress_callback)

        # The other pages' text layers are already in the OCR text.
        native_text = self._extract_native_text(merged_pdf, native_text_pages).strip()
        if not native_text:
            return
        stats.full_text = native_text + "\n\n" + stats.full_text if stats.full_text else native_text

    def _optimize_bilevel_pages(
        self,
        merged_pdf: Path,
        page_result_encodings: dict[int, str],
        page_plans: list[PagePlan],
        stats: ProcessingStats,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> None:
        # A redrawn page holds the one image the pipeline drew from the scan;
        # any other page keeps the original's images, its scan already bilevel.
        bilevel_pages = {
            page_num
            for page_num, plan in enumerate(page_plans, 1)
            if plan.action is PageAction.REDRAW
            and page_result_encodings.get(page_num) in ("jbig2", "ccitt")
        }
        force_bilevel = self.config.force_bilevel_compression
        if not self.config.enable_bilevel_compression or not (bilevel_pages or force_bilevel):
            return
        if progress_callback:
            progress_callback(88, 100, _("Optimizing image compression..."))
        from bigocrpdf.services.ocr.bilevel_optimizer import (
            optimize_bilevel_images,
        )

        pages = optimize_bilevel_images(
            merged_pdf,
            bilevel_pages,
            self.config.max_image_megapixels * 1_000_000,
            force_bilevel=force_bilevel,
            cancel_event=self.cancel_event,
        )
        if not pages:
            return
        # optimize_bilevel_images encodes CCITT G4 wherever jbig2enc is missing.
        if jbig2enc_available():
            note = ngettext(
                "{count} page re-encoded with JBIG2", "{count} pages re-encoded with JBIG2", pages
            ).format(count=pages)
        else:
            note = ngettext(
                "{count} page re-encoded with CCITT G4",
                "{count} pages re-encoded with CCITT G4",
                pages,
            ).format(count=pages)
        stats.output_notes.append(OutputNote(note, missing=False))

    def _finalize_output(
        self,
        merged_pdf: Path,
        output_pdf: Path,
        stats: ProcessingStats,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> list[Path]:
        """Finalize output PDF, optionally converting to PDF/A and splitting by size.

        Uses shutil.move when source and destination are on the same
        filesystem for near-instant transfer (rename), avoiding
        large temporary copies in /tmp.

        Args:
            merged_pdf: Path to merged PDF
            output_pdf: Path for final output PDF
            stats: Receives a note when the output could not be made PDF/A
            progress_callback: Optional progress callback

        Returns:
            List of split part paths if splitting occurred, empty list otherwise
        """
        import shutil

        not_pdfa = None
        if self.config.convert_to_pdfa:
            if progress_callback:
                progress_callback(90, 100, _("Converting to PDF/A..."))
            # PDF/A path sets /PageLayout inside convert_to_pdfa's careful save.
            not_pdfa = convert_to_pdfa(merged_pdf, output_pdf, self.config.page_layout)
            if not_pdfa is None:
                return self._split_if_over_limit(output_pdf, progress_callback, declared_pdfa=True)
        # A regular PDF is saved again only for a non-default /PageLayout;
        # otherwise it is an instant rename, which keeps a copied input whole.
        if self.config.page_layout != "default":
            from bigocrpdf.utils.pdf_utils import set_root_page_layout

            with open_pdf(merged_pdf) as pdf:
                remove_pdfa_claim(pdf)
                set_root_page_layout(pdf, self.config.page_layout)
                pdf.save(output_pdf)
            merged_pdf.unlink(missing_ok=True)
        else:
            shutil.move(str(merged_pdf), str(output_pdf))

        parts = self._split_if_over_limit(output_pdf, progress_callback, declared_pdfa=False)
        if not_pdfa is not None:
            note = _("Saved as a regular PDF, not PDF/A: {reason}")
            if not parts:
                # Only a file published as the input was keeps the input's claim.
                with open_pdf(output_pdf) as published:
                    if published.open_metadata().get("pdfaid:part"):
                        note = _(
                            "Left as it was, with its own PDF/A claim; not made PDF/A: {reason}"
                        )
            stats.output_notes.append(OutputNote(note.format(reason=not_pdfa), missing=False))
        return parts

    def _split_if_over_limit(
        self,
        output_pdf: Path,
        progress_callback: Callable[[int, int, str], None] | None,
        *,
        declared_pdfa: bool,
    ) -> list[Path]:
        """Split *output_pdf* into numbered parts when it exceeds the configured size limit.

        A part keeps a PDF/A claim only when this run declared it: a claim
        the input carried was not checked against the parts.
        """
        max_mb = self.config.max_file_size_mb
        if max_mb <= 0 or output_pdf.stat().st_size <= max_mb * 1024 * 1024:
            return []
        if progress_callback:
            progress_callback(92, 100, _("Splitting PDF by size limit..."))

        parts: list[Path] = []
        with open_pdf(output_pdf) as source_pdf:
            if len(source_pdf.pages) <= 1:
                logger.info(
                    f"PDF has only 1 page ({output_pdf.stat().st_size / 1024 / 1024:.1f} MB), "
                    f"cannot split further"
                )
                return []

            # Every part carries the document properties besides its pages.
            with pikepdf.new() as properties_only:
                _copy_document_properties(source_pdf, properties_only)
                measured = io.BytesIO()
                properties_only.save(measured)
            groups = page_groups_within_size(source_pdf, max_mb * 1024 * 1024 - measured.tell())
            for part_num, pages in enumerate(groups, start=1):
                part_path = output_pdf.with_name(
                    f"{output_pdf.stem}-{part_num:02d}{output_pdf.suffix}"
                )
                part_pdf = pikepdf.new()
                for idx in pages:
                    part_pdf.pages.append(source_pdf.pages[idx])
                _copy_document_properties(source_pdf, part_pdf)
                if not declared_pdfa:
                    remove_pdfa_claim(part_pdf)
                part_pdf.remove_unreferenced_resources()
                part_pdf.save(str(part_path), min_version=source_pdf.pdf_version)
                part_pdf.close()
                parts.append(part_path)
                logger.info(
                    f"Split part {part_num}: {len(pages)} pages, "
                    f"{part_path.stat().st_size / 1024 / 1024:.1f} MB"
                )

        # Remove the original oversized file
        if parts:
            output_pdf.unlink()
            logger.info(
                f"PDF split into {len(parts)} parts "
                f"(max {max_mb} MB each): {[p.name for p in parts]}"
            )
            return parts

        return []

    def _calculate_final_stats(self, stats: ProcessingStats, start_time: float) -> None:
        """Calculate final processing statistics.

        Args:
            stats: Stats object to update
            start_time: Processing start time
        """
        stats.processing_time_seconds = time.time() - start_time
        # From the recorded pages, which every reading path records; a sum one
        # path accumulates misses the regions another read.
        stats.average_confidence = average_confidence(stats)
