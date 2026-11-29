"""The contract between ProfessionalPDFOCR and the pipeline mixins it is built from."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable
    from pathlib import Path

    import numpy as np
    import pikepdf
    from reportlab.pdfgen import canvas

    from bigocrpdf.services.ocr.config import OCRConfig, OCRResult, ProcessingStats
    from bigocrpdf.services.ocr.pdf_assembly import DisplayFrame, PagePlan
    from bigocrpdf.services.ocr.pdf_extractor import PDFImageExtractor
    from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
    from bigocrpdf.services.ocr.ppocr_native import Worker
    from bigocrpdf.services.ocr.preprocessor import ImagePreprocessor
    from bigocrpdf.services.ocr.renderer import TextLayerRenderer
    from bigocrpdf.services.ocr.text_formatting_controller import TextFormattingController


class OCRJobHost:
    """The job state and the steps one mixin calls in another.

    ProfessionalPDFOCR or one of its mixins sets or defines each; the
    declarations exist for the type checker alone, so a definition that drifts
    from its declaration is a type error and the class adds nothing at run time.
    """

    if TYPE_CHECKING:
        config: OCRConfig
        cancel_event: threading.Event
        extractor: PDFImageExtractor
        image_decoder: PdfImageDecoder
        _original_images: dict[tuple[int, int], pikepdf.Object]
        preprocessor: ImagePreprocessor
        renderer: TextLayerRenderer
        _text_formatting: TextFormattingController

        def _raise_if_cancelled(self) -> None: ...

        def _start_ocr_worker(self, threads: int | None = None) -> Worker: ...

        def _process_page_result(
            self,
            c: canvas.Canvas,
            result: dict,
            work_item: dict,
            page_rotations: list[dict],
            page_num: int,
            stats: ProcessingStats,
        ) -> tuple[float, PagePlan]: ...

        @staticmethod
        def _ocr_via_persistent(
            image: np.ndarray,
            ocr_worker: Worker,
            stats: ProcessingStats,
            page_num: int,
            image_of: tuple[int, int] = (1, 1),
        ) -> list[OCRResult]: ...

        def _ocr_image_in_page(
            self,
            img_pos,
            source_pdf: Path | None,
            page: pikepdf.Page,
            page_num: int,
            frame: DisplayFrame,
            stats: ProcessingStats,
            ocr_worker: Worker,
            skip_preprocessing: bool = False,
            image_of: tuple[int, int] = (1, 1),
        ) -> list[str]: ...

        def _calculate_final_stats(self, stats: ProcessingStats, start_time: float) -> None: ...

        def _finalize_output(
            self,
            merged_pdf: Path,
            output_pdf: Path,
            stats: ProcessingStats,
            progress_callback: Callable[[int, int, str], None] | None,
        ) -> list[Path]: ...
