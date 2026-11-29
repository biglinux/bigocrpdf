import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import MagicMock, patch

import pikepdf
import pytest

from bigocrpdf.services.ocr.backend import OCRConfig, ProfessionalPDFOCR, failed_pages_message
from bigocrpdf.services.ocr.config import ProcessingStats
from bigocrpdf.services.ocr.pdf_assembly import KEEP_PAGE, PageAction, PagePlan, merge_text_layer
from bigocrpdf.services.ocr.pdf_extractor import Extraction


class TestBackendModifications(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)
        self.test_pdf = self.test_dir / "test.pdf"
        self.test_pdf.touch()

        self.config = OCRConfig()
        # Mock page modifications:
        # Page 1: Normal
        # Page 2: Deleted
        # Page 3: Rotated 90
        # Page 4: Rotated 180 (original was 0)
        self.config.page_modifications = [
            {"page_number": 2, "deleted": True, "rotation": 0},
            {"page_number": 3, "deleted": False, "rotation": 90},
            {"page_number": 4, "deleted": False, "rotation": 180},
        ]

        # Create backend instance (no heavy OCR engine to init)
        self.backend: Any = ProfessionalPDFOCR(self.config)

        # Mock dependencies
        self.backend.extractor = MagicMock()
        self.backend._finalize_output = MagicMock()
        self.backend._calculate_final_stats = MagicMock()
        self.backend._process_page_result = MagicMock(return_value=(0.95, KEEP_PAGE))
        worker = MagicMock(threads=4)
        worker.wait_ready.return_value = 3
        worker.gpu_fallback = {}
        worker.recognize.return_value = {"boxes": None}
        self.backend._start_ocr_worker = MagicMock(return_value=worker)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_renderer_receives_full_ocr_config(self):
        assert self.backend.renderer.config is self.config

    def test_process_image_only_pdf_modifications(self):
        """Test chunked pipeline applies editor modifications correctly.

        Verifies:
        - Extractor is called with page_range chunks
        - Deleted pages have None img_path in work items
        - apply_final_rotation_to_pdf is invoked
        - Overlay/merge and finalize are called
        """
        input_pdf = self.test_pdf
        output_pdf = self.test_dir / "out.pdf"

        dummy_images = [self.test_dir / f"img_{i}.png" for i in range(1, 5)]

        def extract_chunk(*_args, page_range, **_kwargs):
            start, end = page_range
            return Extraction(dummy_images[start - 1 : end])

        self.backend.extractor.extract.side_effect = extract_chunk

        from bigocrpdf.services.ocr.rotation import PageRotation

        original_rotations = [
            PageRotation(page_number=i, original_pdf_rotation=0, mediabox=[0, 0, 595, 842])
            for i in range(1, 5)
        ]

        with (
            patch(
                "bigocrpdf.services.ocr.backend_pipeline.extract_page_rotations",
                return_value=original_rotations,
            ),
            patch(
                "bigocrpdf.services.ocr.resource_manager.adjust_chunk_size",
                return_value=4,
            ),
            patch(
                "bigocrpdf.services.ocr.backend_pipeline.apply_final_rotation_to_pdf",
            ) as mock_apply_final,
            patch(
                "bigocrpdf.services.ocr.backend_pipeline.merge_text_layer", return_value={}
            ) as merge,
        ):
            self.backend._process_image_only_pdf(input_pdf, output_pdf)

        # Verify extractor was called (chunked extraction)
        self.assertTrue(self.backend.extractor.extract.called)

        # Verify _process_page_result was called for each page
        # (4 pages total; deleted page 2 gets a None img_path)
        self.assertEqual(self.backend._process_page_result.call_count, 4)

        # Check that page 2 was passed with None img_path (deleted)
        all_work_items = []
        for call in self.backend._process_page_result.call_args_list:
            work_item = call[0][2]  # 3rd positional arg is work_item
            all_work_items.append(work_item)

        # Page 2 should have img_path=None (deleted)
        page2_item = next(w for w in all_work_items if w["page_num"] == 2)
        self.assertIsNone(page2_item["img_path"])

        # Pages 1, 3, 4 should have valid img_path
        for page_num in [1, 3, 4]:
            item = next(w for w in all_work_items if w["page_num"] == page_num)
            self.assertIsNotNone(item["img_path"])

        merge.assert_called_once()
        assert merge.call_args.args[3] == [KEEP_PAGE] * 4

        # Verify apply_final_rotation_to_pdf was called
        mock_apply_final.assert_called_once()

        # Verify finalize was called
        self.backend._finalize_output.assert_called_once()


def _backend_reporting(failed_pages: dict[int, str], pages_total: int) -> ProfessionalPDFOCR:
    backend = ProfessionalPDFOCR(OCRConfig())
    backend._process_image_only_pdf = MagicMock(
        return_value=ProcessingStats(pages_total=pages_total, failed_pages=failed_pages)
    )
    return backend


def test_unread_pages_go_out_reported(tmp_path: Path) -> None:
    source = tmp_path / "in.pdf"
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page()
    pdf.save(source)
    failed = {4: "worker crashed", 2: "plan truncated", 7: "plan truncated"}

    stats = _backend_reporting(failed, pages_total=8).process(source, tmp_path / "out.pdf")

    assert stats.failed_pages == failed
    assert failed_pages_message(stats.failed_pages).splitlines() == [
        "Pages 2, 7 could not be read: plan truncated",
        "Page 4 could not be read: worker crashed",
    ]


def test_no_page_read_fails_the_job(tmp_path: Path) -> None:
    source = tmp_path / "in.pdf"
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page()
    pdf.save(source)

    backend = _backend_reporting({1: "worker crashed", 2: "worker crashed"}, pages_total=2)

    with pytest.raises(RuntimeError, match="Pages 1, 2 could not be read: worker crashed"):
        backend.process(source, tmp_path / "out.pdf")


@pytest.mark.parametrize(
    ("content", "refused"),
    [(b"", True), (b"BT /F1 12 Tf 3 Tr 72 700 Td (KEPTWORDS) Tj ET", False)],
    ids=["blank", "earlier OCR"],
)
def test_unread_document_refused_without_text(
    tmp_path: Path, content: bytes, refused: bool
) -> None:
    """Every page failing refuses the document only when none holds text."""
    source = tmp_path / "in.pdf"
    output = tmp_path / "out.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page()
    page.Resources = pikepdf.Dictionary(
        Font=pikepdf.Dictionary(
            F1=pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
            )
        )
    )
    page.Contents = pdf.make_stream(content)
    pdf.save(source)
    backend = _backend_reporting({1: "worker crashed"}, pages_total=1)
    stats = backend._process_image_only_pdf.return_value

    def process_pages(_source: Path, written: Path, *_args) -> ProcessingStats:
        written.write_bytes(source.read_bytes())
        return stats

    backend._process_image_only_pdf.side_effect = process_pages

    if refused:
        with pytest.raises(RuntimeError, match="Page 1 could not be read"):
            backend.process(source, output)
    else:
        assert backend.process(source, output).failed_pages == {1: "worker crashed"}


def test_excluded_pages_leave_failures_fatal(tmp_path: Path) -> None:
    source = tmp_path / "in.pdf"
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page()
    pdf.save(source)
    backend = _backend_reporting({1: "worker crashed"}, pages_total=2)
    backend.config.page_modifications = [{"page_number": 2, "included_for_ocr": False}]

    with pytest.raises(RuntimeError, match="Page 1 could not be read"):
        backend.process(source, tmp_path / "out.pdf")


def test_processing_temp_paths_do_not_follow_predictable_symlinks(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP", encoding="utf-8")
    predictable_paths = [
        tmp_path / ".out_processing.pdf",
        tmp_path / ".out_textlayer.pdf",
    ]
    for predictable_path in predictable_paths:
        predictable_path.symlink_to(victim)

    backend = ProfessionalPDFOCR(OCRConfig())
    backend._analyze_pdf_metadata = MagicMock(return_value={"total_pages": 1})
    backend._run_chunked_ocr_pipeline = MagicMock()
    backend._post_process_pdf = MagicMock()
    backend._calculate_final_stats = MagicMock()

    backend._process_image_only_pdf(tmp_path / "input.pdf", tmp_path / "out.pdf")

    text_layer_path = backend._run_chunked_ocr_pipeline.call_args.args[1]
    worker_scratch_path = backend._run_chunked_ocr_pipeline.call_args.args[3]
    post_process_args = backend._post_process_pdf.call_args.args
    merged_path = post_process_args[2]
    assert text_layer_path not in predictable_paths
    assert merged_path not in predictable_paths
    assert text_layer_path != merged_path
    assert not text_layer_path.exists()
    assert not merged_path.exists()
    assert not worker_scratch_path.exists()
    assert victim.read_text(encoding="utf-8") == "KEEP"
    assert all(path.is_symlink() for path in predictable_paths)


def test_unreadable_page_is_a_failed_page() -> None:
    stats = ProcessingStats()
    canvas = MagicMock()

    ProfessionalPDFOCR(OCRConfig())._process_page_result(
        canvas,
        {"page_num": 2, "success": False, "skipped": True},
        {"img_path": None, "unreadable": "too large to render"},
        [],
        2,
        stats,
    )

    assert stats.failed_pages == {2: "too large to render"}
    canvas.showPage.assert_called_once()


def test_undecodable_page_names_its_cause() -> None:
    stats = ProcessingStats()

    ProfessionalPDFOCR(OCRConfig())._process_page_result(
        MagicMock(),
        {"page_num": 3, "error": "the page image could not be decoded", "undecodable": True},
        {"img_path": "page.jpg"},
        [],
        3,
        stats,
    )

    assert stats.failed_pages == {3: "Unsupported or corrupted image file."}


def _jpeg(pdf: pikepdf.Pdf, bilevel: bool) -> pikepdf.Stream:
    """A 200x200 JPEG: black bars on white as a rebuilt scan, else a color photo."""
    import io

    import numpy as np
    from PIL import Image

    if bilevel:
        pixels = np.full((200, 200, 3), 255, dtype=np.uint8)
        pixels[40:60, 20:180] = 0
        pixels[100:120, 20:140] = 0
    else:
        pixels = np.zeros((200, 200, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.linspace(0, 255, 200, dtype=np.uint8)
        pixels[:, :, 1] = 128
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, "JPEG", quality=95)
    return pdf.make_stream(
        data.getvalue(),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=200,
        Height=200,
        BitsPerComponent=8,
        ColorSpace=pikepdf.Name.DeviceRGB,
        Filter=pikepdf.Name.DCTDecode,
    )


def _merged_pdf(path: Path, pages: list[dict[str, pikepdf.Stream]]) -> None:
    """Write a PDF whose pages draw the given images, each over the whole page."""
    with pikepdf.Pdf.new() as pdf:
        for images in pages:
            page = pdf.add_blank_page(page_size=(200, 200))
            built = {f"/{name}": build(pdf) for name, build in images.items()}
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(built))
            drawn = b" ".join(f"q 200 0 0 200 0 0 cm {name} Do Q".encode() for name in built)
            page.Contents = pdf.make_stream(drawn)
        pdf.save(path)


def _post_process(
    tmp_path: Path, config: OCRConfig, redrawn: list[bool], encodings: dict[int, str]
) -> Path:
    """Run the post-processing phase over the merged PDF already at merged.pdf."""
    from bigocrpdf.services.ocr.rotation import PageRotation, apply_editor_modifications

    backend: Any = ProfessionalPDFOCR(config)
    backend._page_plans = [
        PagePlan(PageAction.REDRAW) if page_redrawn else PagePlan(PageAction.OVERLAY)
        for page_redrawn in redrawn
    ]
    backend._page_original_encodings = encodings
    backend._finalize_output = MagicMock(return_value=[])
    rotations = apply_editor_modifications(
        [PageRotation(page_number=number) for number in range(1, len(redrawn) + 1)],
        config.page_modifications,
    )
    merged = tmp_path / "merged.pdf"
    ctx = {"page_rotations": rotations, "native_text_pages": set()}
    with (
        patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False),
        patch("bigocrpdf.services.ocr.backend_pipeline.merge_text_layer", return_value={}),
    ):
        backend._post_process_pdf(
            tmp_path / "in.pdf",
            tmp_path / "out.pdf",
            merged,
            tmp_path / "text.pdf",
            ctx,
            ProcessingStats(),
            None,
        )
    return merged


def _filters(path: Path) -> list[dict[str, str]]:
    with pikepdf.open(path) as pdf:
        return [
            {str(name): str(image.Filter) for name, image in page.Resources.XObject.items()}
            for page in pdf.pages
        ]


def test_photo_beside_fax_scan_keeps_color(tmp_path: Path) -> None:
    """On a page kept from a fax original, only the pipeline's own image is re-encoded."""

    def fax(pdf: pikepdf.Pdf) -> pikepdf.Stream:
        return pdf.make_stream(
            b"\0" * 64,
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=200,
            Height=200,
            BitsPerComponent=1,
            ColorSpace=pikepdf.Name.DeviceGray,
            Filter=pikepdf.Name.CCITTFaxDecode,
        )

    _merged_pdf(
        tmp_path / "merged.pdf",
        [
            {"Scan": fax, "Photo": lambda pdf: _jpeg(pdf, False)},
            {"Page": lambda pdf: _jpeg(pdf, True)},
        ],
    )

    merged = _post_process(tmp_path, OCRConfig(), [False, True], {1: "ccitt", 2: "ccitt"})

    assert _filters(merged) == [
        {"/Scan": "/CCITTFaxDecode", "/Photo": "/DCTDecode"},
        {"/Page": "/CCITTFaxDecode"},
    ]


def test_deleted_page_leaves_later_photo_alone(tmp_path: Path) -> None:
    """Encodings are keyed by input page; deleting page 1 must not shift them."""
    photo = {"Im0": lambda pdf: _jpeg(pdf, False)}
    _merged_pdf(tmp_path / "merged.pdf", [photo, {"Im0": lambda pdf: _jpeg(pdf, True)}, photo])
    config = OCRConfig()
    config.page_modifications = [{"page_number": 1, "deleted": True}]

    merged = _post_process(tmp_path, config, [False, True, False], {2: "jbig2"})

    assert _filters(merged) == [{"/Im0": "/CCITTFaxDecode"}, {"/Im0": "/DCTDecode"}]


def test_excluded_page_left_out(tmp_path: Path) -> None:
    """Guards: regression: a page the editor excludes from OCR is not
    published, as a deleted one is not."""
    _typed_pdf(tmp_path / "merged.pdf", ["KEPTWORD", "EXCLUDEDWORD", "LASTWORD"])
    config = OCRConfig()
    config.page_modifications = [{"page_number": 2, "included_for_ocr": False}]

    merged = _post_process(tmp_path, config, [False, False, False], {})

    with pikepdf.open(merged) as result:
        assert len(result.pages) == 2
    assert ["KEPTWORD" in _page_text(merged, 1), "LASTWORD" in _page_text(merged, 2)] == [
        True,
        True,
    ]


def _typed_pdf(path: Path, words: list[str]) -> None:
    """Write a PDF with one page of visible Helvetica text per word."""
    with pikepdf.Pdf.new() as pdf:
        for word in words:
            page = pdf.add_blank_page(page_size=(200, 200))
            page.Resources = pikepdf.Dictionary(
                Font=pikepdf.Dictionary(
                    F1=pikepdf.Dictionary(
                        Type=pikepdf.Name.Font,
                        Subtype=pikepdf.Name.Type1,
                        BaseFont=pikepdf.Name.Helvetica,
                    )
                )
            )
            page.Contents = pdf.make_stream(f"BT /F1 12 Tf 20 100 Td ({word}) Tj ET".encode())
        pdf.save(path)


def _page_text(path: Path, page: int) -> str:
    import subprocess

    result = subprocess.run(
        ["pdftotext", "-f", str(page), "-l", str(page), str(path), "-"],
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=10,
    )
    return result.stdout


def test_kept_page_comes_from_original(tmp_path: Path) -> None:
    """A page planned to stay (typed, failed) comes from the original beside a redrawn one."""
    original = tmp_path / "in.pdf"
    layer = tmp_path / "text.pdf"
    _typed_pdf(original, ["SCANWORD", "NATIVEWORD"])
    _merged_pdf(layer, [{"Page": lambda pdf: _jpeg(pdf, True)}, {}])
    merged = tmp_path / "merged.pdf"

    unmerged = merge_text_layer(
        original, layer, merged, [PagePlan(PageAction.REDRAW, pikepdf.Matrix()), KEEP_PAGE]
    )

    assert unmerged == {}
    assert "SCANWORD" not in _page_text(merged, 1)
    assert "NATIVEWORD" in _page_text(merged, 2)
    with pikepdf.open(merged) as result:
        assert list(result.pages[0].Resources.XObject.keys()) == ["/Page"]


@pytest.mark.parametrize(("jbig2", "encoding"), [(False, "CCITT G4"), (True, "JBIG2")])
def test_bilevel_note_counts_pages_by_encoding(tmp_path: Path, jbig2: bool, encoding: str) -> None:
    """The note counts the pages re-encoded, one holding two images here, and
    names the encoding they got."""
    merged = tmp_path / "merged.pdf"
    _merged_pdf(merged, [{"A": lambda pdf: _jpeg(pdf, True), "B": lambda pdf: _jpeg(pdf, True)}])
    backend: Any = ProfessionalPDFOCR(OCRConfig(force_bilevel_compression=True))
    stats = ProcessingStats()

    with (
        patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=jbig2),
        patch("bigocrpdf.services.ocr.backend_pipeline.jbig2enc_available", return_value=jbig2),
        patch("bigocrpdf.services.ocr.bilevel_optimizer.encode_jbig2", return_value=b"\0" * 16),
    ):
        backend._optimize_bilevel_pages(merged, {}, [PagePlan(PageAction.OVERLAY)], stats, None)

    assert [note.text for note in stats.output_notes] == [f"1 page re-encoded with {encoding}"]


def test_confidence_averages_every_recorded_region() -> None:
    """A scanned page read as 0.9 and 0.8 and a typed page's image read as
    0.7 average 0.8, whichever path read each region."""
    from bigocrpdf.services.ocr.config import OCRResult
    from bigocrpdf.services.ocr.ocr_document_pages import record_ocr_page

    def read(*confidences: float) -> list[OCRResult]:
        return [OCRResult("word", [], confidence) for confidence in confidences]

    backend: Any = ProfessionalPDFOCR(OCRConfig())
    stats = ProcessingStats()
    record_ocr_page(stats, 1, read(0.9, 0.8), (100, 100), 300)
    # The chunked pages' sum of confidences, which their path accumulates.
    stats.average_confidence = 1.7
    record_ocr_page(stats, 2, read(0.7), (100, 100), 300)

    backend._calculate_final_stats(stats, 0.0)

    assert stats.average_confidence == pytest.approx(0.8)


def test_merged_file_text_holds_each_page_once(tmp_path: Path) -> None:
    """The scanned page's text layer is already in the OCR text; only typed pages are added."""
    merged = tmp_path / "merged.pdf"
    _typed_pdf(merged, ["ZEBRAQUOTA", "NATIVEWORD"])
    backend: Any = ProfessionalPDFOCR(OCRConfig())
    backend._ocr_native_text_page_images = MagicMock()
    stats = ProcessingStats(full_text="ZEBRAQUOTA\n\n")

    backend._process_native_text_pages(merged, {2}, stats, None)

    assert stats.full_text.count("ZEBRAQUOTA") == 1
    assert stats.full_text.count("NATIVEWORD") == 1


def _add_large_pages(pdf: pikepdf.Pdf, kib: int = 600) -> None:
    """Add three pages of ``kib`` KiB each; at 600, a 1 MB limit splits them one per part."""
    import os

    for _ in range(3):
        page = pdf.add_blank_page(page_size=(200, 200))
        noise = pdf.make_stream(
            os.urandom(kib * 1024),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=1,
            Height=1,
            BitsPerComponent=8,
            ColorSpace=pikepdf.Name.DeviceGray,
        )
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=noise))
        page.Contents = pdf.make_stream(b"/Im0 Do")


def test_split_parts_count_their_document_properties(tmp_path: Path) -> None:
    """Every part carries the catalog entries not bound to pages; the size
    limit holds with them."""
    import os

    merged = tmp_path / "merged.pdf"
    with pikepdf.Pdf.new() as pdf:
        _add_large_pages(pdf, kib=400)
        pdf.Root.PieceInfo = pdf.make_stream(os.urandom(300 * 1024))
        pdf.save(merged)
    config = OCRConfig()
    config.max_file_size_mb = 1
    output = tmp_path / "out.pdf"

    parts = ProfessionalPDFOCR(config)._finalize_output(merged, output, ProcessingStats(), None)

    assert parts
    assert all(Path(part).stat().st_size <= 1024 * 1024 for part in parts)


def test_split_pdfa_parts_stay_pdfa(tmp_path: Path) -> None:
    """Each part of a PDF/A output split by size keeps the claim, intents, layout and info."""
    merged = tmp_path / "merged.pdf"
    with pikepdf.Pdf.new() as pdf:
        _add_large_pages(pdf)
        pdf.docinfo["/Title"] = "Survey"
        pdf.save(merged)
    config = OCRConfig()
    config.convert_to_pdfa = True
    config.page_layout = "two_page"
    config.max_file_size_mb = 1
    output = tmp_path / "out.pdf"

    parts = ProfessionalPDFOCR(config)._finalize_output(merged, output, ProcessingStats(), None)

    assert len(parts) == 3
    for part in parts:
        with pikepdf.open(part) as result:
            assert result.open_metadata()["pdfaid:part"] == "2"
            assert "/OutputIntents" in result.Root
            assert result.Root.PageLayout == pikepdf.Name.TwoColumnLeft
            assert str(result.docinfo["/Title"]) == "Survey"


def test_split_parts_keep_document_settings(tmp_path: Path) -> None:
    """Parts keep the catalog entries not bound to pages, in whatever form the source has them."""
    merged = tmp_path / "merged.pdf"
    with pikepdf.Pdf.new() as pdf:
        _add_large_pages(pdf)
        notes = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.OCG, Name="Notes"))
        pdf.Root.OCProperties = pikepdf.Dictionary(
            OCGs=pikepdf.Array([notes]),
            D=pikepdf.Dictionary(OFF=pikepdf.Array([notes])),
        )
        pdf.Root.Lang = pikepdf.String("pt-BR")
        pdf.Root.ViewerPreferences = pikepdf.Dictionary(DisplayDocTitle=True)
        # A string where the specification asks for a name: kept as the source has it.
        pdf.Root.PageLayout = pikepdf.String("TwoColumnLeft")
        pdf.Root.PageLabels = pikepdf.Dictionary(
            Nums=pikepdf.Array([0, pikepdf.Dictionary(S=pikepdf.Name.r)])
        )
        pdf.save(merged)
    config = OCRConfig()
    config.max_file_size_mb = 1

    parts = ProfessionalPDFOCR(config)._finalize_output(
        merged, tmp_path / "out.pdf", ProcessingStats(), None
    )

    assert len(parts) == 3
    for part in parts:
        with pikepdf.open(part) as result:
            optional_content = result.Root.OCProperties
            assert optional_content.D.OFF[0].objgen == optional_content.OCGs[0].objgen
            assert str(optional_content.OCGs[0].Name) == "Notes"
            assert str(result.Root.Lang) == "pt-BR"
            assert result.Root.ViewerPreferences.DisplayDocTitle
            assert str(result.Root.PageLayout) == "TwoColumnLeft"
            # Labels count from the source's first page, not the part's.
            assert "/PageLabels" not in result.Root


@pytest.mark.parametrize("key", ["/Outlines", "/AcroForm", "/StructTreeRoot"])
def test_split_parts_drop_page_bound_entries(tmp_path: Path, key: str) -> None:
    """Guards: regression: outlines, form fields and the structure tree point
    at the source's pages; a part that kept them would hold references to
    pages it lacks."""
    merged = tmp_path / "merged.pdf"
    with pikepdf.Pdf.new() as pdf:
        _add_large_pages(pdf)
        first = pdf.pages[0].obj
        pdf.Root[key] = {
            "/Outlines": pikepdf.Dictionary(
                Type=pikepdf.Name.Outlines,
                First=pdf.make_indirect(
                    pikepdf.Dictionary(Title="Start", Dest=pikepdf.Array([first, pikepdf.Name.Fit]))
                ),
            ),
            "/AcroForm": pikepdf.Dictionary(
                Fields=pikepdf.Array(
                    [pdf.make_indirect(pikepdf.Dictionary(FT=pikepdf.Name.Tx, P=first, T="Name"))]
                )
            ),
            "/StructTreeRoot": pikepdf.Dictionary(
                Type=pikepdf.Name.StructTreeRoot,
                K=pdf.make_indirect(pikepdf.Dictionary(S=pikepdf.Name.P, Pg=first)),
            ),
        }[key]
        pdf.save(merged)
    config = OCRConfig()
    config.max_file_size_mb = 1

    parts = ProfessionalPDFOCR(config)._finalize_output(
        merged, tmp_path / "out.pdf", ProcessingStats(), None
    )

    assert len(parts) == 3
    for part in parts:
        with pikepdf.open(part) as result:
            assert key not in result.Root


@pytest.mark.parametrize(
    ("annotation_map", "keeps_link"), [(pikepdf.Matrix(), True), (None, False)]
)
def test_standalone_page_keeps_document_references(
    tmp_path: Path, annotation_map: pikepdf.Matrix | None, keeps_link: bool
) -> None:
    """A page redrawn from its processed image stays the page bookmarks point at.

    Its links follow the plan's map, or go without one; the old drawing goes.
    """
    original = tmp_path / "in.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 200))
        page.Rotate = 90
        page.Contents = pdf.make_stream(b"% ORIGINALDRAWING")
        link = pikepdf.Dictionary(
            Type=pikepdf.Name.Annot,
            Subtype=pikepdf.Name.Link,
            Rect=pikepdf.Array([0, 0, 50, 50]),
            A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String("https://example.org")),
        )
        page.Annots = pdf.make_indirect(pikepdf.Array([pdf.make_indirect(link)]))
        with pdf.open_outline() as outline:
            outline.root.append(pikepdf.OutlineItem("Chapter", 0))
        pdf.docinfo["/Title"] = "Survey"
        pdf.save(original)
    layer = tmp_path / "text.pdf"
    _merged_pdf(layer, [{"Page": lambda pdf: _jpeg(pdf, True)}])
    merged = tmp_path / "merged.pdf"

    unmerged = merge_text_layer(
        original, layer, merged, [PagePlan(PageAction.REDRAW, annotation_map)]
    )

    assert unmerged == {}
    with pikepdf.open(merged) as result:
        page = result.pages[0]
        assert list(page.Resources.XObject.keys()) == ["/Page"]
        assert page.obj.get("/Rotate", 0) == 0
        assert result.Root.Outlines.First.Dest[0].objgen == page.objgen
        assert str(result.docinfo["/Title"]) == "Survey"
        assert ("/Annots" in page.obj) is keeps_link
        drawings = [
            obj
            for obj in result.objects
            if isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") != pikepdf.Name.Image
        ]
        assert not any(b"ORIGINALDRAWING" in drawing.read_bytes() for drawing in drawings)


def test_size_split_parts_stay_within_the_limit(tmp_path: Path) -> None:
    """Pages sharing one resource dictionary take only their own image into a part."""
    import os

    merged = tmp_path / "merged.pdf"
    with pikepdf.Pdf.new() as pdf:
        images = {
            f"/Im{index}": pdf.make_stream(
                os.urandom(600 * 1024),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=1,
                Height=1,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
            )
            for index in range(3)
        }
        resources = pdf.make_indirect(pikepdf.Dictionary(XObject=pikepdf.Dictionary(images)))
        for index in range(3):
            page = pdf.add_blank_page(page_size=(200, 200))
            page.obj.Resources = resources
            page.Contents = pdf.make_stream(f"/Im{index} Do".encode())
        pdf.save(merged)
    config = OCRConfig()
    config.max_file_size_mb = 1

    parts = ProfessionalPDFOCR(config)._finalize_output(
        merged, tmp_path / "out.pdf", ProcessingStats(), None
    )

    assert len(parts) == 3
    assert all(part.stat().st_size < 1024 * 1024 for part in parts)
