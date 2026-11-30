"""Error handling and edge case tests for PDF operations."""

import os
import tempfile
from pathlib import Path

import pikepdf
import pytest


def _create_test_pdf(path: str, num_pages: int = 3) -> str:
    """Create a minimal valid PDF for testing."""
    pdf = pikepdf.Pdf.new()
    for _ in range(num_pages):
        page = pikepdf.Page(
            pikepdf.Dictionary(
                Type=pikepdf.Name.Page,
                MediaBox=[0, 0, 612, 792],
            )
        )
        pdf.pages.append(page)
    pdf.save(path)
    return path


class TestPdfOperationsErrorHandling:
    """Error handling tests for pdf_operations module."""

    def test_split_nonexistent_file(self):
        from bigocrpdf.services.pdf_operations import split_by_pages

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            pytest.raises((FileNotFoundError, OSError)),
        ):
            split_by_pages("/nonexistent/file.pdf", tmpdir, pages_per_file=1)

    def test_extract_pages_arg_order(self):
        from bigocrpdf.services.pdf_operations import extract_pages

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "test.pdf")
            _create_test_pdf(pdf_path, num_pages=5)
            out_path = os.path.join(tmpdir, "out.pdf")
            extract_pages(pdf_path, out_path, [1, 3])
            assert os.path.exists(out_path)

    def test_rotate_preserves_page_count(self):
        from bigocrpdf.services.pdf_operations import rotate_pages

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "test.pdf")
            _create_test_pdf(pdf_path, num_pages=3)
            out_path = os.path.join(tmpdir, "rotated.pdf")
            rotate_pages(pdf_path, out_path, [1, 2, 3], angle=90)
            with pikepdf.Pdf.open(out_path) as pdf:
                assert len(pdf.pages) == 3


class TestPdfExtractorErrorHandling:
    """Error handling tests for pdf_extractor module."""

    def test_has_native_text_empty_pdf(self):
        from bigocrpdf.services.ocr.pdf_extractor import has_native_text

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "empty.pdf")
            _create_test_pdf(pdf_path, num_pages=1)
            result = has_native_text(Path(pdf_path))
            assert result is False  # Blank pages have no text

    def test_has_native_text_nonexistent_returns_false(self):
        from bigocrpdf.services.ocr.pdf_extractor import has_native_text

        # The function catches exceptions and returns False
        result = has_native_text(Path("/definitely/not/here.pdf"))
        assert result is False

    def test_null_content_entry_skipped(self, tmp_path: Path):
        """A /Contents array holding a dangling reference, beside a stream qpdf
        cannot decode, still has its readable stream checked."""
        from bigocrpdf.services.ocr.pdf_extractor import has_native_text

        source = tmp_path / "dangling.pdf"
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page()
            undecodable = pdf.make_stream(b"")
            undecodable.write(b"not zlib data", filter=pikepdf.Name.FlateDecode)
            typed = pdf.make_stream(b"BT /F1 12 Tf 10 10 Td (Typed) Tj ET")
            page.Contents = pikepdf.Array([undecodable, typed, None])
            pdf.save(source)

        assert has_native_text(source) is True

    def test_a_page_without_images_has_no_image_positions(self):
        from bigocrpdf.services.ocr.pdf_extractor import (
            extract_image_positions,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "empty.pdf")
            _create_test_pdf(pdf_path, num_pages=1)
            assert extract_image_positions(Path(pdf_path)) == {}


class TestCorruptPdfHandling:
    """Tests for handling corrupt/invalid PDFs."""

    def test_open_corrupt_file(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"This is not a PDF file at all")
            corrupt_path = f.name
        try:
            with pytest.raises(pikepdf.PdfError), pikepdf.Pdf.open(corrupt_path):
                pass
        finally:
            os.unlink(corrupt_path)

    def test_empty_file(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            empty_path = f.name
        try:
            with pytest.raises(pikepdf.PdfError), pikepdf.Pdf.open(empty_path):
                pass
        finally:
            os.unlink(empty_path)
