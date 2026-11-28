"""A PDF whose file name is not valid UTF-8 reads, OCRs and saves like any other.

Old archives and shares mounted with the wrong encoding give such names; the
byte that is not UTF-8 reaches Python as a lone surrogate.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pikepdf
from PIL import Image, ImageDraw

from bigocrpdf.cli import main
from bigocrpdf.services.ocr.backend import ProfessionalPDFOCR
from bigocrpdf.ui.pdf_editor.page_model import PDFDocument
from bigocrpdf.ui.pdf_editor.page_operations import publish_changes_to_pdf
from tests.positional_oracle import extract_words, requires_pdftotext


def _undecodable(folder: Path, stem: bytes) -> Path:
    return folder / os.fsdecode(stem + b"\xff.pdf")


def _scan(path: Path) -> Path:
    """A one-page PDF holding only a scanned image."""
    image = Image.new("L", (600, 300), 255)
    ImageDraw.Draw(image).rectangle((40, 40, 400, 80), fill=0)
    # Pillow would write the file name as the title, which UTF-16 cannot hold.
    image.save(path, "PDF", resolution=150.0, title="scan")
    return path


def test_info_reads_undecodable_name(tmp_path: Path, capsys) -> None:
    source = _scan(_undecodable(tmp_path, b"scan"))

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["info", str(source)])

    assert status == 0
    assert "Pages:     1" in capsys.readouterr().out


@requires_pdftotext
def test_ocr_reads_and_writes_undecodable_names(tmp_path: Path) -> None:
    source = _scan(_undecodable(tmp_path, b"scan"))
    output = _undecodable(tmp_path, b"searchable")
    # The OCR worker's reply for every page: one line, in image pixels.
    worker = MagicMock(threads=1, gpu_fallback={})
    worker.wait_ready.return_value = 1
    worker.recognize.return_value = {
        "boxes": [[[40, 40], [400, 40], [400, 80], [40, 80]]],
        "txts": ["ZEBRAQUOTA"],
        "scores": [0.95],
    }

    with (
        patch("bigocrpdf.cli.logging.basicConfig"),
        patch.object(ProfessionalPDFOCR, "_start_ocr_worker", return_value=worker),
    ):
        status = main(["ocr", str(source), "-o", str(output)])

    assert status == 0
    assert [word.text for word in extract_words(output)] == ["ZEBRAQUOTA"]


def test_editor_saves_over_undecodable_name(tmp_path: Path) -> None:
    source = _undecodable(tmp_path, b"document")
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.add_blank_page()
        pdf.save(source)
    document = PDFDocument(path=str(source), total_pages=2)
    document.pages[1].rotation = 90

    publish_changes_to_pdf(document, source)

    with source.open("rb") as stream, pikepdf.open(stream) as saved:
        assert [int(page.obj.get("/Rotate", 0)) for page in saved.pages] == [0, 90]
