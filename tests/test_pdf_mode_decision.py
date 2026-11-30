import shutil
from pathlib import Path

import pikepdf
import pytest

from bigocrpdf.services.ocr import backend
from bigocrpdf.services.ocr.config import OCRConfig, OCRResult
from bigocrpdf.services.ocr.ocr_document_structure import build_ocr_lines_from_results


def test_pdf_mode_ocr_forces_image_only_pipeline(monkeypatch):
    calls = {"native": 0, "trusted": 0}

    def has_native(_path):
        calls["native"] = 1
        return True

    def has_trusted(_path):
        calls["trusted"] = 1
        return True

    monkeypatch.setattr(backend, "has_native_text", has_native)
    monkeypatch.setattr(backend, "has_trusted_native_text", has_trusted)

    config = OCRConfig(pdf_mode="ocr")

    assert backend.should_use_mixed_content_pipeline(config, Path("doc.pdf")) is False
    assert calls == {"native": 0, "trusted": 0}


def test_auto_mode_uses_mixed_pipeline_for_trusted_native_text(monkeypatch):
    monkeypatch.setattr(backend, "has_native_text", lambda _path: True)
    monkeypatch.setattr(backend, "has_trusted_native_text", lambda _path: True)

    config = OCRConfig(pdf_mode="auto")

    assert backend.should_use_mixed_content_pipeline(config, Path("doc.pdf")) is True


def test_auto_mode_rejects_untrusted_native_text(monkeypatch):
    monkeypatch.setattr(backend, "has_native_text", lambda _path: True)
    monkeypatch.setattr(backend, "has_trusted_native_text", lambda _path: False)

    config = OCRConfig(pdf_mode="auto")

    assert backend.should_use_mixed_content_pipeline(config, Path("doc.pdf")) is False


def test_auto_verified_does_not_skip_ocr_without_box_verifier(monkeypatch):
    calls = {"native": 0, "trusted": 0}

    def has_native(_path):
        calls["native"] = 1
        return True

    def has_trusted(_path):
        calls["trusted"] = 1
        return True

    monkeypatch.setattr(backend, "has_native_text", has_native)
    monkeypatch.setattr(backend, "has_trusted_native_text", has_trusted)

    config = OCRConfig(pdf_mode="auto_verified")

    assert backend.should_use_mixed_content_pipeline(config, Path("doc.pdf")) is False
    assert calls == {"native": 0, "trusted": 0}


def test_force_full_ocr_overrides_pdf_mode(monkeypatch):
    monkeypatch.setattr(backend, "has_native_text", lambda _path: True)
    monkeypatch.setattr(backend, "has_trusted_native_text", lambda _path: True)

    config = OCRConfig(pdf_mode="geometric", force_full_ocr=True)

    assert backend.should_use_mixed_content_pipeline(config, Path("doc.pdf")) is False


@pytest.mark.skipif(
    shutil.which("pdftotext") is None, reason="poppler's pdftotext is not installed"
)
@pytest.mark.parametrize(("visible", "kept"), [(False, "ZEBRAQUOTA"), (True, "ZEBRAQU0TA")])
def test_auto_verified_reads_visible_text(tmp_path: Path, visible: bool, kept: str):
    """auto_verified swaps a reading for the page's own text where they
    agree; an earlier invisible OCR layer, with its misreadings, is not the
    page's own text."""
    source = tmp_path / "scan.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 100))
        helvetica = pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
        )
        page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=helvetica))
        mode = b"" if visible else b"3 Tr "
        page.Contents = pdf.make_stream(b"BT /F1 12 Tf " + mode + b"20 70 Td (ZEBRAQU0TA) Tj ET")
        pdf.save(source)
    # The word's place on the 1 px per point image, from the top-left.
    reading = OCRResult("ZEBRAQUOTA", [[20, 20], [92, 20], [92, 32], [20, 32]], 0.9)
    engine = backend.ProfessionalPDFOCR(OCRConfig(pdf_mode="auto_verified"))

    lines, _quality = engine._auto_verify_ocr_lines(
        build_ocr_lines_from_results([reading]), source, 1, (200, 100), None, False, 0, {}
    )

    assert [line.text for line in lines] == [kept]


def test_auto_verified_keeps_reading_when_scratch_fails(tmp_path: Path, monkeypatch):
    """The page's own text is read from a scratch copy without the old layer:
    a copy that cannot be written leaves the reading unchecked, not the page failed."""
    from bigocrpdf.services.ocr import native_text_verification

    source = tmp_path / "scan.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 100))
        page.Contents = pdf.make_stream(b"BT /F1 12 Tf 3 Tr 20 70 Td (ZEBRAQU0TA) Tj ET")
        pdf.save(source)

    def disk_full(_page, _path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(native_text_verification, "_save_visible_text_page", disk_full)
    reading = OCRResult("ZEBRAQUOTA", [[20, 20], [92, 20], [92, 32], [20, 32]], 0.9)
    engine = backend.ProfessionalPDFOCR(OCRConfig(pdf_mode="auto_verified"))
    diagnostics: dict[str, object] = {}

    lines, quality = engine._auto_verify_ocr_lines(
        build_ocr_lines_from_results([reading]), source, 1, (200, 100), None, False, 0, diagnostics
    )

    assert [line.text for line in lines] == ["ZEBRAQUOTA"]
    assert quality is None
    assert diagnostics["auto_verified"] == {"status": "unavailable"}
