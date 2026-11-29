"""Tests for export_service module."""

import csv
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pikepdf
import pytest

from bigocrpdf.services.export_service import save_odf_file, save_text_file, text_copy_path
from bigocrpdf.utils.durable_writes import write_text_atomically


class TestSaveTextFile:
    def test_basic_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            result = save_text_file(output, "Hello world")
            expected = os.path.join(tmp, "doc.txt")
            assert result == expected
            with open(expected, encoding="utf-8") as f:
                assert f.read() == "Hello world"

    def test_saves_to_separate_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            sep = os.path.join(tmp, "texts")
            result = save_text_file(output, "content", text_copy_path(output, sep))
            assert result == os.path.join(sep, "doc.txt")
            assert os.path.isdir(sep)
            assert result is not None
            with open(result, encoding="utf-8") as f:
                assert f.read() == "content"

    def test_derives_name_from_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "my_scan_ocr.pdf")
            result = save_text_file(output, "text")
            assert result is not None
            assert result.endswith("my_scan_ocr.txt")

    def test_write_error_propagates(self, tmp_path: Path):
        not_a_folder = tmp_path / "file"
        not_a_folder.touch()
        with pytest.raises(OSError):
            save_text_file(str(not_a_folder / "doc.pdf"), "text")

    def test_empty_text_creates_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            result = save_text_file(output, "")
            assert result is not None
            with open(result, encoding="utf-8") as f:
                assert f.read() == ""

    def test_unicode_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            text = "日本語テスト — αβγ — «português»"
            result = save_text_file(output, text)
            assert result is not None
            with open(result, encoding="utf-8") as f:
                assert f.read() == text

    def test_replaces_symlink_without_touching_target(self, tmp_path: Path):
        output_pdf = tmp_path / "document.pdf"
        protected = tmp_path / "protected.txt"
        protected.write_text("KEEP", encoding="utf-8")
        output_text = tmp_path / "document.txt"
        output_text.symlink_to(protected)

        result = save_text_file(str(output_pdf), "safe output")

        assert result == str(output_text)
        assert protected.read_text(encoding="utf-8") == "KEEP"
        assert not output_text.is_symlink()
        assert output_text.read_text(encoding="utf-8") == "safe output"

    def test_with_ocr_boxes_triggers_spread_detection(self):
        boxes = [SimpleNamespace(text="left", x=10, y=10, width=40, height=20, page_num=1)]
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            with patch(
                "bigocrpdf.utils.spread_detector.detect_and_split_spreads",
                return_value=(boxes, {}),
            ) as mock_detect:
                result = save_text_file(output, "left", ocr_boxes=boxes)
                mock_detect.assert_called_once_with(boxes)
                assert result is not None

    def test_with_ocr_boxes_applies_split(self):
        boxes = [SimpleNamespace(text="left", x=10, y=10, width=40, height=20, page_num=1)]
        split_map = {1: (1, 2)}
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            with (
                patch(
                    "bigocrpdf.utils.spread_detector.detect_and_split_spreads",
                    return_value=(boxes, split_map),
                ),
                patch(
                    "bigocrpdf.utils.spread_detector.split_text_by_spreads",
                    return_value="split text",
                ) as mock_split,
            ):
                result = save_text_file(output, "original", ocr_boxes=boxes)
                mock_split.assert_called_once()
                assert result is not None
                with open(result, encoding="utf-8") as f:
                    assert f.read() == "split text"

    def test_unparsable_structured_text_falls_back_to_raw_text(self, tmp_path: Path):
        output = tmp_path / "doc.pdf"
        output.touch()
        with patch(
            "bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text",
            side_effect=csv.Error("field larger than field limit (131072)"),
        ):
            result = save_text_file(str(output), "raw text")

        assert Path(result).read_text(encoding="utf-8") == "raw text"

    def test_structured_text_skips_spread_detection_even_when_object_is_unchanged(self):
        boxes = [SimpleNamespace(text="left", x=10, y=10, width=40, height=20, page_num=1)]
        extracted_text = "structured text"
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "doc.pdf")
            Path(output).touch()
            with (
                patch(
                    "bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text",
                    return_value=extracted_text,
                ),
                patch("bigocrpdf.utils.spread_detector.detect_and_split_spreads") as mock_detect,
            ):
                result = save_text_file(output, extracted_text, ocr_boxes=boxes)

            mock_detect.assert_not_called()
            assert result is not None
            assert Path(result).read_text(encoding="utf-8") == extracted_text


@pytest.mark.parametrize(
    ("overwrite", "copy_name"),
    [(True, "report-ocr"), (False, "report-ocr-1")],
)
def test_copies_replace_only_with_overwrite(
    tmp_path: Path, overwrite: bool, copy_name: str
) -> None:
    output = str(tmp_path / "report-ocr.pdf")
    for suffix in (".txt", ".odt"):
        (tmp_path / f"report-ocr{suffix}").write_text("the person's own", encoding="utf-8")

    def convert(_pdf: str, odf_path: str, *, overwrite: bool, **_options) -> str:
        return str(write_text_atomically(odf_path, "odt", overwrite=overwrite))

    with patch("bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_odf", side_effect=convert):
        published = [
            save_text_file(output, "text", overwrite=overwrite),
            save_odf_file(output, overwrite=overwrite),
        ]

    assert published == [str(tmp_path / f"{copy_name}{suffix}") for suffix in (".txt", ".odt")]
    if not overwrite:
        for suffix in (".txt", ".odt"):
            kept = tmp_path / f"report-ocr{suffix}"
            assert kept.read_text(encoding="utf-8") == "the person's own"


def test_odt_copy_keeps_a_file_made_meanwhile(tmp_path: Path, monkeypatch) -> None:
    """A file another program creates at the copy's free name while the PDF
    is read is kept: the copy takes the next free name."""
    from bigocrpdf.utils import tsv_odf_converter

    output = tmp_path / "report-ocr.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page(page_size=(200, 100))
        pdf.save(output)
    meanwhile = tmp_path / "report-ocr.odt"

    def read_while_another_program_writes(_pdf: str) -> dict:
        meanwhile.write_text("another program's", encoding="utf-8")
        return {}

    monkeypatch.setattr(tsv_odf_converter, "parse_tsv_pages", read_while_another_program_writes)

    published = save_odf_file(str(output), include_images=False, overwrite=False)

    assert published == str(tmp_path / "report-ocr-1.odt")
    assert meanwhile.read_text(encoding="utf-8") == "another program's"
