"""Regression tests for OCR output staging and atomic publication."""

import errno
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pikepdf
import pytest
from pikepdf.models.metadata import PdfMetadata

from bigocrpdf.services.ocr import ocr_document_io
from bigocrpdf.services.ocr.config import (
    OCRConfig,
    OcrDocument,
    OcrPage,
    OutputNote,
    ProcessingStats,
)
from bigocrpdf.services.ocr.ocr_document_io import publish_ocr_pdfs
from bigocrpdf.services.processor import OcrProcessor, _RunOutput


def _write_pdf(path: Path, pages: int = 1) -> None:
    with pikepdf.Pdf.new() as pdf:
        for _index in range(pages):
            pdf.add_blank_page()
        pdf.save(path)


def _pdf_page_count(path: Path) -> int:
    with pikepdf.open(path) as pdf:
        return len(pdf.pages)


def _processor(target: Path, *, overwrite: bool = False) -> OcrProcessor:
    settings = SimpleNamespace(
        processed_files=[],
        overwrite_existing=overwrite,
        display_name=lambda path: Path(path).name,
    )
    processor = OcrProcessor(settings)  # type: ignore[arg-type]
    processor._run_output = _RunOutput(None, False, "ocr", overwrite, None)
    processor._get_output_file_path = MagicMock(return_value=str(target))
    processor._create_ocr_config = MagicMock()
    processor._record_processing_history = MagicMock()
    return processor


def _run_with_engine(
    processor: OcrProcessor,
    engine_process,
) -> tuple[bool, str, list, list[str]]:
    engine = MagicMock()
    engine.process.side_effect = engine_process
    with patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR", return_value=engine):
        return processor._process_single_file(__file__)


def test_engine_failure_leaves_no_partial_output(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def fail(_input: Path, staged: Path, _progress) -> ProcessingStats:
        staged.write_bytes(b"partial")
        raise RuntimeError("engine failed")

    with pytest.raises(RuntimeError, match="engine failed"):
        _run_with_engine(processor, fail)

    assert not target.exists()
    assert list(tmp_path.glob(".bigocr_stage_*")) == []


def test_missing_input_never_reaches_the_engine(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    with (
        patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR") as engine,
        pytest.raises(FileNotFoundError),
    ):
        processor._process_single_file(str(tmp_path / "gone.pdf"))

    engine.assert_not_called()
    assert not target.exists()


def test_removed_input_reports_its_cause(tmp_path: Path) -> None:
    processor = _processor(tmp_path / "out.pdf")
    processor.on_file_complete = None
    gone = tmp_path / "gone.pdf"

    assert processor._process_file_with_checkpoint(str(gone), MagicMock()) is True

    assert processor.get_failures() == [("gone.pdf", f"{os.strerror(errno.ENOENT)}: {gone}")]


@pytest.mark.parametrize("same_folder", (True, False))
def test_output_takes_adjacent_source_mode(tmp_path: Path, same_folder: bool) -> None:
    source = tmp_path / "scan.pdf"
    _write_pdf(source)
    source.chmod(0o604)
    output_dir = tmp_path if same_folder else tmp_path / "elsewhere"
    output_dir.mkdir(exist_ok=True)
    target = output_dir / "scan-ocr.pdf"
    processor = _processor(target)
    engine = MagicMock()

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1, full_text="text")

    engine.process.side_effect = succeed
    with patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR", return_value=engine):
        success, _text, _boxes, _output = processor._process_single_file(str(source))

    assert success is True
    assert (target.stat().st_mode & 0o777 == 0o604) is same_folder


@pytest.mark.parametrize("overwrite", (True, False))
def test_split_output_of_a_read_only_source_is_published(tmp_path: Path, overwrite: bool) -> None:
    source = tmp_path / "doc.pdf"
    _write_pdf(source)
    source.chmod(0o444)
    stage = tmp_path / ".stage"
    stage.mkdir()
    staged = [stage / "doc-ocr-01.pdf", stage / "doc-ocr-02.pdf"]
    for part in staged:
        _write_pdf(part)

    published = publish_ocr_pdfs(
        [(part, tmp_path / part.name) for part in staged],
        overwrite=overwrite,
        family_root=tmp_path / "doc-ocr.pdf",
        source=source,
    )

    assert published == [tmp_path / part.name for part in staged]
    assert [part.stat().st_mode & 0o777 for part in published] == [0o444, 0o444]


@pytest.mark.parametrize("beside_source", (True, False))
def test_regenerated_output_keeps_the_replaced_mode(tmp_path: Path, beside_source: bool) -> None:
    source = tmp_path / "scan.pdf"
    _write_pdf(source)
    source.chmod(0o644)
    output_dir = tmp_path if beside_source else tmp_path / "elsewhere"
    output_dir.mkdir(exist_ok=True)
    target = output_dir / "scan-ocr.pdf"
    _write_pdf(target)
    target.chmod(0o600)
    staged = output_dir / ".scan-ocr.staged"
    _write_pdf(staged, pages=2)
    staged.chmod(0o644)

    published = publish_ocr_pdfs(
        [(staged, target)], overwrite=True, family_root=target, source=source
    )

    assert published == [target]
    assert _pdf_page_count(target) == 2
    assert target.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("mode", (0o200, 0o000))
def test_output_replacing_an_unreadable_file_is_published(tmp_path: Path, mode: int) -> None:
    """A replaced output its owner cannot read gives its mode to the new one,
    which is still synced and published: the finished job is not lost."""
    target = tmp_path / "scan-ocr.pdf"
    _write_pdf(target)
    target.chmod(mode)
    staged = tmp_path / ".scan-ocr.staged"
    _write_pdf(staged, pages=2)

    published = publish_ocr_pdfs([(staged, target)], overwrite=True, family_root=target)

    assert published == [target]
    assert target.stat().st_mode & 0o777 == mode
    target.chmod(0o600)
    assert _pdf_page_count(target) == 2


def test_zero_processed_pages_leaves_no_output(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def no_pages(_input: Path, staged: Path, _progress) -> ProcessingStats:
        staged.write_bytes(b"not a valid result")
        return ProcessingStats(pages_processed=0)

    success, output, _boxes, outputs = _run_with_engine(processor, no_pages)

    assert success is False
    assert output == ""
    assert outputs == []
    assert not target.exists()


def test_invalid_engine_pdf_is_not_published(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def invalid_pdf(_input: Path, staged: Path, _progress) -> ProcessingStats:
        staged.write_bytes(b"not a PDF")
        return ProcessingStats(pages_total=1, pages_processed=1)

    with pytest.raises(ValueError, match="Invalid staged OCR PDF"):
        _run_with_engine(processor, invalid_pdf)

    assert not target.exists()
    assert list(tmp_path.glob("*.json")) == []


def test_success_publishes_complete_output(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1, full_text="text")

    success, text, _boxes, outputs = _run_with_engine(processor, succeed)

    assert success is True
    assert text == "text"
    assert _pdf_page_count(target) == 1
    assert outputs == [str(target)]
    assert processor.settings.processed_files == [str(target)]
    assert processor.get_total_pages() == 1


def test_unread_pages_publish_with_a_warning(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def partly_read(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged, pages=3)
        return ProcessingStats(
            pages_total=3, pages_processed=3, failed_pages={2: "image stream is corrupt"}
        )

    success, _text, _boxes, outputs = _run_with_engine(processor, partly_read)

    assert success is True
    assert _pdf_page_count(target) == 3
    assert processor.get_output_notes() == {
        str(target): [OutputNote("Page 2 could not be read: image stream is corrupt", missing=True)]
    }
    assert outputs == [str(target)]


def test_replaced_output_drops_its_old_note(tmp_path: Path) -> None:
    # Two inputs of one name replace the same output; only the last one's notes describe it.
    target = tmp_path / "out.pdf"
    processor = _processor(target, overwrite=True)

    def partly_read(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged, pages=2)
        return ProcessingStats(pages_total=2, pages_processed=2, failed_pages={1: "corrupt"})

    def read_whole(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged, pages=2)
        return ProcessingStats(pages_total=2, pages_processed=2)

    _run_with_engine(processor, partly_read)
    _run_with_engine(processor, read_whole)

    assert processor.get_output_notes() == {}


def test_split_parts_warn_their_own_pages(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def partly_read(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first, pages=2)
        _write_pdf(second, pages=3)
        return ProcessingStats(
            pages_total=5,
            pages_processed=5,
            failed_pages={4: "image stream is corrupt"},
            split_output_files=[str(first), str(second)],
        )

    _run_with_engine(processor, partly_read)

    assert processor.get_output_notes() == {
        str(tmp_path / "out-part-2.pdf"): [
            OutputNote("Page 2 could not be read: image stream is corrupt", missing=True)
        ]
    }


def test_output_notes_reach_every_part(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)
    not_pdfa = OutputNote("Saved as a regular PDF, not PDF/A: no profile", missing=False)

    def not_archival(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first, pages=1)
        _write_pdf(second, pages=2)
        return ProcessingStats(
            pages_total=3,
            pages_processed=3,
            failed_pages={2: "image stream is corrupt"},
            split_output_files=[str(first), str(second)],
            output_notes=[not_pdfa],
        )

    _run_with_engine(processor, not_archival)

    unread = OutputNote("Page 1 could not be read: image stream is corrupt", missing=True)
    assert processor.get_output_notes() == {
        str(tmp_path / "out-part-1.pdf"): [not_pdfa],
        str(tmp_path / "out-part-2.pdf"): [unread, not_pdfa],
    }


def test_skipped_pages_get_one_note_per_part(tmp_path: Path) -> None:
    """Pages left unchanged are named once per part, in that part's numbering,
    after the editor's removals."""
    target = tmp_path / "out.pdf"
    processor = _processor(target)
    processor._create_ocr_config.return_value.page_modifications = [
        {"page_number": 1, "deleted": True}
    ]

    def already_read(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first, pages=2)
        _write_pdf(second, pages=3)
        return ProcessingStats(
            pages_total=6,
            pages_processed=5,
            skipped_pages={2, 3, 4, 5, 6},
            split_output_files=[str(first), str(second)],
        )

    _run_with_engine(processor, already_read)

    def skipped(pages: str) -> list[OutputNote]:
        text = (
            f"Pages {pages} already have an OCR text layer and were left unchanged. "
            "Enable 'Replace Existing OCR' to read them again."
        )
        return [OutputNote(text, missing=False)]

    assert processor.get_output_notes() == {
        str(tmp_path / "out-part-1.pdf"): skipped("1, 2"),
        str(tmp_path / "out-part-2.pdf"): skipped("1, 2, 3"),
    }


def test_warnings_skip_excluded_pages(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)
    processor._create_ocr_config.return_value.page_modifications = [
        {"page_number": 2, "included_for_ocr": False}
    ]

    def partly_read(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first, pages=2)
        _write_pdf(second, pages=3)
        return ProcessingStats(
            pages_total=6,
            pages_processed=5,
            failed_pages={5: "image stream is corrupt"},
            split_output_files=[str(first), str(second)],
        )

    _run_with_engine(processor, partly_read)

    assert processor.get_output_notes() == {
        str(tmp_path / "out-part-2.pdf"): [
            OutputNote("Page 2 could not be read: image stream is corrupt", missing=True)
        ]
    }


def test_success_publishes_the_pdf_and_nothing_beside_it(tmp_path: Path) -> None:
    """The interface produces one file per run, structured data or not."""
    target = tmp_path / "out.pdf"
    processor = _processor(target)
    document = OcrDocument(
        pages=[
            OcrPage(
                page_index=1,
                width_px=100,
                height_px=100,
                dpi=300,
                native_text="structured text",
            )
        ]
    )

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(
            pages_total=1,
            pages_processed=1,
            ocr_document=document,
        )

    success, _text, _boxes, _outputs = _run_with_engine(processor, succeed)

    assert success is True
    assert [entry.name for entry in tmp_path.iterdir()] == ["out.pdf"]


def test_a_json_left_beside_the_destination_is_neither_read_nor_touched(
    tmp_path: Path,
) -> None:
    """Whatever else lives in the folder belongs to the user, not to us.

    A file named like a structured-OCR companion does not push the output to a
    suffixed name: only the PDF name has to be free, and the stranger is left
    exactly as it was.
    """
    target = tmp_path / "out.pdf"
    stranger = tmp_path / "out.bigocr.json"
    stranger.write_text("external metadata", encoding="utf-8")
    processor = _processor(target)

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_processed=1)

    success, _text, _boxes, _outputs = _run_with_engine(processor, succeed)

    assert success is True
    assert _pdf_page_count(target) == 1
    assert stranger.read_text(encoding="utf-8") == "external metadata"
    assert processor.settings.processed_files == [str(target)]


def test_collision_preserves_existing_output_and_uses_suffix(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    target.write_bytes(b"existing")
    processor = _processor(target)

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_processed=1)

    success, _text, _boxes, _outputs = _run_with_engine(processor, succeed)

    suffixed = tmp_path / "out-1.pdf"
    assert success is True
    assert target.read_bytes() == b"existing"
    assert _pdf_page_count(suffixed) == 1
    assert processor.settings.processed_files == [str(suffixed)]


def test_overwrite_replaces_existing_output_atomically(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    target.write_bytes(b"existing")
    processor = _processor(target, overwrite=True)

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_processed=1)

    success, _text, _boxes, _outputs = _run_with_engine(processor, succeed)

    assert success is True
    assert _pdf_page_count(target) == 1
    assert processor.settings.processed_files == [str(target)]


def test_split_outputs_publish_as_one_complete_set(tmp_path: Path) -> None:
    target = tmp_path / "out.pdf"
    processor = _processor(target)

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first)
        _write_pdf(second, pages=2)
        return ProcessingStats(
            pages_processed=2,
            split_output_files=[str(first), str(second)],
        )

    success, _text, _boxes, outputs = _run_with_engine(processor, succeed)

    parts = [str(tmp_path / "out-part-1.pdf"), str(tmp_path / "out-part-2.pdf")]
    assert success is True
    assert _pdf_page_count(tmp_path / "out-part-1.pdf") == 1
    assert _pdf_page_count(tmp_path / "out-part-2.pdf") == 2
    assert processor.settings.processed_files == parts
    assert outputs == parts


def test_each_output_carries_its_page_count(tmp_path: Path) -> None:
    processor = _processor(tmp_path / "out.pdf")

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first, pages=3)
        _write_pdf(second, pages=2)
        return ProcessingStats(pages_processed=5, split_output_files=[str(first), str(second)])

    _success, _text, _boxes, outputs = _run_with_engine(processor, succeed)

    assert [processor.get_output_page_count(output) for output in outputs] == [3, 2]


def test_overwrite_split_retires_the_prior_single_output(
    tmp_path: Path,
) -> None:
    target = tmp_path / "out.pdf"
    _write_pdf(target)
    processor = _processor(target, overwrite=True)

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-01.pdf")
        second = staged.with_name("out-02.pdf")
        _write_pdf(first)
        _write_pdf(second)
        return ProcessingStats(
            pages_total=2,
            pages_processed=2,
            split_output_files=[str(first), str(second)],
        )

    success, _text, _boxes, _outputs = _run_with_engine(processor, succeed)

    assert success is True
    assert not target.exists()
    assert list(tmp_path.glob("*.json")) == []
    assert (tmp_path / "out-01.pdf").exists()
    assert (tmp_path / "out-02.pdf").exists()


def test_overwrite_single_retires_the_prior_split_parts(
    tmp_path: Path,
) -> None:
    """Each part is recognised by the family recorded inside the PDF."""
    target = tmp_path / "out.pdf"
    processor = _processor(target, overwrite=True)

    def split(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-01.pdf")
        second = staged.with_name("out-02.pdf")
        _write_pdf(first)
        _write_pdf(second)
        return ProcessingStats(
            pages_total=2,
            pages_processed=2,
            split_output_files=[str(first), str(second)],
        )

    split_success, _text, _boxes, _outputs = _run_with_engine(
        processor,
        split,
    )
    assert split_success is True
    prior_parts = [tmp_path / "out-01.pdf", tmp_path / "out-02.pdf"]

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1)

    success, _text, _boxes, _outputs = _run_with_engine(processor, succeed)

    assert success is True
    assert target.exists()
    assert all(not part.exists() for part in prior_parts)
    assert list(tmp_path.glob("*.json")) == []


def test_overwrite_does_not_retire_an_unrelated_numbered_collision(
    tmp_path: Path,
) -> None:
    """A numbered name is not proof of membership; only the metadata is."""
    target = tmp_path / "out.pdf"
    target.write_bytes(b"existing root output")
    for counter in range(1, 10):
        (tmp_path / f"out-{counter}.pdf").write_bytes(b"existing collision")

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1)

    collision_processor = _processor(target)
    collision_success, _text, _boxes, _outputs = _run_with_engine(
        collision_processor,
        succeed,
    )
    assert collision_success is True
    unrelated_pdf = tmp_path / "out-10.pdf"
    old_pdf = unrelated_pdf.read_bytes()

    overwrite_processor = _processor(target, overwrite=True)
    success, _text, _boxes, _outputs = _run_with_engine(
        overwrite_processor,
        succeed,
    )

    assert success is True
    assert unrelated_pdf.read_bytes() == old_pdf


def test_success_marks_checkpoint_without_ui_callback(tmp_path: Path) -> None:
    processor = _processor(tmp_path / "out.pdf")
    processor.on_file_complete = None
    checkpoint = MagicMock()
    processor.settings.processed_files = [str(tmp_path / "out.pdf")]

    processor._record_file_processing_result(
        "input.pdf",
        [str(tmp_path / "out.pdf")],
        True,
        "text",
        [],
        checkpoint,
    )

    checkpoint.mark_file_completed.assert_called_once_with(
        "input.pdf",
        [str(tmp_path / "out.pdf")],
    )


def test_split_uses_first_part_as_primary_and_counts_one_input(
    tmp_path: Path,
) -> None:
    processor = _processor(tmp_path / "out.pdf")
    checkpoint = MagicMock()
    callback = MagicMock()
    processor.on_file_complete = callback

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        first = staged.with_name("out-part-1.pdf")
        second = staged.with_name("out-part-2.pdf")
        _write_pdf(first)
        _write_pdf(second)
        return ProcessingStats(
            pages_total=2,
            pages_processed=2,
            split_output_files=[str(first), str(second)],
        )

    engine = MagicMock()
    engine.process.side_effect = succeed
    with patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR", return_value=engine):
        should_continue = processor._process_file_with_checkpoint(
            __file__,
            checkpoint,
        )

    first_output = str(tmp_path / "out-part-1.pdf")
    second_output = str(tmp_path / "out-part-2.pdf")
    assert should_continue is True
    assert processor.settings.processed_files == [first_output, second_output]
    checkpoint.mark_file_completed.assert_called_once_with(__file__, [first_output, second_output])
    callback.assert_called_once_with(__file__, [first_output, second_output], "", [])
    assert processor._record_processing_history.call_args.args[1] == first_output
    assert processor.get_completed_input_count() == 1
    assert processor.get_successful_input_count() == 1


def test_terminal_failure_counts_completed_but_not_successful_input(
    tmp_path: Path,
) -> None:
    processor = _processor(tmp_path / "out.pdf")
    checkpoint = MagicMock()
    processor.on_file_complete = MagicMock()

    with patch.object(
        processor,
        "_process_single_file",
        side_effect=RuntimeError("simulated failure"),
    ):
        should_continue = processor._process_file_with_checkpoint(
            __file__,
            checkpoint,
        )

    assert should_continue is True
    assert processor.get_completed_input_count() == 1
    assert processor.get_successful_input_count() == 0
    checkpoint.mark_file_failed.assert_called_once()
    assert processor.get_failures() == [(Path(__file__).name, "simulated failure")]


def test_a_non_overwriting_batch_shares_one_free_suffix(tmp_path: Path) -> None:
    staged = [tmp_path / ".first.staged", tmp_path / ".second.staged"]
    for path in staged:
        _write_pdf(path)
    (tmp_path / "part_002.pdf").write_bytes(b"existing")

    published = publish_ocr_pdfs(
        [(staged[0], tmp_path / "part_001.pdf"), (staged[1], tmp_path / "part_002.pdf")],
        overwrite=False,
    )

    assert published == [tmp_path / "part_001-1.pdf", tmp_path / "part_002-1.pdf"]
    assert not (tmp_path / "part_001.pdf").exists()
    assert (tmp_path / "part_002.pdf").read_bytes() == b"existing"


def test_overwriting_a_relative_output_keeps_the_published_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    staged = tmp_path / ".out.staged"
    _write_pdf(staged)

    published = publish_ocr_pdfs(
        [(staged, Path("out.pdf"))], overwrite=True, family_root=Path("out.pdf")
    )

    assert published == [tmp_path / "out.pdf"]
    assert _pdf_page_count(tmp_path / "out.pdf") == 1


@pytest.mark.parametrize(
    ("engine_error", "callback_error", "succeeded", "cause"),
    (
        (MemoryError(), None, 0, "Out of memory processing a.pdf"),
        (None, RuntimeError("viewer broke"), 0, "viewer broke"),
        (None, [None, None, RuntimeError("viewer broke")], 2, "viewer broke"),
    ),
    ids=["engine", "callback", "last-file-callback"],
)
def test_stopped_run_reports_unfinished_inputs(
    tmp_path: Path, engine_error, callback_error, succeeded: int, cause: str
) -> None:
    """An error that escapes a file ends the run as finished, with every
    input it did not finish named as failed, and leaves the checkpoint
    open for a resume."""
    processor = _processor(tmp_path / "out.pdf")
    processor.settings.selected_files = ["a.pdf", "b.pdf", "c.pdf"]
    processor._checkpoint_manager = MagicMock()
    processor._is_processing = processor._processing_started = True
    processor._total_files_at_start = 3
    processor._process_single_file = MagicMock(
        side_effect=engine_error, return_value=(True, "", [], [str(tmp_path / "out.pdf")])
    )
    processor.on_file_complete = MagicMock(side_effect=callback_error)
    processor.on_all_complete = MagicMock()

    with patch("bigocrpdf.services.processor._", side_effect=lambda text: text):
        processor._process_all_files()

    unfinished = ["a.pdf", "b.pdf", "c.pdf"][succeeded:]
    reasons = [f"Processing thread error: {cause}"] * len(unfinished)
    if callback_error is not None:
        # Its callback failed after its PDF was published.
        reasons[0] = f"Saved as {tmp_path / 'out.pdf'}, but processing stopped: {cause}"
    processor.on_all_complete.assert_called_once_with()
    assert processor.get_progress() == 1.0
    assert processor.get_completed_input_count() == 3
    assert processor.get_successful_input_count() == succeeded
    assert processor.get_failures() == list(zip(unfinished, reasons, strict=True))
    processor._checkpoint_manager.complete_session.assert_not_called()


def test_resumed_image_keeps_original_output(tmp_path: Path) -> None:
    from bigocrpdf.utils.checkpoint_manager import CheckpointManager

    photo = tmp_path / "photos" / "receipt.jpg"
    photo.parent.mkdir()
    photo.touch()
    generated = tmp_path / "tmp" / "bigocr_receipt_2cijwx63.pdf"
    generated.parent.mkdir()
    _write_pdf(generated)

    def queue_settings(**queue) -> SimpleNamespace:
        return SimpleNamespace(
            dpi=300,
            destination_folder="",
            save_in_same_folder=True,
            use_original_filename=False,
            get_pdf_suffix=lambda: "ocr",
            overwrite_existing=False,
            separate_txt_folder=False,
            txt_folder="",
            _snapshot_ocr_config=OCRConfig,
            **queue,
        )

    interrupted = queue_settings(
        selected_files=[str(generated)],
        file_modifications={},
        original_file_paths={str(generated): str(photo)},
    )
    CheckpointManager(tmp_path / "state").start_session(
        interrupted.selected_files,
        {"dpi": 300, "destination_folder": "", "save_in_same_folder": True},
        interrupted.file_modifications,
        interrupted.original_file_paths,
    )
    restarted = queue_settings(selected_files=[], file_modifications={}, original_file_paths={})
    processor = OcrProcessor(
        restarted,  # type: ignore[arg-type]
        checkpoint_manager=CheckpointManager(tmp_path / "state"),
    )

    with patch("bigocrpdf.services.processor.track_file") as track_file:
        assert processor.resume_previous_session() is True

    assert restarted.original_file_paths == {str(generated): str(photo)}
    track_file.assert_called_once_with(str(generated))
    restarted.processed_files = []
    processor._setup_processing()
    assert processor._get_output_file_path(str(generated)) == str(photo.parent / "receipt-ocr.pdf")


def test_suffix_too_long_for_a_name_is_cut(tmp_path: Path) -> None:
    """A suffix that leaves no byte of NAME_MAX for the file's own name is cut,
    so the name keeps part of the input's: naming never loops."""
    settings = SimpleNamespace(
        destination_folder=str(tmp_path),
        save_in_same_folder=False,
        use_original_filename=False,
        get_pdf_suffix=lambda: "s" * 300,
        overwrite_existing=False,
        separate_txt_folder=False,
        txt_folder="",
        _snapshot_ocr_config=OCRConfig,
        original_file_paths={},
        selected_files=[],
        processed_files=[],
        dpi=300,
        file_modifications={},
    )
    processor = OcrProcessor(settings, checkpoint_manager=MagicMock())  # type: ignore[arg-type]
    processor._setup_processing()

    name = Path(processor._get_output_file_path(str(tmp_path / "invoice.pdf"))).name

    assert name.startswith("invoice-sss")
    assert name.endswith(".pdf")
    assert len(name.encode()) <= 255 - len("-9999-999")


def test_outputs_are_numbered_only_when_two_inputs_of_a_run_share_a_name(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "out"
    settings = SimpleNamespace(
        destination_folder=str(destination),
        save_in_same_folder=False,
        use_original_filename=False,
        get_pdf_suffix=lambda: "ocr",
        overwrite_existing=False,
        separate_txt_folder=False,
        txt_folder="",
        _snapshot_ocr_config=OCRConfig,
        original_file_paths={},
        selected_files=[],
        processed_files=[],
        dpi=300,
        file_modifications={},
    )
    processor = OcrProcessor(settings, checkpoint_manager=MagicMock())  # type: ignore[arg-type]
    first, second = tmp_path / "first" / "x.pdf", tmp_path / "second" / "x.pdf"
    processor._setup_processing()

    assert processor._get_output_file_path(str(tmp_path / "a.pdf")) == str(
        destination / "a-ocr.pdf"
    )
    assert processor._get_output_file_path(str(tmp_path / "b.pdf")) == str(
        destination / "b-ocr.pdf"
    )
    assert processor._get_output_file_path(str(first)) == str(destination / "x-ocr.pdf")
    assert processor._get_output_file_path(str(second)) == str(destination / "x-ocr-1.pdf")
    settings.use_original_filename = True
    # A run names its files as it began.
    assert processor._get_output_file_path(str(first)) == str(destination / "x-ocr-2.pdf")

    processor._setup_processing()

    assert processor._get_output_file_path(str(first)) == str(destination / "x.pdf")
    assert processor._get_output_file_path(str(second)) == str(destination / "x-1.pdf")


@pytest.mark.parametrize(
    ("overwrite", "outputs"),
    [
        # The name the settings produce is replaced only with overwrite on; a
        # numbered name is always one no file had.
        (False, ["x-ocr-2.pdf", "x-ocr-3.pdf"]),
        (True, ["x-ocr.pdf", "x-ocr-2.pdf"]),
    ],
)
def test_same_name_inputs_spare_unrelated_files(
    tmp_path: Path, overwrite: bool, outputs: list[str]
) -> None:
    destination = tmp_path / "out"
    destination.mkdir()
    (destination / "x-ocr.pdf").write_bytes(b"earlier output")
    (destination / "x-ocr-1.pdf").write_bytes(b"unrelated")
    inputs = [tmp_path / "first" / "x.pdf", tmp_path / "second" / "x.pdf"]
    for source in inputs:
        source.parent.mkdir()
        _write_pdf(source)
    settings = _batch_settings(destination, tmp_path / "txt")
    settings.overwrite_existing = overwrite
    settings.display_name = lambda path: Path(path).name
    processor = OcrProcessor(settings, checkpoint_manager=MagicMock())  # type: ignore[arg-type]
    processor._record_processing_history = MagicMock()
    processor._setup_processing()

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1)

    engine = MagicMock()
    engine.process.side_effect = succeed
    with patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR", return_value=engine):
        published = [processor._process_single_file(str(source))[3] for source in inputs]

    assert published == [[str(destination / name)] for name in outputs]
    assert (destination / "x-ocr-1.pdf").read_bytes() == b"unrelated"


def test_numbered_output_spares_an_earlier_split_family(tmp_path: Path) -> None:
    """Overwrite replaces only the name the settings produce: an output that
    took a ``-N`` name leaves the parts of an earlier output of that name."""
    destination = tmp_path / "out"
    destination.mkdir()
    for index in (1, 2):
        _write_family_part(destination / f"x-ocr-1-0{index}.pdf", "x-ocr-1.pdf", index, 2)
    inputs = [tmp_path / "first" / "x.pdf", tmp_path / "second" / "x.pdf"]
    for source in inputs:
        source.parent.mkdir()
        _write_pdf(source)
    settings = _batch_settings(destination, tmp_path / "txt")
    settings.overwrite_existing = True
    settings.display_name = lambda path: Path(path).name
    processor = OcrProcessor(settings, checkpoint_manager=MagicMock())  # type: ignore[arg-type]
    processor._record_processing_history = MagicMock()
    processor._setup_processing()

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1)

    engine = MagicMock()
    engine.process.side_effect = succeed
    with patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR", return_value=engine):
        published = [processor._process_single_file(str(source))[3] for source in inputs]

    assert published == [[str(destination / "x-ocr.pdf")], [str(destination / "x-ocr-1.pdf")]]
    assert (destination / "x-ocr-1-01.pdf").exists()
    assert (destination / "x-ocr-1-02.pdf").exists()


def _batch_settings(destination: Path, txt_folder: Path) -> SimpleNamespace:
    return SimpleNamespace(
        destination_folder=str(destination),
        save_in_same_folder=destination == Path(),
        use_original_filename=False,
        get_pdf_suffix=lambda: "ocr",
        overwrite_existing=False,
        _snapshot_ocr_config=OCRConfig,
        original_file_paths={},
        selected_files=[],
        processed_files=[],
        dpi=300,
        file_modifications={},
        separate_txt_folder=True,
        txt_folder=str(txt_folder),
    )


def test_resumed_batch_never_reuses_a_name_its_finished_files_took(tmp_path: Path) -> None:
    from bigocrpdf.utils.checkpoint_manager import CheckpointManager

    destination = tmp_path / "out"
    first, second = tmp_path / "a" / "scan.pdf", tmp_path / "b" / "scan.pdf"
    settings = _batch_settings(destination, tmp_path / "txt")
    settings.selected_files = [str(first), str(second)]
    interrupted = OcrProcessor(
        settings,  # type: ignore[arg-type]
        checkpoint_manager=CheckpointManager(tmp_path / "state"),
    )
    interrupted._setup_processing()
    first_output = interrupted._get_output_file_path(str(first))
    assert first_output == str(destination / "scan-ocr.pdf")
    interrupted.checkpoint_manager.mark_file_completed(str(first), [first_output])

    # The second run is interrupted too before it finishes the batch.
    for _run in range(2):
        resumed = OcrProcessor(
            _batch_settings(destination, tmp_path / "txt"),  # type: ignore[arg-type]
            checkpoint_manager=CheckpointManager(tmp_path / "state"),
        )
        assert resumed.resume_previous_session() is True
        assert resumed.settings.selected_files == [str(second)]
        resumed._setup_processing()

        assert resumed._get_output_file_path(str(second)) == str(destination / "scan-ocr-1.pdf")


def test_resumed_batch_keeps_the_text_copy_names_its_finished_files_took(
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils.checkpoint_manager import CheckpointManager

    txt = tmp_path / "txt"
    first, second = tmp_path / "a" / "scan.pdf", tmp_path / "b" / "scan.pdf"
    settings = _batch_settings(Path(), txt)
    settings.selected_files = [str(first), str(second)]
    interrupted = OcrProcessor(
        settings,  # type: ignore[arg-type]
        checkpoint_manager=CheckpointManager(tmp_path / "state"),
    )
    interrupted._setup_processing()
    first_output = interrupted._get_output_file_path(str(first))
    assert interrupted.claim_text_copy_path(first_output) == txt / "scan-ocr.txt"
    interrupted.checkpoint_manager.mark_file_completed(str(first), [first_output])
    resumed = OcrProcessor(
        _batch_settings(Path(), txt),  # type: ignore[arg-type]
        checkpoint_manager=CheckpointManager(tmp_path / "state"),
    )

    assert resumed.resume_previous_session() is True
    resumed._setup_processing()
    second_output = resumed._get_output_file_path(str(second))

    assert second_output == str(second.parent / "scan-ocr.pdf")
    assert resumed.claim_text_copy_path(second_output) == txt / "scan-ocr-1.txt"


def test_resume_keeps_every_split_part_name(tmp_path: Path) -> None:
    from bigocrpdf.utils.checkpoint_manager import CheckpointManager

    txt = tmp_path / "txt"
    first, second = tmp_path / "a" / "scan.pdf", tmp_path / "b" / "scan.pdf"
    settings = _batch_settings(Path(), txt)
    settings.selected_files = [str(first), str(second)]
    interrupted = OcrProcessor(
        settings,  # type: ignore[arg-type]
        checkpoint_manager=CheckpointManager(tmp_path / "state"),
    )
    interrupted.on_file_complete = None
    interrupted._setup_processing()
    parts = [str(first.parent / "scan-ocr-01.pdf"), str(first.parent / "scan-ocr-02.pdf")]
    for part in parts:
        interrupted.claim_text_copy_path(part)
    interrupted._record_file_processing_result(
        str(first), parts, True, "", [], interrupted.checkpoint_manager
    )
    resumed = OcrProcessor(
        _batch_settings(Path(), txt),  # type: ignore[arg-type]
        checkpoint_manager=CheckpointManager(tmp_path / "state"),
    )

    assert resumed.resume_previous_session() is True
    resumed._setup_processing()

    assert resumed.claim_text_copy_path(str(second.parent / "scan-ocr-01.pdf")) == (
        txt / "scan-ocr-01-1.txt"
    )
    assert resumed.claim_text_copy_path(str(second.parent / "scan-ocr-02.pdf")) == (
        txt / "scan-ocr-02-1.txt"
    )


# The split family's XMP namespace: a format stored inside every split part.
_FAMILY_NS = "http://bigocrpdf.biglinux.com.br/ns/ocr/1.0/"


def _write_family_part(path: Path, family_root: str, index: int, count: int) -> None:
    PdfMetadata.register_xml_namespace(_FAMILY_NS, "bigocr")
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
            meta[f"{{{_FAMILY_NS}}}splitFamilyRoot"] = family_root
            meta[f"{{{_FAMILY_NS}}}splitPartIndex"] = str(index)
            meta[f"{{{_FAMILY_NS}}}splitPartCount"] = str(count)
        pdf.save(path)


def _overwrite_single_output(directory: Path) -> list[Path]:
    staged = directory / ".out.staged"
    _write_pdf(staged)
    return publish_ocr_pdfs(
        [(staged, directory / "out.pdf")], overwrite=True, family_root=directory / "out.pdf"
    )


@pytest.mark.parametrize(
    ("name", "index", "count", "retired"),
    [
        ("out-02.pdf", 2, 2, True),
        ("out-01.pdf", 1, 1, False),
        ("out-00.pdf", 0, 2, False),
        ("out-03.pdf", 3, 2, False),
        ("out-02.pdf", 1, 2, False),
    ],
    ids=["declared-part", "count-of-one", "index-zero", "index-over-count", "other-index"],
)
def test_overwrite_retires_only_valid_declared_parts(
    tmp_path: Path, name: str, index: int, count: int, retired: bool
) -> None:
    part = tmp_path / name
    _write_family_part(part, "out.pdf", index, count)

    assert _overwrite_single_output(tmp_path) == [tmp_path / "out.pdf"]

    assert part.exists() is not retired


def test_overwrite_keeps_a_link_to_a_family_part(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _write_family_part(elsewhere / "kept.pdf", "out.pdf", 2, 2)
    directory = tmp_path / "outputs"
    directory.mkdir()
    (directory / "out-02.pdf").symlink_to(elsewhere / "kept.pdf")

    _overwrite_single_output(directory)

    assert (directory / "out-02.pdf").is_symlink()
    assert (elsewhere / "kept.pdf").exists()


def test_split_outputs_in_two_directories_are_refused(tmp_path: Path) -> None:
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_directory.mkdir()
    second_directory.mkdir()
    staged = [first_directory / ".a.staged", second_directory / ".b.staged"]
    for path in staged:
        _write_pdf(path)

    with pytest.raises(ValueError, match="one directory"):
        publish_ocr_pdfs(
            [(staged[0], first_directory / "a.pdf"), (staged[1], second_directory / "b.pdf")],
            overwrite=True,
        )

    assert not (first_directory / "a.pdf").exists()
    assert not (second_directory / "b.pdf").exists()


def test_family_root_in_another_directory_is_refused(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "out.pdf").write_bytes(b"the user's own file")
    staged = tmp_path / ".out.staged"
    _write_pdf(staged)

    with pytest.raises(ValueError, match="publication directory"):
        publish_ocr_pdfs(
            [(staged, tmp_path / "out.pdf")], overwrite=True, family_root=other / "out.pdf"
        )

    assert (other / "out.pdf").read_bytes() == b"the user's own file"
    assert not (tmp_path / "out.pdf").exists()


def test_racing_writer_moves_whole_batch_to_next_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = [tmp_path / ".first.staged", tmp_path / ".second.staged"]
    for path in staged:
        _write_pdf(path)
    real_publish = ocr_document_io.publish_file_exclusively

    def racing_writer_takes_second_name(source: Path, target: Path, **options: bool) -> None:
        if target == tmp_path / "part_002.pdf":
            target.write_bytes(b"another writer")
        real_publish(source, target, **options)

    monkeypatch.setattr(
        ocr_document_io, "publish_file_exclusively", racing_writer_takes_second_name
    )

    published = publish_ocr_pdfs(
        [(staged[0], tmp_path / "part_001.pdf"), (staged[1], tmp_path / "part_002.pdf")],
        overwrite=False,
    )

    assert published == [tmp_path / "part_001-1.pdf", tmp_path / "part_002-1.pdf"]
    assert not (tmp_path / "part_001.pdf").exists()
    assert (tmp_path / "part_002.pdf").read_bytes() == b"another writer"
    assert all(_pdf_page_count(path) == 1 for path in published)


def test_staged_fifo_is_refused_without_blocking(tmp_path: Path) -> None:
    staged = tmp_path / ".out.staged"
    os.mkfifo(staged)
    outcome: list[BaseException | list[Path]] = []

    def publish() -> None:
        try:
            outcome.append(publish_ocr_pdfs([(staged, tmp_path / "out.pdf")], overwrite=True))
        except (OSError, ValueError) as error:
            outcome.append(error)

    worker = threading.Thread(target=publish, daemon=True)
    worker.start()
    worker.join(timeout=5)
    blocked = worker.is_alive()
    if blocked:
        # Release the reader blocked opening the FIFO.
        os.close(os.open(staged, os.O_WRONLY | os.O_NONBLOCK))
        worker.join()

    assert not blocked
    assert len(outcome) == 1
    assert isinstance(outcome[0], ValueError)
    assert not (tmp_path / "out.pdf").exists()


def test_staged_pdf_swapped_before_open_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = tmp_path / ".out.staged"
    _write_pdf(staged)
    replacement = tmp_path / ".replacement"
    _write_pdf(replacement, pages=2)
    real_open = os.open
    swapped = []

    def swap_then_open(path, flags, *args):
        if Path(path) == staged and not swapped:
            swapped.append(path)
            os.replace(replacement, staged)
        return real_open(path, flags, *args)

    monkeypatch.setattr(ocr_document_io.os, "open", swap_then_open)

    with pytest.raises(OSError, match="changed before it was read"):
        publish_ocr_pdfs([(staged, tmp_path / "out.pdf")], overwrite=True)

    assert swapped
    assert not (tmp_path / "out.pdf").exists()


def test_reset_during_a_run_keeps_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reset Settings during a batch leaves the rest of it reading and writing
    as it began."""
    from bigocrpdf.services import settings as settings_module
    from bigocrpdf.services.settings import OcrSettings
    from bigocrpdf.utils import config_manager as config_manager_module
    from bigocrpdf.utils.checkpoint_manager import CheckpointManager
    from bigocrpdf.utils.config_manager import ConfigManager

    manager = ConfigManager(str(tmp_path / "settings.json"))
    monkeypatch.setattr(config_manager_module, "LEGACY_PATHS", {})
    monkeypatch.setattr(settings_module, "get_config_manager", lambda: manager)
    settings = OcrSettings()
    chosen = tmp_path / "chosen"
    settings.destination_folder = str(chosen)
    settings.save_in_same_folder = False
    settings.dpi = 450
    settings.convert_to_pdfa = False
    source = tmp_path / "in" / "scan.pdf"
    settings.selected_files = [str(source)]
    processor = OcrProcessor(settings, checkpoint_manager=CheckpointManager(tmp_path / "state"))
    processor._setup_processing()

    settings.reset_to_defaults()

    assert (settings.dpi, settings.convert_to_pdfa) == (300, True)
    config = processor._create_ocr_config(str(source))
    assert (config.dpi, config.convert_to_pdfa) == (450, False)
    assert processor._get_output_file_path(str(source)) == str(chosen / "scan-ocr.pdf")


@pytest.mark.parametrize("now_split", [True, False])
def test_rerun_keeps_the_family_mode(tmp_path: Path, now_split: bool) -> None:
    """An overwrite that turns a single output into a split family, or back,
    gives every new file the narrowest mode of the files it replaces."""
    source = tmp_path / "scan.pdf"
    _write_pdf(source)
    source.chmod(0o644)
    if now_split:
        _write_pdf(tmp_path / "out.pdf")
        (tmp_path / "out.pdf").chmod(0o600)
        targets = [tmp_path / "out-01.pdf", tmp_path / "out-02.pdf"]
    else:
        for index in (1, 2):
            _write_family_part(tmp_path / f"out-0{index}.pdf", "out.pdf", index, 2)
        (tmp_path / "out-01.pdf").chmod(0o640)
        (tmp_path / "out-02.pdf").chmod(0o604)
        targets = [tmp_path / "out.pdf"]
    staged = [tmp_path / f".staged-{number}" for number in range(len(targets))]
    for path in staged:
        _write_pdf(path)

    published = publish_ocr_pdfs(
        list(zip(staged, targets, strict=True)),
        overwrite=True,
        family_root=tmp_path / "out.pdf",
        source=source,
    )

    assert published == targets
    # 0o640 and 0o604 both allow only what 0o600 allows.
    assert [path.stat().st_mode & 0o777 for path in published] == [0o600] * len(targets)


class _CancelledOnSecondRead(OcrProcessor):
    """A cancel that clears ``on_file_complete`` right after its first read."""

    _callback = None
    _reads = 0

    @property
    def on_file_complete(self):
        self._reads += 1
        return self._callback if self._reads == 1 else None

    @on_file_complete.setter
    def on_file_complete(self, callback) -> None:
        self._callback = callback
        self._reads = 0


def test_cancel_during_callback_never_raises(tmp_path: Path) -> None:
    processor = _CancelledOnSecondRead(SimpleNamespace(processed_files=[]))  # type: ignore[arg-type]
    callback = MagicMock()
    processor.on_file_complete = callback

    processor._record_file_processing_result(
        "in.pdf", [str(tmp_path / "out.pdf")], True, "", [], MagicMock()
    )

    callback.assert_called_once_with("in.pdf", [str(tmp_path / "out.pdf")], "", [])


@pytest.mark.parametrize("use_original_filename", (False, True))
def test_longest_input_name_gets_valid_output(tmp_path: Path, use_original_filename: bool) -> None:
    source = tmp_path / ("é" * 125 + "a.pdf")
    # NAME_MAX, 255 bytes, is the longest name a Linux filesystem takes.
    assert len(os.fsencode(source.name)) == 255
    _write_pdf(source)
    settings = _batch_settings(Path(), tmp_path / "txt")
    settings.use_original_filename = use_original_filename
    settings.display_name = lambda path: Path(path).name
    processor = OcrProcessor(settings, checkpoint_manager=MagicMock())  # type: ignore[arg-type]
    processor._record_processing_history = MagicMock()
    processor._setup_processing()

    def succeed(_input: Path, staged: Path, _progress) -> ProcessingStats:
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1)

    engine = MagicMock()
    engine.process.side_effect = succeed
    with patch("bigocrpdf.services.ocr.backend.ProfessionalPDFOCR", return_value=engine):
        (output,) = processor._process_single_file(str(source))[3]

    name = Path(output).name
    assert len(os.fsencode(name)) <= 255 - len("-9999-999")
    assert name.startswith("é" * 100)
    assert name.endswith(".pdf" if use_original_filename else "-ocr.pdf")
    assert _pdf_page_count(Path(output)) == 1


def test_split_part_with_unparsable_xmp_drops_its_pdfa_claim(tmp_path: Path) -> None:
    """A PDF/A source whose XMP holds an entity XML does not define (as some
    producers write) still gives its split parts, without a claim they would
    not meet, rather than failing the file after its OCR."""
    import pikepdf

    from bigocrpdf.services.ocr import ocr_document_io

    xmp = (
        b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/" '
        b'xmlns:dc="http://purl.org/dc/elements/1.1/"><pdfaid:part>2</pdfaid:part>'
        b"<pdfaid:conformance>B</pdfaid:conformance><dc:title><rdf:Alt>"
        b'<rdf:li xml:lang="x-default">Caf&eacute;</rdf:li></rdf:Alt></dc:title>'
        b'</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )
    part = tmp_path / "part.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page()
        pdf.Root.Metadata = pdf.make_stream(
            xmp, Type=pikepdf.Name.Metadata, Subtype=pikepdf.Name.XML
        )
        pdf.save(part)

    ocr_document_io._write_split_family(
        part, ocr_document_io._SplitFamily(family_root="out.pdf", part_index=1, part_count=2)
    )

    with pikepdf.open(part) as pdf:
        metadata = pdf.open_metadata()
        assert "pdfaid:part" not in metadata
        assert metadata.get(ocr_document_io._XMP_FAMILY_ROOT) == "out.pdf"
