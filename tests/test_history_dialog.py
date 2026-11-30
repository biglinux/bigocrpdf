"""The processing history view and what it reads."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bigocrpdf.services.ocr.config import ProcessingStats
from bigocrpdf.services.processor import OcrProcessor
from bigocrpdf.ui.history_dialog import Adw, Gtk, present_history
from bigocrpdf.utils import history_manager as history_module
from bigocrpdf.utils.history_manager import HistoryEntry, HistoryManager


def _rows(dialog: Adw.Dialog) -> list[Adw.ActionRow]:
    toolbar = dialog.get_child()
    clamp = toolbar.get_content().get_child().get_child()
    rows = clamp.get_child()
    return [row for row in rows if isinstance(row, Adw.ActionRow)]


def _suffix_buttons(row: Adw.ActionRow) -> list[Gtk.Button]:
    found = []
    stack = [row]
    while stack:
        widget = stack.pop()
        if isinstance(widget, Gtk.Button):
            found.append(widget)
        stack.extend(widget)
    return found


def test_history_lists_the_latest_entry_first(tmp_path: Path) -> None:
    with patch.object(history_module, "HISTORY_FILE", str(tmp_path / "history.json")):
        manager = HistoryManager()
        manager.add_entry("/scans/first.pdf", "/scans/first-ocr.pdf", pages_processed=1)
        manager.add_entry("/scans/second.pdf", "/scans/second-ocr.pdf", pages_processed=2)

        assert [entry.input_path for entry in HistoryManager().entries] == [
            "/scans/second.pdf",
            "/scans/first.pdf",
        ]


def test_history_shows_file_and_outcome(tmp_path: Path) -> None:
    output = tmp_path / "report-ocr.pdf"
    output.write_bytes(b"%PDF-1.7\n")
    entries = [
        HistoryEntry(
            input_path="/scans/report.pdf",
            output_path=str(output),
            pages_processed=3,
            processing_time_seconds=75.4,
        ),
        HistoryEntry(input_path="/scans/blank.pdf", output_path="", success=False),
    ]

    dialog = present_history(Gtk.Window(), entries)

    done, failed = _rows(dialog)
    assert (done.get_title(), failed.get_title()) == ("report.pdf", "blank.pdf")
    assert "3 pages" in done.get_subtitle()
    assert "1m 15s" in done.get_subtitle()
    assert "No page could be processed." not in done.get_subtitle()
    assert "No page could be processed." in failed.get_subtitle()
    assert [button.get_tooltip_text() for button in _suffix_buttons(done)] == [
        "Open the processed file"
    ]
    assert _suffix_buttons(failed) == []
    dialog.force_close()


def test_empty_history_says_so() -> None:
    dialog = present_history(Gtk.Window(), [])

    page = dialog.get_child().get_content()
    assert isinstance(page, Adw.StatusPage)
    assert page.get_title() == "No Files Processed Yet"
    dialog.force_close()


def test_history_names_generated_input_original() -> None:
    history = MagicMock()
    settings = SimpleNamespace(original_file_paths={"/tmp/bigocrpdf_1.pdf": "/photos/receipt.png"})
    processor = OcrProcessor(settings, history_manager=history)  # type: ignore[arg-type]

    processor._record_processing_history(
        "/tmp/bigocrpdf_1.pdf", "/photos/receipt-ocr.pdf", ProcessingStats(), True
    )

    assert history.add_entry.call_args.kwargs["input_path"] == "/photos/receipt.png"


def test_history_shows_an_entry_whose_time_glib_cannot_hold() -> None:
    entry = HistoryEntry(input_path="/scans/far.pdf", output_path="", timestamp=1e15)

    dialog = present_history(Gtk.Window(), [entry])

    [row] = _rows(dialog)
    assert row.get_title() == "far.pdf"
    dialog.force_close()
