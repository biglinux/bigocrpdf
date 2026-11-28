import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from bigocrpdf.ui.conclusion_export_mixin import ConclusionExportMixin


def test_unique_path_never_falls_back_to_overwrite() -> None:
    real_descriptor = __import__("os").open("/dev/null", __import__("os").O_RDONLY)
    failures = [FileExistsError()] * 1000 + [real_descriptor]

    with patch("bigocrpdf.ui.conclusion_export_mixin.os.open", side_effect=failures):
        result = ConclusionExportMixin._reserve_unique_path("document.md")

    assert result == "document (1000).md"


def test_unknown_export_format_is_rejected() -> None:
    owner: Any = ConclusionExportMixin.__new__(ConclusionExportMixin)
    with pytest.raises(ValueError, match="unsupported export format"):
        owner._bulk_convert_one(
            "input.pdf",
            "output.txt",
            "txt",
            {},
            threading.Event(),
        )


def test_cancelled_bulk_export_reports_original_total() -> None:
    toast = MagicMock()
    owner: Any = ConclusionExportMixin.__new__(ConclusionExportMixin)
    owner.window = SimpleNamespace(ui=SimpleNamespace(show_toast=toast))
    dialog = MagicMock()

    result = owner._on_bulk_export_finished(
        dialog,
        saved=1,
        failed=0,
        cancelled=True,
        total=4,
        dest_folder="/tmp/exports",
    )

    assert result is False
    dialog.force_close.assert_called_once_with()
    toast.assert_called_once_with("Cancelled: saved 1 of 4 files")


def test_bulk_worker_marks_preexisting_cancellation() -> None:
    idle_calls = []
    cancel_event = threading.Event()
    cancel_event.set()
    owner: Any = ConclusionExportMixin.__new__(ConclusionExportMixin)
    owner._on_bulk_export_finished = MagicMock()

    with patch(
        "bigocrpdf.ui.conclusion_export_mixin.GLib.idle_add",
        side_effect=lambda *args: idle_calls.append(args),
    ):
        owner._bulk_export_worker(
            ["one.pdf", "two.pdf"],
            "/tmp",
            "md",
            {},
            cancel_event,
            MagicMock(),
            MagicMock(),
        )

    assert len(idle_calls) == 1
    assert idle_calls[0][2:6] == (0, 0, True, 2)


def test_single_export_failure_preserves_existing_target(tmp_path) -> None:
    target = tmp_path / "existing.md"
    target.write_text("KEEP", encoding="utf-8")
    owner: Any = ConclusionExportMixin.__new__(ConclusionExportMixin)
    owner._build_progress_dialog = MagicMock(
        return_value=(MagicMock(), MagicMock(), threading.Event())
    )
    owner._on_single_export_finished = MagicMock(return_value=False)

    class ImmediateThread:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self) -> None:
            self.target()

    def fail(_event: threading.Event) -> None:
        raise RuntimeError("conversion failed")

    with (
        patch("bigocrpdf.ui.conclusion_export_mixin.threading.Thread", ImmediateThread),
        patch(
            "bigocrpdf.ui.conclusion_export_mixin.GLib.idle_add",
            side_effect=lambda callback, *args: callback(*args),
        ),
    ):
        owner._run_single_export(
            str(target),
            "input.pdf",
            "Exporting…",
            "Markdown",
            False,
            fail,
        )

    assert target.read_text(encoding="utf-8") == "KEEP"


def _chosen_export_path(tmp_path, typed_name: str) -> tuple[Any, MagicMock]:
    """Run the export chooser's response for a typed name; return the owner and callback."""
    from gi.repository import Gio

    owner: Any = ConclusionExportMixin.__new__(ConclusionExportMixin)
    owner.window = MagicMock()
    owner._confirm_export_replace = MagicMock()
    callback = MagicMock()
    with patch("bigocrpdf.ui.conclusion_export_mixin.Gtk.FileDialog") as file_dialog:
        owner._show_export_file_dialog(
            title="Export",
            initial_name="scan-ocr.md",
            initial_folder=str(tmp_path),
            filter_name="Markdown",
            patterns=("*.md",),
            mime_type="text/markdown",
            callback=callback,
            error_context="Markdown",
            extensions=(".md",),
            default_extension=".md",
        )
    on_saved = file_dialog.return_value.save.call_args.kwargs["callback"]
    chooser = MagicMock()
    chooser.save_finish.return_value = Gio.File.new_for_path(str(tmp_path / typed_name))
    on_saved(chooser, MagicMock())
    return owner, callback


def test_export_asks_before_replacing_the_name_it_completed(tmp_path) -> None:
    (tmp_path / "scan-ocr.md").write_text("existing", encoding="utf-8")

    owner, callback = _chosen_export_path(tmp_path, "scan-ocr")

    callback.assert_not_called()
    owner._confirm_export_replace.assert_called_once_with(str(tmp_path / "scan-ocr.md"), callback)


@pytest.mark.parametrize("typed_name", ["scan-ocr", "scan-ocr.md"])
def test_export_needs_no_second_question(tmp_path, typed_name) -> None:
    # A new completed name, or a typed name the chooser itself confirmed.
    if typed_name.endswith(".md"):
        (tmp_path / typed_name).write_text("existing", encoding="utf-8")

    owner, callback = _chosen_export_path(tmp_path, typed_name)

    callback.assert_called_once_with(str(tmp_path / "scan-ocr.md"))
    owner._confirm_export_replace.assert_not_called()


@pytest.mark.parametrize(("response", "exported"), [("overwrite", True), ("cancel", False)])
def test_export_replace_question_decides_the_export(response, exported) -> None:
    owner: Any = ConclusionExportMixin.__new__(ConclusionExportMixin)
    owner.window = MagicMock()
    callback = MagicMock()
    dialog = MagicMock()

    with patch("bigocrpdf.ui.conclusion_export_mixin.Adw.AlertDialog", return_value=dialog):
        owner._confirm_export_replace("/exports/scan-ocr.md", callback)
    dialog.connect.call_args.args[1](dialog, response)

    assert callback.call_count == int(exported)
    if exported:
        callback.assert_called_once_with("/exports/scan-ocr.md")
