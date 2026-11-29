"""Tests for safe extracted-text publication."""

from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")

from unittest.mock import MagicMock

import pytest
from gi.repository import Gio, GLib, Gtk

from bigocrpdf.ui import file_save_controller
from bigocrpdf.ui.file_save_controller import FileSaveController


@pytest.fixture(autouse=True)
def _write_at_once(monkeypatch):
    """Run the worker's write and its report in the test's own thread."""
    monkeypatch.setattr(file_save_controller, "run_in_worker", lambda work, done: done(work()))


def _controller() -> FileSaveController:
    return FileSaveController(MagicMock(), MagicMock())


def _dialog_error(code: Gtk.DialogError, message: str = "dialog error") -> GLib.Error:
    return GLib.Error.new_literal(Gtk.DialogError.quark(), message, code)


def test_dismissed_save_dialog_is_silent() -> None:
    controller = _controller()
    dialog = MagicMock()
    dialog.save_finish.side_effect = _dialog_error(Gtk.DialogError.DISMISSED)
    controller._show_error_dialog = MagicMock()

    controller._on_save_dialog_response(dialog, MagicMock(), "text")

    controller._show_error_dialog.assert_not_called()


def test_failed_save_dialog_reports_the_error() -> None:
    controller = _controller()
    dialog = MagicMock()
    dialog.save_finish.side_effect = _dialog_error(Gtk.DialogError.FAILED, "portal failed")
    controller._show_error_dialog = MagicMock()

    controller._on_save_dialog_response(dialog, MagicMock(), "text")

    controller._show_error_dialog.assert_called_once()
    assert "portal failed" in controller._show_error_dialog.call_args.args[1]


def test_remote_save_destination_is_rejected() -> None:
    controller = _controller()
    dialog = MagicMock()
    dialog.save_finish.return_value = Gio.File.new_for_uri("sftp://example.invalid/extracted.txt")
    controller._show_error_dialog = MagicMock()

    controller._on_save_dialog_response(dialog, MagicMock(), "text")

    controller._show_error_dialog.assert_called_once_with(
        "Save Failed", "Remote locations are not supported"
    )


def test_replacement_confirmed_in_the_chooser_is_written(tmp_path: Path) -> None:
    target = tmp_path / "text.txt"
    target.write_text("existing", encoding="utf-8")
    show_toast = MagicMock()
    controller = FileSaveController(MagicMock(), show_toast)
    dialog = MagicMock()
    dialog.save_finish.return_value = Gio.File.new_for_path(str(target))

    controller._on_save_dialog_response(dialog, MagicMock(), "new")

    assert target.read_text(encoding="utf-8") == "new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["text.txt"]
    show_toast.assert_called_once_with("Text saved to text.txt")


def test_file_created_after_the_chooser_is_kept(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "text.txt"
    show_toast = MagicMock()
    controller = FileSaveController(MagicMock(), show_toast)
    dialog = MagicMock()
    dialog.save_finish.return_value = Gio.File.new_for_path(str(target))

    def another_program_writes_first(work, done):
        target.write_text("other", encoding="utf-8")
        done(work())

    monkeypatch.setattr(file_save_controller, "run_in_worker", another_program_writes_first)

    controller._on_save_dialog_response(dialog, MagicMock(), "new")

    assert target.read_text(encoding="utf-8") == "other"
    [saved] = [path for path in tmp_path.iterdir() if path != target]
    assert saved.read_text(encoding="utf-8") == "new"
    show_toast.assert_called_once_with(f"Text saved to {saved.name}")


def test_dangling_link_chosen_is_kept(tmp_path: Path) -> None:
    target = tmp_path / "text.txt"
    target.symlink_to(tmp_path / "nowhere")
    show_toast = MagicMock()
    controller = FileSaveController(MagicMock(), show_toast)
    dialog = MagicMock()
    dialog.save_finish.return_value = Gio.File.new_for_path(str(target))

    controller._on_save_dialog_response(dialog, MagicMock(), "new")

    assert target.is_symlink()
    [saved] = [path for path in tmp_path.iterdir() if path != target]
    assert saved.read_text(encoding="utf-8") == "new"
    show_toast.assert_called_once_with(f"Text saved to {saved.name}")


def test_overwrite_replaces_symlink_without_touching_target(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP", encoding="utf-8")
    target = tmp_path / "text.txt"
    target.symlink_to(victim)
    controller = _controller()

    controller._write_text_to_file(str(target), "replacement", overwrite=True)

    assert victim.read_text(encoding="utf-8") == "KEEP"
    assert not target.is_symlink()
    assert target.read_text(encoding="utf-8") == "replacement"


def test_missing_parent_is_reported_without_creating_directories(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "text.txt"
    controller = _controller()
    controller._show_error_dialog = MagicMock()

    controller._write_text_to_file(str(target), "text", overwrite=False)

    assert not target.parent.exists()
    controller._show_error_dialog.assert_called_once()


def test_save_proposes_the_document_name_and_folder(monkeypatch, tmp_path: Path) -> None:
    shown = []
    monkeypatch.setattr(Gtk.FileDialog, "save", lambda dialog, **_kwargs: shown.append(dialog))

    _controller().save_text("text", str(tmp_path / "scan-ocr.pdf"))

    [dialog] = shown
    assert dialog.get_initial_name() == "scan-ocr.txt"
    assert dialog.get_initial_folder().get_path() == str(tmp_path)


@pytest.mark.parametrize("written", [True, False])
def test_text_save_holds_the_application(monkeypatch, tmp_path: Path, written: bool) -> None:
    """Closing the last window while its text is written leaves the
    application running until the outcome is reported."""
    pending = []
    monkeypatch.setattr(
        file_save_controller, "run_in_worker", lambda work, done: pending.append((work, done))
    )
    controller = _controller()
    controller._show_error_dialog = MagicMock()
    app = controller._parent.get_application.return_value
    target = tmp_path / "text.txt" if written else tmp_path / "missing" / "text.txt"

    controller._write_text_to_file(str(target), "words", overwrite=False)

    app.hold.assert_called_once_with()
    app.release.assert_not_called()
    work, done = pending.pop()
    done(work())
    app.release.assert_called_once_with()
