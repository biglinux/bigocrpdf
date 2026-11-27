"""Tests for the standalone editor command."""

import argparse
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from bigocrpdf.cli_editor_commands import _cmd_edit


def test_edit_command_checks_runtime_before_importing_editor(tmp_path: Path) -> None:
    real_import = __import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"gi.repository", "bigocrpdf.ui.pdf_editor.editor_window"}:
            raise AssertionError("editor imported before runtime validation")
        return real_import(name, globals, locals, fromlist, level)

    with (
        patch("bigocrpdf._check_gtk_dependencies", return_value=False),
        patch("builtins.__import__", side_effect=guarded_import),
    ):
        result = _cmd_edit(
            argparse.Namespace(input=tmp_path / "document.pdf"),
            logging.getLogger("test"),
        )

    assert result == 1


def _edit(document: Path, *, display: bool):
    """Run the edit command on ``document``, with or without a display, the
    application's main loop replaced: its result and the run mock."""
    from bigocrpdf.application import BigOcrPdfApp

    with (
        patch("bigocrpdf._check_gtk_dependencies", return_value=True),
        patch("gi.repository.Gtk.init_check", return_value=True),
        patch("gi.repository.Gdk.Display.get_default", return_value=object() if display else None),
        patch.object(BigOcrPdfApp, "run", autospec=True, return_value=0) as run,
    ):
        result = _cmd_edit(argparse.Namespace(input=document), logging.getLogger("test"))
    return result, run


def test_edit_command_runs_the_application_editing_the_file_in_place(tmp_path: Path) -> None:
    import pikepdf

    document = tmp_path / "document.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(document)

    result, run = _edit(document, display=True)

    [app, argv] = run.call_args.args
    assert result == 0
    assert argv == []
    assert app._edit_in_place == str(document.resolve())


@pytest.mark.parametrize(
    ("content", "display", "named"),
    [(b"%PDF-1.7\nno objects", True, "Could not open"), (None, False, "graphical display")],
    ids=["unreadable", "no-display"],
)
def test_edit_command_fails_without_opening_the_editor(
    tmp_path: Path, capsys, content: bytes | None, display: bool, named: str
) -> None:
    import pikepdf

    document = tmp_path / "document.pdf"
    if content is None:
        with pikepdf.Pdf.new() as pdf:
            pdf.add_blank_page()
            pdf.save(document)
    else:
        document.write_bytes(content)

    result, run = _edit(document, display=display)

    assert result == 1
    assert named in capsys.readouterr().err
    run.assert_not_called()


def test_each_edit_command_owns_its_process_and_the_application_actions() -> None:
    from gi.repository import Gio

    from bigocrpdf import OcrDependencyState
    from bigocrpdf.application import BigOcrPdfApp
    from bigocrpdf.config import EDITOR_APP_ID

    app = BigOcrPdfApp(
        ocr_dependency=OcrDependencyState(is_available=True), edit_in_place="/tmp/a.pdf"
    )

    assert app.get_application_id() == EDITOR_APP_ID
    assert app.get_flags() & Gio.ApplicationFlags.NON_UNIQUE
    assert not app.get_flags() & Gio.ApplicationFlags.HANDLES_COMMAND_LINE
    assert app.lookup_action("about") is not None
    assert app.lookup_action("quit") is not None
    assert app.get_accels_for_action("editor.help") == ["F1"]


def test_editing_in_place_loads_the_stylesheet_and_saves_over_the_file() -> None:
    from types import SimpleNamespace

    from bigocrpdf.application import BigOcrPdfApp

    app = SimpleNamespace(_edit_in_place="/tmp/a.pdf")
    with (
        patch("bigocrpdf.application.init_config"),
        patch("bigocrpdf.application.load_css") as load_css,
        patch("bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow") as editor,
    ):
        BigOcrPdfApp._open_editor_in_place(app, app)

    load_css.assert_called_once_with()
    editor.assert_called_once_with(application=app, pdf_path="/tmp/a.pdf", save_in_place=True)
    editor.return_value.present.assert_called_once_with()
