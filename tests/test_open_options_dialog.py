"""The dialog that opens several PDFs in the editor, by keyboard and assistive technology."""

from unittest.mock import MagicMock

import gi
import pytest

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GLib

from bigocrpdf.ui.pdf_editor.open_options_dialog import MultiPdfOpenDialog


def _settle() -> None:
    context = GLib.MainContext.default()
    while context.pending():
        context.iteration(False)


@pytest.fixture(scope="module")
def app() -> Adw.Application:
    if Gdk.Display.get_default() is None:
        pytest.skip("no display")
    application = Adw.Application()
    application.register(None)
    return application


@pytest.fixture
def dialog(monkeypatch, app):
    monkeypatch.setattr(MultiPdfOpenDialog, "_load_dialog_size", lambda _self: (500, 500))
    monkeypatch.setattr(MultiPdfOpenDialog, "_save_dialog_size", lambda _self: None)
    combined = MagicMock()
    window = MultiPdfOpenDialog(
        app, ["/a/one.pdf", "/a/two.pdf", "/a/three.pdf"], MagicMock(), combined
    )
    window.present()
    _settle()
    yield window, combined
    window.destroy()


def test_option_rows_can_be_activated_by_assistive_technology(dialog) -> None:
    window, combined = dialog
    row = window._build_option_row("Combine", "All pages", "view-paged-symbolic", combined)

    assert row.activate_action("row.activate", None)
    combined.assert_called_once_with()


def test_moving_a_file_keeps_focus_on_its_button(dialog) -> None:
    dialog, _combined = dialog
    dialog._show_order_page()
    _settle()

    dialog._move_file(0, 1)
    _settle()
    assert dialog._file_paths[1] == "/a/one.pdf"
    assert dialog.get_focus() is dialog._move_buttons[1][1]

    dialog._move_file(1, 1)
    _settle()
    # At the end of the list Move down is insensitive: focus goes to Move up.
    assert dialog.get_focus() is dialog._move_buttons[2][0]
