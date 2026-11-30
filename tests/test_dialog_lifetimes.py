"""Dialogs are freed once closed: no handler of their own widgets holds them."""

import gc
from types import SimpleNamespace

import gi
import pytest

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GLib

from bigocrpdf.ui.pdf_editor.editor_help_controller import EditorHelpController
from bigocrpdf.ui.pdf_options_controller import PDFOptionsController
from bigocrpdf.ui.welcome_dialog_controller import WelcomeDialogController


def _settle() -> None:
    context = GLib.MainContext.default()
    while context.pending():
        context.iteration(False)


def _options_settings() -> SimpleNamespace:
    return SimpleNamespace(
        use_original_filename=False,
        pdf_suffix="ocr",
        overwrite_existing=False,
        save_txt=False,
        separate_txt_folder=False,
        txt_folder="",
        save_odf=False,
        odf_include_images=True,
        include_date=False,
        date_format_order={"year": 1, "month": 2, "day": 3},
        include_year=True,
        include_month=True,
        include_day=True,
        include_time=False,
        _save_all_settings=lambda: True,
    )


@pytest.mark.parametrize("dialog", ["welcome", "pdf options", "editor help"])
def test_closed_dialogs_are_freed(monkeypatch, tmp_path, dialog) -> None:
    if Gdk.Display.get_default() is None:
        pytest.skip("no display")
    Adw.init()
    window = Adw.ApplicationWindow()
    shown: list[Adw.Dialog] = []
    monkeypatch.setattr(Adw.Dialog, "present", lambda self, _parent: shown.append(self))
    if dialog == "welcome":
        controller = WelcomeDialogController(window, tmp_path / "show-welcome")
        open_dialog = controller.show
    elif dialog == "editor help":
        open_dialog = EditorHelpController(window, tmp_path / "show-editor-help").show
    else:
        options = PDFOptionsController(window, _options_settings())
        open_dialog = lambda: options.show_pdf_options_dialog(lambda _saved: None)  # noqa: E731

    freed: list[int] = []
    for index in range(3):
        open_dialog()
        opened = shown.pop()
        opened.weak_ref(freed.append, index)
        opened.force_close()
        del opened
        _settle()
    gc.collect()
    _settle()

    assert sorted(freed) == [0, 1, 2]
