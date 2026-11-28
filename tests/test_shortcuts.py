"""Shortcuts the applications answer on every window."""

import gi
import pytest

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk

from bigocrpdf.config import SHORTCUTS
from bigocrpdf.ui.shortcuts import keep_quit_over_dialogs


def _settle() -> None:
    context = GLib.MainContext.default()
    while context.pending():
        context.iteration(False)


def _quit_shortcuts(dialog: Adw.Dialog) -> list[tuple[str, str]]:
    return [
        (shortcut.get_trigger().to_string(), shortcut.get_action().get_action_name())
        for controller in dialog.observe_controllers()
        if isinstance(controller, Gtk.ShortcutController)
        for shortcut in controller
        if isinstance(shortcut.get_action(), Gtk.NamedAction)
    ]


@pytest.mark.parametrize("window_type", [Adw.ApplicationWindow, Adw.Window])
def test_presented_dialog_answers_quit(window_type) -> None:
    application = Adw.Application(
        application_id=f"br.com.biglinux.bigocrpdf.tests.Quit{window_type.__name__}",
        flags=Gio.ApplicationFlags.NON_UNIQUE,
    )
    application.register(None)
    keep_quit_over_dialogs(application)
    window = window_type(application=application)
    dialog = Adw.AlertDialog(heading="Open")
    dialog.add_response("close", "Close")

    for _ in range(2):
        dialog.present(window)
        _settle()
        dialog.force_close()
        _settle()

    assert _quit_shortcuts(dialog) == [(SHORTCUTS["quit"], "app.quit")]
    window.destroy()
