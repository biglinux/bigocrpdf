"""Keyboard shortcuts the applications answer on every window."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GObject, Gtk

from bigocrpdf.config import SHORTCUTS

_QUIT_OVER_DIALOG = "quit-over-dialog"

# Sections of a shortcuts dialog: a title and its (description, accelerator) items.
ShortcutGroups = tuple[tuple[str, tuple[tuple[str, str], ...]], ...]


def build_shortcuts_dialog(groups: ShortcutGroups) -> Adw.ShortcutsDialog:
    """The keyboard shortcuts dialog listing ``groups``."""
    dialog = Adw.ShortcutsDialog()
    for title, shortcuts in groups:
        section = Adw.ShortcutsSection(title=title)
        for description, accelerator in shortcuts:
            section.add(Adw.ShortcutsItem.new(description, accelerator))
        dialog.add(section)
    return dialog


def keep_quit_over_dialogs(application: Gtk.Application) -> None:
    """Answer the quit accelerator in each Adw.Dialog presented on a window of
    ``application``: a presented dialog grabs the keyboard, so the application
    accelerators the window answers do not reach it."""
    application.connect("window-added", _watch_dialogs)


def _watch_dialogs(_application: Gtk.Application, window: Gtk.Window) -> None:
    if isinstance(window, (Adw.ApplicationWindow, Adw.Window)):
        window.connect(
            "notify::visible-dialog", _add_quit_shortcut, SHORTCUTS.get("quit", "<Control>q")
        )


def _add_quit_shortcut(
    window: Adw.Window | Adw.ApplicationWindow, _pspec: GObject.ParamSpec, accelerator: str
) -> None:
    dialog = window.get_visible_dialog()
    if dialog is None or any(
        controller.get_name() == _QUIT_OVER_DIALOG for controller in dialog.observe_controllers()
    ):
        return
    controller = Gtk.ShortcutController(
        name=_QUIT_OVER_DIALOG, propagation_phase=Gtk.PropagationPhase.CAPTURE
    )
    controller.add_shortcut(
        Gtk.Shortcut(
            trigger=Gtk.ShortcutTrigger.parse_string(accelerator),
            action=Gtk.NamedAction.new("app.quit"),
        )
    )
    dialog.add_controller(controller)
