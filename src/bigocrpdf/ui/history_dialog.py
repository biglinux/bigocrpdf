"""Processing history: the files processed with OCR, most recent first."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk

from bigocrpdf.ui.widgets import launch_file
from bigocrpdf.utils.a11y import set_a11y_label
from bigocrpdf.utils.format_utils import format_elapsed_time
from bigocrpdf.utils.history_manager import HistoryEntry
from bigocrpdf.utils.i18n import _, display_text, ngettext

if TYPE_CHECKING:
    from bigocrpdf.window import BigOcrPdfWindow


def present_history(window: BigOcrPdfWindow, entries: list[HistoryEntry]) -> Adw.Dialog:
    """Show *entries* in a dialog over *window* and return the dialog."""
    toolbar = Adw.ToolbarView()
    toolbar.add_top_bar(Adw.HeaderBar())
    if entries:
        rows = Gtk.ListBox(
            selection_mode=Gtk.SelectionMode.NONE,
            valign=Gtk.Align.START,
            css_classes=["boxed-list"],
        )
        for entry in entries:
            rows.append(_entry_row(window, entry))
        clamp = Adw.Clamp(
            child=rows, margin_top=12, margin_bottom=12, margin_start=12, margin_end=12
        )
        toolbar.set_content(Gtk.ScrolledWindow(child=clamp, vexpand=True))
    else:
        toolbar.set_content(
            Adw.StatusPage(
                icon_name="clock-symbolic",
                title=_("No Files Processed Yet"),
                description=_("Each file you process with OCR is listed here."),
            )
        )
    dialog = Adw.Dialog(
        title=_("Processing History"), content_width=600, content_height=560, child=toolbar
    )
    dialog.present(window)
    return dialog


def _entry_row(window: BigOcrPdfWindow, entry: HistoryEntry) -> Adw.ActionRow:
    """One processed file: when, how many pages and how long, and whether it failed."""
    details = [
        ngettext("{count} page", "{count} pages", entry.pages_processed).format(
            count=entry.pages_processed
        ),
        format_elapsed_time(round(entry.processing_time_seconds)),
    ]
    # A time GLib cannot represent, past the year 9999, leaves the date out:
    # PyGObject raises for it rather than returning None.
    try:
        moment = GLib.DateTime.new_from_unix_local(int(entry.timestamp))
    except (TypeError, OverflowError):
        moment = None
    if moment is not None:
        details.insert(0, moment.format("%x %X") or "")
    if not entry.success:
        details.append(_("No page could be processed."))
    row = Adw.ActionRow(
        title=display_text(os.path.basename(entry.input_path)),
        subtitle=" · ".join(details),
        use_markup=False,
    )
    icon = "x-office-document-symbolic" if entry.success else "dialog-warning-symbolic"
    # The subtitle says what the warning icon shows.
    row.add_prefix(Gtk.Image(icon_name=icon, accessible_role=Gtk.AccessibleRole.PRESENTATION))
    if entry.success and os.path.isfile(entry.output_path):
        open_button = Gtk.Button(
            # Adwaita draws document-open as an open folder.
            icon_name="x-office-document-symbolic",
            tooltip_text=_("Open the processed file"),
            valign=Gtk.Align.CENTER,
            css_classes=["flat"],
        )
        set_a11y_label(open_button, _("Open the processed file"))
        open_button.connect("clicked", lambda _button: launch_file(window, entry.output_path))
        row.add_suffix(open_button)
    return row
