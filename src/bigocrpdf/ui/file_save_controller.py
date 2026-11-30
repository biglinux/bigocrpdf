"""Save extracted text through native GTK dialogs."""

import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk

from bigocrpdf.ui.pdf_editor.page_thumbnail_export import run_in_worker
from bigocrpdf.utils.durable_writes import write_text_atomically
from bigocrpdf.utils.i18n import _, describe_error, display_text
from bigocrpdf.utils.logger import logger

# The text saves each window waits for, and the windows a quit closes once
# theirs land; both touched on the main loop only.
_saves_in_progress: Counter[Gtk.Window] = Counter()
_closing_when_saved: set[Gtk.Window] = set()


def saving_text(window: Gtk.Window) -> bool:
    """Whether a text save ``window`` started has yet to land."""
    return _saves_in_progress[window] > 0


def close_once_saved(window: Gtk.Window) -> None:
    """Close ``window`` once its text saves land; one that fails keeps it open with its error."""
    # A text viewer would otherwise go with the main window the quit closes first.
    window.set_destroy_with_parent(False)
    _closing_when_saved.add(window)


class FileSaveController:
    """Own extracted-text publication dialogs."""

    def __init__(
        self,
        parent: Gtk.Window,
        show_toast: Callable[[str], None],
    ) -> None:
        self._parent = parent
        self._show_toast = show_toast

    def save_text(self, text: str, source_path: str) -> None:
        """Select a destination for the plain text extracted from ``source_path``,
        proposing its name and folder."""
        stem = display_text(os.path.splitext(os.path.basename(source_path))[0])
        dialog = Gtk.FileDialog(
            title=_("Save Extracted Text"),
            modal=True,
            initial_name=f"{stem}.txt",
            initial_folder=Gio.File.new_for_path(os.path.dirname(source_path) or os.curdir),
        )
        file_filter = Gtk.FileFilter(name=_("Text Extraction"))
        file_filter.add_mime_type("text/plain")
        file_filter.add_pattern("*.txt")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(file_filter)
        dialog.set_filters(filters)
        dialog.set_default_filter(file_filter)
        dialog.save(
            parent=self._parent,
            cancellable=None,
            callback=lambda chooser, result: self._on_save_dialog_response(chooser, result, text),
        )

    def _on_save_dialog_response(
        self,
        dialog: Gtk.FileDialog,
        result: Gio.AsyncResult,
        text: str,
    ) -> None:
        try:
            file = dialog.save_finish(result)
        except GLib.Error as error:
            dismissed = (
                error.matches(Gtk.DialogError.quark(), Gtk.DialogError.CANCELLED)
                or error.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED)
                or error.matches(Gio.io_error_quark(), Gio.IOErrorEnum.CANCELLED)
            )
            if not dismissed:
                logger.error("Error choosing text destination: %s", error)
                self._show_error_dialog(_("Save Failed"), str(error))
            return

        file_path = file.get_path()
        if file_path is None:
            self._show_error_dialog(_("Save Failed"), _("Remote locations are not supported"))
        else:
            # Only a name the chooser confirmed is replaced: one that existed
            # when it returned (a dangling link does not), never one made later.
            self._write_text_to_file(file_path, text, overwrite=os.path.exists(file_path))

    def _write_text_to_file(self, file_path: str, text: str, *, overwrite: bool) -> None:
        """Write on a worker, since a durable write can stall on a slow disk,
        and report on the main loop."""

        def write() -> Path | OSError | ValueError:
            try:
                return write_text_atomically(file_path, text, overwrite=overwrite)
            except (OSError, ValueError) as error:
                return error

        _saves_in_progress[self._parent] += 1
        # Held until reported: closing the last window must not end the write.
        application = self._parent.get_application()
        if application is not None:
            application.hold()

        def report(outcome: Path | OSError | ValueError) -> None:
            try:
                self._report_written(outcome)
            finally:
                if application is not None:
                    application.release()

        run_in_worker(write, report)

    def _report_written(self, outcome: Path | OSError | ValueError) -> None:
        window = self._parent
        _saves_in_progress[window] -= 1
        closing = window in _closing_when_saved and not saving_text(window)
        if not saving_text(window):
            del _saves_in_progress[window]
            _closing_when_saved.discard(window)
        if not isinstance(outcome, Path):
            # The window stays open with the error, whatever other saves do.
            _closing_when_saved.discard(window)
            logger.error("Error writing text to file: %s", outcome)
            self._show_error_dialog(_("Save Failed"), describe_error(outcome))
            return
        logger.info("Text saved to %s", outcome)
        if closing:
            # As a person's close does, so the window releases what it holds.
            window.close()
            return
        self._show_toast(_("Text saved to {filename}").format(filename=display_text(outcome.name)))

    def _show_error_dialog(self, title: str, message: str) -> None:
        dialog = Adw.AlertDialog(heading=title, body=message)
        dialog.add_response("ok", _("OK"))
        dialog.set_close_response("ok")
        dialog.present(self._parent)
