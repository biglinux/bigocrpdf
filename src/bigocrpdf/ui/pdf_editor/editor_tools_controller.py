"""Document-level tool controller for PDFEditorWindow."""

from __future__ import annotations

import locale
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk

from bigocrpdf.utils.a11y import set_a11y_label
from bigocrpdf.utils.i18n import _, display_text
from bigocrpdf.utils.logger import logger

if TYPE_CHECKING:
    from bigocrpdf.services.pdf_operations import OperationResult
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow


class EditorToolsController:
    """Own the editor's compress, split, and reverse workflows."""

    def __init__(self, owner: PDFEditorWindow) -> None:
        self._owner = owner

    def compress(self, _action, _param) -> None:
        """Show compress dialog and compress the document."""
        if not self._owner._document:
            return

        dialog = Adw.AlertDialog()
        dialog.set_heading(_("Compress PDF"))
        dialog.set_body(
            _(
                "Reduce the file size by compressing the images inside the PDF. "
                "Lower values produce smaller files but with less image detail."
            )
        )

        quality_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        quality_box.set_halign(Gtk.Align.CENTER)

        quality_row, quality_spin = _labeled_spin(_("Image Quality:"), 10, 95, 5, 60)
        quality_box.append(quality_row)

        quality_hint = Gtk.Label(
            label=_("10 = smallest file, 95 = best quality. 60 is a good default.")
        )
        quality_hint.add_css_class("dim-label")
        quality_hint.add_css_class("caption")
        quality_box.append(quality_hint)

        dpi_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        dpi_box.set_halign(Gtk.Align.CENTER)

        dpi_row, dpi_spin = _labeled_spin(_("Image Resolution (DPI):"), 72, 600, 10, 150)
        dpi_box.append(dpi_row)

        dpi_hint = Gtk.Label(
            label=_("72 = screen only, 150 = digital reading, 300 = print quality.")
        )
        dpi_hint.add_css_class("dim-label")
        dpi_hint.add_css_class("caption")
        dpi_box.append(dpi_hint)

        content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        content_box.set_margin_start(24)
        content_box.set_margin_end(24)
        content_box.append(quality_box)
        content_box.append(dpi_box)
        dialog.set_extra_child(content_box)

        dialog.add_response("cancel", _("Cancel"))
        dialog.add_response("compress", _("Compress"))
        dialog.set_response_appearance("compress", Adw.ResponseAppearance.SUGGESTED)

        dialog.connect(
            "response",
            lambda d, r: (
                self._do_compress(int(quality_spin.get_value()), int(dpi_spin.get_value()))
                if r == "compress"
                else None
            ),
        )
        dialog.present(self._owner)

    def _do_compress(self, quality: int, dpi: int) -> None:
        """Execute PDF compression."""
        document = self._owner._document
        if not document:
            return

        from bigocrpdf.services.pdf_operations import OperationResult, compress_pdf
        from bigocrpdf.ui.pdf_editor.page_operations import apply_changes_to_pdf
        from bigocrpdf.ui.pdf_editor.page_thumbnail_export import run_in_worker
        from bigocrpdf.utils.temp_manager import mkstemp as _mkstemp
        from bigocrpdf.utils.temp_manager import remove_file as _rmfile

        # The worker writes a copy, since the user may keep editing meanwhile.
        snapshot = document.snapshot()
        fd, tmp_edited = _mkstemp(suffix=".pdf", prefix="bigocr_edit_")
        os.close(fd)
        fd2, tmp_compressed = _mkstemp(suffix=".pdf", prefix="bigocr_cmp_")
        os.close(fd2)

        def compress() -> tuple[OperationResult, int]:
            try:
                if not apply_changes_to_pdf(snapshot, tmp_edited):
                    message = _("Failed to prepare document for compression.")
                    return OperationResult(success=False, message=message), 0
                size_before = os.path.getsize(tmp_edited)
                result = compress_pdf(
                    tmp_edited, tmp_compressed, image_quality=quality, image_dpi=dpi
                )
            except Exception as error:
                # The result must reach the main loop, or the busy banner stays.
                logger.exception("Compression failed")
                return OperationResult(success=False, message=str(error)), 0
            finally:
                _rmfile(tmp_edited)
            return result, size_before

        self._owner._actions["compress"].set_enabled(False)
        self._owner._show_busy(_("Optimizing image compression…"))
        run_in_worker(compress, lambda outcome: self._offer_compressed(*outcome, tmp_compressed))

    def _offer_compressed(
        self, result: OperationResult, size_before: int, tmp_compressed: str
    ) -> None:
        """Show what compression achieved and offer to save it, or report why there is none."""
        from bigocrpdf.utils.temp_manager import remove_file as _rmfile

        self._owner._actions["compress"].set_enabled(True)
        self._owner._end_busy()
        if not self._owner.get_mapped():
            # The editor was closed while the document was being compressed.
            _rmfile(tmp_compressed)
            return
        if not result.success:
            _rmfile(tmp_compressed)
            self._owner._show_error(_("Compression failed: {}").format(result.message))
            return

        size_after = os.path.getsize(tmp_compressed)
        change = (size_after - size_before) / size_before * 100 if size_before else 0.0
        message = _("Size change: {before} → {after} ({percent}%)").format(
            before=GLib.format_size(size_before),
            after=GLib.format_size(size_after),
            percent=locale.format_string("%+.1f", change),
        )
        dialog = Adw.AlertDialog()
        dialog.set_body(message)
        if size_after < size_before:
            dialog.set_heading(_("Save Compressed PDF"))
            dialog.add_response("cancel", _("Cancel"))
            dialog.add_response("save", _("Save As"))
            dialog.set_response_appearance("save", Adw.ResponseAppearance.SUGGESTED)
            dialog.set_default_response("save")
        else:
            dialog.set_heading(_("Compression would not make this PDF smaller"))
            dialog.add_response("cancel", _("Close"))
        dialog.set_close_response("cancel")
        dialog.connect(
            "response",
            lambda _d, response: (
                self._choose_compressed_destination(tmp_compressed, message)
                if response == "save"
                else _rmfile(tmp_compressed)
            ),
        )
        dialog.present(self._owner)

    def _choose_compressed_destination(self, tmp_compressed: str, message: str) -> None:
        dialog = Gtk.FileDialog()
        dialog.set_title(_("Save Compressed PDF"))
        stem = display_text(Path(self._owner._display_path or "document").stem)
        dialog.set_initial_name(f"compressed_{stem}.pdf")
        dialog.set_initial_folder(Gio.File.new_for_path(self._owner._default_save_dir()))

        pdf_filter = Gtk.FileFilter()
        pdf_filter.set_name(_("PDF Files"))
        pdf_filter.add_pattern("*.pdf")
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(pdf_filter)
        dialog.set_filters(store)

        dialog.save(
            self._owner,
            None,
            lambda d, r: self._finish_compress_save(d, r, tmp_compressed, message),
        )

    def _finish_compress_save(self, dialog, result, tmp_path, message) -> None:
        """Finish saving the compressed file."""
        from bigocrpdf.utils.durable_writes import copy_file_atomically
        from bigocrpdf.utils.temp_manager import remove_tracked_file

        try:
            file = dialog.save_finish(result)
            if file:
                path = file.get_path()
                if path:
                    copy_file_atomically(
                        tmp_path,
                        path,
                        overwrite=True,
                    )
                    self._owner._show_info(message)
        except GLib.Error:
            pass
        except (OSError, ValueError) as e:
            self._owner._show_error(_("Failed to save compressed PDF: {}").format(str(e)))
        finally:
            remove_tracked_file(tmp_path)

    def split_pages(self, _action, _param) -> None:
        """Show split-by-pages dialog."""
        self._ask_split_value(
            _("Split by Page Count"),
            _("Split the document into parts with a fixed number of pages each."),
            _labeled_spin(_("Pages per file:"), 1, 9999, 1, 5),
            lambda spin: self._pick_output_dir_and_split("pages", int(spin.get_value())),
        )

    def split_size(self, _action, _param) -> None:
        """Show split-by-size dialog."""
        self._ask_split_value(
            _("Split by File Size"),
            _("Split the document so each part is at most the specified size."),
            _labeled_spin(_("Max size (MB):"), 1, 500, 1, 10),
            lambda spin: self._pick_output_dir_and_split("size", float(spin.get_value())),
        )

    def _ask_split_value(
        self,
        heading: str,
        body: str,
        labeled_spin: tuple[Gtk.Box, Gtk.SpinButton],
        on_split: Callable[[Gtk.SpinButton], None],
    ) -> None:
        if not self._owner._document:
            return

        row, spin = labeled_spin
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.set_extra_child(row)
        dialog.add_response("cancel", _("Cancel"))
        dialog.add_response("split", _("Split"))
        dialog.set_response_appearance("split", Adw.ResponseAppearance.SUGGESTED)

        def on_response(_dialog: Adw.AlertDialog, response: str) -> None:
            if response == "split":
                on_split(spin)

        dialog.connect("response", on_response)
        dialog.present(self._owner)

    def _pick_output_dir_and_split(self, mode: str, value: float) -> None:
        """Let user pick an output directory, then run the split."""
        dialog = Gtk.FileDialog()
        dialog.set_title(_("Select Output Directory"))
        dialog.set_initial_folder(Gio.File.new_for_path(self._owner._default_save_dir()))

        dialog.select_folder(
            self._owner,
            None,
            lambda d, r: self._finish_split(d, r, mode, value),
        )

    def _finish_split(self, dialog, result, mode: str, value: float) -> None:
        """Split the document into the chosen directory, in a worker."""
        try:
            folder = dialog.select_folder_finish(result)
            if not folder:
                return
            output_dir = folder.get_path()
            if not output_dir:
                return
        except GLib.Error:
            return

        document = self._owner._document
        if document is None:
            return

        from bigocrpdf.services.pdf_operations import split_by_pages, split_by_size
        from bigocrpdf.ui.pdf_editor.page_operations import apply_changes_to_pdf
        from bigocrpdf.utils.temp_manager import mkstemp as _mkstemp
        from bigocrpdf.utils.temp_manager import remove_file as _rmfile

        # The worker writes a copy, since the user may keep editing meanwhile.
        snapshot = document.snapshot()
        # The opened file names the parts, not the temporary PDF an image became.
        original_stem = Path(self._owner._display_path or document.path).stem

        def split() -> tuple[bool, str]:
            """Whether the parts were written, and the message saying so or why not."""
            tmp_path = None
            try:
                fd, tmp_path = _mkstemp(suffix=".pdf", prefix="bigocr_split_")
                os.close(fd)
                if not apply_changes_to_pdf(snapshot, tmp_path):
                    return False, _("Failed to prepare document for splitting.")
                if mode == "pages":
                    parts = split_by_pages(tmp_path, output_dir, int(value), prefix=original_stem)
                else:
                    parts = split_by_size(tmp_path, output_dir, value, prefix=original_stem)
            except Exception as error:
                # The result must reach the main loop, or the busy banner stays.
                logger.exception("Split failed")
                return False, _("Split failed: {}").format(str(error))
            finally:
                if tmp_path is not None:
                    _rmfile(tmp_path)
            return True, _("Parts: {parts} · Pages: {pages}").format(
                parts=parts.parts, pages=parts.total_pages
            )

        def split_done(outcome: tuple[bool, str]) -> None:
            succeeded, message = outcome
            self._owner._actions["split-pages"].set_enabled(True)
            self._owner._actions["split-size"].set_enabled(True)
            self._owner._end_busy()
            if succeeded:
                self._owner._show_info(message)
            else:
                self._owner._show_error(message)

        self._owner._actions["split-pages"].set_enabled(False)
        self._owner._actions["split-size"].set_enabled(False)
        self._owner._show_busy(_("Splitting…"))
        self._owner._run_file_write(split, split_done)

    def reverse(self, _action, _param) -> None:
        """Reverse the page order."""
        if not self._owner._document:
            return

        pages = sorted(self._owner._document.pages, key=lambda page: page.position)
        total = len(pages)
        if total < 2:
            return

        self._owner._push_undo()
        for i, page in enumerate(pages):
            page.position = total - 1 - i

        self._owner._document.mark_modified()
        self._owner._page_grid.refresh()
        self._owner._update_status_bar()
        logger.info("Reversed page order")


def _labeled_spin(
    label: str, lower: float, upper: float, step: float, value: float
) -> tuple[Gtk.Box, Gtk.SpinButton]:
    """A centered row of *label* and a spin button that screen readers announce by it."""
    row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    row.set_halign(Gtk.Align.CENTER)
    spin = Gtk.SpinButton.new_with_range(lower, upper, step)
    spin.set_value(value)
    set_a11y_label(spin, label)
    row.append(Gtk.Label(label=label))
    row.append(spin)
    return row, spin
