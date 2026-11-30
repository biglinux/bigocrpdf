"""Page manipulation actions for PDFEditorWindow: rotate, flip, move, drop, keyboard."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
from gi.repository import Gdk, Gio, GLib, Gtk

from bigocrpdf.ui.pdf_editor.editor_window_host import EditorWindowHost
from bigocrpdf.ui.pdf_editor.page_model import PageState, PDFDocument
from bigocrpdf.ui.pdf_editor.page_thumbnail_export import run_in_worker
from bigocrpdf.ui.pdf_editor.thumbnail_renderer import get_thumbnail_renderer
from bigocrpdf.ui.widgets import (
    get_default_clipboard,
    offers_copied_files,
    read_copied_files,
    write_texture_as_tiff,
)
from bigocrpdf.utils.i18n import _, describe_error, display_text, ngettext
from bigocrpdf.utils.image_pages import UnreadableImageError
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import IMAGE_EXTENSIONS
from bigocrpdf.utils.temp_manager import remove_file

if TYPE_CHECKING:
    from bigocrpdf.ui.pdf_editor.page_grid import PageGrid


_SUPPORTED_EXTENSIONS = (".pdf", *IMAGE_EXTENSIONS)


def _valid_external_drop_paths(files: Gdk.FileList) -> list[str]:
    paths = (file.get_path() for file in files.get_files())
    return [
        path
        for path in paths
        if path and os.path.exists(path) and path.lower().endswith(_SUPPORTED_EXTENSIONS)
    ]


def _count_pages(file_paths: list[str]) -> list[tuple[str, int | Exception]]:
    """Each file's page count, or why it could not be read. Blocks."""
    renderer = get_thumbnail_renderer()
    counts: list[tuple[str, int | Exception]] = []
    for path in file_paths:
        try:
            counts.append((path, renderer.get_page_count(path)))
        except Exception as error:  # reported per file on the main loop
            logger.exception(f"Failed to add file {path}")
            counts.append((path, error))
    return counts


class EditorPageActionsMixin(EditorWindowHost):
    """Mixin providing page-level actions for the PDF editor."""

    def _on_external_file_drop(
        self, _target: Gtk.DropTarget, value: Gdk.FileList, _x: float, _y: float
    ) -> bool:
        """Handle external file drop onto the editor."""
        valid_paths = _valid_external_drop_paths(value)
        if not valid_paths:
            return False

        return self._add_files_to_document(valid_paths, "dropped")

    def _add_files_to_document(
        self,
        file_paths: list[str],
        origin: str = "opened",
        on_added: Callable[[int], None] | None = None,
    ) -> bool:
        """Count the pages of ``file_paths`` (PDFs or images) in a worker,
        with editing locked, then add them in order and pass how many pages
        were added to ``on_added``. False, starting nothing, while there is
        no document or editing is locked. ``origin`` names how the files
        arrived, for the log.
        """
        if not self._document or self._editing_locked():
            return False
        document = self._document
        self._set_saving(True, _("Adding pages…"))
        run_in_worker(
            lambda: _count_pages(file_paths),
            lambda counts: self._add_counted_pages(document, counts, origin, on_added),
        )
        return True

    def _add_counted_pages(
        self,
        document: PDFDocument,
        counts: list[tuple[str, int | Exception]],
        origin: str,
        on_added: Callable[[int], None] | None,
    ) -> None:
        if self._close_prepared:
            # Closed by a quit while the files were read: nothing shows them.
            return
        self._set_saving(False)
        added_pages: list[PageState] = []
        for path, page_count in counts:
            if isinstance(page_count, Exception):
                logger.warning(f"Could not add {path}: {page_count}")
                name = display_text(os.path.basename(path))
                if isinstance(page_count, UnreadableImageError):
                    # The decoder's own words name a buffer, not the person's file.
                    message = ngettext(
                        "Could not read the image {files}", "Could not read the images {files}", 1
                    ).format(files=name)
                else:
                    message = _("Failed to add file {}: {}").format(
                        name, describe_error(page_count)
                    )
                self._show_error(message)
                continue
            for i in range(page_count):
                added_pages.append(
                    PageState(
                        page_number=i + 1,
                        position=document.total_pages + len(added_pages),
                        source_file=path,
                    )
                )
            logger.info(f"Added {page_count} pages from: {path}")
        if document is not self._document:
            # The editor holds another document now: these pages belong to none.
            added_pages.clear()

        added_count = len(added_pages)
        if added_count > 0:
            self._push_undo()
            document.pages.extend(added_pages)
            document.total_pages += added_count
            document.mark_modified()
            self._page_grid.refresh()
            self._update_status_bar()
            logger.info(f"Added {added_count} {origin} pages. Total: {document.total_pages}")
        if on_added is not None:
            on_added(added_count)
        # A close or quit asked for while the files were read.
        self._close_when_written()

    def _on_key_pressed(
        self,
        controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        """Handle keyboard shortcuts."""
        # The controller runs in the capture phase, ahead of an open dialog's
        # own widgets: their keys belong to the dialog.
        if self.get_visible_dialog() is not None:
            return False
        ctrl = state & Gdk.ModifierType.CONTROL_MASK

        if ctrl:
            return self._handle_ctrl_shortcut(keyval)

        if keyval == Gdk.KEY_Delete:
            if self._page_grid.selected_indices and not self._editing_locked():
                self._page_grid.toggle_ocr_for_selected()
            return True
        if keyval == Gdk.KEY_Escape:
            self.close()
            return True
        if keyval in (Gdk.KEY_Page_Up, Gdk.KEY_Page_Down):
            self._scroll_page(keyval == Gdk.KEY_Page_Up)
            return True
        if keyval in (Gdk.KEY_plus, Gdk.KEY_equal, Gdk.KEY_KP_Add):
            self._zoom_step(1)
            return True
        if keyval in (Gdk.KEY_minus, Gdk.KEY_underscore, Gdk.KEY_KP_Subtract):
            self._zoom_step(-1)
            return True

        return False

    def _handle_ctrl_shortcut(self, keyval: int) -> bool:
        """Dispatch Ctrl+key shortcuts. Returns True if handled."""
        dispatch = {
            Gdk.KEY_l: lambda: self._rotate_selected_pages(-90),
            Gdk.KEY_r: lambda: self._rotate_selected_pages(90),
            Gdk.KEY_z: self._undo,
            Gdk.KEY_a: self._page_grid.select_all,
            Gdk.KEY_Up: lambda: self._move_selected_pages(-1),
            Gdk.KEY_Down: lambda: self._move_selected_pages(1),
            Gdk.KEY_v: self._paste_from_clipboard,
            Gdk.KEY_s: lambda: (
                self._on_save_as_clicked if self._standalone else self._on_ok_clicked
            )(None),
        }
        handler = dispatch.get(keyval)
        if handler is None:
            return False
        # Edits wait for a running save, which writes the pages as they were.
        if not self._editing_locked():
            handler()
        return True

    def _scroll_page(self, up: bool) -> None:
        """Scroll the page grid by ~80% of visible area."""
        vadj = self._page_grid.get_vadjustment()
        step = vadj.get_page_size() * 0.8
        if up:
            vadj.set_value(max(vadj.get_lower(), vadj.get_value() - step))
        else:
            vadj.set_value(min(vadj.get_upper() - vadj.get_page_size(), vadj.get_value() + step))

    def _paste_from_clipboard(self) -> None:
        """Read clipboard and add images or PDFs as new pages."""
        clipboard = get_default_clipboard()
        if clipboard is None:
            logger.warning("Editor clipboard is unavailable because no display is active")
            return
        formats = clipboard.get_formats()

        if offers_copied_files(formats):
            read_copied_files(clipboard, None, self._on_editor_clipboard_files_ready)
        elif formats.contain_gtype(Gdk.Texture):
            clipboard.read_texture_async(None, self._on_editor_clipboard_texture_ready)
        else:
            self._show_notification(
                _("No image or PDF in the clipboard"), "dialog-warning-symbolic"
            )

    def _on_editor_clipboard_files_ready(
        self, file_paths: list[str] | None, too_large: bool
    ) -> None:
        """Add the supported files among those copied in a file manager."""
        if too_large:
            self._show_error(_("Clipboard file list is too large"))
            return
        valid = [p for p in file_paths or () if p.lower().endswith(_SUPPORTED_EXTENSIONS)]
        if valid:
            self._add_files_to_document(valid, "pasted")
        elif file_paths is not None:
            self._show_notification(
                _("No image or PDF in the clipboard"), "dialog-warning-symbolic"
            )

    def _on_editor_clipboard_texture_ready(
        self, clipboard: Gdk.Clipboard, result: Gio.AsyncResult
    ) -> None:
        """Handle clipboard image texture in the editor."""
        try:
            texture = clipboard.read_texture_finish(result)
        except GLib.Error as e:
            logger.error(f"Editor: failed to read clipboard image: {e}")
            return

        if texture is None:
            return

        def encode() -> str | OSError:
            try:
                return write_texture_as_tiff(texture, "bigocrpdf_paste_")
            except OSError as error:
                return error

        run_in_worker(encode, self._add_pasted_image)

    def _add_pasted_image(self, encoded: str | OSError) -> None:
        if isinstance(encoded, OSError):
            logger.error(f"Editor: failed to save clipboard image: {encoded}")
            self._show_error(_("Could not read the clipboard image"))
            return

        def added(page_count: int) -> None:
            if page_count == 0:
                remove_file(encoded)

        if not self._add_files_to_document([encoded], "pasted", added):
            remove_file(encoded)

    def _on_add_files_clicked(self, _button: Gtk.Button) -> None:
        """Handle Add Files button click."""
        dialog = Gtk.FileDialog()
        dialog.set_title(_("Add Files"))

        filter_any = Gtk.FileFilter()
        filter_any.set_name(_("PDFs and Images"))
        filter_any.add_mime_type("application/pdf")
        for mime in [
            "image/jpeg",
            "image/png",
            "image/webp",
            "image/tiff",
            "image/bmp",
            "image/avif",
        ]:
            filter_any.add_mime_type(mime)

        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(filter_any)
        dialog.set_filters(store)

        dialog.open_multiple(cast(Gtk.Window, self), None, self._on_pdfs_selected)

    def _on_pdfs_selected(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        """Handle PDF file selection result."""
        try:
            files = dialog.open_multiple_finish(result)
            if files:
                file_paths = [f.get_path() for f in files if f.get_path()]
                if file_paths:
                    self._add_files_to_document(file_paths)
        except GLib.Error as e:
            if "dismissed" not in str(e).lower():
                logger.error(f"Error selecting files: {e}")

    def _on_include_all(self) -> None:
        self._page_grid.select_all_for_ocr()

    def _on_exclude_all(self) -> None:
        self._page_grid.deselect_all_for_ocr()

    def _on_rotate_left(self, _action: Gio.SimpleAction, _param: GLib.Variant | None) -> None:
        """Handle rotate left action."""
        if not self._document:
            return
        self._rotate_selected_pages(-90)

    def _on_rotate_right(self, _action: Gio.SimpleAction, _param: GLib.Variant | None) -> None:
        """Handle rotate right action."""
        if not self._document:
            return
        self._rotate_selected_pages(90)

    def _on_flip_horizontal(self, _action: Gio.SimpleAction, _param: GLib.Variant | None) -> None:
        """Handle flip horizontal action."""
        if not self._document:
            return
        self._flip_selected_pages(horizontal=True)

    def _on_flip_vertical(self, _action: Gio.SimpleAction, _param: GLib.Variant | None) -> None:
        """Handle flip vertical action."""
        if not self._document:
            return
        self._flip_selected_pages(horizontal=False)

    def _rotate_selected_pages(self, degrees: int) -> None:
        """Rotate selected pages by degrees. If none selected, rotate all included."""
        pages, target = _pages_to_transform(self._page_grid)
        if not pages or degrees % 360 == 0 or self._document is None:
            return

        self._push_undo()
        for page in pages:
            page.rotate(degrees)
        self._document.mark_modified()
        self._page_grid.show_pages_transformed(pages, degrees=degrees)
        self._update_status_bar()
        logger.info(f"Rotated {len(pages)} {target} page(s) by {degrees}°")

    def _flip_selected_pages(self, horizontal: bool = True) -> None:
        """Flip selected pages. If none selected, flip all included."""
        pages, target = _pages_to_transform(self._page_grid)
        if not pages or self._document is None:
            return

        self._push_undo()
        for page in pages:
            if horizontal:
                page.toggle_flip_horizontal()
            else:
                page.toggle_flip_vertical()
        self._document.mark_modified()
        self._page_grid.show_pages_transformed(pages, flip_horizontal=horizontal)
        self._update_status_bar()
        direction = "horizontally" if horizontal else "vertically"
        logger.info(f"Flipped {len(pages)} {target} page(s) {direction}")

    def _move_selected_pages(self, direction: int) -> None:
        """Move selected pages up or down by one position."""
        if not self._document:
            return

        pages = self._document.pages
        total = len(pages)
        selected = sorted(idx for idx in self._page_grid.selected_indices if 0 <= idx < total)
        if not selected:
            return
        if any(not 0 <= idx + direction < total for idx in selected):
            return

        self._push_undo()

        # Moving up: process from top; moving down: process from bottom
        if direction == 1:
            selected = list(reversed(selected))

        swaps: list[tuple[int, int]] = []
        for idx in selected:
            new_idx = idx + direction
            pages[idx], pages[new_idx] = pages[new_idx], pages[idx]
            swaps.append((idx, new_idx))

        for i, page in enumerate(pages):
            page.position = i

        self._page_grid.selected_indices = {
            idx + direction for idx in self._page_grid.selected_indices
        }

        self._document.mark_modified()
        # Swap thumbnails in FlowBox without remove/insert (preserves scroll)
        self._page_grid.swap_pages_in_grid(swaps)
        self._update_status_bar()
        logger.info(f"Moved {len(selected)} page(s) {'up' if direction < 0 else 'down'}")


def _pages_to_transform(page_grid: PageGrid) -> tuple[list[PageState], str]:
    """The selected pages still in the document, or every included page without a selection.

    The second value names which of the two it was, for the log.
    """
    thumbnails = page_grid.thumbnails
    selected = page_grid.selected_indices
    if selected:
        chosen = [thumbnails[idx] for idx in selected if 0 <= idx < len(thumbnails)]
    else:
        chosen = thumbnails
    pages = [thumb.page_state for thumb in chosen if not thumb.page_state.deleted]
    return pages, "selected" if selected else "included"
