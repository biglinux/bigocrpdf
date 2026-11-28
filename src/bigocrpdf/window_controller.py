"""Actions, drag-and-drop, preferences, and session UI for the main window."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk

from bigocrpdf.ui.pdf_editor.page_thumbnail_export import run_in_worker
from bigocrpdf.ui.session_recovery_controller import SessionRecoveryController
from bigocrpdf.ui.settings_reset_controller import SettingsResetController
from bigocrpdf.ui.welcome_dialog_controller import WelcomeDialogController
from bigocrpdf.ui.widgets import (
    get_default_clipboard,
    offers_copied_files,
    paste_into_focused_text,
    read_copied_files,
    write_texture_as_tiff,
)
from bigocrpdf.utils.i18n import _, ngettext
from bigocrpdf.utils.logger import logger

if TYPE_CHECKING:
    from bigocrpdf import OcrDependencyState
    from bigocrpdf.processing_controller import ProcessingController
    from bigocrpdf.services.settings import OcrSettings
    from bigocrpdf.ui.file_selection_manager import FileSelectionManager
    from bigocrpdf.ui.window_ui import BigOcrPdfUI

_QUEUE_ACTION_NAMES = (
    "add-files",
    "start-processing",
    "remove-all-files",
    "paste-clipboard",
)


class WindowController:
    """Own main-window actions and transient interaction workflows."""

    def __init__(
        self,
        *,
        parent: Adw.ApplicationWindow,
        settings: OcrSettings,
        ui: BigOcrPdfUI,
        file_manager: FileSelectionManager,
        processing: ProcessingController,
        ocr_dependency: OcrDependencyState,
        show_ocr_unavailable: Callable[[], bool],
        welcome_config_path: str,
    ) -> None:
        self.parent = parent
        self.settings = settings
        self.ui = ui
        self.file_manager = file_manager
        self.processing = processing
        self.ocr_dependency = ocr_dependency
        self._show_ocr_unavailable = show_ocr_unavailable
        self.welcome = WelcomeDialogController(parent, welcome_config_path)
        self.sessions = SessionRecoveryController(parent, settings, ui, processing)
        self.reset = SettingsResetController(
            parent,
            settings,
            ui.settings_page_manager.sync_ui_to_settings,
            ui.show_toast,
            ui.report_settings_saved,
        )

    def setup_window_actions(self) -> None:
        """Set up window-level actions for keyboard shortcuts."""
        # Add files action (Ctrl+O)
        add_files_action = Gio.SimpleAction.new("add-files", None)
        add_files_action.connect("activate", self._on_add_files_action)
        self.parent.add_action(add_files_action)

        # Start processing action (Ctrl+Enter)
        start_action = Gio.SimpleAction.new("start-processing", None)
        start_action.connect("activate", self._on_start_processing_action)
        self.parent.add_action(start_action)

        # Cancel processing action (Escape)
        cancel_action = Gio.SimpleAction.new("cancel-processing", None)
        cancel_action.connect("activate", self._on_cancel_processing_action)
        self.parent.add_action(cancel_action)

        # Remove all files action (Ctrl+R)
        remove_all_action = Gio.SimpleAction.new("remove-all-files", None)
        remove_all_action.connect("activate", self._on_remove_all_files_action)
        self.parent.add_action(remove_all_action)

        # Paste from clipboard action (Ctrl+V)
        paste_action = Gio.SimpleAction.new("paste-clipboard", None)
        paste_action.connect("activate", self._on_paste_clipboard_action)
        self.parent.add_action(paste_action)

        self.sync_for_page()
        logger.info("Window actions set up for keyboard shortcuts")

    def _is_queue_page(self) -> bool:
        """Return whether the queue is the actual visible main page."""
        return self.ui.main_stack.get_visible_child_name() == "main_view"

    def sync_for_page(self, page_name: str | None = None) -> None:
        """Enable only the window actions valid for the visible main page."""
        current_page = page_name or self.ui.main_stack.get_visible_child_name()
        is_queue_page = current_page == "main_view"

        for action_name in _QUEUE_ACTION_NAMES:
            action = self.parent.lookup_action(action_name)
            if action is not None:
                cast(Gio.SimpleAction, action).set_enabled(is_queue_page)

        cancel_action = self.parent.lookup_action("cancel-processing")
        if cancel_action is not None:
            cast(Gio.SimpleAction, cancel_action).set_enabled(current_page == "terminal")

    def _on_add_files_action(self, _action: Gio.SimpleAction, _param) -> None:
        """Handle add files shortcut (Ctrl+O)."""
        if self._is_queue_page():
            self.file_manager.show_open_files_dialog()

    def _on_start_processing_action(self, _action: Gio.SimpleAction, _param) -> None:
        """Handle start processing shortcut (Ctrl+Enter)."""
        if self._is_queue_page() and self.settings.selected_files:
            if not self.ocr_dependency.is_available:
                self._show_ocr_unavailable()
                return
            self.processing.start()

    def _on_cancel_processing_action(self, _action: Gio.SimpleAction, _param) -> None:
        """Handle cancel processing shortcut (Escape)."""
        current_page = self.ui.main_stack.get_visible_child_name()
        if current_page == "terminal":
            self.processing.cancel()

    def _on_remove_all_files_action(self, _action: Gio.SimpleAction, _param) -> None:
        """Handle remove all files shortcut (Ctrl+R)."""
        if self._is_queue_page():
            self.ui.custom_header_bar.ask_to_clear_queue()

    def _on_paste_clipboard_action(self, _action: Gio.SimpleAction, _param) -> None:
        """Handle paste from clipboard (Ctrl+V).

        Reads the system clipboard and adds images or file URIs to the
        processing queue. Supports:
        - Image data (screenshots / copied images)
        - File URIs (files copied in a file manager)
        """
        if paste_into_focused_text(self.parent) or not self._is_queue_page():
            return

        clipboard = get_default_clipboard()
        if clipboard is None:
            logger.warning("Clipboard is unavailable because no display is active")
            return
        formats = clipboard.get_formats()

        if offers_copied_files(formats):
            read_copied_files(clipboard, None, self._on_clipboard_files_ready)
        elif formats.contain_gtype(Gdk.Texture):
            clipboard.read_texture_async(None, self._on_clipboard_texture_ready)
        else:
            self.ui.show_toast(_("No image or PDF in the clipboard"))

    def _on_clipboard_files_ready(self, file_paths: list[str] | None, too_large: bool) -> None:
        """Queue the supported files among those copied in a file manager."""
        if not self._is_queue_page():
            return
        if too_large:
            self.ui.show_toast(_("Clipboard file list is too large"))
            return
        if file_paths is None:
            self.ui.show_toast(_("Could not read the files in the clipboard"))
            return
        if not file_paths:
            self.ui.show_toast(_("No supported files in clipboard"))
            return

        self.ui.dialogs_manager.queue_files(
            file_paths,
            "pasted",
            self._report_clipboard_files_added,
            lambda: self.ui.show_toast(_("No supported files in clipboard")),
        )

    def _report_clipboard_files_added(self, added: int) -> None:
        if added:
            self.ui.update_file_info()
            self.ui.show_toast(
                ngettext(
                    "{count} file added from clipboard",
                    "{count} files added from clipboard",
                    added,
                ).format(count=added)
            )

    def _on_clipboard_texture_ready(
        self, clipboard: Gdk.Clipboard, result: Gio.AsyncResult
    ) -> None:
        """Queue a pasted image, such as a screenshot, written to a file off the main loop."""
        try:
            texture = clipboard.read_texture_finish(result)
        except GLib.Error as error:
            logger.error("Failed to read clipboard image: %s", error)
            self.ui.show_toast(_("Could not read the clipboard image"))
            return

        if not self._is_queue_page():
            return
        if texture is None:
            self.ui.show_toast(_("No image or PDF in the clipboard"))
            return

        def encode() -> str | OSError:
            try:
                return write_texture_as_tiff(texture, "bigocrpdf_paste_")
            except OSError as error:
                return error

        run_in_worker(encode, self._queue_pasted_image)

    def _queue_pasted_image(self, encoded: str | OSError) -> None:
        if isinstance(encoded, OSError):
            logger.error("Failed to save clipboard image: %s", encoded)
            self.ui.show_toast(_("Could not read the pasted image: {error}").format(error=encoded))
            return

        def on_queued(queued: int) -> None:
            if queued:
                self.ui.update_file_info()
                self.ui.show_toast(_("Image from clipboard added"))

        self.settings._name_pasted_image(encoded, self._pasted_image_path())
        self.ui.dialogs_manager.queue_images_as_pdfs([[encoded]], on_queued, remove_sources=True)

    def _pasted_image_path(self) -> str:
        """The file a pasted image's output is named after: it has no folder of
        its own, so it goes to the destination folder, else to Documents."""
        folders = (
            self.settings.destination_folder,
            GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_DOCUMENTS),
        )
        folder = next((path for path in folders if path and os.path.isdir(path)), None)
        stamp = time.strftime("%Y-%m-%d %H-%M-%S")
        name = _("Pasted image {time}").format(time=stamp)
        return os.path.join(folder or GLib.get_home_dir(), f"{name}.png")

    def setup_global_drag_drop(self) -> None:
        """Set up global drag and drop for the entire window."""
        drop_target = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop_target.connect("drop", self._on_global_drop)
        drop_target.connect("enter", self._on_global_drop_enter)
        self.parent.add_controller(drop_target)
        logger.info("Global drag & drop enabled")

    def _on_global_drop(self, _drop_target: Gtk.DropTarget, value, _x: float, _y: float) -> bool:
        """Handle global file drop on the window.

        Args:
            _drop_target: The drop target controller
            value: The dropped file or files
            _x: X coordinate
            _y: Y coordinate

        Returns:
            True if drop was handled
        """
        if not self._is_queue_page():
            return False

        return self.ui.settings_page_manager._on_drop(_drop_target, value, _x, _y)

    def _on_global_drop_enter(
        self, _drop_target: Gtk.DropTarget, _x: float, _y: float
    ) -> Gdk.DragAction:
        """Handle drag enter on the window."""
        if self._is_queue_page():
            return Gdk.DragAction.COPY
        return Gdk.DragAction(0)

    def clear_file_queue(self) -> None:
        """Clear all files from the queue and repaint the queue from the model.

        The repaint is unconditional because an empty model does not imply an
        empty screen: every file is removed as it finishes processing, while
        the terminal page is showing and nothing repaints. Returning early on
        "the model did not change" would leave a finished batch still listed and
        the header button stuck on the label it took when processing began.
        """
        self.settings._clear_files()
        self.ui.update_file_info()
