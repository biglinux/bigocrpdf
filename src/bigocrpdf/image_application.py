"""Standalone image OCR application.

It has its own application id so Wayland taskbars group its window apart
from the PDF application.
"""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk

from bigocrpdf import OcrDependencyState
from bigocrpdf.config import (
    APP_DEVELOPERS,
    APP_ISSUES,
    APP_VERSION,
    APP_WEBSITE,
    IMAGE_APP_ICON_NAME,
    IMAGE_APP_ID,
    SHORTCUTS,
)
from bigocrpdf.ui.image_ocr_window import ImageOcrWindow, shortcuts_dialog
from bigocrpdf.ui.shortcuts import keep_quit_over_dialogs
from bigocrpdf.ui.widgets import load_css
from bigocrpdf.utils.i18n import _
from bigocrpdf.utils.icons import setup_icons
from bigocrpdf.utils.logger import logger


class ImageOcrApp(Adw.Application):
    """Standalone application for Image OCR.

    Uses a separate application_id (br.com.biglinux.bigocrimage) so that
    it appears as a separate application in the Wayland taskbar.
    """

    def __init__(self, *, ocr_dependency: OcrDependencyState) -> None:
        """Initialize the image OCR application."""
        super().__init__(
            application_id=IMAGE_APP_ID,
            flags=Gio.ApplicationFlags.HANDLES_OPEN,
        )
        self.ocr_dependency = ocr_dependency

        self.add_main_option(
            "version",
            ord("v"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            _("Print version information and exit"),
            None,
        )
        # setup_environment() has applied these already; GApplication only has
        # to accept them.
        self.add_main_option(
            "debug",
            ord("d"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            _("Enable debug mode"),
            None,
        )
        self.add_main_option(
            "verbose",
            0,
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            _("Enable verbose output"),
            None,
        )

        self.connect("activate", self.on_activate)
        self.connect("open", self.on_open)
        self.connect("handle-local-options", self.on_handle_local_options)
        self.connect("shutdown", self._on_shutdown)
        keep_quit_over_dialogs(self)

        self._setup_actions()

    def do_startup(self) -> None:
        """Register the bundled icon theme before any widget is created."""
        Adw.Application.do_startup(self)
        setup_icons()

    def _setup_actions(self) -> None:
        """Set up application actions."""
        # About action
        about_action = Gio.SimpleAction.new("about", None)
        about_action.connect("activate", self.on_about_action)
        self.add_action(about_action)

        shortcuts_action = Gio.SimpleAction.new("shortcuts", None)
        shortcuts_action.connect("activate", self._on_shortcuts_action)
        self.add_action(shortcuts_action)

        # Quit action
        quit_action = Gio.SimpleAction.new("quit", None)
        quit_action.connect("activate", self._on_quit_action)
        self.add_action(quit_action)

        self.set_accels_for_action("app.quit", [SHORTCUTS.get("quit", "<Control>q")])
        self.set_accels_for_action("app.shortcuts", ["<Control>question"])
        self.set_accels_for_action(
            "win.paste-clipboard",
            [SHORTCUTS.get("paste-clipboard", "<Control>v")],
        )
        self.set_accels_for_action(
            "win.cancel-processing",
            [SHORTCUTS.get("cancel-processing", "Escape")],
        )

    def _prepare_image_windows_for_shutdown(self) -> None:
        """Cancel window-owned workers before application teardown."""
        for window in self.get_windows():
            if isinstance(window, ImageOcrWindow):
                window.prepare_close()

    def _on_quit_action(self, *_args: object) -> None:
        """Prepare image windows before the explicit quit action."""
        self._prepare_image_windows_for_shutdown()
        self.quit()

    def _on_shutdown(self, *_args: object) -> None:
        """Defensively prepare windows for non-action shutdown paths."""
        self._prepare_image_windows_for_shutdown()

    def on_handle_local_options(self, app: Adw.Application, options: GLib.VariantDict) -> int:
        """Handle command line options."""
        if options.contains("version"):
            print(f"Big Image OCR {APP_VERSION}")
            return 0
        return -1

    def on_activate(self, app: Adw.Application) -> None:
        """Callback for application activation."""
        load_css()
        win = self.get_active_window()
        if not isinstance(win, ImageOcrWindow):
            win = ImageOcrWindow(app, ocr_dependency=self.ocr_dependency)
            logger.info("Started Image OCR application")
        win.present()
        if not self.ocr_dependency.is_available:
            GLib.idle_add(win.show_ocr_unavailable_dialog)

    def on_open(
        self,
        app: Adw.Application,
        files: list[Gio.File],
        n_files: int,
        _hint: str,
    ) -> None:
        """Open each image in a window of its own; a window still showing its
        welcome page takes the first one."""
        logger.debug(f"on_open called with {n_files} files")
        load_css()
        unused = next(
            (
                window
                for window in self.get_windows()
                if isinstance(window, ImageOcrWindow) and window.is_waiting_for_image()
            ),
            None,
        )
        if not self.ocr_dependency.is_available:
            # No image can be read: one window says why, not one per image.
            files = files[:1]
        opened = False
        for gfile in files:
            path = gfile.get_path()
            if not path:
                logger.warning(f"Could not open image URI: {gfile.get_uri()}")
                continue
            opened = True
            if unused is not None:
                unused.present()
                unused.open_image(path)
                unused = None
                continue
            window = ImageOcrWindow(app, image_path=path, ocr_dependency=self.ocr_dependency)
            window.present()
            if not self.ocr_dependency.is_available:
                GLib.idle_add(window.show_ocr_unavailable_dialog)
        if not opened:
            self.on_activate(app)

    def _on_shortcuts_action(self, _action: Gio.SimpleAction, _param: None) -> None:
        """Show the keyboard shortcuts dialog."""
        shortcuts_dialog().present(self.get_active_window())

    def on_about_action(self, _action: Gio.SimpleAction, _param: None) -> None:
        """Show the About dialog."""
        about = Adw.AboutDialog.new()
        about.set_application_name("Big Image OCR")
        about.set_application_icon(IMAGE_APP_ICON_NAME)
        about.set_version(APP_VERSION)
        about.set_developer_name(_("BigLinux Team"))
        about.set_comments(_("Extract text from images using OCR"))
        about.set_website(APP_WEBSITE)
        about.set_issue_url(APP_ISSUES)
        about.set_developers(APP_DEVELOPERS)
        about.set_license_type(Gtk.License.GPL_3_0)
        about.present(self.get_active_window())
