"""The PDF OCR Adw.Application: command line, windows, actions and shutdown."""

import os
from typing import TYPE_CHECKING, Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk

from bigocrpdf import OcrDependencyState
from bigocrpdf.config import (
    APP_DEVELOPERS,
    APP_ICON_NAME,
    APP_ID,
    APP_ISSUES,
    APP_NAME,
    APP_VERSION,
    APP_WEBSITE,
    EDITOR_APP_ID,
    SHORTCUTS,
    get_app_description,
    init_config,
)
from bigocrpdf.ui.image_ocr_window import ImageOcrWindow
from bigocrpdf.ui.image_ocr_window import shortcuts_dialog as image_shortcuts_dialog
from bigocrpdf.ui.pdf_editor.thumbnail_renderer import shutdown_thumbnail_renderer
from bigocrpdf.ui.shortcuts import build_shortcuts_dialog, keep_quit_over_dialogs
from bigocrpdf.ui.widgets import load_css
from bigocrpdf.utils.i18n import _, describe_error, display_text, ngettext
from bigocrpdf.utils.icons import setup_icons
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import get_pdf_page_count, is_image_file
from bigocrpdf.window import BigOcrPdfWindow

if TYPE_CHECKING:
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow


class BigOcrPdfApp(Adw.Application):
    """Application class for BigOcrPdf."""

    def __init__(
        self, *, ocr_dependency: OcrDependencyState, edit_in_place: str | None = None
    ) -> None:
        """Initialize the application.

        ``edit_in_place`` names a PDF to open alone in an editor whose Apply
        rewrites it, as ``bigocrpdf-cli edit`` does.
        """
        if edit_in_place is None:
            # HANDLES_COMMAND_LINE forwards each invocation's options to the primary
            # instance, so --edit still applies when a window is already open.
            super().__init__(
                application_id=APP_ID,
                flags=Gio.ApplicationFlags.HANDLES_OPEN | Gio.ApplicationFlags.HANDLES_COMMAND_LINE,
            )
        else:
            # Each file edited in place owns its process: a second edit command
            # must open its own file, not activate this one.
            super().__init__(application_id=EDITOR_APP_ID, flags=Gio.ApplicationFlags.NON_UNIQUE)

        self.ocr_dependency = ocr_dependency
        self._edit_in_place = edit_in_place

        self.add_main_option(
            "version",
            ord("v"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            _("Print version information and exit"),
            None,
        )
        self.add_main_option(
            "edit",
            ord("e"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            _("Open files directly in the PDF editor"),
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

        if edit_in_place is None:
            self.connect("activate", self.on_activate)
        else:
            self.connect("activate", self._open_editor_in_place)
        self.connect("open", self.on_open)
        self.connect("command-line", self.on_command_line)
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

        # Quit action
        quit_action = Gio.SimpleAction.new("quit", None)
        quit_action.connect("activate", self._on_quit_action)
        self.add_action(quit_action)

        # Image OCR action
        image_ocr_action = Gio.SimpleAction.new("image-ocr", None)
        image_ocr_action.connect("activate", self.on_image_ocr_action)
        self.add_action(image_ocr_action)

        # Keyboard Shortcuts dialog action
        shortcuts_action = Gio.SimpleAction.new("shortcuts", None)
        shortcuts_action.connect("activate", self._on_shortcuts_action)
        self.add_action(shortcuts_action)

        self._setup_keyboard_shortcuts()

    def _prepare_windows_for_shutdown(self, windows: list[Gtk.Window] | None = None) -> None:
        """Release resources owned by ``windows``, by default every application window."""
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        for window in self.get_windows() if windows is None else windows:
            if isinstance(window, (BigOcrPdfWindow, ImageOcrWindow)):
                window.prepare_close()
            elif isinstance(window, PDFEditorWindow):
                window._prepare_close()

    def _on_quit_action(self, *_args: object) -> None:
        """Quit, asking once first when editors hold unsaved changes.

        The one question covers every such editor and no window is asked on
        its own, so a dialog open on a window neither holds nor hides the quit.
        An editor still reading the files it adds is asked about with them; one
        saving its document is not, since the save keeps its changes. Any
        editor writing files closes once they are written.
        """

        unsaved = self._editors_losing_edits()
        if not unsaved:
            self._close_every_window()
            return

        dialog = Adw.AlertDialog(
            heading=_("Quit and Discard Changes?"),
            body=ngettext(
                "Changes in this editor are not saved:\n{editors}",
                "Changes in these editors are not saved:\n{editors}",
                len(unsaved),
            ).format(editors="\n".join(self._quit_question_name(window) for window in unsaved)),
        )
        dialog.add_response("cancel", _("Cancel"))
        dialog.add_response("quit", _("Discard and Quit"))
        dialog.set_response_appearance("quit", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.connect("response", self._on_quit_answered, unsaved)
        dialog.present(self.get_active_window() or unsaved[0])

    def _editors_losing_edits(self) -> "list[PDFEditorWindow]":
        """Editors whose edits a quit drops: unsaved, or still being read in,
        unless the editor's own save is writing them."""
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        return [
            window
            for window in self.get_windows()
            if isinstance(window, PDFEditorWindow)
            and (window.has_unsaved_changes() or window._saving)
            and not window._writing
        ]

    @staticmethod
    def _quit_question_name(editor: "PDFEditorWindow") -> str:
        """The editor's title, saying so when what it would lose are the files it still adds."""
        title = editor.get_title() or ""
        if editor._saving and not editor.has_unsaved_changes():
            return _("{title} (still adding files)").format(title=title)
        return title

    def _on_quit_answered(
        self, _dialog: Adw.AlertDialog, response: str, named: "list[PDFEditorWindow]"
    ) -> None:
        if response != "quit":
            return
        # Edits made, or a save failed, while the question was open: ask again
        # rather than drop what it did not name.
        if any(editor not in named for editor in self._editors_losing_edits()):
            self._on_quit_action()
            return
        self._close_every_window()

    def _close_every_window(self) -> None:
        """Release and close every window, whatever dialog it shows, then quit.

        An editor writing files (a save, split parts, an exported page), or a
        window saving extracted text, stays until they are written and then
        closes, so the app ends with its last window; one whose save fails
        stays open with its error and its changes. An editor reading files
        closes, its read left to end unseen.
        """
        from bigocrpdf.ui.file_save_controller import close_once_saved, saving_text
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        editors = [
            window
            for window in self.get_windows()
            if isinstance(window, PDFEditorWindow) and window.writing_files()
        ]
        for editor in editors:
            editor.close_once_written()
        saving = [
            window for window in self.get_windows() if window not in editors and saving_text(window)
        ]
        for window in saving:
            close_once_saved(window)
        closing = [
            window
            for window in self.get_windows()
            if window not in editors and window not in saving
        ]
        self._prepare_windows_for_shutdown([*closing, *saving])
        for window in closing:
            window.destroy()
        if not editors and not saving:
            self.quit()

    def _on_shutdown(self, *_args: object) -> None:
        """Release window resources for every shutdown path."""
        self._prepare_windows_for_shutdown()
        shutdown_thumbnail_renderer(wait=True)

    def _setup_keyboard_shortcuts(self) -> None:
        """Set up application-level keyboard shortcuts."""
        self.set_accels_for_action("app.quit", [SHORTCUTS.get("quit", "<Control>q")])
        self.set_accels_for_action("win.help", [SHORTCUTS.get("help", "F1")])
        self.set_accels_for_action("editor.help", [SHORTCUTS.get("help", "F1")])
        self.set_accels_for_action("app.shortcuts", ["<Control>question"])
        self.set_accels_for_action("win.add-files", [SHORTCUTS.get("add-files", "<Control>o")])
        self.set_accels_for_action(
            "win.start-processing", [SHORTCUTS.get("start-processing", "<Control>Return")]
        )
        self.set_accels_for_action(
            "win.cancel-processing", [SHORTCUTS.get("cancel-processing", "Escape")]
        )
        self.set_accels_for_action(
            "win.remove-all-files", [SHORTCUTS.get("remove-all-files", "<Control>r")]
        )
        self.set_accels_for_action(
            "win.paste-clipboard", [SHORTCUTS.get("paste-clipboard", "<Control>v")]
        )

    def on_handle_local_options(self, app: Adw.Application, options: GLib.VariantDict) -> int:
        """Handle command line options.

        Args:
            app: The application
            options: Command line options

        Returns:
            Integer value indicating if processing should continue
        """
        if options.contains("version"):
            print(f"{APP_NAME} {APP_VERSION}")
            return 0  # Exit successfully

        if options.contains("edit") and self._edit_in_place is None:
            # Registration follows this signal: the editors of every --edit
            # share one process of their own, named and grouped as the editor.
            self.set_application_id(EDITOR_APP_ID)
        return -1  # Continue processing

    def on_command_line(
        self, app: Adw.Application, command_line: Gio.ApplicationCommandLine
    ) -> int:
        """Handle one invocation in the primary instance.

        --edit is read from this invocation's options rather than stored on the
        application, so it neither gets lost when another window is already open
        nor leaks into later invocations.
        """
        edit_mode = command_line.get_options_dict().contains("edit")
        files = [command_line.create_file_for_arg(arg) for arg in command_line.get_arguments()[1:]]

        if files:
            self._open_files(app, files, edit_mode=edit_mode)
        elif edit_mode:
            load_css()
            self._open_standalone_editor(app)
        else:
            self.activate()
        return 0

    def _open_standalone_editor(self, app: Adw.Application) -> "PDFEditorWindow":
        """Open an empty PDF editor window."""
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        win = PDFEditorWindow(
            application=app,
            standalone=True,
        )
        win.present()
        logger.info("Opened standalone PDF editor (no file)")
        return win

    def _open_editor_in_place(self, app: Adw.Application) -> None:
        """Open the editor whose Apply rewrites the file given to edit in place."""
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        init_config()
        load_css()
        PDFEditorWindow(application=app, pdf_path=self._edit_in_place, save_in_place=True).present()

    def on_activate(self, app: Adw.Application) -> None:
        """Callback for application activation.

        Args:
            app: The application instance
        """
        try:
            # Ensure configuration directory exists
            init_config()

            load_css()

            existing = self._find_main_window()
            if existing is not None:
                existing.present()
                return

            win = BigOcrPdfWindow(app, ocr_dependency=self.ocr_dependency)
            win.present()

            if self.ocr_dependency.is_available:
                # Check if we should show the welcome dialog
                if win.actions.welcome.should_show():
                    # Use a small delay to ensure the window is fully drawn
                    GLib.timeout_add(300, lambda: win.actions.welcome.show())

                # Check for resumable session (after welcome dialog)
                GLib.timeout_add(500, lambda: win.actions.sessions.check())
            else:
                GLib.idle_add(win.show_ocr_unavailable_dialog)

            logger.info(_("Application started successfully"))

        except Exception as e:
            logger.exception(_("Error activating application"))
            error_dialog = Gtk.AlertDialog()
            error_dialog.set_message(_("Error starting application"))
            error_dialog.set_detail(str(e))
            error_dialog.show()

    def _find_main_window(self) -> BigOcrPdfWindow | None:
        """The application's main window, if it has one, whichever window has the focus."""
        return next(
            (window for window in self.get_windows() if isinstance(window, BigOcrPdfWindow)),
            None,
        )

    @staticmethod
    def _categorize_files(files) -> tuple[list[str], list[str], list[str]]:
        """Split GFile objects into supported PDFs, images, and rejected paths."""
        pdf_paths: list[str] = []
        image_paths: list[str] = []
        unsupported_paths: list[str] = []
        for gfile in files:
            path = gfile.get_path()
            if path:
                if is_image_file(path):
                    image_paths.append(path)
                elif path.lower().endswith(".pdf"):
                    pdf_paths.append(path)
                else:
                    unsupported_paths.append(path)
        return pdf_paths, image_paths, unsupported_paths

    def _open_edit_mode(self, app, pdf_paths, image_paths):
        """Handle --edit mode file opening."""
        if len(pdf_paths) > 1 and not image_paths:
            self._show_multi_pdf_open_dialog(app, pdf_paths)
            return

        if pdf_paths:
            self._open_pdf_files_individually(app, pdf_paths, image_paths)
            return

        if image_paths:
            self._open_images_in_editor(app, image_paths)

    def _show_multi_pdf_open_dialog(self, app: Adw.Application, pdf_paths: list[str]) -> None:
        """Ask how multiple selected PDFs should be opened in edit mode."""
        from bigocrpdf.ui.pdf_editor.open_options_dialog import MultiPdfOpenDialog

        dialog = MultiPdfOpenDialog(
            application=app,
            file_paths=pdf_paths,
            on_open_individual=lambda paths: self._open_pdf_files_individually(app, paths, []),
            on_open_combined=lambda paths: self._open_pdf_files_combined(app, paths),
        )
        dialog.present()
        logger.info(f"Prompting for multi-PDF edit mode with {len(pdf_paths)} files")

    def _open_pdf_files_individually(
        self, app: Adw.Application, pdf_paths: list[str], image_paths: list[str]
    ) -> None:
        """Open each PDF in its own standalone editor window."""
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        for pdf_path in pdf_paths:
            win = PDFEditorWindow(application=app, pdf_path=pdf_path, standalone=True)
            win.present()
            logger.info(f"Opened PDF editor for: {pdf_path}")

        if image_paths:
            win = self.get_active_window()
            if isinstance(win, PDFEditorWindow):

                def add_images_to_editor() -> bool:
                    win._add_files_to_document(image_paths)
                    return False

                GLib.timeout_add(200, add_images_to_editor)

    def _open_pdf_files_combined(self, app: Adw.Application, pdf_paths: list[str]) -> None:
        """Open several PDFs in one editor window, preserving the given file order."""
        if not pdf_paths:
            return

        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        first_pdf = pdf_paths[0]
        remaining_pdfs = pdf_paths[1:]
        win = PDFEditorWindow(application=app, pdf_path=first_pdf, standalone=True)
        win.present()

        if remaining_pdfs:

            def name_combined(added_pages: int) -> None:
                if added_pages == 0:
                    logger.error("No pages from the additional PDFs could be imported")
                    return
                win.set_title(_("PDF Editor - Combined PDF"))
                win._filename_label.set_text(
                    ngettext(
                        "Combined PDF ({count} file)",
                        "Combined PDF ({count} files)",
                        len(pdf_paths),
                    ).format(count=len(pdf_paths))
                )
                logger.info(f"Opened combined PDF editor with {len(pdf_paths)} files")

            def add_remaining_files() -> bool:
                win._add_files_to_document(remaining_pdfs, on_added=name_combined)
                return False

            GLib.timeout_add(200, add_remaining_files)

    def _open_normal_mode(self, app, pdf_paths, image_paths):
        """Open one image in an Image OCR window, anything else in the main window's queue."""
        if len(image_paths) == 1 and not pdf_paths:
            win = ImageOcrWindow(
                app,
                image_path=image_paths[0],
                ocr_dependency=self.ocr_dependency,
            )
            win.present()
            if not self.ocr_dependency.is_available:
                GLib.idle_add(win.show_ocr_unavailable_dialog)
            logger.info(f"Opened image OCR window with: {image_paths[0]}")
            return

        win = self._find_main_window()
        if win is None:
            win = BigOcrPdfWindow(app, ocr_dependency=self.ocr_dependency)
            if not self.ocr_dependency.is_available:
                GLib.idle_add(win.show_ocr_unavailable_dialog)
        win.present()

        input_paths = [*pdf_paths, *image_paths]
        if input_paths:

            def add_files_when_ready() -> bool:
                win.queue_opened_files(input_paths)
                return False

            GLib.timeout_add(100, add_files_when_ready)

    def on_open(self, app: Adw.Application, files: list, n_files: int, _hint: str) -> None:
        """Callback for files opened through the GApplication Open method."""
        self._open_files(app, files, edit_mode=False)

    def _open_files(self, app: Adw.Application, files: list, *, edit_mode: bool) -> None:
        """Open files in the PDF editor or in the OCR windows."""
        load_css()
        pdf_paths, image_paths, unsupported_paths = self._categorize_files(files)

        if not pdf_paths and not image_paths:
            if edit_mode:
                self._open_standalone_editor(app)
            else:
                self.on_activate(app)

        if edit_mode:
            self._open_edit_mode(app, pdf_paths, image_paths)
        else:
            self._open_normal_mode(app, pdf_paths, image_paths)

        opened_count = len(pdf_paths) + len(image_paths)
        if opened_count:
            logger.info(
                ngettext(
                    "Opened {count} file",
                    "Opened {count} files",
                    opened_count,
                ).format(count=opened_count)
            )
        if unsupported_paths:
            GLib.idle_add(self._show_unsupported_files_dialog, unsupported_paths)

    def _show_unsupported_files_dialog(self, paths: list[str]) -> bool:
        """Explain which command-line or file-manager inputs were rejected."""
        parent = self.get_active_window()
        if parent is None:
            logger.warning(_("Unsupported file type: {0}").format(", ".join(paths)))
            return False

        dialog = Adw.AlertDialog(
            heading=_("Unsupported file format"),
            body=_(
                "{files}\n\nBig OCR PDF opens PDF documents and PNG, JPEG, WebP, BMP, TIFF "
                "and AVIF images."
            ).format(files=display_text("\n".join(paths))),
        )
        dialog.add_response("close", _("Close"))
        dialog.set_default_response("close")
        dialog.set_close_response("close")
        dialog.present(parent)
        return False

    def _open_images_in_editor(self, app: Adw.Application, image_paths: list[str]) -> None:
        """Open the images in a new editor, shown at once and busy while the
        first readable one becomes a temporary PDF off the main loop; the
        images after it are added once it shows that PDF. Every page is an
        image page, so what keys on a page's file sees the image. The editor
        names each image it could not open."""
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow
        from bigocrpdf.ui.pdf_editor.page_model import PageState, PDFDocument
        from bigocrpdf.ui.pdf_editor.page_thumbnail_export import run_in_worker
        from bigocrpdf.utils.image_pages import images_to_pdf
        from bigocrpdf.utils.temp_manager import remove_file

        editor = PDFEditorWindow(application=app, standalone=True, source_path=image_paths[0])
        editor.present()
        editor._set_saving(True, _("Adding pages…"))

        def convert() -> tuple[int, str | None, int, list[tuple[str, Exception]]]:
            """The index of the first image converted, its PDF and its pages,
            and the images before it that failed, with why."""
            failures: list[tuple[str, Exception]] = []
            for index, path in enumerate(image_paths):
                try:
                    pdf_path = images_to_pdf([path])
                except Exception as error:  # the editor reports it once the main loop has it
                    logger.exception("Failed to convert %s for the editor", path)
                    failures.append((path, error))
                    continue
                return index, pdf_path, get_pdf_page_count(pdf_path), failures
            return len(image_paths), None, 0, failures

        def converted(result: tuple[int, str | None, int, list[tuple[str, Exception]]]) -> None:
            index, pdf_path, page_count, failures = result
            if editor._close_prepared:
                # Closed by a quit while the image converted.
                if pdf_path is not None:
                    remove_file(pdf_path)
                return
            editor._set_saving(False)
            if editor._close_after_save:
                # Closed while the image converted: nothing is left to show it in.
                editor._close_after_save = False
                if pdf_path is not None:
                    remove_file(pdf_path)
                editor.close()
                return
            if failures:
                editor._show_error(
                    "\n".join(
                        _("Could not open {name}: {error}").format(
                            name=display_text(os.path.basename(path)),
                            error=describe_error(error),
                        )
                        for path, error in failures
                    )
                )
            if pdf_path is None:
                return
            editor._initial_state = PDFDocument(
                path=pdf_path,
                pages=[
                    PageState(
                        page_number=number, position=number - 1, source_file=image_paths[index]
                    )
                    for number in range(1, page_count + 1)
                ],
            ).to_dict()
            if not editor.show_document(pdf_path, image_paths[index]):
                remove_file(pdf_path)
            elif index + 1 < len(image_paths):
                editor._add_files_to_document(image_paths[index + 1 :])

        run_in_worker(convert, converted)

    def _on_shortcuts_action(self, _action: Gio.SimpleAction, _param: Any) -> None:
        """Show the keyboard shortcuts dialog of the active window."""
        window = self.get_active_window()
        if isinstance(window, ImageOcrWindow):
            image_shortcuts_dialog().present(window)
        else:
            self._build_shortcuts_dialog().present(window)

    def _build_shortcuts_dialog(self) -> Adw.ShortcutsDialog:
        """Build the keyboard shortcuts dialog."""
        groups = (
            (
                _("File"),
                (
                    (_("Add files"), SHORTCUTS.get("add-files", "<Control>o")),
                    (_("Paste from clipboard"), SHORTCUTS.get("paste-clipboard", "<Control>v")),
                    (_("Quit"), SHORTCUTS.get("quit", "<Control>q")),
                ),
            ),
            (
                _("Processing"),
                (
                    (_("Start OCR"), SHORTCUTS.get("start-processing", "<Control>Return")),
                    (_("Cancel processing"), SHORTCUTS.get("cancel-processing", "Escape")),
                    (_("Clear file queue"), SHORTCUTS.get("remove-all-files", "<Control>r")),
                ),
            ),
            (
                _("General"),
                (
                    (_("Keyboard shortcuts"), "<Control>question"),
                    (_("Help"), SHORTCUTS.get("help", "F1")),
                ),
            ),
        )
        return build_shortcuts_dialog(groups)

    def on_about_action(self, _action: Gio.SimpleAction, _param: Any) -> None:
        """Show about dialog.

        Args:
            _action: The action that triggered this callback (unused)
            _param: Action parameters (unused)
        """
        win = self.get_active_window()

        about = Adw.AboutDialog()
        about.set_application_name(APP_NAME)
        about.set_version(APP_VERSION)
        about.set_developer_name(_("BigLinux Team"))
        about.set_license_type(Gtk.License.GPL_3_0)
        about.set_comments(get_app_description())
        about.set_website(APP_WEBSITE)
        about.set_issue_url(APP_ISSUES)

        # Legal information
        about.add_legal_section(
            _("Interface"),
            None,
            Gtk.License.GPL_3_0,
            None,
        )
        about.add_legal_section(
            _("Third-party Components"),
            _(
                "The OCR engine and other libraries used by this application "
                "are independent projects, each distributed under its own license."
            ),
            Gtk.License.CUSTOM,
            None,
        )

        # Use app icon for the about dialog
        about.set_application_icon(APP_ICON_NAME)

        about.add_credit_section(_("Developers"), APP_DEVELOPERS)

        # Acknowledge base projects
        about.add_credit_section(
            _("Powered by"),
            [
                "ppocr-native https://github.com/biglinux/ppocr-native",
                "PaddleOCR (PP-OCRv6) https://github.com/PaddlePaddle/PaddleOCR",
                "OpenCV https://opencv.org",
                "pikepdf https://github.com/pikepdf/pikepdf",
                "Pillow https://python-pillow.org",
            ],
        )

        about.present(win)

    def on_image_ocr_action(self, _action: Gio.SimpleAction, _param: Any) -> None:
        """Open the independent Image OCR window.

        Args:
            _action: The action that triggered this callback
            _param: Action parameters
        """
        win = ImageOcrWindow(self, ocr_dependency=self.ocr_dependency)
        win.present()
        if not self.ocr_dependency.is_available:
            GLib.idle_add(win.show_ocr_unavailable_dialog)
