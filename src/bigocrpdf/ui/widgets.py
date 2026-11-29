"""Widgets and helpers shared by the windows: clipboard, illustrations,
copyable failure details, the OCR-unavailable dialog, and the stylesheet.
"""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
import os
from collections.abc import Callable
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse

gi.require_version("Gdk", "4.0")
from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, Gtk, Pango

from bigocrpdf.config import RESOURCES_DIR
from bigocrpdf.services.ocr.ppocr_native import WORKER
from bigocrpdf.utils.i18n import _, display_text
from bigocrpdf.utils.logger import logger

if TYPE_CHECKING:
    from bigocrpdf import OcrDependencyState
    from bigocrpdf.window import BigOcrPdfWindow

_ILLUSTRATIONS_DIR = os.path.join(os.path.dirname(__file__), "..", "resources", "illustrations")
_css_provider: Gtk.CssProvider | None = None


def window_buttons_on_left() -> bool:
    """Whether the desktop puts the close button on the left of the title bar."""
    settings = Gtk.Settings.get_default()
    if settings is None:
        return False

    layout = settings.get_property("gtk-decoration-layout") or ""
    left, separator, _right = layout.partition(":")
    return bool(separator and "close" in left.split(","))


def get_default_clipboard() -> Gdk.Clipboard | None:
    """Return the current display clipboard when a graphical display exists."""
    display = Gdk.Display.get_default()
    return display.get_clipboard() if display is not None else None


def paste_into_focused_text(window: Gtk.Window) -> bool:
    """Paste into the window's focused editable text and return True, or
    return False when the focus is elsewhere.

    An application accelerator runs before the focused widget sees the key, so
    the action that owns Ctrl+V gives a text field its own paste.
    """
    focus = window.get_focus()
    # Entries, spin buttons and entry rows take the focus in their inner Gtk.Text.
    if not isinstance(focus, (Gtk.Text, Gtk.TextView)) or not focus.get_editable():
        return False
    return focus.activate_action("clipboard.paste", None)


def parse_clipboard_file_paths(raw: str) -> list[str]:
    """Return existing local files from a copied-file clipboard payload."""
    file_paths: list[str] = []
    for raw_line in raw.strip().splitlines():
        line = raw_line.strip()
        if not line or line in ("copy", "cut"):
            continue
        parsed = urlparse(line)
        if parsed.scheme == "file":
            if parsed.hostname not in (None, "", "localhost"):
                continue
            path = unquote(parsed.path)
        elif parsed.scheme == "":
            path = line
        else:
            continue
        if os.path.isfile(path):
            file_paths.append(path)
    return file_paths


# What file managers put on the clipboard for copied files, in their order of preference.
COPIED_FILES_MIME_TYPES = ("x-special/gnome-copied-files", "text/uri-list")
# A copied-file list longer than this is refused rather than read into memory.
_MAX_COPIED_FILES_BYTES = 64 * 1024
_COPIED_FILES_CHUNK_BYTES = 8192


def offers_copied_files(formats: Gdk.ContentFormats) -> bool:
    """Whether the clipboard holds files copied in a file manager."""
    return any(formats.contain_mime_type(mime_type) for mime_type in COPIED_FILES_MIME_TYPES)


def read_copied_files(
    clipboard: Gdk.Clipboard,
    cancellable: Gio.Cancellable | None,
    on_done: Callable[[list[str] | None, bool], None],
) -> None:
    """Read the files copied in a file manager without blocking GTK.

    A pipe read may return less than it was asked for, so the list is read in
    chunks until the end of the stream. ``on_done(paths, too_large)`` gets the
    existing local files, or ``None`` when the read failed, was cancelled or
    passed the size limit (``too_large`` then says which).
    """
    payload = bytearray()

    def read_next(stream: Gio.InputStream) -> None:
        remaining = _MAX_COPIED_FILES_BYTES + 1 - len(payload)
        stream.read_bytes_async(
            min(_COPIED_FILES_CHUNK_BYTES, remaining),
            GLib.PRIORITY_DEFAULT,
            cancellable,
            on_chunk,
        )

    def on_chunk(stream: Gio.InputStream, result: Gio.AsyncResult) -> None:
        try:
            data = stream.read_bytes_finish(result).get_data() or b""
        except GLib.Error as error:
            close_stream_async(stream)
            if not error.matches(Gio.io_error_quark(), Gio.IOErrorEnum.CANCELLED):
                logger.error("Could not read the copied files: %s", error.message)
            on_done(None, False)
            return
        if not data:
            close_stream_async(stream)
            on_done(parse_clipboard_file_paths(payload.decode("utf-8", errors="replace")), False)
            return
        payload.extend(data)
        if len(payload) > _MAX_COPIED_FILES_BYTES:
            close_stream_async(stream)
            on_done(None, True)
            return
        read_next(stream)

    def on_stream(source: Gdk.Clipboard, result: Gio.AsyncResult) -> None:
        try:
            stream, _mime_type = source.read_finish(result)
        except GLib.Error as error:
            if not error.matches(Gio.io_error_quark(), Gio.IOErrorEnum.CANCELLED):
                logger.error("Could not read the copied files: %s", error.message)
            on_done(None, False)
            return
        if stream is None:
            on_done(None, False)
            return
        read_next(stream)

    clipboard.read_async(
        list(COPIED_FILES_MIME_TYPES), GLib.PRIORITY_DEFAULT, cancellable, on_stream
    )


def write_texture_as_tiff(texture: Gdk.Texture, prefix: str) -> str:
    """Write a pasted texture to a tracked temporary TIFF and return its path.

    Uncompressed, since PNG compression of a screen-sized texture takes a
    second, and in 8-bit RGBA, since GDK writes float textures as float TIFF,
    which Pillow cannot open. Safe on a worker thread: a texture is immutable.

    Raises:
        OSError: GTK could not write the file, which is removed then.
    """
    from bigocrpdf.utils.temp_manager import mkstemp, remove_file

    fd, path = mkstemp(suffix=".tiff", prefix=prefix)
    os.close(fd)
    downloader = Gdk.TextureDownloader.new(texture)
    downloader.set_format(Gdk.MemoryFormat.R8G8B8A8)
    pixels, stride = downloader.download_bytes()
    rgba = Gdk.MemoryTexture.new(
        texture.get_width(), texture.get_height(), Gdk.MemoryFormat.R8G8B8A8, pixels, stride
    )
    if not rgba.save_to_tiff(path):
        remove_file(path)
        raise OSError("GTK could not write the clipboard texture")
    return path


def close_stream_async(stream: Gio.InputStream) -> None:
    """Close an input stream without blocking the GTK main loop."""

    def on_closed(source: Gio.InputStream, result: Gio.AsyncResult) -> None:
        try:
            source.close_finish(result)
        except GLib.Error:
            pass

    stream.close_async(GLib.PRIORITY_DEFAULT, None, on_closed)


# Illustrations are drawn at twice their size, so they stay sharp at scale 2.
_ILLUSTRATION_DENSITY = 2


def load_svg_picture(filename: str, size: int = 92) -> Gtk.Image:
    """Load an SVG illustration shown ``size`` pixels wide."""
    path = os.path.join(_ILLUSTRATIONS_DIR, filename)
    image = Gtk.Image(accessible_role=Gtk.AccessibleRole.PRESENTATION)
    if os.path.exists(path):
        side = size * _ILLUSTRATION_DENSITY
        pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_scale(path, side, side, True)
        assert pixbuf is not None  # a failed load raises GLib.Error
        image.set_from_paintable(
            Gdk.MemoryTexture.new(
                pixbuf.get_width(),
                pixbuf.get_height(),
                Gdk.MemoryFormat.R8G8B8A8 if pixbuf.get_has_alpha() else Gdk.MemoryFormat.R8G8B8,
                pixbuf.read_pixel_bytes(),
                pixbuf.get_rowstride(),
            )
        )
    image.set_pixel_size(size)
    image.set_halign(Gtk.Align.CENTER)
    image.set_valign(Gtk.Align.CENTER)
    image.set_hexpand(False)
    image.set_vexpand(False)
    return image


def failure_details(details: str) -> Gtk.Widget:
    """Show failure causes as selectable text with a button that copies them."""
    label = Gtk.Label(
        label=details,
        selectable=True,
        wrap=True,
        wrap_mode=Pango.WrapMode.WORD_CHAR,
        xalign=0,
    )
    # A focused selectable label selects all its text, and the dialog passes
    # focus through it on the way to its default button; the button copies.
    label.set_focusable(False)
    scrolled = Gtk.ScrolledWindow(
        child=label,
        hscrollbar_policy=Gtk.PolicyType.NEVER,
        propagate_natural_height=True,
        max_content_height=240,
    )
    copy_button = Gtk.Button(label=_("Copy Details"), halign=Gtk.Align.CENTER)

    def copy(button: Gtk.Button) -> None:
        button.get_clipboard().set(details)
        button.set_label(_("Copied to clipboard"))

    copy_button.connect("clicked", copy)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
    box.append(scrolled)
    box.append(copy_button)
    return box


class OcrUnavailableNotice:
    """The unavailable-engine dialog of one window, presented once at a time."""

    def __init__(self, dependency: "OcrDependencyState") -> None:
        self._dependency = dependency
        self._dialog: Adw.AlertDialog | None = None

    def present(self, parent: Gtk.Widget) -> bool:
        """Explain why OCR is blocked and how to recover.

        Returns False, so it also serves as a one-shot ``GLib.idle_add`` callback.
        The cause names the engine's model folder, so it is shown for copying.
        """
        if self._dependency.is_available or self._dialog is not None:
            return False
        body = _("Install the {package} package, then restart the application.").format(
            package=WORKER
        )
        dialog = Adw.AlertDialog(heading=_("OCR is unavailable"), body=body)
        dialog.set_extra_child(
            failure_details(
                self._dependency.error.strip() or _("The OCR engine could not be loaded.")
            )
        )
        dialog.add_response("close", _("Close"))
        dialog.set_default_response("close")
        dialog.set_close_response("close")
        dialog.connect("response", self._on_response)
        dialog.present(parent)
        self._dialog = dialog
        return False

    def _on_response(self, _dialog: Adw.AlertDialog, _response: str) -> None:
        self._dialog = None


def launch_file(window: "BigOcrPdfWindow", path: str, *, in_folder: bool = False) -> None:
    """Open path in its default app, or show it selected in the file manager.

    The launcher passes the compositor an activation token for window, so the
    opened program is raised instead of appearing behind it.
    """
    launcher = Gtk.FileLauncher.new(Gio.File.new_for_path(path))

    def on_done(source: Gtk.FileLauncher, result: Gio.AsyncResult) -> None:
        try:
            if in_folder:
                source.open_containing_folder_finish(result)
            else:
                source.launch_finish(result)
        except GLib.Error as error:
            if error.matches(Gtk.dialog_error_quark(), Gtk.DialogError.DISMISSED):
                return
            logger.warning(f"Could not launch {path}: {error.message}")
            if in_folder:
                # Without a FileManager1 service, open the folder itself.
                launch_file(window, os.path.dirname(path))
                return
            message = _("Could not open {name}: {error}").format(
                name=display_text(os.path.basename(path) or path), error=error.message
            )
            window.ui.show_toast(message, timeout=6)

    if in_folder:
        launcher.open_containing_folder(window, None, on_done)
    else:
        launcher.launch(window, None, on_done)


def load_css() -> bool:
    """Load custom CSS styles for the application."""
    global _css_provider

    if _css_provider is not None:
        return True

    css_file = os.path.join(RESOURCES_DIR, "styles.css")
    if not os.path.exists(css_file):
        logger.error(_("CSS file not found: {0}").format(css_file))
        return False

    display = Gdk.Display.get_default()
    if display is None:
        logger.error(_("Error loading CSS styles: {0}").format("display is unavailable"))
        return False

    css_provider = Gtk.CssProvider()
    try:
        css_provider.load_from_file(Gio.File.new_for_path(css_file))
    except GLib.Error as error:
        logger.error(_("Error loading CSS styles: {0}").format(error))
        return False

    Gtk.StyleContext.add_provider_for_display(
        display,
        css_provider,
        Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
    )
    _css_provider = css_provider
    logger.info(_("Custom CSS styles loaded successfully"))
    return True
