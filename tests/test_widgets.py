"""Shared UI widget regressions."""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from gi.repository import Gio, GLib

from bigocrpdf.ui import widgets


class _CopiedFilesClipboard:
    """Hands back a payload stream the way Gdk.Clipboard.read_async does."""

    def __init__(self, payload: bytes) -> None:
        self._stream = Gio.MemoryInputStream.new_from_bytes(GLib.Bytes.new(payload))
        self.mime_types: list[str] | None = None

    def read_async(self, mime_types, _priority, _cancellable, callback) -> None:
        self.mime_types = mime_types
        GLib.idle_add(lambda: callback(self, None))

    def read_finish(self, _result):
        return self._stream, "x-special/gnome-copied-files"


def _read_copied_files(clipboard: _CopiedFilesClipboard) -> tuple[list[str] | None, bool]:
    results: list[tuple[list[str] | None, bool]] = []
    widgets.read_copied_files(
        clipboard, None, lambda paths, too_large: results.append((paths, too_large))
    )
    deadline = time.monotonic() + 5
    while not results and time.monotonic() < deadline:
        GLib.MainContext.default().iteration(False)
    assert results, "read_copied_files never called back"
    return results[0]


def test_copied_files_read_to_end(tmp_path: Path) -> None:
    files = [tmp_path / f"scan-{index:03d}-{'x' * 60}.pdf" for index in range(150)]
    for path in files:
        path.write_bytes(b"%PDF")
    payload = "copy\n" + "\n".join(path.as_uri() for path in files)
    # Longer than one read chunk, so only reading to the end of the stream gets them all.
    assert len(payload) > 2 * widgets._COPIED_FILES_CHUNK_BYTES
    clipboard = _CopiedFilesClipboard(payload.encode())

    assert _read_copied_files(clipboard) == ([str(path) for path in files], False)
    assert clipboard.mime_types == list(widgets.COPIED_FILES_MIME_TYPES)


def test_oversized_copied_files_refused() -> None:
    payload = b"file:///nowhere\n" * (widgets._MAX_COPIED_FILES_BYTES // 16 + 1)

    assert _read_copied_files(_CopiedFilesClipboard(payload)) == (None, True)


def test_svg_illustration_is_accessibility_presentation() -> None:
    with patch.object(widgets.os.path, "exists", return_value=False):
        image = widgets.load_svg_picture("missing.svg")

    assert image.get_accessible_role() == widgets.Gtk.AccessibleRole.PRESENTATION
    # The role is per instance: other images must keep theirs.
    assert widgets.Gtk.Image().get_accessible_role() == widgets.Gtk.AccessibleRole.IMG


def test_css_is_registered_only_once() -> None:
    provider = MagicMock()
    display = MagicMock()

    with (
        patch.object(widgets.os.path, "exists", return_value=True),
        patch.object(widgets.Gtk, "CssProvider", return_value=provider),
        patch.object(widgets.Gdk.Display, "get_default", return_value=display),
        patch.object(widgets.Gtk.StyleContext, "add_provider_for_display") as add_provider,
    ):
        widgets._css_provider = None
        assert widgets.load_css() is True
        assert widgets.load_css() is True

    add_provider.assert_called_once_with(
        display,
        provider,
        widgets.Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
    )
    widgets._css_provider = None
