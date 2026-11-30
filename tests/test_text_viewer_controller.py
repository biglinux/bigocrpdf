"""Contracts for the composed extracted-text viewer and dialog manager."""

import gc
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from gi.repository import Gio

from bigocrpdf.ui.dialogs_manager import DialogsManager
from bigocrpdf.ui.text_viewer_controller import (
    Adw,
    Gdk,
    GLib,
    TextViewerController,
    TextViewerState,
)
from bigocrpdf.ui.text_viewer_controller import Gtk as ViewerGtk


def _controller(settings=None) -> TextViewerController:
    if settings is None:
        settings = SimpleNamespace(extracted_text={})
    return TextViewerController(MagicMock(), settings)


def test_cached_extracted_text_is_used_before_file_fallbacks(tmp_path) -> None:
    file_path = str(tmp_path / "cached.pdf")
    (tmp_path / "cached.pdf").write_bytes(b"%PDF")
    settings = SimpleNamespace(extracted_text={file_path: "cached text"})
    controller = _controller(settings)

    with patch("bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text") as convert:
        assert controller._get_extracted_text_for_file(file_path) == "cached text"

    convert.assert_not_called()


def test_structured_text_is_cached_after_sidecar_fallbacks(tmp_path) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"%PDF")
    settings = SimpleNamespace(extracted_text={})
    controller = _controller(settings)

    with (
        patch("bigocrpdf.ui.text_viewer_controller.read_text_from_sidecar", return_value=None),
        patch(
            "bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text",
            return_value="structured text",
        ),
    ):
        assert controller._get_extracted_text_for_file(str(pdf_path)) == "structured text"

    assert settings.extracted_text[str(pdf_path)] == "structured text"


def test_whitespace_sidecars_do_not_hide_structured_text(tmp_path) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"%PDF")
    settings = SimpleNamespace(extracted_text={})
    controller = _controller(settings)

    with (
        patch(
            "bigocrpdf.ui.text_viewer_controller.read_text_from_sidecar",
            side_effect=["  \n", "\t"],
        ),
        patch(
            "bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text",
            return_value="structured text",
        ),
    ):
        assert controller._get_extracted_text_for_file(str(pdf_path)) == "structured text"

    assert settings.extracted_text[str(pdf_path)] == "structured text"


def test_expected_structured_extraction_failure_uses_uncached_fallback(tmp_path) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"%PDF")
    settings = SimpleNamespace(extracted_text={})
    controller = _controller(settings)

    with (
        patch("bigocrpdf.ui.text_viewer_controller.read_text_from_sidecar", return_value=None),
        patch(
            "bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text",
            side_effect=subprocess.CalledProcessError(1, ["pdftotext"]),
        ),
    ):
        result = controller._get_extracted_text_for_file(str(pdf_path))

    assert result == ""
    assert str(pdf_path) not in settings.extracted_text


def test_programming_error_from_structured_extractor_is_not_hidden(tmp_path) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"%PDF")
    controller = _controller()

    with (
        patch("bigocrpdf.ui.text_viewer_controller.read_text_from_sidecar", return_value=None),
        patch(
            "bigocrpdf.utils.tsv_odf_converter.convert_pdf_to_text",
            side_effect=TypeError("invalid parser state"),
        ),
        pytest.raises(TypeError, match="invalid parser state"),
    ):
        controller._get_extracted_text_for_file(str(pdf_path))


def test_unicode_search_uses_gtk_match_offsets() -> None:
    buffer = ViewerGtk.TextBuffer()
    buffer.set_text("Straße STRASSE")
    buffer.create_tag("search_highlight")
    buffer.create_tag("current_match")
    text_view = MagicMock(spec=ViewerGtk.TextView)
    text_view.get_buffer.return_value = buffer
    state = TextViewerState()

    count = TextViewerController._highlight_text_matches(text_view, state, "straße")

    assert count == 2
    assert state.matches == [(0, 6), (7, 14)]


def test_pending_search_source_is_removed_when_viewer_closes() -> None:
    state = TextViewerState(debounce_id=42)

    with patch("bigocrpdf.ui.text_viewer_controller.GLib.source_remove") as source_remove:
        assert TextViewerController._clear_pending_search(state) is False

    source_remove.assert_called_once_with(42)
    assert state.debounce_id == 0


def test_font_zoom_reuses_one_css_provider() -> None:
    provider = MagicMock()
    state = TextViewerState(font_provider=provider)
    zoom_out = MagicMock()
    zoom_in = MagicMock()

    TextViewerController._apply_text_viewer_font_size(zoom_out, zoom_in, state, 14)
    TextViewerController._apply_text_viewer_font_size(zoom_out, zoom_in, state, 16)

    assert provider.load_from_string.call_count == 2
    assert state.font_size == 16


def test_copy_puts_the_text_on_the_clipboard_and_confirms_in_the_viewer() -> None:
    button = create_autospec(ViewerGtk.Button, instance=True)
    clipboard = create_autospec(Gdk.Clipboard, instance=True)
    button.get_clipboard.return_value = clipboard
    overlay = create_autospec(Adw.ToastOverlay, instance=True)
    button.get_ancestor.return_value = overlay

    TextViewerController._copy_text_to_clipboard(button, "OCR text")

    clipboard.set.assert_called_once_with("OCR text")
    button.get_ancestor.assert_called_once_with(Adw.ToastOverlay)
    assert overlay.add_toast.call_args.args[0].get_title() == "Copied to clipboard"


def test_closed_text_viewers_are_freed() -> None:
    if Gdk.Display.get_default() is None:
        pytest.skip("no display")
    Adw.init()
    controller = TextViewerController(ViewerGtk.Window(), SimpleNamespace(extracted_text={}))
    freed: list[int] = []

    def settle() -> None:
        context = GLib.MainContext.default()
        while context.pending():
            context.iteration(False)

    for index in range(3):
        viewer = controller._create_text_viewer_window("scan.pdf", "OCR text")
        viewer.weak_ref(freed.append, index)
        # Destroying the window, which the Close button and Escape lead to,
        # frees it unless a handler of one of its widgets holds it.
        viewer.destroy()
        del viewer
        settle()
    gc.collect()
    settle()

    assert sorted(freed) == [0, 1, 2]


def test_text_viewer_belongs_to_the_application() -> None:
    """A quit and the application's hold see the viewer and its text save."""
    # Its own id: another test's anonymous application holds the default object path.
    app = Adw.Application(
        application_id="br.com.biglinux.bigocrpdf.TextViewerTest",
        flags=Gio.ApplicationFlags.NON_UNIQUE,
    )
    app.register(None)
    controller = TextViewerController(
        ViewerGtk.ApplicationWindow(application=app), SimpleNamespace(extracted_text={})
    )

    viewer = controller._create_text_viewer_window("scan.pdf", "OCR text")

    assert viewer.get_application() is app
    viewer.destroy()


def test_dialogs_manager_passes_parent_to_text_viewer() -> None:
    parent = MagicMock()
    settings = MagicMock()

    with (
        patch("bigocrpdf.ui.dialogs_manager.TextViewerController") as text_viewer,
        patch("bigocrpdf.ui.dialogs_manager.PDFOptionsController"),
    ):
        DialogsManager(
            parent, settings, MagicMock(), is_queue_page=lambda: True, show_converting=MagicMock()
        )

    text_viewer.assert_called_once_with(parent, settings)


def test_dialogs_manager_delegates_text_viewer_contract() -> None:
    manager = DialogsManager(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        is_queue_page=lambda: True,
        show_converting=MagicMock(),
    )
    manager._text_viewer = MagicMock()

    manager.show_extracted_text("processed.pdf")

    manager._text_viewer.show_extracted_text.assert_called_once_with("processed.pdf")


def test_merge_failure_completes_without_success_toast() -> None:
    manager = DialogsManager(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        is_queue_page=lambda: True,
        show_converting=MagicMock(),
    )
    manager.queue_images_as_pdfs = MagicMock(side_effect=lambda _groups, on_done: on_done(0))
    manager._show_toast = MagicMock()
    complete = MagicMock()
    dialog = MagicMock()

    with patch("bigocrpdf.ui.dialogs_manager.Adw.AlertDialog", return_value=dialog):
        manager._ask_to_merge(["one.png", "two.png"], "selected", complete)

    response_callback = dialog.connect.call_args.args[1]
    response_callback(dialog, "merge")

    assert manager.queue_images_as_pdfs.call_args.args[0] == [["one.png", "two.png"]]
    manager._show_toast.assert_not_called()
    complete.assert_called_once_with(0)


@pytest.mark.parametrize(
    ("response", "queued"),
    [("merge", []), ("separate", ["valid.png"])],
)
def test_unreadable_image_is_reported(tmp_path, response, queued, finish_image_conversions) -> None:
    from PIL import Image

    valid, garbage = tmp_path / "valid.png", tmp_path / "garbage.png"
    Image.new("RGB", (10, 10), "white").save(valid)
    garbage.write_bytes(b"not an image")
    settings = MagicMock()
    settings._add_generated_file.return_value = True
    show_toast = MagicMock()
    manager = DialogsManager(
        MagicMock(), settings, show_toast, is_queue_page=lambda: True, show_converting=MagicMock()
    )
    dialog = MagicMock()

    with patch("bigocrpdf.ui.dialogs_manager.Adw.AlertDialog", return_value=dialog):
        manager._ask_to_merge([str(valid), str(garbage)], "selected", MagicMock())
    dialog.connect.call_args.args[1](dialog, response)
    finish_image_conversions()

    assert show_toast.call_count == 1
    assert "garbage.png" in show_toast.call_args.args[0]
    assert "valid.png" not in show_toast.call_args.args[0]
    queued_originals = [call.args[1] for call in settings._add_generated_file.call_args_list]
    assert queued_originals == [str(tmp_path / name) for name in queued]


def test_images_convert_off_the_main_thread_and_queue_on_it(finish_image_conversions) -> None:
    import threading

    converting_threads: list[threading.Thread] = []
    queueing_threads: list[threading.Thread] = []

    def images_to_pdf(_image_files, **_options):
        converting_threads.append(threading.current_thread())
        return "/tmp/merged.pdf"

    def add_generated_file(_pdf_path, _original_path, _sources):
        queueing_threads.append(threading.current_thread())
        return True

    settings = MagicMock()
    settings._add_generated_file.side_effect = add_generated_file
    manager = DialogsManager(
        MagicMock(), settings, MagicMock(), is_queue_page=lambda: True, show_converting=MagicMock()
    )
    done = MagicMock()

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", side_effect=images_to_pdf):
        manager.queue_images_as_pdfs([["one.png", "two.png"]], done)
        finish_image_conversions()

    assert converting_threads[0] is not threading.main_thread()
    assert queueing_threads == [threading.main_thread()]
    done.assert_called_once_with(1)
