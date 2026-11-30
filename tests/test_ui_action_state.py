"""Focused tests for recoverable UI action state."""

import os
import re
import threading
import time
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from gi.repository import Adw, GLib
from PIL import Image

from bigocrpdf import OcrDependencyState
from bigocrpdf.processing_controller import ProcessingController
from bigocrpdf.services.screen_capture import ImageOcrOutcome, ImageOcrStatus
from bigocrpdf.ui.header_bar import HeaderBar
from bigocrpdf.ui.image_ocr_window import ImageOcrWindow
from bigocrpdf.ui.settings_reset_controller import SettingsResetController
from bigocrpdf.ui.terminal_page import TerminalPageManager
from bigocrpdf.ui.widgets import (
    parse_clipboard_file_paths,
    window_buttons_on_left,
    write_texture_as_tiff,
)
from bigocrpdf.ui.window_ui import BigOcrPdfUI, Gtk
from bigocrpdf.window_controller import Gdk, WindowController

_WINDOW_ACTION_NAMES = (
    "add-files",
    "start-processing",
    "remove-all-files",
    "paste-clipboard",
    "cancel-processing",
)
_OCR_AVAILABLE = OcrDependencyState(is_available=True)
_OCR_UNAVAILABLE = OcrDependencyState(
    is_available=False,
    error="The OCR engine, ppocr-native, is not installed.",
)


def _make_window_controller(
    page_name: str = "main_view", processing: object | None = None
) -> WindowController:
    parent = MagicMock()
    settings = MagicMock()
    settings.selected_files = ["queued.pdf"]
    ui = MagicMock()
    ui.main_stack.get_visible_child_name.return_value = page_name
    return WindowController(
        parent=parent,
        settings=settings,
        ui=ui,
        file_manager=MagicMock(),
        processing=processing or MagicMock(),
        welcome_config_path="",
    )


def test_start_button_remains_owned_by_processing_validation():
    button = MagicMock()
    start = MagicMock(return_value=False)
    header = SimpleNamespace(window=SimpleNamespace(processing=SimpleNamespace(start=start)))

    HeaderBar._on_start_clicked(header, button)

    start.assert_called_once_with(button)
    button.set_sensitive.assert_not_called()


def test_rejected_processing_validation_does_not_disable_start():
    processor = MagicMock()
    processor.has_active_worker.return_value = False
    events = []
    processing = SimpleNamespace(
        ocr_dependency=_OCR_AVAILABLE,
        ocr_processor=processor,
        ui=SimpleNamespace(dialogs_manager=SimpleNamespace(is_converting=False)),
        _get_settings_from_ui=MagicMock(side_effect=lambda: events.append("sync")),
        _validate_ocr_settings=MagicMock(side_effect=lambda: events.append("validate") or False),
    )

    started = ProcessingController.start(processing)

    assert started is False
    assert events == ["sync", "validate"]


def test_failed_processing_start_restores_start_button():
    start_button = MagicMock()
    processor = MagicMock()
    processor.has_active_worker.return_value = False
    processor.process_with_api.return_value = False
    processing = SimpleNamespace(
        ocr_dependency=_OCR_AVAILABLE,
        _validate_ocr_settings=MagicMock(return_value=True),
        _get_settings_from_ui=MagicMock(),
        ui=SimpleNamespace(
            custom_header_bar=SimpleNamespace(start_button=start_button),
            show_toast=MagicMock(),
            dialogs_manager=SimpleNamespace(is_converting=False),
        ),
        _cleanup_ocr_processor=MagicMock(),
        process_start_time=0.0,
        ocr_processor=processor,
        _on_file_processed=MagicMock(),
        _on_processing_complete=MagicMock(),
    )

    started = ProcessingController.start(processing)

    assert started is False
    assert start_button.set_sensitive.call_args_list == [call(False), call(True)]


def test_processing_waits_for_converting_images():
    processor = MagicMock()
    processor.has_active_worker.return_value = False
    processing = SimpleNamespace(
        ocr_dependency=_OCR_AVAILABLE,
        ocr_processor=processor,
        ui=SimpleNamespace(
            show_toast=MagicMock(), dialogs_manager=SimpleNamespace(is_converting=True)
        ),
        _get_settings_from_ui=MagicMock(),
        _validate_ocr_settings=MagicMock(),
    )

    assert ProcessingController.start(processing) is False
    processing.ui.show_toast.assert_called_once()
    processor.process_with_api.assert_not_called()


def test_processing_start_rejects_worker_that_is_still_stopping():
    processor = MagicMock()
    processor.has_active_worker.return_value = True
    processing = SimpleNamespace(
        ocr_dependency=_OCR_AVAILABLE,
        ocr_processor=processor,
        ui=SimpleNamespace(show_toast=MagicMock()),
        _get_settings_from_ui=MagicMock(),
        _validate_ocr_settings=MagicMock(),
    )

    assert ProcessingController.start(processing) is False

    processor.process_with_api.assert_not_called()
    processing.ui.show_toast.assert_called_once_with(
        "The previous run is still stopping. Try again in a moment."
    )


def test_unavailable_processing_stops_before_validation_or_processor_io():
    processing = SimpleNamespace(
        ocr_dependency=_OCR_UNAVAILABLE,
        _show_ocr_unavailable=MagicMock(),
        _get_settings_from_ui=MagicMock(),
        _validate_ocr_settings=MagicMock(),
        ocr_processor=MagicMock(),
    )

    started = ProcessingController.start(processing)

    assert started is False
    processing._show_ocr_unavailable.assert_called_once_with()
    processing.ocr_processor.process_with_api.assert_not_called()


@pytest.mark.parametrize(
    ("stored", "shown", "saved"),
    [
        # An emptied entry clears a stale destination.
        ("/old/output", "", ""),
        # A folder whose name is not UTF-8, shown as text and left as shown.
        ("/mnt/relat\udcf3rios", "/mnt/relat\ufffdrios", "/mnt/relat\udcf3rios"),
        ("/mnt/relat\udcf3rios", "/home/ana/out", "/home/ana/out"),
    ],
)
def test_settings_sync_reads_destination_entry(stored: str, shown: str, saved: str):
    settings = SimpleNamespace(
        destination_folder=stored,
        save_settings=MagicMock(return_value=False),
    )
    settings_page = SimpleNamespace(
        dest_entry=SimpleNamespace(get_text=MagicMock(return_value=shown)),
        folder_combo=SimpleNamespace(get_selected=MagicMock(return_value=1)),
    )
    processing = SimpleNamespace(
        settings=settings,
        ui=SimpleNamespace(settings_page_manager=settings_page, report_settings_saved=MagicMock()),
        ocr_processor=MagicMock(),
    )
    processing.get_save_in_same_folder = ProcessingController.get_save_in_same_folder.__get__(
        processing
    )

    ProcessingController._get_settings_from_ui(processing)

    settings.save_settings.assert_called_once_with(saved, False)
    processing.ui.report_settings_saved.assert_called_once_with(False)


def test_cancelled_capture_restores_stable_page_without_showing_error():
    text_buffer = MagicMock()
    text_buffer.get_bounds.return_value = (object(), object())
    text_buffer.get_text.return_value = "previous result"
    window = SimpleNamespace(
        _show_error=MagicMock(),
        _stack=MagicMock(),
        _stable_page_name="welcome",
        _stable_title="Big Image OCR",
        _text_buffer=text_buffer,
        _copy_button=MagicMock(),
        set_title=MagicMock(),
        get_title=MagicMock(return_value="Big Image OCR"),
    )
    window._sync_copy_button_state = ImageOcrWindow._sync_copy_button_state.__get__(window)

    ImageOcrWindow._on_processing_complete(
        window,
        ImageOcrOutcome(ImageOcrStatus.CANCELLED),
    )

    window._show_error.assert_not_called()
    window._stack.set_visible_child_name.assert_called_once_with("welcome")
    window._copy_button.set_sensitive.assert_called_once_with(True)


def test_failed_image_ocr_restores_copy_for_previous_result():
    text_buffer = MagicMock()
    text_buffer.get_bounds.return_value = (object(), object())
    text_buffer.get_text.return_value = "previous result"
    window = SimpleNamespace(
        _show_error=MagicMock(),
        _stack=MagicMock(),
        _stable_page_name="results",
        _stable_title="Big Image OCR",
        _text_buffer=text_buffer,
        _copy_button=MagicMock(),
        set_title=MagicMock(),
        get_title=MagicMock(return_value="Big Image OCR"),
    )
    window._sync_copy_button_state = ImageOcrWindow._sync_copy_button_state.__get__(window)

    ImageOcrWindow._on_processing_complete(
        window,
        ImageOcrOutcome(ImageOcrStatus.ERROR, message="failed"),
    )

    window._show_error.assert_called_once_with("failed", None, heading=None)
    window._stack.set_visible_child_name.assert_called_once_with("results")
    window._copy_button.set_sensitive.assert_called_once_with(True)


def test_empty_result_shows_the_empty_page_instead_of_placeholder_prose():
    text_buffer = MagicMock()
    text_buffer.get_bounds.return_value = (object(), object())
    window = SimpleNamespace(
        _show_error=MagicMock(),
        _stack=MagicMock(),
        _stable_page_name="welcome",
        _stable_title="Big Image OCR",
        _text_buffer=text_buffer,
        _copy_button=MagicMock(),
        set_title=MagicMock(),
        get_title=MagicMock(return_value="Big Image OCR"),
    )

    ImageOcrWindow._on_processing_complete(window, ImageOcrOutcome(ImageOcrStatus.EMPTY))

    window._stack.set_visible_child_name.assert_called_once_with("empty")
    assert window._stable_page_name == "empty"
    text_buffer.set_text.assert_called_once_with("")
    window._copy_button.set_sensitive.assert_called_once_with(False)


@pytest.mark.parametrize("status", (ImageOcrStatus.CANCELLED, ImageOcrStatus.ERROR))
def test_failure_after_an_empty_result_keeps_copy_disabled(status):
    text_buffer = MagicMock()
    text_buffer.get_bounds.return_value = (object(), object())
    text_buffer.get_text.return_value = ""
    window = SimpleNamespace(
        _show_error=MagicMock(),
        _stack=MagicMock(),
        _stable_page_name="empty",
        _stable_title="Big Image OCR",
        _text_buffer=text_buffer,
        _copy_button=MagicMock(),
        set_title=MagicMock(),
        get_title=MagicMock(return_value="Big Image OCR"),
    )
    window._sync_copy_button_state = ImageOcrWindow._sync_copy_button_state.__get__(window)

    ImageOcrWindow._on_processing_complete(
        window,
        ImageOcrOutcome(status, message="failed" if status == ImageOcrStatus.ERROR else None),
    )

    window._stack.set_visible_child_name.assert_called_once_with("empty")
    window._copy_button.set_sensitive.assert_called_once_with(False)


@pytest.mark.parametrize(
    ("page_name", "enabled_actions"),
    (
        (
            "main_view",
            {"add-files", "start-processing", "remove-all-files", "paste-clipboard"},
        ),
        ("terminal", {"cancel-processing"}),
        ("conclusion", set()),
    ),
)
def test_window_action_matrix_follows_main_stack(page_name, enabled_actions):
    actions = {name: MagicMock() for name in _WINDOW_ACTION_NAMES}
    controller = _make_window_controller(page_name)
    controller.parent.lookup_action.side_effect = actions.get

    controller.sync_for_page()

    for action_name, action in actions.items():
        action.set_enabled.assert_called_once_with(action_name in enabled_actions)


@pytest.mark.parametrize(
    ("page_name", "is_queue_page"),
    (("main_view", True), ("terminal", False), ("conclusion", False)),
)
def test_queue_shortcuts_and_drop_follow_main_stack(page_name, is_queue_page):
    settings_page_manager = SimpleNamespace(_on_drop=MagicMock(return_value=True))
    controller = _make_window_controller(page_name)
    controller.ui.settings_page_manager = settings_page_manager

    controller._on_add_files_action(MagicMock(), None)
    controller._on_start_processing_action(MagicMock(), None)
    controller._on_remove_all_files_action(MagicMock(), None)
    drop_handled = controller._on_global_drop(MagicMock(), MagicMock(), 0, 0)
    drop_action = controller._on_global_drop_enter(MagicMock(), 0, 0)

    assert controller.file_manager.show_open_files_dialog.called is is_queue_page
    assert controller.processing.start.called is is_queue_page
    assert controller.ui.custom_header_bar.ask_to_clear_queue.called is is_queue_page
    assert drop_handled is is_queue_page
    assert bool(drop_action & Gdk.DragAction.COPY) is is_queue_page


def _unavailable_processing() -> SimpleNamespace:
    """Processing whose start makes its own engine check, the engine missing."""
    processing = SimpleNamespace(
        ocr_dependency=_OCR_UNAVAILABLE,
        _show_ocr_unavailable=MagicMock(),
        _get_settings_from_ui=MagicMock(),
        _validate_ocr_settings=MagicMock(),
        ocr_processor=MagicMock(),
    )
    processing.start = MethodType(ProcessingController.start, processing)
    return processing


def test_unavailable_engine_keeps_start_action_enabled():
    actions = {name: MagicMock() for name in _WINDOW_ACTION_NAMES}
    controller = _make_window_controller(processing=_unavailable_processing())
    controller.parent.lookup_action.side_effect = actions.get

    controller.sync_for_page()

    # Ctrl+Return then presents the unavailable notice, which the next test checks.
    for action_name in ("start-processing", "add-files", "remove-all-files", "paste-clipboard"):
        actions[action_name].set_enabled.assert_called_once_with(True)


def test_unavailable_start_shortcut_reports_cause_without_starting():
    processing = _unavailable_processing()
    controller = _make_window_controller(processing=processing)

    controller._on_start_processing_action(MagicMock(), None)

    processing._show_ocr_unavailable.assert_called_once_with()
    processing.ocr_processor.process_with_api.assert_not_called()


def test_clear_file_queue_repaints_even_when_the_model_was_already_empty():
    """The screen and the model go out of step, so one cannot stand for the other.

    Files are removed one by one as they finish, while the terminal page is up
    and nothing repaints. By the time the user comes back the model is empty
    and ``_clear_files`` reports "nothing to do". Returning early on that would
    leave the finished batch still listed with the header button stuck on the
    label it took when processing started.
    """
    controller = _make_window_controller()
    controller.settings.selected_files = []
    controller.settings._clear_files.return_value = False

    controller.clear_file_queue()

    controller.ui.update_file_info.assert_called_once_with()


def test_clear_file_queue_repaints_after_a_persisted_clear():
    controller = _make_window_controller()
    controller.settings._clear_files.return_value = True

    controller.clear_file_queue()

    controller.ui.update_file_info.assert_called_once_with()


def test_clear_file_queue_repaints_from_the_model_not_from_zero():
    """``_clear_files`` also reports False after a failed save rolled the queue back.

    Asserting an empty header there would claim the files were gone while they
    are still queued, so the repaint has to read the model.
    """
    controller = _make_window_controller()
    controller.settings._clear_files.return_value = False

    controller.clear_file_queue()

    controller.ui.custom_header_bar.update_queue_size.assert_not_called()


@pytest.mark.parametrize(
    ("layout", "buttons_on_left"),
    (
        ("close,minimize,maximize:", True),
        ("menu:minimize,maximize,close", False),
    ),
)
def test_window_button_position_uses_gtk_decoration_layout(layout, buttons_on_left):
    gtk_settings = MagicMock()
    gtk_settings.get_property.return_value = layout

    with patch("bigocrpdf.ui.widgets.Gtk.Settings.get_default", return_value=gtk_settings):
        assert window_buttons_on_left() is buttons_on_left

    gtk_settings.get_property.assert_called_once_with("gtk-decoration-layout")


@pytest.mark.parametrize("page_name", ("terminal", "conclusion"))
def test_paste_shortcut_does_not_read_clipboard_outside_queue(page_name):
    controller = _make_window_controller(page_name)

    with patch("bigocrpdf.window_controller.get_default_clipboard") as get_clipboard:
        controller._on_paste_clipboard_action(MagicMock(), None)

    get_clipboard.assert_not_called()


def test_paste_shortcut_pastes_into_focused_entry():
    controller = _make_window_controller()
    entry_text = MagicMock(spec=Gtk.Text)
    entry_text.get_editable.return_value = True
    entry_text.activate_action.return_value = True
    controller.parent.get_focus.return_value = entry_text

    with patch("bigocrpdf.window_controller.get_default_clipboard") as get_clipboard:
        controller._on_paste_clipboard_action(MagicMock(), None)

    entry_text.activate_action.assert_called_once_with("clipboard.paste", None)
    get_clipboard.assert_not_called()


def test_pending_clipboard_read_cannot_mutate_queue_after_page_transition():
    controller = _make_window_controller("terminal")

    controller._on_clipboard_files_ready(["/tmp/queued.pdf"], False)

    controller.ui.dialogs_manager.queue_files.assert_not_called()


def test_clipboard_texture_encodes_off_main_loop():
    clipboard = MagicMock()
    clipboard.read_texture_finish.return_value = Gdk.MemoryTexture.new(
        8, 6, Gdk.MemoryFormat.R8G8B8A8, GLib.Bytes.new(bytes(4 * 8 * 6)), 4 * 8
    )
    controller = _make_window_controller()
    controller._is_queue_page = MagicMock(return_value=True)
    queue = controller.ui.dialogs_manager.queue_images_as_pdfs
    encoded_on: list[threading.Thread] = []

    def write(texture: Gdk.Texture, prefix: str) -> str:
        encoded_on.append(threading.current_thread())
        return write_texture_as_tiff(texture, prefix)

    with patch("bigocrpdf.window_controller.write_texture_as_tiff", side_effect=write):
        controller._on_clipboard_texture_ready(clipboard, MagicMock())
        context = GLib.MainContext.default()
        deadline = time.monotonic() + 10
        while not queue.called and time.monotonic() < deadline:
            context.iteration(False)

    assert encoded_on and encoded_on[0] is not threading.main_thread()
    [[path]] = queue.call_args.args[0]
    with Image.open(path) as image:
        assert image.size == (8, 6)
    assert queue.call_args.kwargs == {"remove_sources": True}
    os.remove(path)


def test_unreadable_pasted_image_is_reported(tmp_path, finish_image_conversions):
    from bigocrpdf.ui.dialogs_manager import DialogsManager

    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not an image")
    controller = _make_window_controller()
    controller.ui.dialogs_manager = DialogsManager(
        MagicMock(),
        controller.settings,
        controller.ui.show_toast,
        is_queue_page=lambda: True,
        show_converting=MagicMock(),
    )

    controller._on_clipboard_files_ready([str(garbage)], False)
    finish_image_conversions()

    (toast,) = controller.ui.show_toast.call_args.args
    assert controller.ui.show_toast.call_count == 1
    assert "garbage.png" in toast
    controller.settings._add_generated_file.assert_not_called()


def _controller_queueing_into_owner(
    tmp_path, names: list[str]
) -> tuple[WindowController, list[str]]:
    from bigocrpdf.ui.dialogs_manager import DialogsManager

    controller = _make_window_controller()
    controller.settings.original_file_paths = {}
    controller.ui.dialogs_manager = DialogsManager(
        MagicMock(),
        controller.settings,
        controller.ui.show_toast,
        is_queue_page=lambda: True,
        show_converting=MagicMock(),
    )
    paths = []
    for name in names:
        (tmp_path / name).write_bytes(b"content")
        paths.append(str(tmp_path / name))
    return controller, paths


def test_clipboard_uri_toast_reports_only_files_actually_queued(tmp_path):
    controller, (one, duplicate, scan) = _controller_queueing_into_owner(
        tmp_path, ["one.pdf", "duplicate.pdf", "scan.png"]
    )
    controller.settings.selected_files = [duplicate]
    controller.settings.add_files.return_value = 1
    controller.ui.dialogs_manager.queue_images_as_pdfs = MagicMock(
        side_effect=lambda _groups, on_done: on_done(0)
    )

    controller._on_clipboard_files_ready([one, duplicate, scan], False)

    controller.settings.add_files.assert_called_once_with([one])
    controller.ui.update_file_info.assert_called_once_with()
    # The file left out is named too, not skipped in silence.
    assert [entry.args[0] for entry in controller.ui.show_toast.call_args_list] == [
        "Already in the queue: duplicate.pdf",
        "1 file added from clipboard",
    ]


def test_clipboard_counts_pdfs_now_and_images_after_merge_choice(tmp_path):
    controller, (document, first, second) = _controller_queueing_into_owner(
        tmp_path, ["document.pdf", "first.png", "second.png"]
    )
    controller.settings.add_files.return_value = 1
    merge = MagicMock()
    controller.ui.dialogs_manager._ask_to_merge = merge

    controller._on_clipboard_files_ready([document, first, second], False)

    controller.settings.add_files.assert_called_once_with([document])
    assert merge.call_args.args[:2] == ([first, second], "pasted")
    controller.ui.show_toast.assert_called_once_with("1 file added from clipboard")

    merge.call_args.args[2](2)

    controller.ui.show_toast.assert_called_with("2 files added from clipboard")


def test_unwritable_pasted_image_queues_nothing():
    clipboard = MagicMock()
    controller = _make_window_controller()
    controller._is_queue_page = MagicMock(return_value=True)

    with (
        patch(
            "bigocrpdf.window_controller.write_texture_as_tiff",
            side_effect=OSError("disk full"),
        ),
        patch(
            "bigocrpdf.window_controller.run_in_worker",
            side_effect=lambda work, done: done(work()),
        ),
    ):
        controller._on_clipboard_texture_ready(clipboard, MagicMock())

    controller.ui.dialogs_manager.queue_images_as_pdfs.assert_not_called()
    controller.ui.show_toast.assert_called_once_with("Could not read the clipboard image")


def _paste(controller: WindowController, step: str) -> None:
    """Run the paste path that ends at ``step`` with nothing to queue."""
    clipboard = MagicMock()
    if step == "text":
        clipboard.get_formats.return_value.contain_gtype.return_value = False
        with (
            patch("bigocrpdf.window_controller.get_default_clipboard", return_value=clipboard),
            patch("bigocrpdf.window_controller.offers_copied_files", return_value=False),
            patch("bigocrpdf.window_controller.paste_into_focused_text", return_value=False),
        ):
            controller._on_paste_clipboard_action(MagicMock(), None)
    elif step == "unreadable image":
        clipboard.read_texture_finish.side_effect = GLib.Error("broken image")
        controller._on_clipboard_texture_ready(clipboard, MagicMock())
    elif step == "no image":
        clipboard.read_texture_finish.return_value = None
        controller._on_clipboard_texture_ready(clipboard, MagicMock())
    elif step == "unreadable file list":
        controller._on_clipboard_files_ready(None, False)
    else:
        controller._on_clipboard_files_ready([], False)


@pytest.mark.parametrize(
    ("step", "toast"),
    (
        ("text", "No image or PDF in the clipboard"),
        ("unreadable image", "Could not read the clipboard image"),
        ("no image", "No image or PDF in the clipboard"),
        ("unreadable file list", "Could not read the files in the clipboard"),
        ("no local files", "No supported files in clipboard"),
    ),
)
def test_empty_paste_says_why(step: str, toast: str):
    controller = _make_window_controller()

    _paste(controller, step)

    controller.ui.show_toast.assert_called_once_with(toast)
    controller.ui.dialogs_manager.queue_files.assert_not_called()
    controller.ui.dialogs_manager.queue_images_as_pdfs.assert_not_called()


def test_clipboard_file_parser_rejects_remote_file_authority(tmp_path):
    local_file = tmp_path / "scan.png"
    local_file.write_bytes(b"png")
    payload = f"file://remote-host{local_file}\n{local_file.as_uri()}"

    assert parse_clipboard_file_paths(payload) == [str(local_file)]


def test_main_stack_transition_resynchronizes_window_actions():
    stack = SimpleNamespace(get_visible_child_name=MagicMock(return_value="terminal"))
    window = SimpleNamespace(actions=SimpleNamespace(sync_for_page=MagicMock()))
    ui = SimpleNamespace(window=window)

    BigOcrPdfUI._on_main_stack_changed(ui, stack, None)

    window.actions.sync_for_page.assert_called_once_with("terminal")


def test_ui_cleanup_continues_after_terminal_cleanup_failure():
    settings_cleanup = MagicMock()
    terminal_cleanup = MagicMock(side_effect=RuntimeError("failed"))
    conclusion_reset = MagicMock()
    ui = SimpleNamespace(
        dialogs_manager=SimpleNamespace(close=MagicMock()),
        settings_page_manager=SimpleNamespace(cleanup=settings_cleanup),
        terminal_page_manager=SimpleNamespace(cleanup=terminal_cleanup),
        conclusion_page_manager=SimpleNamespace(reset_page=conclusion_reset),
    )

    with pytest.raises(ExceptionGroup) as raised:
        BigOcrPdfUI.cleanup(ui)

    settings_cleanup.assert_called_once_with()
    terminal_cleanup.assert_called_once_with()
    conclusion_reset.assert_called_once_with()
    assert [str(error) for error in raised.value.exceptions] == ["failed"]


def test_reset_syncs_settings_owner_before_toast():
    settings = SimpleNamespace(reset_to_defaults=MagicMock(), save_error=None)
    event_order = []

    def sync_ui_to_settings():
        event_order.append("sync")

    settings_page_manager = SimpleNamespace(
        sync_ui_to_settings=MagicMock(side_effect=sync_ui_to_settings)
    )
    controller = _make_window_controller()
    controller.settings = settings
    controller.ui = SimpleNamespace(
        settings_page_manager=settings_page_manager,
        show_toast=MagicMock(side_effect=lambda _message: event_order.append("toast")),
    )

    report_settings_saved = MagicMock()
    reset = SettingsResetController(
        MagicMock(),
        settings,
        settings_page_manager.sync_ui_to_settings,
        controller.ui.show_toast,
        report_settings_saved,
    )
    reset._on_response(MagicMock(), "reset")

    settings.reset_to_defaults.assert_called_once_with()
    settings_page_manager.sync_ui_to_settings.assert_called_once_with()
    report_settings_saved.assert_called_once_with(True)
    assert event_order == ["sync", "toast"]


def test_failed_reset_leaves_banner_alone():
    """A reset that could not write changed nothing: the toast names the
    cause, and the page and the settings banner stay as they were."""
    settings = SimpleNamespace(
        reset_to_defaults=MagicMock(side_effect=OSError("disk full")), save_error=None
    )
    sync = MagicMock()
    show_toast = MagicMock()
    report_settings_saved = MagicMock()
    reset = SettingsResetController(MagicMock(), settings, sync, show_toast, report_settings_saved)

    reset._on_response(MagicMock(), "reset")

    sync.assert_not_called()
    show_toast.assert_called_once_with("Error saving settings: disk full")
    report_settings_saved.assert_not_called()


def test_full_width_header_uses_system_decoration_layout():
    header = MagicMock()
    toolbar = MagicMock()
    controller = SimpleNamespace(
        window=SimpleNamespace(), settings_banner=Adw.Banner(), _retry_settings_save=MagicMock()
    )

    with (
        patch("bigocrpdf.ui.window_ui.Adw.HeaderBar", return_value=header),
        patch("bigocrpdf.ui.window_ui.Adw.ToolbarView", return_value=toolbar),
        patch("bigocrpdf.ui.window_ui.Gtk.Label", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.Gtk.MenuButton", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.Gio.Menu", return_value=MagicMock()),
    ):
        result = BigOcrPdfUI._create_full_width_page_with_header(
            controller,
            is_terminal=True,
        )

    assert result is toolbar
    header.set_decoration_layout.assert_not_called()


def test_toast_message_is_plain_text():
    toast = MagicMock()
    overlay = MagicMock()
    ui = SimpleNamespace(toast_overlay=overlay)

    with patch("bigocrpdf.ui.window_ui.Adw.Toast.new", return_value=toast):
        BigOcrPdfUI.show_toast(ui, "<scan & copy>", timeout=5)

    toast.set_use_markup.assert_called_once_with(False)
    toast.set_timeout.assert_called_once_with(5)
    overlay.add_toast.assert_called_once_with(toast)


def test_left_sidebar_preserves_system_button_layout():
    toolbar = MagicMock()
    header = MagicMock()
    controller = SimpleNamespace(split_view=MagicMock())

    with (
        patch("bigocrpdf.ui.window_ui.window_buttons_on_left", return_value=True),
        patch("bigocrpdf.ui.window_ui.Adw.ToolbarView", return_value=toolbar),
        patch("bigocrpdf.ui.window_ui.Adw.HeaderBar", return_value=header),
        patch("bigocrpdf.ui.window_ui.Gtk.Box", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.Gtk.Label", return_value=MagicMock()),
    ):
        BigOcrPdfUI._create_left_sidebar(controller)

    header.set_decoration_layout.assert_not_called()


def test_conclusion_back_icon_is_decorative():
    header = MagicMock()
    toolbar = MagicMock()
    back_box = MagicMock()
    controller = SimpleNamespace(
        window=SimpleNamespace(), settings_banner=Adw.Banner(), _retry_settings_save=MagicMock()
    )

    with (
        patch("bigocrpdf.ui.window_ui.Adw.HeaderBar", return_value=header),
        patch("bigocrpdf.ui.window_ui.Adw.ToolbarView", return_value=toolbar),
        patch("bigocrpdf.ui.window_ui.Gtk.Button", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.Gtk.Box", return_value=back_box),
        patch("bigocrpdf.ui.window_ui.Gtk.Label", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.Gtk.MenuButton", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.Gio.Menu", return_value=MagicMock()),
        patch("bigocrpdf.ui.window_ui.set_a11y_label"),
    ):
        BigOcrPdfUI._create_full_width_page_with_header(controller)

    (back_icon,) = [
        c.args[0] for c in back_box.append.call_args_list if isinstance(c.args[0], Gtk.Image)
    ]
    assert back_icon.get_accessible_role() == Gtk.AccessibleRole.PRESENTATION
    # The role is per instance: other images must keep theirs.
    assert Gtk.Image().get_accessible_role() == Gtk.AccessibleRole.IMG


def test_processing_status_is_the_only_status_label():
    manager = TerminalPageManager(MagicMock())
    with patch.object(manager, "_add_active_settings_summary"):
        manager.create_terminal_page()

    assert manager.terminal_status_bar is not None
    assert manager.terminal_status_bar.get_accessible_role() == Gtk.AccessibleRole.STATUS
    # The role is per instance: every other label stays a label.
    assert Gtk.Label().get_accessible_role() == Gtk.AccessibleRole.LABEL


@pytest.mark.parametrize("destination_set", (True, False))
def test_pasted_image_output_avoids_temp_folder(
    tmp_path, monkeypatch, finish_image_conversions, destination_set
):
    from gi.repository import GLib

    from bigocrpdf.services import settings as settings_module
    from bigocrpdf.services.processor import OcrProcessor
    from bigocrpdf.services.settings import OcrSettings
    from bigocrpdf.ui.dialogs_manager import DialogsManager
    from bigocrpdf.utils import config_manager as config_manager_module
    from bigocrpdf.utils.config_manager import ConfigManager

    monkeypatch.setattr(config_manager_module, "LEGACY_PATHS", {})
    manager = ConfigManager(str(tmp_path / "settings.json"))
    monkeypatch.setattr(settings_module, "get_config_manager", lambda: manager)
    destination, documents = tmp_path / "chosen", tmp_path / "Documents"
    destination.mkdir()
    documents.mkdir()
    monkeypatch.setattr(GLib, "get_user_special_dir", lambda _directory: str(documents))
    settings = OcrSettings()
    settings.destination_folder = str(destination) if destination_set else ""
    controller = _make_window_controller()
    controller.settings = settings
    controller.ui.dialogs_manager = DialogsManager(
        MagicMock(),
        settings,
        controller.ui.show_toast,
        is_queue_page=lambda: True,
        show_converting=MagicMock(),
    )
    pixels = GLib.Bytes.new(bytes([255, 255, 255]) * 16)
    texture = Gdk.MemoryTexture.new(4, 4, Gdk.MemoryFormat.R8G8B8, pixels, 12)
    clipboard = MagicMock()
    clipboard.read_texture_finish.return_value = texture

    with patch(
        "bigocrpdf.window_controller.run_in_worker",
        side_effect=lambda work, done: done(work()),
    ):
        controller._on_clipboard_texture_ready(clipboard, MagicMock())
    finish_image_conversions()
    (generated,) = settings.selected_files
    processor = OcrProcessor(settings, checkpoint_manager=MagicMock())
    processor._setup_processing()
    output = Path(processor._get_output_file_path(generated))

    kept_folder = destination if destination_set else documents
    assert output.parent == kept_folder
    assert re.fullmatch(r"Pasted image \d{4}-\d\d-\d\d \d\d-\d\d-\d\d-ocr\.pdf", output.name)
    assert settings.destination_folder == str(kept_folder)


def test_clear_queue_waits_for_confirmation():
    clear = MagicMock()
    header = SimpleNamespace(
        window=SimpleNamespace(
            settings=SimpleNamespace(selected_files=["a.pdf", "b.pdf"]),
            actions=SimpleNamespace(clear_file_queue=clear),
        )
    )
    header._on_clear_queue_response = lambda dialog, response: HeaderBar._on_clear_queue_response(
        header, dialog, response
    )

    with patch("bigocrpdf.ui.header_bar.Adw.AlertDialog") as alert_class:
        HeaderBar.ask_to_clear_queue(header)
        alert_class.return_value.present.assert_called_once_with(header.window)
        clear.assert_not_called()
        on_response = alert_class.return_value.connect.call_args.args[1]
        on_response(alert_class.return_value, "cancel")
        clear.assert_not_called()
        on_response(alert_class.return_value, "clear")

    clear.assert_called_once_with()
