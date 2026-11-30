"""Contracts for propagating and enforcing resolved OCR availability."""

from __future__ import annotations

import os
import sys
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call, patch

import gi
import pytest
from PIL import Image

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

import bigocrpdf
from bigocrpdf import OcrDependencyState, config
from bigocrpdf.application import BigOcrPdfApp
from bigocrpdf.image_application import ImageOcrApp
from bigocrpdf.services.ocr.config import OCRConfig
from bigocrpdf.services.screen_capture import ImageOcrOutcome, ImageOcrStatus
from bigocrpdf.ui.header_bar import HeaderBar
from bigocrpdf.ui.image_ocr_window import ImageOcrWindow
from bigocrpdf.ui.widgets import OcrUnavailableNotice
from bigocrpdf.window import BigOcrPdfWindow

_OCR_AVAILABLE = OcrDependencyState(is_available=True)
_OCR_UNAVAILABLE = OcrDependencyState(
    is_available=False,
    error="The OCR engine, ppocr-native, is not installed.",
)


def _fake_gi_modules(
    gtk_version: tuple[int, int, int],
    adw_version: tuple[int, int, int],
    display: object | None = "wayland-0",
) -> dict[str, ModuleType]:
    gi_module = cast(Any, ModuleType("gi"))
    repository = cast(Any, ModuleType("gi.repository"))
    gi_module.require_version = MagicMock()
    gi_module.repository = repository
    repository.Gtk = SimpleNamespace(
        get_major_version=lambda: gtk_version[0],
        get_minor_version=lambda: gtk_version[1],
        get_micro_version=lambda: gtk_version[2],
        init_check=lambda: display is not None,
    )
    repository.Gdk = SimpleNamespace(Display=SimpleNamespace(get_default=lambda: display))
    repository.Adw = SimpleNamespace(
        get_major_version=lambda: adw_version[0],
        get_minor_version=lambda: adw_version[1],
        get_micro_version=lambda: adw_version[2],
    )
    return {"gi": gi_module, "gi.repository": repository}


def _bind_image_lifecycle(window: SimpleNamespace) -> None:
    """Attach the private lifecycle methods used by focused namespace tests."""
    window._alive = True
    window.set_title = getattr(window, "set_title", MagicMock())
    window._active_request = getattr(window, "_active_request", None)
    window._processing_generation = getattr(window, "_processing_generation", 0)
    window._hidden_capture_generation = getattr(
        window,
        "_hidden_capture_generation",
        None,
    )
    window._is_hidden_for_capture = getattr(window, "_is_hidden_for_capture", False)
    window._capture_delay_source_id = 0
    window._focus_idle_source_id = 0
    window._input_cancellable = None
    window._stable_page_name = "welcome"
    window._stable_title = "Big Image OCR"
    window._remove_source = MethodType(ImageOcrWindow._remove_source, window)
    window._set_cancel_enabled = MagicMock()
    if not hasattr(window, "_restore_after_capture"):
        window._restore_after_capture = MethodType(
            ImageOcrWindow._restore_after_capture,
            window,
        )
    window._begin_operation = MethodType(ImageOcrWindow._begin_operation, window)
    window._is_current_operation = MethodType(
        ImageOcrWindow._is_current_operation,
        window,
    )


@pytest.mark.parametrize(
    ("gtk_version", "adw_version", "expected_error"),
    [
        ((4, 21, 9), (1, 9, 0), "GTK 4.22 or newer is required"),
        ((4, 22, 0), (1, 8, 9), "libadwaita 1.9 or newer is required"),
    ],
)
def test_gtk_probe_rejects_unsupported_runtime(
    gtk_version: tuple[int, int, int],
    adw_version: tuple[int, int, int],
    expected_error: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch.dict(sys.modules, _fake_gi_modules(gtk_version, adw_version)):
        assert not bigocrpdf._check_gtk_dependencies()

    assert expected_error in capsys.readouterr().err


@pytest.mark.parametrize(
    ("gtk_version", "adw_version"),
    [
        # What Ubuntu 26.04 LTS ships.
        ((4, 22, 0), (1, 9, 0)),
        # A newer desktop.
        ((4, 24, 1), (1, 10, 0)),
    ],
)
def test_gtk_probe_accepts_supported_runtime(
    gtk_version: tuple[int, int, int],
    adw_version: tuple[int, int, int],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch.dict(sys.modules, _fake_gi_modules(gtk_version, adw_version)):
        assert bigocrpdf._check_gtk_dependencies()


def test_gtk_probe_rejects_missing_display(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.dict(sys.modules, _fake_gi_modules((4, 24, 1), (1, 10, 0), display=None)):
        assert not bigocrpdf._check_gtk_dependencies()

    assert "no graphical display" in capsys.readouterr().err

    assert capsys.readouterr().err == ""


def test_pdf_application_registers_expected_shortcuts() -> None:
    app = SimpleNamespace(set_accels_for_action=MagicMock())

    BigOcrPdfApp._setup_keyboard_shortcuts(app)

    assert app.set_accels_for_action.call_args_list == [
        call("app.quit", [config.SHORTCUTS.get("quit", "<Control>q")]),
        call("win.help", ["F1"]),
        call("editor.help", ["F1"]),
        call("app.shortcuts", ["<Control>question"]),
        call("win.add-files", [config.SHORTCUTS.get("add-files", "<Control>o")]),
        call(
            "win.start-processing",
            [config.SHORTCUTS.get("start-processing", "<Control>Return")],
        ),
        call(
            "win.cancel-processing",
            [config.SHORTCUTS.get("cancel-processing", "Escape")],
        ),
        call(
            "win.remove-all-files",
            [config.SHORTCUTS.get("remove-all-files", "<Control>r")],
        ),
        call(
            "win.paste-clipboard",
            [config.SHORTCUTS.get("paste-clipboard", "<Control>v")],
        ),
    ]


def test_pdf_application_does_not_hide_shortcut_registration_errors() -> None:
    app = SimpleNamespace(
        set_accels_for_action=MagicMock(side_effect=RuntimeError("invalid accelerator"))
    )

    with pytest.raises(RuntimeError, match="invalid accelerator"):
        BigOcrPdfApp._setup_keyboard_shortcuts(app)


def test_pdf_application_uses_libadwaita_shortcuts_dialog() -> None:
    class FakeDialog:
        def __init__(self) -> None:
            self.sections = []

        def add(self, section) -> None:
            self.sections.append(section)

    class FakeSection:
        def __init__(self, *, title: str) -> None:
            self.title = title
            self.items = []

        def add(self, item) -> None:
            self.items.append(item)

    class FakeItem:
        @staticmethod
        def new(title: str, accelerator: str) -> tuple[str, str]:
            return title, accelerator

    fake_adw = SimpleNamespace(
        ShortcutsDialog=FakeDialog,
        ShortcutsSection=FakeSection,
        ShortcutsItem=FakeItem,
    )

    with patch("bigocrpdf.ui.shortcuts.Adw", fake_adw):
        dialog = BigOcrPdfApp._build_shortcuts_dialog(SimpleNamespace())

    assert [len(section.items) for section in dialog.sections] == [3, 3, 2]
    assert dialog.sections[0].items[0][1] == config.SHORTCUTS.get("add-files", "<Control>o")
    assert dialog.sections[2].items[0][1] == "<Control>question"


def test_main_checks_runtime_before_importing_pdf_application(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        config,
        "setup_environment",
        MagicMock(return_value=SimpleNamespace(image_mode=False, files=[])),
    )
    real_import = __import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "bigocrpdf.application":
            raise AssertionError("graphical application imported before runtime validation")
        return real_import(name, globals, locals, fromlist, level)

    with (
        patch.object(bigocrpdf, "setup_i18n"),
        patch.object(bigocrpdf, "_check_gtk_dependencies", return_value=False),
        patch("builtins.__import__", side_effect=guarded_import),
    ):
        assert bigocrpdf.main() == 1


def test_main_image_checks_runtime_before_importing_application() -> None:
    real_import = __import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "bigocrpdf.image_application":
            raise AssertionError("image application imported before runtime validation")
        return real_import(name, globals, locals, fromlist, level)

    with (
        patch.object(bigocrpdf, "setup_i18n"),
        patch.object(bigocrpdf, "_check_gtk_dependencies", return_value=False),
        patch("builtins.__import__", side_effect=guarded_import),
    ):
        assert bigocrpdf.main_image() == 1


def test_main_propagates_failed_probe_to_pdf_application(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        config,
        "setup_environment",
        MagicMock(return_value=SimpleNamespace(image_mode=False, files=[])),
    )

    with (
        patch.object(bigocrpdf, "setup_i18n"),
        patch.object(bigocrpdf, "_check_gtk_dependencies", return_value=True),
        patch.object(
            bigocrpdf,
            "_check_ocr_dependencies",
            return_value=_OCR_UNAVAILABLE,
        ),
        patch("bigocrpdf.application.BigOcrPdfApp") as application_class,
    ):
        application_class.return_value.run.return_value = 17
        result = bigocrpdf.main()

    assert result == 17
    state = application_class.call_args.kwargs["ocr_dependency"]
    assert state == _OCR_UNAVAILABLE


def test_main_image_propagates_successful_probe_to_image_application() -> None:
    with (
        patch.object(bigocrpdf, "setup_i18n"),
        patch.object(bigocrpdf, "_check_gtk_dependencies", return_value=True),
        patch.object(bigocrpdf, "_check_ocr_dependencies", return_value=_OCR_AVAILABLE),
        patch("bigocrpdf.image_application.ImageOcrApp") as application_class,
    ):
        application_class.return_value.run.return_value = 23
        result = bigocrpdf.main_image()

    assert result == 23
    state = application_class.call_args.kwargs["ocr_dependency"]
    assert state == _OCR_AVAILABLE


def test_pdf_application_presents_before_scheduling_unavailable_dialog() -> None:
    events: list[str] = []
    window = SimpleNamespace(
        present=MagicMock(side_effect=lambda: events.append("present")),
        show_ocr_unavailable_dialog=MagicMock(),
    )
    application = SimpleNamespace(
        ocr_dependency=_OCR_UNAVAILABLE,
        _find_main_window=MagicMock(return_value=None),
    )
    window_constructor = MagicMock(return_value=window)

    class FakePdfWindow:
        def __new__(cls, *args, **kwargs):
            return window_constructor(*args, **kwargs)

    with (
        patch("bigocrpdf.application.init_config"),
        patch("bigocrpdf.application.load_css"),
        patch("bigocrpdf.application.BigOcrPdfWindow", FakePdfWindow),
        patch(
            "bigocrpdf.application.GLib.idle_add",
            side_effect=lambda _callback: events.append("schedule"),
        ),
    ):
        BigOcrPdfApp.on_activate(application, application)

    window_constructor.assert_called_once_with(application, ocr_dependency=_OCR_UNAVAILABLE)
    assert events == ["present", "schedule"]


def test_file_categorization_rejects_unknown_inputs_instead_of_treating_them_as_pdfs() -> None:
    files = [
        SimpleNamespace(get_path=MagicMock(return_value="/tmp/document.pdf")),
        SimpleNamespace(get_path=MagicMock(return_value="/tmp/photo.png")),
        SimpleNamespace(get_path=MagicMock(return_value="/tmp/archive.pdf.gz")),
        SimpleNamespace(get_path=MagicMock(return_value="/tmp/notes.txt")),
    ]

    pdfs, images, unsupported = BigOcrPdfApp._categorize_files(files)

    assert pdfs == ["/tmp/document.pdf"]
    assert images == ["/tmp/photo.png"]
    assert unsupported == ["/tmp/archive.pdf.gz", "/tmp/notes.txt"]


def _open_in_editor(
    image_paths: list[str], *, closed_meanwhile: bool = False, quit_meanwhile: bool = False
) -> MagicMock:
    """The editor ``_open_images_in_editor`` shows, its conversion run at
    once, ``closed_meanwhile`` as when the person closed it during that, and
    ``quit_meanwhile`` as when a quit closed it."""
    editor = MagicMock(_close_after_save=closed_meanwhile, _close_prepared=quit_meanwhile)
    with (
        patch("bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow", return_value=editor),
        patch(
            "bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker",
            side_effect=lambda work, deliver: (editor.converting(), deliver(work())),
        ),
    ):
        BigOcrPdfApp._open_images_in_editor(cast(Any, SimpleNamespace()), MagicMock(), image_paths)
    return editor


def test_editor_shows_while_converting(tmp_path) -> None:
    photo, second = tmp_path / "photo.png", tmp_path / "second.png"
    for path in (photo, second):
        Image.new("RGB", (8, 8)).save(path)

    editor = _open_in_editor([str(photo), str(second)])

    calls = [entry[0] for entry in editor.method_calls]
    assert calls[:3] == ["present", "_set_saving", "converting"]
    pdf_path, source_path = editor.show_document.call_args.args
    assert pdf_path.endswith(".pdf")
    assert source_path == str(photo)
    editor._add_files_to_document.assert_called_once_with([str(second)])


def test_first_image_opens_as_image_pages(tmp_path) -> None:
    photo, second = tmp_path / "photo.png", tmp_path / "second.png"
    for path in (photo, second):
        Image.new("RGB", (8, 8)).save(path)

    editor = _open_in_editor([str(photo), str(second)])

    # The editor builds its document from this state when show_document loads it.
    state = editor._initial_state
    pdf_path, _source_path = editor.show_document.call_args.args
    assert state["path"] == pdf_path
    assert [page["source_file"] for page in state["pages"]] == [str(photo)]


def test_unreadable_first_image_opens_an_editor_that_says_why(tmp_path) -> None:
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")

    editor = _open_in_editor([str(broken)])

    [message] = editor._show_error.call_args.args
    assert message.startswith("Could not open broken.png: ")
    editor.show_document.assert_not_called()


def test_unreadable_first_image_keeps_the_others(tmp_path) -> None:
    broken, photo, third = tmp_path / "broken.png", tmp_path / "photo.png", tmp_path / "third.png"
    broken.write_bytes(b"not an image")
    for path in (photo, third):
        Image.new("RGB", (8, 8)).save(path)

    editor = _open_in_editor([str(broken), str(photo), str(third)])

    [message] = editor._show_error.call_args.args
    assert message.startswith("Could not open broken.png: ")
    pdf_path, source_path = editor.show_document.call_args.args
    assert pdf_path.endswith(".pdf")
    assert source_path == str(photo)
    editor._add_files_to_document.assert_called_once_with([str(third)])


def test_closed_editor_leaves_no_pdf(tmp_path) -> None:
    made = tmp_path / "made.pdf"
    made.write_bytes(b"%PDF-1.4")

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", return_value=str(made)):
        editor = _open_in_editor(["photo.png"], closed_meanwhile=True)

    editor.close.assert_called_once_with()
    editor.show_document.assert_not_called()
    assert not made.exists()


def test_quit_meanwhile_leaves_no_pdf(tmp_path) -> None:
    made = tmp_path / "made.pdf"
    made.write_bytes(b"%PDF-1.4")

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", return_value=str(made)):
        editor = _open_in_editor(["photo.png"], quit_meanwhile=True)

    editor.close.assert_not_called()
    editor.show_document.assert_not_called()
    assert not made.exists()


def test_unsupported_input_dialog_names_rejected_paths() -> None:
    parent = MagicMock()
    application = SimpleNamespace(get_active_window=MagicMock(return_value=parent))

    with (
        patch("bigocrpdf.application._", side_effect=lambda text: text),
        patch("bigocrpdf.application.Adw.AlertDialog") as alert_class,
    ):
        result = BigOcrPdfApp._show_unsupported_files_dialog(
            application,
            ["/tmp/archive.pdf.gz", "/tmp/notes.txt"],
        )

    assert result is False
    assert "/tmp/archive.pdf.gz\n/tmp/notes.txt" in alert_class.call_args.kwargs["body"]
    alert_class.return_value.present.assert_called_once_with(parent)


def test_image_application_presents_before_scheduling_unavailable_dialog() -> None:
    events: list[str] = []
    window = SimpleNamespace(
        present=MagicMock(side_effect=lambda: events.append("present")),
        show_ocr_unavailable_dialog=MagicMock(),
    )
    application = SimpleNamespace(
        ocr_dependency=_OCR_UNAVAILABLE,
        get_active_window=MagicMock(return_value=None),
    )
    window_constructor = MagicMock(return_value=window)

    class FakeImageWindow:
        def __new__(cls, *args, **kwargs):
            return window_constructor(*args, **kwargs)

    with (
        patch("bigocrpdf.image_application.load_css"),
        patch("bigocrpdf.image_application.ImageOcrWindow", FakeImageWindow),
        patch(
            "bigocrpdf.image_application.GLib.idle_add",
            side_effect=lambda _callback: events.append("schedule"),
        ),
    ):
        ImageOcrApp.on_activate(application, application)

    window_constructor.assert_called_once_with(application, ocr_dependency=_OCR_UNAVAILABLE)
    assert events == ["present", "schedule"]


def test_image_application_does_not_hide_activation_errors() -> None:
    application = SimpleNamespace()

    with (
        patch("bigocrpdf.image_application.load_css", side_effect=RuntimeError("invalid CSS")),
        pytest.raises(RuntimeError, match="invalid CSS"),
    ):
        ImageOcrApp.on_activate(cast(Any, application), cast(Any, application))


def test_image_application_uses_window_scoped_clipboard_shortcuts() -> None:
    actions: list[str] = []
    app = SimpleNamespace(
        ocr_dependency=_OCR_AVAILABLE,
        on_about_action=MagicMock(),
        _on_shortcuts_action=MagicMock(),
        _on_quit_action=MagicMock(),
        add_action=lambda action: actions.append(action.name),
        set_accels_for_action=MagicMock(),
    )

    class FakeAction:
        def __init__(self, name: str) -> None:
            self.name = name

        def connect(self, *_args: object) -> None:
            pass

    with patch(
        "bigocrpdf.image_application.Gio.SimpleAction.new",
        side_effect=lambda name, _parameter_type: FakeAction(name),
    ):
        ImageOcrApp._setup_actions(cast(Any, app))

    assert actions == ["about", "shortcuts", "quit"]
    assert app.set_accels_for_action.call_args_list == [
        call("app.quit", [config.SHORTCUTS.get("quit", "<Control>q")]),
        call("app.shortcuts", ["<Control>question"]),
        call(
            "win.paste-clipboard",
            [config.SHORTCUTS.get("paste-clipboard", "<Control>v")],
        ),
        call(
            "win.cancel-processing",
            [config.SHORTCUTS.get("cancel-processing", "Escape")],
        ),
    ]


@pytest.mark.parametrize(
    "window_type",
    (
        BigOcrPdfWindow,
        ImageOcrWindow,
    ),
)
def test_unavailable_dialog_contains_probe_cause_and_recovery_action(
    window_type: type,
) -> None:
    window = SimpleNamespace(_ocr_unavailable_notice=OcrUnavailableNotice(_OCR_UNAVAILABLE))

    with (
        patch("bigocrpdf.ui.widgets._", side_effect=lambda text: text),
        patch("bigocrpdf.ui.widgets.Adw.AlertDialog") as alert_class,
        patch("bigocrpdf.ui.widgets.failure_details") as details,
    ):
        window_type.show_ocr_unavailable_dialog(window)
        window_type.show_ocr_unavailable_dialog(window)

    alert_class.assert_called_once()
    details.assert_called_once_with(_OCR_UNAVAILABLE.error)
    alert_class.return_value.set_extra_child.assert_called_once_with(details.return_value)
    assert "restart the application" in alert_class.call_args.kwargs["body"]
    alert_class.return_value.present.assert_called_once_with(window)


@pytest.mark.parametrize(
    ("state", "tooltip"),
    (
        (_OCR_AVAILABLE, "Start OCR processing"),
        (
            _OCR_UNAVAILABLE,
            "OCR is unavailable. Install the required engine and restart the application.",
        ),
    ),
)
def test_pdf_start_button_follows_resolved_ocr_state(
    state: OcrDependencyState,
    tooltip: str,
) -> None:
    button = MagicMock()
    header = SimpleNamespace(window=SimpleNamespace(ocr_dependency=state))

    with patch("bigocrpdf.ui.header_bar._", side_effect=lambda text: text):
        HeaderBar._apply_ocr_availability_to_button(header, button)

    # Without the engine a click presents the notice, so the button stays active.
    button.set_sensitive.assert_called_once_with(True)
    button.set_tooltip_text.assert_called_once_with(tooltip)


@pytest.mark.parametrize("state", (_OCR_AVAILABLE, _OCR_UNAVAILABLE))
def test_image_window_sources_stay_active(state: OcrDependencyState) -> None:
    button = Gtk.Button(tooltip_text="Open an image file")
    window = SimpleNamespace(ocr_dependency=state)

    ImageOcrWindow._explain_missing_ocr(window, button)

    # A click on Open Image or Screen Capture presents the notice when OCR cannot run.
    assert button.get_sensitive()
    assert (button.get_tooltip_text() == "Open an image file") is state.is_available


@pytest.mark.parametrize(
    ("state", "expected_started"),
    ((_OCR_AVAILABLE, True), (_OCR_UNAVAILABLE, False)),
)
def test_image_processing_allow_deny_stops_before_service_io(
    state: OcrDependencyState,
    expected_started: bool,
) -> None:
    config = OCRConfig(detection_full_resolution=True)
    settings = SimpleNamespace(
        lang="en",
        load_settings=MagicMock(),
        _snapshot_ocr_config=MagicMock(return_value=config),
    )
    window = SimpleNamespace(
        ocr_dependency=state,
        show_ocr_unavailable_dialog=MagicMock(),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _screen_capture_service=MagicMock(),
        _settings=settings,
        _on_processing_complete=MagicMock(),
    )
    window._require_ocr_available = MethodType(ImageOcrWindow._require_ocr_available, window)
    _bind_image_lifecycle(window)

    started = ImageOcrWindow._start_processing(window, "/tmp/scan.png")

    assert started is expected_started
    if expected_started:
        window._screen_capture_service.process_image_file.assert_called_once()
        call_kwargs = window._screen_capture_service.process_image_file.call_args.kwargs
        assert call_kwargs["config"] is config
        assert "language" not in call_kwargs
        settings.load_settings.assert_called_once_with()
        window.show_ocr_unavailable_dialog.assert_not_called()
    else:
        window._screen_capture_service.process_image_file.assert_not_called()
        settings.load_settings.assert_not_called()
        window._stack.set_visible_child_name.assert_not_called()
        window.show_ocr_unavailable_dialog.assert_called_once_with()


def test_image_processing_removes_owned_input_after_async_callback() -> None:
    config = OCRConfig()
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(),
            _snapshot_ocr_config=MagicMock(return_value=config),
        ),
        _on_processing_complete=MagicMock(),
    )
    _bind_image_lifecycle(window)

    with patch("bigocrpdf.ui.image_ocr_window.remove_file") as remove_file:
        assert ImageOcrWindow._start_processing(
            window, "/tmp/paste.tiff", cleanup_path="/tmp/paste.tiff"
        )
        callback = window._screen_capture_service.process_image_file.call_args.kwargs["callback"]
        remove_file.assert_not_called()
        outcome = ImageOcrOutcome(ImageOcrStatus.SUCCESS, text="text")
        callback(outcome)

    remove_file.assert_called_once_with("/tmp/paste.tiff")
    window._on_processing_complete.assert_called_once_with(outcome)


def test_unreadable_settings_are_reported_when_an_image_is_opened() -> None:
    """The results kept on screen keep their Copy."""
    from gi.repository import Gtk

    kept = Gtk.TextBuffer()
    kept.set_text("earlier result")
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _text_buffer=kept,
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(side_effect=OSError("Could not refresh settings from disk")),
        ),
        _show_error=MagicMock(),
    )
    _bind_image_lifecycle(window)
    window._stable_page_name = "results"
    window._sync_copy_button_state = MethodType(ImageOcrWindow._sync_copy_button_state, window)

    assert not ImageOcrWindow._start_processing(window, "/tmp/scan.png")

    window._screen_capture_service.process_image_file.assert_not_called()
    assert "Could not refresh settings" in window._show_error.call_args.args[1]
    window._stack.set_visible_child_name.assert_called_with("results")
    window._copy_button.set_sensitive.assert_called_with(True)


def test_latest_image_processing_request_owns_the_visible_result() -> None:
    config = OCRConfig()
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(),
            _snapshot_ocr_config=MagicMock(return_value=config),
        ),
        _on_processing_complete=MagicMock(),
        _processing_generation=0,
    )
    _bind_image_lifecycle(window)

    assert ImageOcrWindow._start_processing(window, "first.png")
    first_request = window._active_request
    first_callback = window._screen_capture_service.process_image_file.call_args.kwargs["callback"]
    assert ImageOcrWindow._start_processing(window, "second.png")
    second_callback = window._screen_capture_service.process_image_file.call_args.kwargs["callback"]

    new_outcome = ImageOcrOutcome(ImageOcrStatus.SUCCESS, text="new")
    second_callback(new_outcome)
    first_callback(ImageOcrOutcome(ImageOcrStatus.SUCCESS, text="stale"))

    window._on_processing_complete.assert_called_once_with(new_outcome)
    first_request.cancel.assert_called_once_with()


def test_newer_image_request_supersedes_pending_capture_result() -> None:
    config = OCRConfig()
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _restore_after_capture=MagicMock(),
        _on_capture_taken=MagicMock(),
        _on_processing_complete=MagicMock(),
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(),
            _snapshot_ocr_config=MagicMock(return_value=config),
        ),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _processing_generation=0,
    )
    _bind_image_lifecycle(window)

    assert ImageOcrWindow._trigger_capture(window) is False
    capture_request = window._active_request
    capture_callbacks = window._screen_capture_service.capture_screen_region.call_args.kwargs
    assert ImageOcrWindow._start_processing(window, "newer.png")
    image_callback = window._screen_capture_service.process_image_file.call_args.kwargs["callback"]

    capture_callbacks["on_processing"]()
    capture_callbacks["callback"](ImageOcrOutcome(ImageOcrStatus.SUCCESS, text="stale"))
    new_outcome = ImageOcrOutcome(ImageOcrStatus.SUCCESS, text="new")
    image_callback(new_outcome)

    window._on_capture_taken.assert_not_called()
    window._on_processing_complete.assert_called_once_with(new_outcome)
    capture_request.cancel.assert_called_once_with()


def test_image_started_during_capture_delay_prevents_stale_capture_start() -> None:
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(),
            _snapshot_ocr_config=MagicMock(return_value=OCRConfig()),
        ),
        _on_processing_complete=MagicMock(),
        set_visible=MagicMock(),
        present=MagicMock(),
        _trigger_capture=MagicMock(return_value=False),
    )
    _bind_image_lifecycle(window)
    window._on_capture_delay = MethodType(ImageOcrWindow._on_capture_delay, window)
    scheduled = {}

    def fake_timeout_add(_delay, callback, generation):
        scheduled["callback"] = callback
        scheduled["generation"] = generation
        return 41

    with (
        patch(
            "bigocrpdf.ui.image_ocr_window.GLib.timeout_add",
            side_effect=fake_timeout_add,
        ),
        patch("bigocrpdf.ui.image_ocr_window.safe_remove_source"),
    ):
        ImageOcrWindow._on_new_capture_clicked(window)
        assert ImageOcrWindow._start_processing(window, "newer.png")
        scheduled["callback"](scheduled["generation"])

    window._trigger_capture.assert_not_called()
    window.set_visible.assert_has_calls([call(False), call(True)])


def test_stale_capture_cannot_restore_a_newer_hidden_capture() -> None:
    window = SimpleNamespace(
        _alive=True,
        _is_hidden_for_capture=True,
        _hidden_capture_generation=7,
        set_visible=MagicMock(),
        present=MagicMock(),
    )

    ImageOcrWindow._restore_after_capture(window, 6)

    assert window._is_hidden_for_capture is True
    assert window._hidden_capture_generation == 7
    window.set_visible.assert_not_called()


def test_image_window_close_cancels_owned_async_work_once() -> None:
    request = MagicMock()
    cancellable = MagicMock()
    window = SimpleNamespace(
        _alive=True,
        _processing_generation=4,
        _input_generation=2,
        _capture_delay_source_id=11,
        _focus_idle_source_id=12,
        _active_request=request,
        _input_cancellable=cancellable,
        _screen_capture_service=MagicMock(),
        _hidden_capture_generation=4,
        _is_hidden_for_capture=True,
        _set_cancel_enabled=MagicMock(),
        _save_window_size=MagicMock(),
    )
    window._remove_source = MethodType(ImageOcrWindow._remove_source, window)

    with patch("bigocrpdf.ui.image_ocr_window.safe_remove_source") as remove_source:
        ImageOcrWindow.prepare_close(window)
        ImageOcrWindow.prepare_close(window)

    assert window._alive is False
    request.cancel.assert_called_once_with()
    cancellable.cancel.assert_called_once_with()
    window._screen_capture_service.shutdown.assert_called_once_with(wait=False)
    window._save_window_size.assert_called_once_with()
    assert remove_source.call_args_list == [call(11), call(12)]
    assert ImageOcrWindow._is_current_operation(window, 5) is False


@pytest.mark.parametrize(("maximized", "fullscreen"), ((True, False), (False, True)))
def test_image_window_does_not_save_transient_toplevel_size(maximized, fullscreen) -> None:
    window = SimpleNamespace(
        is_maximized=MagicMock(return_value=maximized),
        is_fullscreen=MagicMock(return_value=fullscreen),
        get_width=MagicMock(),
        get_height=MagicMock(),
    )

    with patch("bigocrpdf.ui.image_ocr_window.get_config_manager") as get_config_manager:
        ImageOcrWindow._save_window_size(window)

    get_config_manager.assert_not_called()
    window.get_width.assert_not_called()
    window.get_height.assert_not_called()


def test_pdf_window_close_is_idempotent_and_continues_after_cleanup_failure() -> None:
    window = SimpleNamespace(
        _close_prepared=False,
        _save_window_size=MagicMock(),
        processing=SimpleNamespace(cleanup=MagicMock(side_effect=RuntimeError("failed"))),
        ui=SimpleNamespace(cleanup=MagicMock()),
        settings=SimpleNamespace(reset_processing_state=MagicMock()),
    )

    BigOcrPdfWindow.prepare_close(window)
    BigOcrPdfWindow.prepare_close(window)

    window._save_window_size.assert_called_once_with()
    window.processing.cleanup.assert_called_once_with()
    window.ui.cleanup.assert_called_once_with()
    window.settings.reset_processing_state.assert_called_once_with()


@pytest.mark.parametrize(("maximized", "fullscreen"), ((True, False), (False, True)))
def test_pdf_window_does_not_save_transient_toplevel_size(maximized, fullscreen) -> None:
    window = SimpleNamespace(
        is_maximized=MagicMock(return_value=maximized),
        is_fullscreen=MagicMock(return_value=fullscreen),
        get_width=MagicMock(),
        get_height=MagicMock(),
    )

    with patch("bigocrpdf.window.get_config_manager") as get_config_manager:
        BigOcrPdfWindow._save_window_size(window)

    get_config_manager.assert_not_called()
    window.get_width.assert_not_called()
    window.get_height.assert_not_called()


def test_pdf_window_close_request_prepares_resources_and_allows_close() -> None:
    window = SimpleNamespace(prepare_close=MagicMock())

    assert BigOcrPdfWindow._on_close_request(window, MagicMock()) is False
    window.prepare_close.assert_called_once_with()


def test_pdf_application_prepares_main_window_resources() -> None:
    class FakeMainWindow:
        def __init__(self) -> None:
            self.prepare_close = MagicMock()

    main_window = FakeMainWindow()
    app = SimpleNamespace(get_windows=MagicMock(return_value=[main_window]))

    with (
        patch("bigocrpdf.application.BigOcrPdfWindow", FakeMainWindow),
        patch("bigocrpdf.application.ImageOcrWindow", type("FakeImageWindow", (), {})),
        patch(
            "bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow",
            type("FakeEditorWindow", (), {}),
        ),
    ):
        BigOcrPdfApp._prepare_windows_for_shutdown(app)

    main_window.prepare_close.assert_called_once_with()


def test_image_application_quit_prepares_windows_before_quitting() -> None:
    app = SimpleNamespace(
        _prepare_image_windows_for_shutdown=MagicMock(),
        quit=MagicMock(),
    )

    ImageOcrApp._on_quit_action(app)

    assert app._prepare_image_windows_for_shutdown.call_args_list == [call()]
    app.quit.assert_called_once_with()


class _Window:
    """A window that leaves the application's list when destroyed."""

    def __init__(
        self,
        open_windows: list[Any],
        title: str,
        *,
        unsaved: bool = False,
        saving: bool = False,
        writing: bool = False,
        splitting: bool = False,
    ) -> None:
        self._open_windows = open_windows
        self.title = title
        self.unsaved = unsaved
        self._saving = saving or writing
        self._writing = writing
        self._file_writes = int(writing) + int(splitting)
        self._quit_when_written = False
        self._close_after_save = False
        self.prepared = False
        open_windows.append(self)

    def get_title(self) -> str:
        return self.title

    def get_application(self) -> None:
        return None

    def set_destroy_with_parent(self, setting: bool) -> None:
        pass

    def has_unsaved_changes(self) -> bool:
        return self.unsaved

    def writing_files(self) -> bool:
        return self._file_writes > 0

    def close_once_written(self) -> None:
        self._quit_when_written = True

    def destroy(self) -> None:
        self._open_windows.remove(self)

    def close(self) -> None:
        self.destroy()


class _EditorWindow(_Window):
    pass


def _quit(open_windows: list[Any]) -> tuple[SimpleNamespace, MagicMock]:
    """Run app.quit on ``open_windows``; the application and the question it presented."""
    app = SimpleNamespace(
        get_windows=lambda: list(open_windows),
        get_active_window=lambda: open_windows[0],
        quit=MagicMock(),
    )
    app._close_every_window = MethodType(BigOcrPdfApp._close_every_window, app)
    app._editors_losing_edits = MethodType(BigOcrPdfApp._editors_losing_edits, app)
    app._on_quit_action = MethodType(BigOcrPdfApp._on_quit_action, app)
    app._on_quit_answered = MethodType(BigOcrPdfApp._on_quit_answered, app)
    app._quit_question_name = BigOcrPdfApp._quit_question_name
    app._prepare_windows_for_shutdown = lambda windows: [
        setattr(window, "prepared", True) for window in windows
    ]
    with (
        patch("bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow", _EditorWindow),
        patch("bigocrpdf.application.Adw.AlertDialog") as alert_class,
    ):
        BigOcrPdfApp._on_quit_action(cast(Any, app))
    return app, alert_class


def test_quit_closes_every_window_without_unsaved_changes() -> None:
    open_windows: list[Any] = []
    windows = [_Window(open_windows, "main"), _EditorWindow(open_windows, "PDF Editor - a.pdf")]

    app, alert_class = _quit(open_windows)

    alert_class.assert_not_called()
    assert open_windows == []
    assert all(window.prepared for window in windows)
    app.quit.assert_called_once_with()


def test_quit_asks_once_about_every_unsaved_editor() -> None:
    open_windows: list[Any] = []
    main = _Window(open_windows, "main")
    _EditorWindow(open_windows, "PDF Editor - a.pdf", unsaved=True)
    _EditorWindow(open_windows, "PDF Editor - b.pdf")
    _EditorWindow(open_windows, "PDF Editor - c.png", unsaved=True)

    app, alert_class = _quit(open_windows)

    alert_class.assert_called_once()
    body = alert_class.call_args.kwargs["body"]
    assert "PDF Editor - a.pdf\nPDF Editor - c.png" in body
    assert "b.pdf" not in body
    question = alert_class.return_value
    question.present.assert_called_once_with(main)
    assert len(open_windows) == 4
    app.quit.assert_not_called()

    [(signal, answer, named)] = [entry.args for entry in question.connect.call_args_list]
    assert signal == "response"
    answer(question, "cancel", named)
    assert len(open_windows) == 4
    app.quit.assert_not_called()

    answer(question, "quit", named)
    assert open_windows == []
    app.quit.assert_called_once_with()


def test_quit_waits_for_running_save() -> None:
    """An editor whose save runs is not asked to discard it: the other windows
    close, and the editor closes, ending the app, once its save ends."""
    open_windows: list[Any] = []
    main = _Window(open_windows, "main")
    saving = _EditorWindow(open_windows, "PDF Editor - a.pdf", unsaved=True, writing=True)

    app, alert_class = _quit(open_windows)

    alert_class.assert_not_called()
    assert open_windows == [saving]
    assert main.prepared and not saving.prepared
    assert saving._quit_when_written
    app.quit.assert_not_called()


def test_quit_names_a_splitting_editor_and_waits_for_its_parts() -> None:
    """Splitting writes parts, not the editor's edits: the question names
    the edits it drops, and the editor closes once its parts are written."""
    open_windows: list[Any] = []
    _Window(open_windows, "main")
    splitting = _EditorWindow(open_windows, "PDF Editor - a.pdf", unsaved=True, splitting=True)

    app, alert_class = _quit(open_windows)

    assert "PDF Editor - a.pdf" in alert_class.call_args.kwargs["body"]
    question = alert_class.return_value
    [(_signal, answer, named)] = [entry.args for entry in question.connect.call_args_list]
    with patch("bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow", _EditorWindow):
        answer(question, "quit", named)
    assert open_windows == [splitting]
    assert splitting._quit_when_written
    app.quit.assert_not_called()


def test_quit_asks_about_reading_editor() -> None:
    """An editor still reading the files it adds holds changes the quit
    would drop: the one question names it, and quitting closes it."""
    open_windows: list[Any] = []
    _Window(open_windows, "main")
    _EditorWindow(open_windows, "PDF Editor - photo.png", saving=True)

    app, alert_class = _quit(open_windows)

    alert_class.assert_called_once()
    assert "PDF Editor - photo.png (still adding files)" in alert_class.call_args.kwargs["body"]
    question = alert_class.return_value
    [(_signal, answer, named)] = [entry.args for entry in question.connect.call_args_list]
    answer(question, "quit", named)
    assert open_windows == []
    app.quit.assert_called_once_with()


@pytest.mark.parametrize("quit_confirmed", [True, False])
def test_editor_closes_once_its_files_are_written(quit_confirmed) -> None:
    from bigocrpdf.ui.pdf_editor import editor_window
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow
    from bigocrpdf.ui.pdf_editor.page_model import PDFDocument

    editor: Any = PDFEditorWindow.__new__(PDFEditorWindow)
    editor._document = PDFDocument(path="a.pdf", total_pages=1)
    editor._document.mark_modified()
    editor._file_writes = 0
    editor._saving = False
    editor._close_prepared = False
    editor._quit_when_written = quit_confirmed
    editor._close_after_save = not quit_confirmed
    editor._close_window = MagicMock()
    editor.close = MagicMock()
    parts_written = []
    pending = []

    with patch(
        "bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker",
        lambda work, done: pending.append(lambda: done(work())),
    ):
        editor._run_file_write(lambda: "parts", parts_written.append)
    assert editor.writing_files()
    editor._close_window.assert_not_called()

    pending.pop()()

    assert parts_written == ["parts"]
    assert not editor.writing_files()
    if quit_confirmed:
        # The quit discarded the edits: no second question.
        editor._close_window.assert_called_once_with()
        assert not editor.has_unsaved_changes()
    else:
        # A plain close asks about the edits now.
        editor.close.assert_called_once_with()
    assert editor_window.PDFEditorWindow is PDFEditorWindow


def test_quit_asks_again_when_a_save_fails_while_it_waits() -> None:
    """A save that fails while the question is open leaves edits it did not name."""
    open_windows: list[Any] = []
    _Window(open_windows, "main")
    saving = _EditorWindow(open_windows, "PDF Editor - a.pdf", unsaved=True, writing=True)
    _EditorWindow(open_windows, "PDF Editor - b.pdf", unsaved=True)

    app, alert_class = _quit(open_windows)
    assert "a.pdf" not in alert_class.call_args.kwargs["body"]
    [(_signal, answer, named)] = [
        entry.args for entry in alert_class.return_value.connect.call_args_list
    ]
    saving._writing = saving._saving = False
    saving._file_writes = 0

    with (
        patch("bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow", _EditorWindow),
        patch("bigocrpdf.application.Adw.AlertDialog") as second_question,
    ):
        answer(alert_class.return_value, "quit", named)

    assert "PDF Editor - a.pdf" in second_question.call_args.kwargs["body"]
    assert len(open_windows) == 3
    app.quit.assert_not_called()


def _writing_editor() -> Any:
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow
    from bigocrpdf.ui.pdf_editor.page_model import PDFDocument

    editor: Any = PDFEditorWindow.__new__(PDFEditorWindow)
    editor._document = PDFDocument(path="a.pdf", total_pages=1)
    editor._file_writes = 0
    editor._saving = False
    editor._close_prepared = False
    editor._quit_when_written = True
    editor._close_after_save = False
    editor._close_window = MagicMock()
    editor._show_error = MagicMock()
    editor.close = MagicMock()
    return editor


def test_a_write_that_raises_still_ends_and_closes() -> None:
    editor = _writing_editor()

    def fail() -> None:
        raise PermissionError("denied")

    with patch(
        "bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker",
        lambda work, done: done(work()),
    ):
        editor._run_file_write(fail, MagicMock())

    assert not editor.writing_files()
    assert "denied" in editor._show_error.call_args.args[0]
    editor._close_window.assert_called_once_with()


def test_a_decided_close_happens_after_the_last_write() -> None:
    """Apply, or a save that closes, while parts were written: the close
    request was refused then, and is made again once they are."""
    editor = _writing_editor()
    editor._quit_when_written = False
    editor._close_prepared = True

    editor._close_when_written()

    editor.close.assert_called_once_with()


def test_editor_reports_unsaved_changes() -> None:
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow
    from bigocrpdf.ui.pdf_editor.page_model import PDFDocument

    editor = PDFEditorWindow.__new__(PDFEditorWindow)
    editor._document = None
    assert not editor.has_unsaved_changes()
    editor._document = PDFDocument(path="a.pdf", total_pages=1)
    assert not editor.has_unsaved_changes()
    editor._document.mark_modified()
    assert editor.has_unsaved_changes()


def test_pdf_application_shutdown_prepares_windows_before_releasing_renderer() -> None:
    events: list[str] = []
    app = SimpleNamespace(
        _prepare_windows_for_shutdown=MagicMock(side_effect=lambda: events.append("windows"))
    )

    with patch(
        "bigocrpdf.application.shutdown_thumbnail_renderer",
        side_effect=lambda **_kwargs: events.append("renderer"),
    ) as shutdown_renderer:
        BigOcrPdfApp._on_shutdown(app)

    app._prepare_windows_for_shutdown.assert_called_once_with()
    shutdown_renderer.assert_called_once_with(wait=True)
    assert events == ["windows", "renderer"]


def test_pdf_application_prepares_editor_window_thumbnail_requests() -> None:
    class FakeEditorWindow:
        def __init__(self) -> None:
            self._prepare_close = MagicMock()

    editor = FakeEditorWindow()
    app = SimpleNamespace(get_windows=MagicMock(return_value=[editor]))
    with (
        patch(
            "bigocrpdf.ui.pdf_editor.editor_window.PDFEditorWindow",
            FakeEditorWindow,
        ),
        patch("bigocrpdf.application.ImageOcrWindow", type("FakeImageWindow", (), {})),
    ):
        BigOcrPdfApp._prepare_windows_for_shutdown(app)

    editor._prepare_close.assert_called_once_with()


def _encode_texture(
    texture: Any, tiff_path: str, *, publish: bool = False
) -> tuple[Any, MagicMock]:
    """Run a pasted texture through the image window's encoder, inline.

    Returns what the encoder hands to the main loop, and the ``remove_file``
    mock, which sees the cleanup only when ``publish`` runs the real handler.
    """
    window = SimpleNamespace(_alive=True, _toast_overlay=MagicMock())
    for name in (
        "_is_current_input_operation",
        "_finish_input_operation",
        "_save_clipboard_texture_worker",
    ):
        setattr(window, name, MethodType(getattr(ImageOcrWindow, name), window))
    saved = MagicMock()
    window._on_clipboard_texture_saved = saved
    if publish:
        saved.side_effect = MethodType(ImageOcrWindow._on_clipboard_texture_saved, window)
    clipboard = MagicMock()
    clipboard.read_texture_finish.return_value = texture

    class ImmediateThread:
        def __init__(self, *, target, args, daemon):
            assert daemon is True
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    with (
        patch(
            "bigocrpdf.utils.temp_manager.mkstemp",
            return_value=(os.open(os.devnull, os.O_RDONLY), tiff_path),
        ),
        patch("bigocrpdf.ui.image_ocr_window.threading.Thread", ImmediateThread),
        patch(
            "bigocrpdf.ui.image_ocr_window.GLib.idle_add",
            side_effect=lambda callback, *args: callback(*args),
        ),
        patch("bigocrpdf.ui.image_ocr_window.remove_file") as remove_file,
        patch("bigocrpdf.utils.temp_manager.remove_file", remove_file),
    ):
        ImageOcrWindow._on_clipboard_texture_ready(window, clipboard, MagicMock())
    return saved.call_args.args, remove_file


def _memory_texture(memory_format: str, pixels: Any) -> Any:
    from gi.repository import Gdk, GLib

    height, width = pixels.shape[:2]
    data = pixels.tobytes()
    return Gdk.MemoryTexture.new(
        width,
        height,
        getattr(Gdk.MemoryFormat, memory_format),
        GLib.Bytes.new(data),
        len(data) // height,
    )


def test_unsaved_clipboard_texture_is_removed(tmp_path) -> None:
    import numpy as np

    texture = _memory_texture("R8G8B8A8", np.zeros((10, 10, 4), dtype=np.uint8))
    unwritable = str(tmp_path / "missing" / "paste.tiff")

    (_, saved, _error, *_), remove_file = _encode_texture(texture, unwritable, publish=True)

    assert not saved
    remove_file.assert_called_once_with(unwritable)


@pytest.mark.parametrize(
    ("memory_format", "dtype"),
    [
        ("R8G8B8A8", "uint8"),
        ("R16G16B16A16", "uint16"),
        ("R16G16B16A16_FLOAT", "float16"),
        ("R32G32B32A32_FLOAT", "float32"),
    ],
)
def test_pasted_texture_reaches_ocr(tmp_path, memory_format: str, dtype: str) -> None:
    import numpy as np

    from bigocrpdf.services.screen_capture import ScreenCaptureService

    full = 1.0 if dtype.startswith("float") else np.iinfo(dtype).max
    pixels = np.full((30, 40, 4), full, dtype=dtype)
    pixels[10:20, 5:35, :3] = 0
    tiff_path = str(tmp_path / "paste.tiff")

    (path, saved, error, *_), _ = _encode_texture(_memory_texture(memory_format, pixels), tiff_path)

    assert saved, error
    image = ScreenCaptureService._load_image_for_ocr(path, OCRConfig())
    assert image.shape == (30, 40, 3)
    assert image[15, 20].tolist() == [0, 0, 0]
    assert image[0, 0].tolist() == [255, 255, 255]


def test_oversized_clipboard_texture_is_rejected_before_encoding() -> None:
    window = SimpleNamespace(_alive=True, _toast_overlay=MagicMock())
    window._is_current_input_operation = MethodType(
        ImageOcrWindow._is_current_input_operation,
        window,
    )
    window._finish_input_operation = MethodType(
        ImageOcrWindow._finish_input_operation,
        window,
    )
    clipboard = MagicMock()
    texture = clipboard.read_texture_finish.return_value
    texture.get_width.return_value = 6000
    texture.get_height.return_value = 5000

    with patch("bigocrpdf.utils.temp_manager.mkstemp") as make_temp:
        ImageOcrWindow._on_clipboard_texture_ready(window, clipboard, MagicMock())

    make_temp.assert_not_called()
    texture.save_to_tiff.assert_not_called()


def test_clipboard_texture_encoding_starts_in_worker_thread() -> None:
    window = SimpleNamespace(_alive=True, _toast_overlay=MagicMock())
    window._is_current_input_operation = MethodType(
        ImageOcrWindow._is_current_input_operation,
        window,
    )
    window._finish_input_operation = MethodType(
        ImageOcrWindow._finish_input_operation,
        window,
    )
    window._save_clipboard_texture_worker = MethodType(
        ImageOcrWindow._save_clipboard_texture_worker,
        window,
    )
    clipboard = MagicMock()
    texture = clipboard.read_texture_finish.return_value
    texture.get_width.return_value = 100
    texture.get_height.return_value = 100

    with (
        patch(
            "bigocrpdf.utils.temp_manager.mkstemp",
            return_value=(10, "/tmp/paste.tiff"),
        ),
        patch("bigocrpdf.ui.image_ocr_window.threading.Thread") as thread_class,
    ):
        ImageOcrWindow._on_clipboard_texture_ready(window, clipboard, MagicMock())

    thread_class.assert_called_once()
    thread_class.return_value.start.assert_called_once_with()
    texture.save_to_tiff.assert_not_called()


def test_clipboard_encoder_keeps_only_the_latest_pending_texture() -> None:
    pending_threads = []

    class DeferredThread:
        def __init__(self, *, target, args, daemon):
            assert args == ()
            assert daemon is True
            self.target = target
            pending_threads.append(self)

        def start(self):
            return None

    window = SimpleNamespace(_alive=True)
    first_texture = MagicMock()
    second_texture = MagicMock()
    first_cancellable = MagicMock()
    second_cancellable = MagicMock()

    with patch(
        "bigocrpdf.ui.image_ocr_window.threading.Thread",
        DeferredThread,
    ):
        assert ImageOcrWindow._queue_clipboard_texture(
            window,
            first_texture,
            1,
            first_cancellable,
        )
        assert ImageOcrWindow._queue_clipboard_texture(
            window,
            second_texture,
            2,
            second_cancellable,
        )

    assert len(pending_threads) == 1
    assert window._clipboard_encode_pending.texture is second_texture
    first_cancellable.cancel.assert_called_once_with()
    second_cancellable.cancel.assert_not_called()


def test_clipboard_encoder_start_failure_rolls_back_and_allows_retry() -> None:
    starts = 0
    encoded = []

    class FlakyThread:
        def __init__(self, *, target, args, daemon):
            assert args == ()
            assert daemon is True
            self.target = target

        def start(self):
            nonlocal starts
            starts += 1
            if starts == 1:
                raise RuntimeError("thread unavailable")
            self.target()

    window = SimpleNamespace(_alive=True)
    window._save_clipboard_texture_worker = encoded.append
    first_texture = MagicMock()
    second_texture = MagicMock()

    with patch("bigocrpdf.ui.image_ocr_window.threading.Thread", FlakyThread):
        with pytest.raises(RuntimeError, match="thread unavailable"):
            ImageOcrWindow._queue_clipboard_texture(
                window,
                first_texture,
                1,
                MagicMock(),
            )

        assert window._clipboard_encode_thread is None
        assert window._clipboard_encode_pending is None

        assert ImageOcrWindow._queue_clipboard_texture(
            window,
            second_texture,
            2,
            MagicMock(),
        )

    assert starts == 2
    assert [job.texture for job in encoded] == [second_texture]


def test_capture_start_failure_restores_hidden_window() -> None:
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _restore_after_capture=MagicMock(),
        _show_error=MagicMock(),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(side_effect=OSError("settings unavailable")),
            _snapshot_ocr_config=MagicMock(),
        ),
        _screen_capture_service=MagicMock(),
        _processing_generation=3,
    )
    _bind_image_lifecycle(window)
    window._processing_generation = 3

    with patch("bigocrpdf.ui.image_ocr_window._", side_effect=lambda text: text):
        assert ImageOcrWindow._trigger_capture(window, 3) is False

    window._restore_after_capture.assert_called_once_with(3)
    window._stack.set_visible_child_name.assert_called_once_with("welcome")
    window._set_cancel_enabled.assert_called_once_with(False)
    window._show_error.assert_called_once()
    window._screen_capture_service.capture_screen_region.assert_not_called()


def test_image_capture_deny_keeps_window_visible_and_does_not_schedule_capture() -> None:
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=False),
        _is_hidden_for_capture=False,
        set_visible=MagicMock(),
    )

    with patch("bigocrpdf.ui.image_ocr_window.GLib.timeout_add") as timeout_add:
        ImageOcrWindow._on_new_capture_clicked(window)

    assert window._is_hidden_for_capture is False
    window.set_visible.assert_not_called()
    timeout_add.assert_not_called()


def test_image_clipboard_deny_does_not_read_clipboard() -> None:
    window = SimpleNamespace(_require_ocr_available=MagicMock(return_value=False))

    with patch("bigocrpdf.ui.image_ocr_window.Gdk.Display.get_default") as get_display:
        ImageOcrWindow.paste_from_clipboard(window)

    get_display.assert_not_called()


def test_image_window_exposes_paste_as_a_window_action() -> None:
    cancel_action = MagicMock()
    paste_action = MagicMock()
    window = SimpleNamespace(
        ocr_dependency=_OCR_AVAILABLE,
        _on_cancel_processing=MagicMock(),
        _on_paste_action=MagicMock(),
        add_action=MagicMock(),
    )

    with patch(
        "bigocrpdf.ui.image_ocr_window.Gio.SimpleAction.new",
        side_effect=[cancel_action, paste_action],
    ) as new_action:
        ImageOcrWindow._setup_window_actions(window)

    assert [call.args[0] for call in new_action.call_args_list] == [
        "cancel-processing",
        "paste-clipboard",
    ]
    paste_action.connect.assert_called_once_with("activate", window._on_paste_action)
    paste_action.set_enabled.assert_called_once_with(True)
    assert window.add_action.call_args_list == [call(cancel_action), call(paste_action)]


def test_image_window_paste_keeps_ctrl_v_in_a_focused_text_field() -> None:
    text_view = MagicMock(spec=Gtk.TextView)
    text_view.get_editable.return_value = True
    text_view.activate_action.return_value = True
    window = SimpleNamespace(
        get_focus=MagicMock(return_value=text_view), paste_from_clipboard=MagicMock()
    )

    ImageOcrWindow._on_paste_action(cast(Any, window))

    text_view.activate_action.assert_called_once_with("clipboard.paste", None)
    window.paste_from_clipboard.assert_not_called()


def test_image_window_paste_reads_an_image_outside_text_fields() -> None:
    read_only_text = MagicMock(spec=Gtk.TextView)
    read_only_text.get_editable.return_value = False
    window = SimpleNamespace(
        get_focus=MagicMock(return_value=read_only_text), paste_from_clipboard=MagicMock()
    )

    ImageOcrWindow._on_paste_action(cast(Any, window))

    read_only_text.activate_action.assert_not_called()
    window.paste_from_clipboard.assert_called_once_with()


def test_image_copy_reports_failure_when_clipboard_rejects_content() -> None:
    clipboard = MagicMock()
    clipboard.set_content.return_value = False
    text_buffer = MagicMock()
    text_buffer.get_bounds.return_value = (MagicMock(), MagicMock())
    text_buffer.get_text.return_value = "recognized text"
    window = SimpleNamespace(
        _text_buffer=text_buffer,
        _toast_overlay=MagicMock(),
    )

    with (
        patch(
            "bigocrpdf.ui.image_ocr_window.get_default_clipboard",
            return_value=clipboard,
        ),
        patch(
            "bigocrpdf.ui.image_ocr_window.Adw.Toast",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
        patch("bigocrpdf.ui.image_ocr_window._", side_effect=lambda text: text),
    ):
        ImageOcrWindow._on_copy_clicked(window, MagicMock())

    toast = window._toast_overlay.add_toast.call_args.args[0]
    assert toast.title == "Could not copy text to the clipboard"
    clipboard.set_content.assert_called_once()


@pytest.mark.parametrize(
    ("image_path", "cleanup_path", "status", "title"),
    [
        ("/photos/receipt.png", None, ImageOcrStatus.SUCCESS, "Big Image OCR - receipt.png"),
        ("/photos/r\udcffcu.png", None, ImageOcrStatus.SUCCESS, "Big Image OCR - r\ufffdcu.png"),
        ("/tmp/paste.png", "/tmp/paste.png", ImageOcrStatus.SUCCESS, "Big Image OCR"),
        ("/photos/receipt.png", None, ImageOcrStatus.CANCELLED, "Big Image OCR - earlier.png"),
        ("/photos/receipt.png", None, ImageOcrStatus.ERROR, "Big Image OCR - earlier.png"),
    ],
)
def test_image_window_titled_after_shown_result(
    image_path: str, cleanup_path: str | None, status: ImageOcrStatus, title: str
) -> None:
    """The title names the image whose result is on screen; a pasted image's
    private file is never named, and a read that ends without a result keeps
    the earlier one's title with its text."""
    titles = ["Big Image OCR - earlier.png"]
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _text_buffer=Gtk.TextBuffer(),
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(), _snapshot_ocr_config=MagicMock(return_value=OCRConfig())
        ),
        _show_error=MagicMock(),
        set_title=titles.append,
        get_title=lambda: titles[-1],
    )
    _bind_image_lifecycle(window)
    window._stable_page_name = "results"
    window._stable_title = titles[0]
    window._sync_copy_button_state = MethodType(ImageOcrWindow._sync_copy_button_state, window)
    window._on_processing_complete = MethodType(ImageOcrWindow._on_processing_complete, window)

    with patch("bigocrpdf.ui.image_ocr_window.remove_file"):
        assert ImageOcrWindow._start_processing(window, image_path, cleanup_path=cleanup_path)
        callback = window._screen_capture_service.process_image_file.call_args.kwargs["callback"]
        callback(ImageOcrOutcome(status, text="read"))

    assert titles[-1] == title


def test_cancel_keeps_title_of_shown_result() -> None:
    titles = ["Big Image OCR - earlier.png"]
    window = SimpleNamespace(
        _require_ocr_available=MagicMock(return_value=True),
        _stack=MagicMock(),
        _copy_button=MagicMock(),
        _text_buffer=Gtk.TextBuffer(),
        _screen_capture_service=MagicMock(),
        _settings=SimpleNamespace(
            load_settings=MagicMock(), _snapshot_ocr_config=MagicMock(return_value=OCRConfig())
        ),
        set_title=titles.append,
    )
    _bind_image_lifecycle(window)
    window._stable_page_name = "results"
    window._stable_title = titles[0]
    window._sync_copy_button_state = MethodType(ImageOcrWindow._sync_copy_button_state, window)

    assert ImageOcrWindow._start_processing(window, "/photos/receipt.png")
    ImageOcrWindow._on_cancel_processing(window)

    assert titles[-1] == "Big Image OCR - earlier.png"


def test_quit_asks_about_an_apply_still_merging() -> None:
    """The merged PDF an Apply writes reaches the queue only once delivered,
    which a quit cancels: the edits are lost unless the quit asks."""
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

    editor = _writing_editor()
    editor._quit_when_written = False
    editor._document.mark_modified()
    editor._set_saving = MagicMock()
    open_windows: list[Any] = [editor]
    app = SimpleNamespace(get_windows=lambda: list(open_windows))

    with (
        patch("bigocrpdf.ui.pdf_editor.page_operations.write_changes_to_pdf"),
        patch("bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker", MagicMock()),
    ):
        editor._apply_merged(editor._document)

    assert isinstance(editor, PDFEditorWindow)
    assert BigOcrPdfApp._editors_losing_edits(app) == [editor]  # type: ignore[arg-type]


@pytest.mark.parametrize("written", [True, False])
def test_quit_waits_for_a_text_save(tmp_path: Any, written: bool) -> None:
    """A text file the person chose to save lands before the window that
    saves it closes; one that fails keeps that window open with its error."""
    from bigocrpdf.ui.file_save_controller import FileSaveController

    open_windows: list[Any] = []
    _Window(open_windows, "main")
    viewer = _Window(open_windows, "text viewer")
    pending = []
    toast = MagicMock()
    controller = FileSaveController(cast(Any, viewer), toast)
    controller._show_error_dialog = MagicMock()
    with patch(
        "bigocrpdf.ui.file_save_controller.run_in_worker",
        lambda work, done: pending.append(lambda: done(work())),
    ):
        target = tmp_path / "text.txt" if written else tmp_path / "missing" / "dir" / "text.txt"
        if not written:
            (tmp_path / "missing").write_text("a file where a folder must be")
        controller._write_text_to_file(str(target), "words", overwrite=False)

    app, _alert = _quit(open_windows)

    app.quit.assert_not_called()
    assert open_windows == [viewer]
    pending.pop()()
    if written:
        assert target.read_text(encoding="utf-8") == "words"
        assert open_windows == []
    else:
        controller._show_error_dialog.assert_called_once()
        assert open_windows == [viewer]
