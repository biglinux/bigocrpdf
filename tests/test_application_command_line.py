"""Per-invocation command-line handling in the primary application instance."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest

from bigocrpdf.application import BigOcrPdfApp
from bigocrpdf.config import APP_ID, EDITOR_APP_ID
from bigocrpdf.image_application import ImageOcrApp
from bigocrpdf.window import BigOcrPdfWindow


def _command_line(arguments: list[str], *, edit: bool) -> SimpleNamespace:
    options = SimpleNamespace(contains=lambda name: edit and name == "edit")
    return SimpleNamespace(
        get_options_dict=MagicMock(return_value=options),
        get_arguments=MagicMock(return_value=arguments),
        create_file_for_arg=MagicMock(side_effect=lambda arg: f"file:{arg}"),
    )


def _application() -> SimpleNamespace:
    return SimpleNamespace(
        _open_files=MagicMock(),
        _open_standalone_editor=MagicMock(),
        activate=MagicMock(),
    )


def test_edit_flag_reaches_an_already_running_instance() -> None:
    application = _application()
    command_line = _command_line(["bigocrpdf", "/tmp/photo.png"], edit=True)

    result = BigOcrPdfApp.on_command_line(application, application, command_line)

    assert result == 0
    application._open_files.assert_called_once_with(
        application, ["file:/tmp/photo.png"], edit_mode=True
    )


def test_edit_flag_does_not_leak_into_the_next_invocation() -> None:
    application = _application()

    BigOcrPdfApp.on_command_line(
        application, application, _command_line(["bigocrpdf", "/tmp/photo.png"], edit=True)
    )
    BigOcrPdfApp.on_command_line(
        application, application, _command_line(["bigocrpdf", "/tmp/scan.pdf"], edit=False)
    )

    assert application._open_files.call_args_list[-1].kwargs == {"edit_mode": False}


def test_edit_flag_without_files_opens_the_standalone_editor() -> None:
    application = _application()

    with patch("bigocrpdf.application.load_css"):
        BigOcrPdfApp.on_command_line(
            application, application, _command_line(["bigocrpdf"], edit=True)
        )

    application._open_standalone_editor.assert_called_once_with(application)
    application._open_files.assert_not_called()
    application.activate.assert_not_called()


def test_plain_invocation_activates_the_main_window() -> None:
    application = _application()

    BigOcrPdfApp.on_command_line(application, application, _command_line(["bigocrpdf"], edit=False))

    application.activate.assert_called_once_with()
    application._open_files.assert_not_called()


def test_open_signal_uses_normal_mode() -> None:
    application = _application()
    files = ["file:/tmp/photo.png"]

    BigOcrPdfApp.on_open(application, application, files, 1, "")

    application._open_files.assert_called_once_with(application, files, edit_mode=False)


def test_edit_mode_sends_images_to_the_editor() -> None:
    application = SimpleNamespace(
        _categorize_files=BigOcrPdfApp._categorize_files,
        _open_edit_mode=MagicMock(),
        _open_normal_mode=MagicMock(),
    )
    files = [SimpleNamespace(get_path=MagicMock(return_value="/tmp/photo.png"))]

    with patch("bigocrpdf.application.load_css"):
        BigOcrPdfApp._open_files(application, application, files, edit_mode=True)

    application._open_edit_mode.assert_called_once_with(application, [], ["/tmp/photo.png"])
    application._open_normal_mode.assert_not_called()


class _MainWindow:
    """Stands in for BigOcrPdfWindow, which the application finds by type."""

    queue_opened_files = BigOcrPdfWindow.queue_opened_files

    def __init__(self, page: str = "main_view") -> None:
        self.present = MagicMock()
        self.file_manager = MagicMock()
        self.settings = MagicMock()
        self.ui = SimpleNamespace(main_stack=SimpleNamespace(get_visible_child_name=lambda: page))
        self._return_to_main_view = MagicMock(
            side_effect=lambda: self.file_manager.add_files.assert_not_called()
        )


def _application_with_windows(*windows: object) -> SimpleNamespace:
    application = SimpleNamespace(
        ocr_dependency=SimpleNamespace(is_available=True),
        get_windows=MagicMock(return_value=list(windows)),
        get_active_window=MagicMock(return_value=windows[-1] if windows else None),
    )
    application._find_main_window = lambda: BigOcrPdfApp._find_main_window(application)
    return application


def test_open_queues_images_through_their_pdf_conversion() -> None:
    main_window = _MainWindow()
    application = _application_with_windows(main_window)

    with (
        patch("bigocrpdf.application.BigOcrPdfWindow", _MainWindow),
        patch(
            "bigocrpdf.application.GLib.timeout_add",
            side_effect=lambda _delay, callback: callback(),
        ),
    ):
        BigOcrPdfApp._open_normal_mode(
            application, application, ["/tmp/scan.pdf"], ["/tmp/photo1.png", "/tmp/photo2.jpg"]
        )

    main_window.file_manager.add_files.assert_called_once_with(
        ["/tmp/scan.pdf", "/tmp/photo1.png", "/tmp/photo2.jpg"]
    )
    main_window.settings.add_files.assert_not_called()


def test_several_opened_images_are_all_queued() -> None:
    main_window = _MainWindow()
    application = _application_with_windows(main_window)
    image_window = MagicMock()

    with (
        patch("bigocrpdf.application.BigOcrPdfWindow", _MainWindow),
        patch("bigocrpdf.application.ImageOcrWindow", image_window),
        patch(
            "bigocrpdf.application.GLib.timeout_add",
            side_effect=lambda _delay, callback: callback(),
        ),
    ):
        BigOcrPdfApp._open_normal_mode(
            application, application, [], ["/tmp/photo1.png", "/tmp/photo2.jpg"]
        )

    image_window.assert_not_called()
    main_window.file_manager.add_files.assert_called_once_with(
        ["/tmp/photo1.png", "/tmp/photo2.jpg"]
    )


@pytest.mark.parametrize(("page", "returns"), (("conclusion", True), ("terminal", False)))
def test_opened_files_leave_results_page(page: str, returns: bool) -> None:
    main_window = _MainWindow(page)

    main_window.queue_opened_files(["/tmp/scan.pdf"])

    assert main_window._return_to_main_view.called is returns
    main_window.file_manager.add_files.assert_called_once_with(["/tmp/scan.pdf"])


def test_one_opened_image_opens_its_image_ocr_window() -> None:
    application = _application_with_windows()
    image_window = MagicMock()

    with patch("bigocrpdf.application.ImageOcrWindow", image_window):
        BigOcrPdfApp._open_normal_mode(application, application, [], ["/tmp/photo1.png"])

    image_window.assert_called_once_with(
        application, image_path="/tmp/photo1.png", ocr_dependency=application.ocr_dependency
    )
    image_window.return_value.present.assert_called_once_with()


def test_activation_reuses_main_window_behind_another_window() -> None:
    main_window = _MainWindow()
    application = _application_with_windows(main_window, object())

    with (
        patch("bigocrpdf.application.BigOcrPdfWindow", _MainWindow),
        patch("bigocrpdf.application.init_config"),
        patch("bigocrpdf.application.load_css"),
        patch("bigocrpdf.application.GLib.timeout_add") as timeout_add,
    ):
        BigOcrPdfApp.on_activate(application, application)
        BigOcrPdfApp._open_normal_mode(application, application, ["/tmp/scan.pdf"], [])

    # Both entries raise the existing window; only the queue add is scheduled,
    # no second welcome or session check.
    assert main_window.present.call_count == 2
    timeout_add.assert_called_once()


class _ImageWindow:
    """Stands in for ImageOcrWindow; every one made is kept in ``made``."""

    made: ClassVar[list[_ImageWindow]] = []

    def __init__(self, _application=None, image_path=None, *, ocr_dependency=None, waiting=False):
        self.image_path = image_path
        self.waiting = waiting
        self.present = MagicMock()
        self.show_ocr_unavailable_dialog = MagicMock()
        self.made.append(self)

    def is_waiting_for_image(self) -> bool:
        return self.waiting

    def open_image(self, path: str) -> None:
        self.image_path = path
        self.waiting = False


def _open_images(paths: list[str], *windows: _ImageWindow, engine: bool = True) -> None:
    application = SimpleNamespace(
        ocr_dependency=SimpleNamespace(is_available=engine),
        get_windows=MagicMock(return_value=list(windows)),
        on_activate=MagicMock(),
    )
    files = [SimpleNamespace(get_path=lambda p=path: p, get_uri=MagicMock()) for path in paths]
    with (
        patch("bigocrpdf.image_application.load_css"),
        patch("bigocrpdf.image_application.ImageOcrWindow", _ImageWindow),
    ):
        ImageOcrApp.on_open(application, application, files, len(files), "")
    application.on_activate.assert_not_called()


def test_image_app_opens_each_image() -> None:
    _ImageWindow.made = []

    _open_images(["/tmp/photo2.jpg", "/tmp/photo1.png"])

    assert [window.image_path for window in _ImageWindow.made] == [
        "/tmp/photo2.jpg",
        "/tmp/photo1.png",
    ]
    assert all(window.present.called for window in _ImageWindow.made)


def test_image_app_fills_waiting_window_first() -> None:
    _ImageWindow.made = []
    busy = _ImageWindow(image_path="/tmp/old.png")
    waiting = _ImageWindow(waiting=True)

    _open_images(["/tmp/a.png", "/tmp/b.png"], busy, waiting)

    assert [window.image_path for window in _ImageWindow.made] == [
        "/tmp/old.png",
        "/tmp/a.png",
        "/tmp/b.png",
    ]


@pytest.mark.parametrize(
    ("arguments", "application_id"),
    ((["--edit"], EDITOR_APP_ID), (["-e"], EDITOR_APP_ID), ([], APP_ID)),
)
def test_edit_runs_as_editor_app(arguments: list[str], application_id: str) -> None:
    application = BigOcrPdfApp(ocr_dependency=SimpleNamespace(is_available=True))
    parsed: list[str] = []

    def stop_after_parsing(app: BigOcrPdfApp, _options: object) -> int:
        parsed.append(app.get_application_id())
        return 0

    # Runs after the application's own handler, so registration never happens.
    application.connect_after("handle-local-options", stop_after_parsing)

    assert application.run(["bigocrpdf", *arguments]) == 0
    assert parsed == [application_id]


def test_image_app_without_engine_opens_one_window() -> None:
    """No image can be read: one window explains why, not one alert per image."""
    _ImageWindow.made = []

    with patch("bigocrpdf.image_application.GLib.idle_add"):
        _open_images(["/tmp/a.png", "/tmp/b.png", "/tmp/c.png"], engine=False)

    assert [window.image_path for window in _ImageWindow.made] == ["/tmp/a.png"]
