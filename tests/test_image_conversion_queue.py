"""Images turned into PDFs for the queue: one ordered worker, and results that
land only on a live window showing the queue."""

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from bigocrpdf.ui.dialogs_manager import DialogsManager


def _manager(settings: MagicMock, *, on_queue_page: bool = True) -> DialogsManager:
    return DialogsManager(
        MagicMock(),
        settings,
        MagicMock(),
        is_queue_page=lambda: on_queue_page,
        show_converting=MagicMock(),
    )


def _settings() -> MagicMock:
    settings = MagicMock()
    settings.selected_files = []
    settings.original_file_paths = {}
    settings._add_generated_file.return_value = True
    return settings


def test_image_still_converting_counts_as_queued(tmp_path: Path, finish_image_conversions) -> None:
    image = tmp_path / "scan.png"
    image.write_bytes(b"png")
    settings = _settings()
    manager = _manager(settings)
    release = threading.Event()

    def convert(_images: list[str], **_options) -> str:
        release.wait(5)
        return str(tmp_path / "scan.pdf")

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", side_effect=convert):
        assert manager.queue_files([str(image)], "dropped", MagicMock())
        assert not manager.queue_files([str(image)], "dropped", MagicMock())
        release.set()
        finish_image_conversions()

    settings._add_generated_file.assert_called_once_with(
        str(tmp_path / "scan.pdf"), str(image), [str(image)]
    )
    manager._show_toast.assert_called_once_with("Already in the queue: scan.png")


def test_conversions_land_in_the_order_asked(tmp_path: Path, finish_image_conversions) -> None:
    settings = _settings()
    manager = _manager(settings)

    def convert(images: list[str], **_options) -> str:
        # The first conversion is the slow one.
        if images == ["first.png"]:
            time.sleep(0.2)
        return str(tmp_path / f"{images[0]}.pdf")

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", side_effect=convert):
        manager.queue_images_as_pdfs([["first.png"]])
        manager.queue_images_as_pdfs([["second.png"]])
        finish_image_conversions()

    originals = [entry.args[1] for entry in settings._add_generated_file.call_args_list]
    assert originals == ["first.png", "second.png"]


def test_window_closed_meanwhile_gets_no_pdf(tmp_path: Path, finish_image_conversions) -> None:
    converted = tmp_path / "scan.pdf"
    settings = _settings()
    manager = _manager(settings)
    done = MagicMock()
    release = threading.Event()

    def convert(_images: list[str], **_options) -> str:
        release.wait(5)
        converted.write_bytes(b"%PDF-1.4")
        return str(converted)

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", side_effect=convert):
        manager.queue_images_as_pdfs([["scan.png"]], done)
        manager.close()
        release.set()
        finish_image_conversions()

    settings._add_generated_file.assert_not_called()
    done.assert_not_called()
    assert not converted.exists()


def test_queue_not_shown_gets_no_pdf(tmp_path: Path, finish_image_conversions) -> None:
    converted = tmp_path / "scan.pdf"
    converted.write_bytes(b"%PDF-1.4")
    settings = _settings()
    manager = _manager(settings, on_queue_page=False)

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", return_value=str(converted)):
        manager.queue_images_as_pdfs([["scan.png"]])
        finish_image_conversions()

    settings._add_generated_file.assert_not_called()
    assert not converted.exists()
    assert manager._show_converting.call_args_list == [call(True), call(False)]
    manager._show_toast.assert_called_once_with("Go back to the queue to add scan.png")


def test_files_off_queue_refused(tmp_path: Path) -> None:
    """Files opened while the window shows another page, as during OCR,
    are refused at once with a toast, never converted and then dropped."""
    image, document = tmp_path / "scan.png", tmp_path / "late.pdf"
    image.write_bytes(b"png")
    document.write_bytes(b"%PDF-1.4")
    settings = _settings()
    manager = _manager(settings, on_queue_page=False)

    with patch("bigocrpdf.utils.image_pages.images_to_pdf") as convert:
        assert not manager.queue_files([str(document), str(image)], "selected", MagicMock())

    convert.assert_not_called()
    settings.add_files.assert_not_called()
    manager._show_toast.assert_called_once_with("Go back to the queue to add late.pdf, scan.png")
    assert not manager.is_converting


def test_closing_the_window_stops_the_conversion(finish_image_conversions) -> None:
    manager = _manager(_settings())
    started = threading.Event()

    def convert(_images: list[str], cancel_event: threading.Event) -> str:
        started.set()
        if cancel_event.wait(5):
            raise InterruptedError
        return "never.pdf"

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", side_effect=convert):
        manager.queue_images_as_pdfs([["first.png"], ["second.png"]])
        assert started.wait(5)
        began = time.monotonic()
        manager.close()
        finish_image_conversions()

    assert time.monotonic() - began < 2


def test_any_conversion_failure_is_reported(tmp_path: Path, finish_image_conversions) -> None:
    pasted = tmp_path / "pasted.png"
    pasted.write_bytes(b"png")
    manager = _manager(_settings())
    done = MagicMock()

    with patch("bigocrpdf.utils.image_pages.images_to_pdf", side_effect=MemoryError):
        manager.queue_images_as_pdfs([[str(pasted)]], done, remove_sources=True)
        finish_image_conversions()

    manager._show_toast.assert_called_once_with("Error adding files")
    done.assert_called_once_with(0)
    assert not pasted.exists()
    assert not manager.is_converting


def test_many_queued_files_are_named_reason_first(tmp_path: Path) -> None:
    from bigocrpdf.ui.dialogs_manager import _already_queued_message

    paths = [str(tmp_path / f"receipt_{index}.png") for index in range(5)]

    assert _already_queued_message(paths) == (
        "Already in the queue: receipt_0.png, receipt_1.png, receipt_2.png and 2 more"
    )


def test_unsupported_file_alone_is_nothing_new(tmp_path: Path) -> None:
    """Guards: refusal: an unsupported file never reaches the queue owner."""
    notes = tmp_path / "notes.txt"
    notes.write_text("text", encoding="utf-8")
    settings = _settings()
    manager = _manager(settings)
    nothing_new = MagicMock()

    assert not manager.queue_files([str(notes)], "dropped", MagicMock(), nothing_new)

    nothing_new.assert_called_once_with()
    settings.add_files.assert_not_called()
