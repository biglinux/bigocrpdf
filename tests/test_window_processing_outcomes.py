"""Headless contracts for OCR batch completion states."""

import os
import shutil
import zipfile
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from reportlab.pdfgen import canvas

from bigocrpdf.processing_controller import (
    ProcessingController,
    _BatchCompletionAction,
    _BatchCompletionState,
    _build_batch_completion,
)
from bigocrpdf.services.ocr.config import OutputNote
from bigocrpdf.services.processor import OcrProcessor, _RunOutput
from tests.positional_oracle import requires_pdftotext


@pytest.mark.parametrize(
    ("total", "successful", "state", "action", "message"),
    (
        (
            1,
            1,
            _BatchCompletionState.SUCCESS,
            _BatchCompletionAction.SHOW_RESULTS,
            "OCR processing completed successfully for 1 file",
        ),
        (
            3,
            3,
            _BatchCompletionState.SUCCESS,
            _BatchCompletionAction.SHOW_RESULTS,
            "OCR processing completed successfully for 3 files",
        ),
        (
            3,
            1,
            _BatchCompletionState.PARTIAL,
            _BatchCompletionAction.REVIEW_PARTIAL,
            "Saved 1; 2 failed",
        ),
        (
            3,
            0,
            _BatchCompletionState.FAILURE,
            _BatchCompletionAction.RETURN_TO_QUEUE,
            "3 files could not be processed.",
        ),
    ),
)
def test_batch_completion_matrix(total, successful, state, action, message):
    with (
        patch("bigocrpdf.processing_controller._", side_effect=lambda text: text),
        patch(
            "bigocrpdf.processing_controller.ngettext",
            side_effect=lambda singular, plural, count: singular if count == 1 else plural,
        ),
    ):
        outcome = _build_batch_completion(total, successful)

    assert outcome.state is state
    assert outcome.action is action
    assert outcome.message == message
    assert outcome.successful_files == successful
    assert outcome.failed_files == total - successful


@pytest.mark.parametrize(("total", "successful"), ((0, 0), (2, -1), (2, 3)))
def test_batch_completion_rejects_unverifiable_counts(total, successful):
    with pytest.raises(ValueError):
        _build_batch_completion(total, successful)


def test_processor_cleanup_preserves_worker_ownership():
    processor = MagicMock()
    controller = SimpleNamespace(
        settings=MagicMock(),
        ocr_processor=processor,
    )

    with patch("bigocrpdf.processing_controller.OcrProcessor") as processor_type:
        ProcessingController._cleanup_ocr_processor(controller)

    processor.force_cleanup.assert_called_once_with()
    processor_type.assert_not_called()
    assert controller.ocr_processor is processor


def test_controller_cleanup_stops_without_replacing_processor():
    processor = MagicMock()
    controller = SimpleNamespace(
        _closed=False,
        ocr_processor=processor,
        _clear_conclusion_timer=MagicMock(),
        _cleanup_ocr_processor=MagicMock(side_effect=processor.force_cleanup),
    )

    with patch("bigocrpdf.processing_controller.OcrProcessor") as processor_type:
        ProcessingController.cleanup(controller)

    assert controller._closed is True
    controller._clear_conclusion_timer.assert_called_once_with()
    processor.force_cleanup.assert_called_once_with()
    processor_type.assert_not_called()


def test_cancelled_state_is_reset_again_after_worker_becomes_idle():
    idle_callbacks = []
    processor = MagicMock()
    processor.run_when_idle.side_effect = idle_callbacks.append
    settings = MagicMock()
    ui = SimpleNamespace(
        terminal_page_manager=SimpleNamespace(stop_progress_monitor=MagicMock()),
        custom_header_bar=SimpleNamespace(start_button=MagicMock()),
        update_file_info=MagicMock(),
    )
    controller = SimpleNamespace(
        conclusion_timer_id=None,
        ocr_processor=processor,
        settings=settings,
        nav_manager=SimpleNamespace(navigate_to_settings=MagicMock()),
        ocr_dependency=SimpleNamespace(is_available=True),
        ui=ui,
        _closed=False,
        _clear_conclusion_timer=MagicMock(),
        _cleanup_ocr_processor=MagicMock(side_effect=processor.force_cleanup),
        _schedule_processing_state_reset=MagicMock(),
        _finalize_processing_state_reset=MagicMock(return_value=False),
    )

    ProcessingController.reset_to_settings(controller)
    idle_callbacks[0]()

    settings.reset_processing_state.assert_called_once_with(full=False)
    controller._clear_conclusion_timer.assert_called_once_with()
    controller._schedule_processing_state_reset.assert_called_once_with()


def test_failed_file_callback_keeps_input_in_queue_and_results_clean():
    window = SimpleNamespace(
        _closed=False,
        ocr_processor=SimpleNamespace(remove_processed_file=MagicMock()),
        settings=SimpleNamespace(processed_files=[]),
        ui=SimpleNamespace(),
    )

    with patch(
        "bigocrpdf.processing_controller.GLib.idle_add", side_effect=lambda callback: callback()
    ):
        ProcessingController._on_file_processed(
            window,
            "failed.pdf",
            [],
            "error: OCR dependency unavailable",
            [],
        )

    assert window.settings.processed_files == []
    window.ocr_processor.remove_processed_file.assert_not_called()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to any folder")
def test_run_refused_for_unwritable_destination(tmp_path: Path):
    destination = tmp_path / "read-only"
    destination.mkdir()
    destination.chmod(0o500)
    controller = SimpleNamespace(ui=SimpleNamespace(show_toast=MagicMock()))
    try:
        accepted = ProcessingController._validate_output_destinations(
            controller, {str(destination): 1}
        )
    finally:
        destination.chmod(0o700)

    assert accepted is False
    controller.ui.show_toast.assert_called_once()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to any folder")
def test_run_refused_for_unwritable_input_folder(tmp_path: Path):
    writable, read_only = tmp_path / "writable", tmp_path / "read-only"
    for folder in (writable, read_only):
        folder.mkdir()
        (folder / "scan.pdf").write_bytes(b"%PDF-1.7\n")
    read_only.chmod(0o500)
    controller = SimpleNamespace(
        ui=SimpleNamespace(show_toast=MagicMock()),
        settings=SimpleNamespace(
            selected_files=[str(writable / "scan.pdf"), str(read_only / "scan.pdf")],
            original_file_paths={},
            destination_folder="",
        ),
        get_save_in_same_folder=lambda: True,
    )
    controller._validate_output_destinations = MethodType(
        ProcessingController._validate_output_destinations, controller
    )
    try:
        accepted = ProcessingController._validate_ocr_settings(controller)
    finally:
        read_only.chmod(0o700)

    assert accepted is False
    (toast,) = controller.ui.show_toast.call_args.args
    assert str(read_only) in toast


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to any folder")
def test_generated_input_checked_at_original(tmp_path: Path):
    generated_folder, read_only = tmp_path / "generated", tmp_path / "read-only"
    for folder in (generated_folder, read_only):
        folder.mkdir()
    generated = generated_folder / "photo.pdf"
    generated.write_bytes(b"%PDF-1.7\n")
    (read_only / "photo.jpg").write_bytes(b"\xff\xd8\xff")
    read_only.chmod(0o500)
    controller = SimpleNamespace(
        ui=SimpleNamespace(show_toast=MagicMock()),
        settings=SimpleNamespace(
            selected_files=[str(generated)],
            original_file_paths={str(generated): str(read_only / "photo.jpg")},
            destination_folder="",
        ),
        get_save_in_same_folder=lambda: True,
    )
    controller._validate_output_destinations = MethodType(
        ProcessingController._validate_output_destinations, controller
    )
    try:
        accepted = ProcessingController._validate_ocr_settings(controller)
    finally:
        read_only.chmod(0o700)

    assert accepted is False
    (toast,) = controller.ui.show_toast.call_args.args
    assert str(read_only) in toast


def test_run_refused_without_room_for_its_output(tmp_path: Path):
    controller = SimpleNamespace(ui=SimpleNamespace(show_toast=MagicMock()))
    free = shutil.disk_usage(tmp_path).free

    accepted = ProcessingController._validate_output_destinations(
        controller, {str(tmp_path): free * 2}
    )

    assert accepted is False
    controller.ui.show_toast.assert_called_once()


def test_input_folders_share_their_filesystem_room(tmp_path: Path):
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
        (folder / "scan.pdf").write_bytes(b"%PDF-1.7\n")
    controller = SimpleNamespace(
        ui=SimpleNamespace(show_toast=MagicMock()),
        settings=SimpleNamespace(
            selected_files=[str(first / "scan.pdf"), str(second / "scan.pdf")],
            original_file_paths={},
            destination_folder="",
        ),
        get_save_in_same_folder=lambda: True,
    )
    controller._validate_output_destinations = MethodType(
        ProcessingController._validate_output_destinations, controller
    )
    # Each folder's output fits the free space alone; both together do not.
    share = shutil.disk_usage(tmp_path).free * 3 // 5

    with patch("bigocrpdf.processing_controller._estimate_output_bytes", return_value=share):
        accepted = ProcessingController._validate_ocr_settings(controller)

    assert accepted is False
    (toast,) = controller.ui.show_toast.call_args.args
    assert "disk space" in toast


def test_success_releases_generated_input_after_all_consumers_finish():
    events = []
    comparison = SimpleNamespace(
        input_size_mb=1.0,
        output_size_mb=0.5,
        size_change_percent=-50.0,
    )
    processor = SimpleNamespace(
        remove_processed_file=lambda _path: events.append("remove"),
        get_completed_input_count=MagicMock(return_value=1),
        get_total_count=MagicMock(return_value=1),
    )
    settings = SimpleNamespace(
        processed_files=[],
        extracted_text={},
        save_txt=False,
        save_odf=False,
        comparison_results=[],
        display_name=lambda _path: events.append("display-name") or "source.pdf",
    )
    ui = SimpleNamespace(
        terminal_page_manager=SimpleNamespace(
            update_processing_status=lambda _path: events.append("terminal")
        )
    )
    window = SimpleNamespace(
        _closed=False,
        _copy_notes={},
        ocr_processor=processor,
        settings=settings,
        ui=ui,
    )
    window._save_copies = MethodType(ProcessingController._save_copies, window)

    with (
        patch(
            "bigocrpdf.processing_controller.GLib.idle_add",
            side_effect=lambda callback: callback(),
        ),
        patch(
            "bigocrpdf.processing_controller.compare_pdfs",
            side_effect=lambda **_kwargs: events.append("compare") or comparison,
        ),
    ):
        ProcessingController._on_file_processed(
            window,
            "generated-input.pdf",
            ["published-output.pdf"],
            "text",
            [],
        )

    assert events == ["compare", "display-name", "terminal", "remove"]


def test_republished_output_drops_its_old_copy_note():
    # Two inputs of one name replace the same output; the last one's copies were saved.
    processor = SimpleNamespace(
        remove_processed_file=MagicMock(),
        get_completed_input_count=MagicMock(return_value=2),
        get_total_count=MagicMock(return_value=2),
    )
    settings = SimpleNamespace(
        processed_files=[],
        extracted_text={},
        save_txt=False,
        save_odf=False,
        comparison_results=[],
        display_name=lambda _path: "source.pdf",
    )
    window = SimpleNamespace(
        _closed=False,
        _copy_notes={"out.pdf": [OutputNote("The text copy was not saved", missing=True)]},
        ocr_processor=processor,
        settings=settings,
        ui=SimpleNamespace(
            terminal_page_manager=SimpleNamespace(update_processing_status=MagicMock())
        ),
    )
    window._save_copies = MethodType(ProcessingController._save_copies, window)
    comparison = SimpleNamespace(input_size_mb=1.0, output_size_mb=1.0, size_change_percent=0.0)

    with (
        patch(
            "bigocrpdf.processing_controller.GLib.idle_add",
            side_effect=lambda callback: callback(),
        ),
        patch("bigocrpdf.processing_controller.compare_pdfs", return_value=comparison),
    ):
        ProcessingController._on_file_processed(window, "second.pdf", ["out.pdf"], "text", [])

    assert window._copy_notes == {}


def _completion_window(
    total: int,
    successful: int,
    output_notes: dict[str, list[OutputNote]] | None = None,
    copy_notes: dict[str, list[OutputNote]] | None = None,
):
    output_files = [f"output-{index}.pdf" for index in range(successful)]
    terminal_page_manager = SimpleNamespace(
        show_completion_ui=MagicMock(),
        update_terminal_progress=MagicMock(),
        stop_progress_monitor=MagicMock(),
    )
    conclusion_page_manager = SimpleNamespace(update_conclusion_page=MagicMock())
    ui = SimpleNamespace(
        main_stack=SimpleNamespace(get_visible_child_name=MagicMock(return_value="terminal")),
        terminal_page_manager=terminal_page_manager,
        conclusion_page_manager=conclusion_page_manager,
        show_toast=MagicMock(),
    )
    settings = SimpleNamespace(processed_files=output_files)
    window = SimpleNamespace(
        _closed=False,
        _copy_notes=dict(copy_notes or {}),
        ocr_processor=SimpleNamespace(
            get_total_count=MagicMock(return_value=total),
            get_successful_input_count=MagicMock(return_value=successful),
            get_failures=MagicMock(return_value=[("scan.pdf", "damaged")]),
            get_output_notes=MagicMock(return_value=dict(output_notes or {})),
        ),
        nav_manager=SimpleNamespace(navigate_to_conclusion=MagicMock()),
        reset_to_settings=MagicMock(),
        ui=ui,
        settings=settings,
        conclusion_timer_id=None,
        _announce_status=MagicMock(),
        _schedule_conclusion_page=MagicMock(),
        _present_batch_completion=MagicMock(),
    )
    window._result_notes = MethodType(ProcessingController._result_notes, window)
    return window


def test_scheduled_conclusion_replaces_previous_one_shot_timer():
    controller = SimpleNamespace(
        conclusion_timer_id=7,
        _clear_conclusion_timer=MagicMock(),
        _show_scheduled_conclusion_page=MagicMock(),
    )

    with patch("bigocrpdf.processing_controller.GLib.timeout_add", return_value=11) as timeout:
        ProcessingController._schedule_conclusion_page(controller)

    controller._clear_conclusion_timer.assert_called_once_with()
    timeout.assert_called_once_with(2000, controller._show_scheduled_conclusion_page)
    assert controller.conclusion_timer_id == 11


def test_scheduled_conclusion_clears_timer_and_only_opens_from_terminal():
    controller = SimpleNamespace(
        _closed=False,
        conclusion_timer_id=11,
        ui=SimpleNamespace(
            main_stack=SimpleNamespace(get_visible_child_name=MagicMock(return_value="terminal"))
        ),
        nav_manager=SimpleNamespace(navigate_to_conclusion=MagicMock()),
    )

    assert ProcessingController._show_scheduled_conclusion_page(controller) is False

    assert controller.conclusion_timer_id is None
    controller.nav_manager.navigate_to_conclusion.assert_called_once_with()

    controller.conclusion_timer_id = 12
    controller.ui.main_stack.get_visible_child_name.return_value = "main_view"
    assert ProcessingController._show_scheduled_conclusion_page(controller) is False
    controller.nav_manager.navigate_to_conclusion.assert_called_once_with()


def test_closed_controller_drops_deferred_ui_reset():
    controller = SimpleNamespace(
        _closed=True,
        _finalize_processing_state_reset=MagicMock(),
    )

    with patch("bigocrpdf.processing_controller.GLib.idle_add") as idle_add:
        ProcessingController._schedule_processing_state_reset(controller)

    idle_add.assert_not_called()


@pytest.mark.parametrize(
    ("successful", "expected_state"),
    (
        (3, _BatchCompletionState.SUCCESS),
        (1, _BatchCompletionState.PARTIAL),
        (0, _BatchCompletionState.FAILURE),
    ),
)
def test_processing_completion_routes_each_truthful_state(successful, expected_state):
    window = _completion_window(total=3, successful=successful)

    with (
        patch("bigocrpdf.processing_controller._", side_effect=lambda text: text),
        patch(
            "bigocrpdf.processing_controller.ngettext",
            side_effect=lambda singular, plural, count: singular if count == 1 else plural,
        ),
        patch(
            "bigocrpdf.processing_controller.GLib.idle_add",
            side_effect=lambda callback: callback(),
        ),
    ):
        ProcessingController._on_processing_complete(window)

    window.ui.show_toast.assert_not_called()
    if successful == 3:
        window._schedule_conclusion_page.assert_called_once_with()
        window._present_batch_completion.assert_not_called()
    else:
        outcome, failures, incomplete = window._present_batch_completion.call_args.args
        assert outcome.state is expected_state
        assert failures == [("scan.pdf", "damaged")]
        assert incomplete == []
        # The page behind the dialog is where its outcome leads.
        assert window.nav_manager.navigate_to_conclusion.called is bool(successful)
        assert window.reset_to_settings.called is not bool(successful)

    terminal_page = window.ui.terminal_page_manager
    terminal_page.show_completion_ui.assert_not_called()
    terminal_page.update_terminal_progress.assert_called_once_with(1.0, "100%")
    terminal_page.stop_progress_monitor.assert_called_once_with()

    if successful:
        window.ui.conclusion_page_manager.update_conclusion_page.assert_called_once_with()
    else:
        window.ui.conclusion_page_manager.update_conclusion_page.assert_not_called()


def test_incomplete_files_get_own_heading():
    unread = OutputNote("Page 2 could not be read: corrupt", missing=True)
    reencoded = OutputNote("2 pages re-encoded with JBIG2", missing=False)
    no_txt = OutputNote("The text copy (.txt) was not saved: disk full", missing=True)
    no_odf = OutputNote("The ODF copy (.odt) was not saved: no space", missing=True)
    window = _completion_window(
        total=2,
        successful=2,
        output_notes={"/out/scan.pdf": [unread, reencoded], "/out/form.pdf": [reencoded]},
        copy_notes={"/out/scan.pdf": [no_txt], "/out/form.pdf": [no_odf]},
    )

    with (
        patch("bigocrpdf.processing_controller._", side_effect=lambda text: text),
        patch(
            "bigocrpdf.processing_controller.ngettext",
            side_effect=lambda singular, plural, count: singular if count == 1 else plural,
        ),
        patch(
            "bigocrpdf.processing_controller.GLib.idle_add",
            side_effect=lambda callback: callback(),
        ),
    ):
        ProcessingController._on_processing_complete(window)

    window.ui.show_toast.assert_not_called()
    window.nav_manager.navigate_to_conclusion.assert_called_once_with()
    (outcome,) = window._present_batch_completion.call_args.args
    kwargs = window._present_batch_completion.call_args.kwargs
    assert outcome.state is _BatchCompletionState.SUCCESS
    assert outcome.title == "Some files are incomplete"
    scan_note = "Page 2 could not be read: corrupt\nThe text copy (.txt) was not saved: disk full"
    form_note = "The ODF copy (.odt) was not saved: no space"
    assert kwargs == {
        "failures": [],
        "incomplete": [("scan.pdf", scan_note), ("form.pdf", form_note)],
    }
    assert window.settings.result_notes == {
        "/out/scan.pdf": [unread, reencoded, no_txt],
        "/out/form.pdf": [reencoded, no_odf],
    }


def test_informational_notes_go_straight_to_results():
    """A note on how a file was written is no reason to call it incomplete."""
    reencoded = OutputNote("2 pages re-encoded with JBIG2", missing=False)
    window = _completion_window(total=1, successful=1, output_notes={"/out/scan.pdf": [reencoded]})

    with patch(
        "bigocrpdf.processing_controller.GLib.idle_add",
        side_effect=lambda callback: callback(),
    ):
        ProcessingController._on_processing_complete(window)

    window._schedule_conclusion_page.assert_called_once_with()
    window._present_batch_completion.assert_not_called()
    assert window.settings.result_notes == {"/out/scan.pdf": [reencoded]}


@pytest.mark.parametrize("successful", (1, 0))
def test_non_success_dialog_names_each_failed_file_and_cause(successful):
    dialog = MagicMock()
    parent = MagicMock()
    controller = SimpleNamespace(parent=parent, reset_to_settings=MagicMock())
    failures = [("scan.pdf", "unable to find trailer dictionary"), ("b.pdf", "No page")]
    with (
        patch("bigocrpdf.processing_controller._", side_effect=lambda text: text),
        patch("bigocrpdf.processing_controller.Adw.AlertDialog", return_value=dialog) as alert,
    ):
        outcome = _build_batch_completion(3, successful)
        ProcessingController._present_batch_completion(controller, outcome, failures, [])

    alert.assert_called_once_with(heading=outcome.title, body=outcome.message)
    # A partial run opens over its results; returning to the queue keeps the
    # failed files there to retry.
    expected = [call("close", "Close")]
    if successful:
        expected.insert(0, call("queue", "Back to Queue"))
        dialog.connect.call_args.args[1]()
        controller.reset_to_settings.assert_called_once_with()
    assert dialog.add_response.call_args_list == expected
    dialog.set_default_response.assert_called_once_with("close")
    dialog.set_close_response.assert_called_once_with("close")
    details = dialog.set_extra_child.call_args.args[0]
    label = details.get_first_child().get_child().get_child()
    assert label.get_label() == "scan.pdf: unable to find trailer dictionary\nb.pdf: No page"
    assert label.get_selectable()
    dialog.present.assert_called_once_with(parent)


def test_result_postprocessing_finishes_before_gtk_publication():
    idle_callbacks = []
    events = []
    comparison = SimpleNamespace(
        input_size_mb=1.0,
        output_size_mb=0.5,
        size_change_percent=-50.0,
    )
    settings = SimpleNamespace(
        processed_files=["published-output.pdf"],
        extracted_text={},
        save_txt=True,
        txt_folder="/txt",
        separate_txt_folder=True,
        save_odf=True,
        odf_include_images=True,
        comparison_results=[],
        display_name=lambda _path: "source.pdf",
    )
    processor = SimpleNamespace(
        claim_text_copy_path=MagicMock(),
        overwrites_existing=False,
        remove_processed_file=MagicMock(),
        get_completed_input_count=MagicMock(return_value=1),
        get_total_count=MagicMock(return_value=1),
    )
    terminal = SimpleNamespace(update_processing_status=MagicMock())
    controller = SimpleNamespace(
        _closed=False,
        _copy_notes={},
        ocr_processor=processor,
        settings=settings,
        ui=SimpleNamespace(terminal_page_manager=terminal),
    )
    controller._save_copies = MethodType(ProcessingController._save_copies, controller)

    with (
        patch(
            "bigocrpdf.processing_controller.save_text_file",
            side_effect=lambda *_args, **_kwargs: events.append("txt"),
        ),
        patch(
            "bigocrpdf.processing_controller.save_odf_file",
            side_effect=lambda *_args, **_kwargs: events.append("odf"),
        ),
        patch(
            "bigocrpdf.processing_controller.compare_pdfs",
            side_effect=lambda **_kwargs: events.append("compare") or comparison,
        ),
        patch(
            "bigocrpdf.processing_controller.GLib.idle_add",
            side_effect=idle_callbacks.append,
        ),
    ):
        ProcessingController._on_file_processed(
            controller,
            "generated-input.pdf",
            ["published-output.pdf"],
            "text",
            ["box"],
        )

    assert events == ["txt", "odf", "compare"]
    assert settings.processed_files == ["published-output.pdf"]
    assert settings.extracted_text == {}
    assert settings.comparison_results == []
    terminal.update_processing_status.assert_not_called()
    processor.remove_processed_file.assert_not_called()

    assert idle_callbacks[0]() is False

    assert settings.extracted_text == {"published-output.pdf": "text"}
    assert settings.comparison_results == [comparison]
    terminal.update_processing_status.assert_called_once_with("generated-input.pdf")
    processor.remove_processed_file.assert_called_once_with("generated-input.pdf")


def test_closed_controller_skips_result_postprocessing():
    controller = SimpleNamespace(_closed=True)

    with (
        patch("bigocrpdf.processing_controller.save_text_file") as save_text,
        patch("bigocrpdf.processing_controller.save_odf_file") as save_odf,
        patch("bigocrpdf.processing_controller.compare_pdfs") as compare,
        patch("bigocrpdf.processing_controller.GLib.idle_add") as idle_add,
    ):
        ProcessingController._on_file_processed(
            controller,
            "input.pdf",
            ["output.pdf"],
            "text",
            [],
        )

    save_text.assert_not_called()
    save_odf.assert_not_called()
    compare.assert_not_called()
    idle_add.assert_not_called()


def test_partial_lists_incomplete_files_apart():
    dialog = MagicMock()
    controller = SimpleNamespace(parent=MagicMock(), reset_to_settings=MagicMock())
    with (
        patch("bigocrpdf.processing_controller._", side_effect=lambda text: text),
        patch("bigocrpdf.processing_controller.Adw.AlertDialog", return_value=dialog),
    ):
        ProcessingController._present_batch_completion(
            controller,
            _build_batch_completion(2, 1),
            [("b.pdf", "No page")],
            [("a-ocr.pdf", "Page 2 could not be read: corrupt")],
        )

    details = dialog.set_extra_child.call_args.args[0]
    label = details.get_first_child().get_child().get_child()
    assert label.get_label() == (
        "b.pdf: No page\n\nSaved, but incomplete:\na-ocr.pdf: Page 2 could not be read: corrupt"
    )


@pytest.mark.parametrize(
    ("failing_writer", "error", "note"),
    (
        ("save_text_file", OSError("disk full"), "The text copy (.txt) was not saved: disk full"),
        # A converter bug costs the copy, never the OCR result it is made from.
        ("save_text_file", IndexError("no box"), "The text copy (.txt) was not saved: no box"),
        ("save_odf_file", ValueError("bad table"), "The ODF copy (.odt) was not saved: bad table"),
    ),
)
def test_failed_copy_becomes_result_note(failing_writer, error, note):
    settings = SimpleNamespace(
        save_txt=True,
        txt_folder="",
        separate_txt_folder=False,
        save_odf=True,
        odf_include_images=False,
    )
    controller = SimpleNamespace(settings=settings, ocr_processor=MagicMock())
    writers = {"save_text_file": MagicMock(), "save_odf_file": MagicMock()}
    writers[failing_writer].side_effect = error

    with (
        patch("bigocrpdf.processing_controller._", side_effect=lambda text: text),
        patch("bigocrpdf.processing_controller.save_text_file", writers["save_text_file"]),
        patch("bigocrpdf.processing_controller.save_odf_file", writers["save_odf_file"]),
    ):
        notes = ProcessingController._save_copies(controller, "out.pdf", "text", [])

    # One copy failing still leaves the other written.
    writers["save_text_file"].assert_called_once()
    writers["save_odf_file"].assert_called_once()
    assert notes == [note]


def _text_pdf(path: Path, word: str) -> Path:
    page = canvas.Canvas(str(path))
    page.drawString(72, 720, word)
    page.save()
    return path


def _copy_settings(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        save_txt=True,
        txt_folder="",
        separate_txt_folder=False,
        save_odf=True,
        odf_include_images=False,
        save_in_same_folder=True,
        destination_folder="",
        use_original_filename=False,
        get_pdf_suffix=lambda: "ocr",
        overwrite_existing=False,
        **overrides,
    )


def _running_processor(settings: SimpleNamespace) -> OcrProcessor:
    """A processor in a run started with ``settings``."""
    processor = OcrProcessor(settings)  # type: ignore[arg-type]
    processor._run_output = _RunOutput.of(settings)  # type: ignore[arg-type]
    return processor


def test_text_copies_of_same_named_outputs_share_a_folder(tmp_path: Path):
    settings = _copy_settings()
    settings.txt_folder = str(tmp_path / "txt")
    settings.separate_txt_folder = True
    settings.save_odf = False
    controller = SimpleNamespace(settings=settings, ocr_processor=_running_processor(settings))

    for folder, text in (("a", "first"), ("b", "second")):
        output = str(tmp_path / folder / "scan-ocr.pdf")
        assert ProcessingController._save_copies(controller, output, text, []) == []

    assert (tmp_path / "txt" / "scan-ocr.txt").read_text(encoding="utf-8") == "first"
    assert (tmp_path / "txt" / "scan-ocr-1.txt").read_text(encoding="utf-8") == "second"


@requires_pdftotext
def test_copies_keep_existing_files(tmp_path: Path):
    pdf = _text_pdf(tmp_path / "scan-ocr.pdf", "Delta")
    existing_txt, existing_odt = tmp_path / "scan-ocr.txt", tmp_path / "scan-ocr.odt"
    existing_txt.write_text("kept", encoding="utf-8")
    existing_odt.write_bytes(b"kept")
    settings = _copy_settings()
    # The TXT name was free when claimed; another program took it before the write.
    processor = SimpleNamespace(
        claim_text_copy_path=lambda _output: existing_txt, overwrites_existing=False
    )
    controller = SimpleNamespace(settings=settings, ocr_processor=processor)

    assert ProcessingController._save_copies(controller, str(pdf), "Delta", []) == []

    assert existing_txt.read_text(encoding="utf-8") == "kept"
    assert existing_odt.read_bytes() == b"kept"
    assert "Delta" in (tmp_path / "scan-ocr-1.txt").read_text(encoding="utf-8")
    assert "Delta" in _odt_text(tmp_path / "scan-ocr-1.odt")


def _odt_text(path: Path) -> str:
    with zipfile.ZipFile(path) as odt:
        return odt.read("content.xml").decode()


@requires_pdftotext
def test_copies_written_without_ocr_text(tmp_path: Path):
    """A PDF that needed no OCR still gets the copies, from its own text."""
    pdf = _text_pdf(tmp_path / "born-digital.pdf", "Charlie")
    settings = _copy_settings()
    controller = SimpleNamespace(settings=settings, ocr_processor=_running_processor(settings))

    notes = ProcessingController._save_copies(controller, str(pdf), "", [])

    assert notes == []
    assert "Charlie" in (tmp_path / "born-digital.txt").read_text(encoding="utf-8")
    assert "Charlie" in _odt_text(tmp_path / "born-digital.odt")


@requires_pdftotext
def test_split_output_copies_each_part(tmp_path: Path):
    parts = [
        _text_pdf(tmp_path / "out-part-1.pdf", "Alpha"),
        _text_pdf(tmp_path / "out-part-2.pdf", "Bravo"),
    ]
    settings = _copy_settings(
        extracted_text={},
        comparison_results=[],
        display_name=lambda path: Path(path).name,
    )
    controller = SimpleNamespace(
        _closed=False,
        _copy_notes={},
        ocr_processor=SimpleNamespace(
            claim_text_copy_path=_running_processor(settings).claim_text_copy_path,
            overwrites_existing=False,
            remove_processed_file=MagicMock(),
            get_completed_input_count=MagicMock(return_value=1),
            get_total_count=MagicMock(return_value=1),
        ),
        settings=settings,
        ui=SimpleNamespace(
            terminal_page_manager=SimpleNamespace(update_processing_status=MagicMock())
        ),
    )
    controller._save_copies = MethodType(ProcessingController._save_copies, controller)
    comparison = SimpleNamespace(input_size_mb=1.0, output_size_mb=1.0, size_change_percent=0.0)

    with (
        patch("bigocrpdf.processing_controller.compare_pdfs", return_value=comparison),
        patch(
            "bigocrpdf.processing_controller.GLib.idle_add",
            side_effect=lambda callback: callback(),
        ),
    ):
        ProcessingController._on_file_processed(
            controller, "source.pdf", [str(part) for part in parts], "Alpha\n\nBravo", []
        )

    for own, other in (("1", "Bravo"), ("2", "Alpha")):
        text = (tmp_path / f"out-part-{own}.txt").read_text(encoding="utf-8")
        assert other not in text
        assert other not in _odt_text(tmp_path / f"out-part-{own}.odt")
    assert "Alpha" in (tmp_path / "out-part-1.txt").read_text(encoding="utf-8")
    assert "Bravo" in (tmp_path / "out-part-2.txt").read_text(encoding="utf-8")
    assert settings.extracted_text == {str(parts[0]): ""}
