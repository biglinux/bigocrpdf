"""OCR processing workflow controller for the main window."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, cast

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk

from bigocrpdf.services.export_service import save_odf_file, save_text_file
from bigocrpdf.services.ocr.config import OutputNote
from bigocrpdf.services.processor import OcrProcessor
from bigocrpdf.ui.widgets import failure_details
from bigocrpdf.utils.comparison import compare_pdfs
from bigocrpdf.utils.i18n import _, describe_error, display_text, ngettext
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.temp_manager import check_disk_space, check_writable
from bigocrpdf.utils.timer import safe_remove_source

if TYPE_CHECKING:
    from bigocrpdf import OcrDependencyState
    from bigocrpdf.services.settings import OcrSettings
    from bigocrpdf.ui.navigation_manager import NavigationManager
    from bigocrpdf.ui.window_ui import BigOcrPdfUI


class _BatchCompletionState(Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


class _BatchCompletionAction(Enum):
    SHOW_RESULTS = "show-results"
    REVIEW_PARTIAL = "review-partial"
    RETURN_TO_QUEUE = "return-to-queue"


@dataclass(frozen=True)
class _BatchCompletion:
    state: _BatchCompletionState
    title: str
    message: str
    action: _BatchCompletionAction
    successful_files: int
    failed_files: int


def _build_batch_completion(total_files: int, successful_files: int) -> _BatchCompletion:
    """Build the user-visible outcome from confirmed input-file counts."""
    if total_files <= 0:
        raise ValueError("total_files must be positive")
    if successful_files < 0 or successful_files > total_files:
        raise ValueError("successful_files must be between zero and total_files")

    failed_files = total_files - successful_files
    if successful_files == total_files:
        return _BatchCompletion(
            state=_BatchCompletionState.SUCCESS,
            title=_("OCR processing complete"),
            message=ngettext(
                "OCR processing completed successfully for {count} file",
                "OCR processing completed successfully for {count} files",
                successful_files,
            ).format(count=successful_files),
            action=_BatchCompletionAction.SHOW_RESULTS,
            successful_files=successful_files,
            failed_files=0,
        )

    if successful_files:
        return _BatchCompletion(
            state=_BatchCompletionState.PARTIAL,
            title=_("Some files were not processed"),
            message=_("Saved {ok}; {n} failed").format(ok=successful_files, n=failed_files),
            action=_BatchCompletionAction.REVIEW_PARTIAL,
            successful_files=successful_files,
            failed_files=failed_files,
        )

    return _BatchCompletion(
        state=_BatchCompletionState.FAILURE,
        title=_("OCR processing failed."),
        message=ngettext(
            "{count} file could not be processed.",
            "{count} files could not be processed.",
            failed_files,
        ).format(count=failed_files),
        action=_BatchCompletionAction.RETURN_TO_QUEUE,
        successful_files=0,
        failed_files=failed_files,
    )


def _estimate_output_bytes(selected_files: list[str]) -> int:
    total_input_bytes = 0
    for selected_file in selected_files:
        try:
            total_input_bytes += Path(selected_file).stat().st_size
        except OSError:
            pass

    return int(total_input_bytes * 1.5) if total_input_bytes else 0


class ProcessingController:
    """Own the main-window OCR workflow and its transient batch state."""

    def __init__(
        self,
        *,
        parent: Adw.ApplicationWindow,
        settings: OcrSettings,
        ui: BigOcrPdfUI,
        nav_manager: NavigationManager,
        ocr_dependency: OcrDependencyState,
        show_ocr_unavailable: Callable[[], bool],
        announce_status: Callable[[str], None],
    ) -> None:
        self.parent = parent
        self.settings = settings
        self.ocr_processor = OcrProcessor(settings)
        self.ui = ui
        self.nav_manager = nav_manager
        self.ocr_dependency = ocr_dependency
        self._show_ocr_unavailable = show_ocr_unavailable
        self._announce_status = announce_status
        self.process_start_time = 0.0
        self.conclusion_timer_id: int | None = None
        self._closed = False
        # The TXT and ODF copies of each output that could not be written, and why.
        self._copy_notes: dict[str, list[OutputNote]] = {}

    def _validate_ocr_settings(self) -> bool:
        """Validate OCR settings before processing.

        Checks: files selected, destination folder, disk space, write permissions.

        Returns:
            True if settings are valid
        """
        if not self.settings.selected_files:
            logger.warning(_("No files selected for processing"))
            self.ui.show_toast(_("No files selected for processing"))
            return False

        save_in_same_folder = self.get_save_in_same_folder()

        if not save_in_same_folder and not self.settings.destination_folder:
            logger.warning(_("No destination folder selected"))
            self.ui.show_toast(_("Please select a destination folder"))
            return False

        if save_in_same_folder:
            # Each output goes beside the person's file it is made from.
            files_by_folder: dict[str, list[str]] = {}
            for file_path in self.settings.selected_files:
                original = self.settings.original_file_paths.get(file_path, file_path)
                files_by_folder.setdefault(os.path.dirname(original), []).append(file_path)
        else:
            files_by_folder = {self.settings.destination_folder: self.settings.selected_files}
        return self._validate_output_destinations(
            {folder: _estimate_output_bytes(files) for folder, files in files_by_folder.items()}
        )

    def _validate_output_destinations(self, needs: dict[str, int]) -> bool:
        """Whether each folder of *needs* is writable and its filesystem has
        room for the bytes it maps to, summed with the other folders there."""
        for folder in needs:
            ok, msg = check_writable(folder)
            if not ok:
                self.ui.show_toast(msg)
                return False

        ok, msg = check_disk_space(needs)
        if not ok:
            self.ui.show_toast(msg)
            return False

        return True

    def get_save_in_same_folder(self) -> bool:
        """Get the value of the save in same folder switch.

        Returns:
            True if files should be saved in the same folder
        """
        folder_combo = self.ui.settings_page_manager.folder_combo
        if folder_combo:
            # folder_combo: 0 = same folder, 1 = custom folder
            return folder_combo.get_selected() == 0
        return True

    def _get_settings_from_ui(self) -> None:
        """Get settings from UI components."""
        settings_page = self.ui.settings_page_manager
        save_in_same_folder = self.get_save_in_same_folder()

        destination = self.settings.destination_folder
        if settings_page.dest_entry is not None:
            typed = settings_page.dest_entry.get_text()
            # The entry shows a folder whose name is not UTF-8 as text; left
            # as shown, it still means that folder.
            if typed != display_text(destination or ""):
                destination = typed

        # A failed save is reported, never a reason to refuse the run.
        saved = self.settings.save_settings(destination, save_in_same_folder)
        self.ui.report_settings_saved(saved)

    def start(self, _button: Gtk.Button | None = None) -> bool:
        """Process the selected files with OCR.

        Args:
            _button: The button that triggered processing, when applicable.

        Returns:
            True when OCR processing started successfully.
        """
        if not self.ocr_dependency.is_available:
            self._show_ocr_unavailable()
            return False

        if self.ocr_processor.has_active_worker():
            # A cancelled run ends once its current page does.
            self.ui.show_toast(_("The previous run is still stopping. Try again in a moment."))
            return False

        if self.ui.dialogs_manager.is_converting:
            self.ui.show_toast(_("OCR can start once the images are PDFs"))
            return False

        self._get_settings_from_ui()

        if not self._validate_ocr_settings():
            return False

        # Immediate visual feedback (Doherty Threshold: respond within same frame)
        start_btn = self.ui.custom_header_bar.start_button
        start_btn.set_sensitive(False)
        start_btn.set_label(_("Starting…"))

        # Clean up any previous processing state
        self._cleanup_ocr_processor()
        self.process_start_time = time.time()

        self.ocr_processor.register_callbacks(
            on_file_complete=self._on_file_processed,
            on_all_complete=self._on_processing_complete,
        )
        self._copy_notes = {}

        success = self.ocr_processor.process_with_api()
        if not success:
            logger.error(_("Failed to start OCR processing"))
            self.ui.show_toast(_("Failed to start OCR processing"))
            start_btn.set_label(_("Start OCR"))
            start_btn.set_sensitive(True)
            return False

        # Switch to terminal page (in main_stack) and update UI
        self.nav_manager.navigate_to_terminal()

        self.ui.terminal_page_manager.start_progress_monitor()

        self._announce_status(_("OCR processing started"))
        logger.info(_("OCR processing started using Python API"))
        return True

    def reset_to_settings(self) -> None:
        """Reset the application state and return to the settings page."""
        # Stop all timers first
        self.ui.terminal_page_manager.stop_progress_monitor()

        self._clear_conclusion_timer()

        # Clean up OCR processor
        self._cleanup_ocr_processor()

        # Reset processing state but keep remaining files in queue
        self.settings.reset_processing_state(full=False)
        self.ocr_processor.run_when_idle(self._schedule_processing_state_reset)

        # Navigate back to settings page
        self.nav_manager.navigate_to_settings()

        # Restore Start OCR button state
        start_btn = self.ui.custom_header_bar.start_button
        start_btn.set_label(_("Start OCR"))
        start_btn.set_sensitive(True)

        self.ui.update_file_info()
        logger.info("Application state reset - ready for new files")

    def _schedule_processing_state_reset(self) -> None:
        """Move the terminal worker reset back onto the GTK main loop."""
        if not self._closed:
            GLib.idle_add(self._finalize_processing_state_reset)

    def _finalize_processing_state_reset(self) -> bool:
        """Clear mutations completed by a worker after non-blocking cancellation."""
        if self._closed:
            return GLib.SOURCE_REMOVE

        self.settings.reset_processing_state(full=False)
        self.ui.update_file_info()
        return GLib.SOURCE_REMOVE

    def _cleanup_ocr_processor(self) -> None:
        """Stop callbacks and request non-blocking cleanup of the current worker."""
        self.ocr_processor.force_cleanup()
        logger.info("Cleaned OCR processor state")

    def _on_file_processed(
        self,
        input_file: str,
        output_files: list[str],
        extracted_text: str = "",
        ocr_boxes: list | None = None,
    ) -> None:
        """Prepare a completed OCR result and publish it on the GTK main loop."""
        if self._closed:
            return

        if not output_files:
            logger.error("OCR processing failed for input file: %s", input_file)
            return

        output_file = output_files[0]
        if len(output_files) == 1:
            text, boxes = extracted_text, ocr_boxes or []
        else:
            # The text and boxes cover the whole document: each part's copies
            # and text view read that part's own PDF.
            text, boxes = "", []
        copy_notes = {
            part: notes for part in output_files if (notes := self._save_copies(part, text, boxes))
        }

        comparison = compare_pdfs(
            input_path=input_file,
            output_paths=output_files,
            extracted_text=extracted_text,
            include_thumbnails=False,
        )

        def publish_result() -> bool:
            if self._closed:
                return GLib.SOURCE_REMOVE

            self.settings.extracted_text[output_file] = text
            # A path published again in this run is described by its last file alone.
            for part in output_files:
                if part in copy_notes:
                    self._copy_notes[part] = [
                        OutputNote(note, missing=True) for note in copy_notes[part]
                    ]
                else:
                    self._copy_notes.pop(part, None)
            self.settings.comparison_results.append(comparison)
            logger.debug(
                "Comparison: %sMB -> %sMB (%+.1f%%)",
                comparison.input_size_mb,
                comparison.output_size_mb,
                comparison.size_change_percent,
            )
            logger.info(
                _("Processed file {current}/{total}: {filename}").format(
                    current=self.ocr_processor.get_completed_input_count(),
                    total=self.ocr_processor.get_total_count(),
                    filename=self.settings.display_name(input_file),
                )
            )
            self.ui.terminal_page_manager.update_processing_status(input_file)

            # Generated inputs can be released after every result consumer finishes.
            self.ocr_processor.remove_processed_file(input_file)
            return GLib.SOURCE_REMOVE

        GLib.idle_add(publish_result)

    def _save_copies(self, output_file: str, extracted_text: str, boxes: list) -> list[str]:
        """Write the TXT and ODF copies the settings ask for; return a note for
        each copy that could not be written."""
        notes = []
        # A converter bug costs the copy, never the OCR result it is made from.
        if self.settings.save_txt:
            try:
                txt_path = self.ocr_processor.claim_text_copy_path(output_file)
                save_text_file(
                    output_file,
                    extracted_text,
                    txt_path,
                    boxes,
                    overwrite=self.ocr_processor.overwrites_existing,
                )
            except Exception as error:
                logger.exception("Could not save the text copy of %s", output_file)
                notes.append(
                    _("The text copy (.txt) was not saved: {error}").format(
                        error=describe_error(error)
                    )
                )
        if self.settings.save_odf:
            try:
                save_odf_file(
                    output_file,
                    include_images=self.settings.odf_include_images,
                    overwrite=self.ocr_processor.overwrites_existing,
                )
            except Exception as error:
                logger.exception("Could not save the ODF copy of %s", output_file)
                notes.append(
                    _("The ODF copy (.odt) was not saved: {error}").format(
                        error=describe_error(error)
                    )
                )
        return notes

    def _result_notes(self) -> dict[str, list[OutputNote]]:
        """What the person should know about each output file, by its path."""
        notes = self.ocr_processor.get_output_notes()
        for output, copy_notes in self._copy_notes.items():
            notes[output] = notes.get(output, []) + copy_notes
        return notes

    def _on_processing_complete(self) -> None:
        """Callback when all files are processed with OCR."""

        def complete_in_main_thread():
            if self._closed:
                return GLib.SOURCE_REMOVE

            logger.info(_("OCR processing complete callback triggered"))

            # Terminal page is in main_stack, not stack
            if self.ui.main_stack.get_visible_child_name() != "terminal":
                logger.info(
                    _("Processing complete but no longer on terminal page, likely cancelled")
                )
                return GLib.SOURCE_REMOVE

            outcome = _build_batch_completion(
                total_files=self.ocr_processor.get_total_count(),
                successful_files=self.ocr_processor.get_successful_input_count(),
            )

            # Publish the outcome derived from canonical input-level counters.
            terminal_page = self.ui.terminal_page_manager
            terminal_page.update_terminal_progress(1.0, "100%")
            terminal_page.stop_progress_monitor()

            result_notes = self._result_notes()
            self.settings.result_notes = result_notes
            if outcome.successful_files:
                self.ui.conclusion_page_manager.update_conclusion_page()

            logger.info("%s: %s", outcome.title, outcome.message)
            self._announce_status(outcome.message)

            # The dialog opens over the page its outcome leads to, never over
            # the finished progress view.
            incomplete = [
                (os.path.basename(output), "\n".join(missing))
                for output, notes in result_notes.items()
                if (missing := [note.text for note in notes if note.missing])
            ]
            if outcome.action is _BatchCompletionAction.SHOW_RESULTS:
                if not incomplete:
                    self._schedule_conclusion_page()
                    return GLib.SOURCE_REMOVE
                self.nav_manager.navigate_to_conclusion()
                saved = replace(
                    outcome,
                    title=_("Some files are incomplete"),
                    message=_("Every file was saved, but each one below is missing something."),
                )
                self._present_batch_completion(saved, failures=[], incomplete=incomplete)
                return GLib.SOURCE_REMOVE

            if outcome.action is _BatchCompletionAction.REVIEW_PARTIAL:
                self.nav_manager.navigate_to_conclusion()
            else:
                self.reset_to_settings()
            self._present_batch_completion(outcome, self.ocr_processor.get_failures(), incomplete)

            return GLib.SOURCE_REMOVE

        GLib.idle_add(complete_in_main_thread)

    def _schedule_conclusion_page(self) -> None:
        """Schedule the results page after the terminal completion feedback."""
        self._clear_conclusion_timer()
        self.conclusion_timer_id = GLib.timeout_add(
            2000,
            self._show_scheduled_conclusion_page,
        )

    def _show_scheduled_conclusion_page(self) -> bool:
        """Show results if processing completion is still the active page."""
        self.conclusion_timer_id = None
        if not self._closed and self.ui.main_stack.get_visible_child_name() == "terminal":
            self.nav_manager.navigate_to_conclusion()
        return GLib.SOURCE_REMOVE

    def _clear_conclusion_timer(self) -> None:
        if self.conclusion_timer_id is not None:
            safe_remove_source(self.conclusion_timer_id)
            self.conclusion_timer_id = None

    def _present_batch_completion(
        self,
        outcome: _BatchCompletion,
        failures: list[tuple[str, str]],
        incomplete: list[tuple[str, str]],
    ) -> None:
        """Explain a batch that did not fully succeed: each failed file and its
        cause, then each saved file that is missing something, and what."""
        dialog = Adw.AlertDialog(heading=outcome.title, body=outcome.message)
        if outcome.action is _BatchCompletionAction.REVIEW_PARTIAL:
            # The failed files are still queued; the results page's Back clears them.
            dialog.add_response("queue", _("Back to Queue"))
            dialog.connect("response::queue", lambda *_args: self.reset_to_settings())
        dialog.add_response("close", _("Close"))
        dialog.set_default_response("close")
        dialog.set_close_response("close")

        def lines(entries: list[tuple[str, str]]) -> list[str]:
            return [
                _("{file}: {reason}").format(file=name, reason=reason) for name, reason in entries
            ]

        details = lines(failures)
        if failures and incomplete:
            details += ["", _("Saved, but incomplete:")]
        details += lines(incomplete)
        if details:
            dialog.set_extra_child(failure_details(display_text("\n".join(details))))
        dialog.present(cast(Gtk.Widget, self.parent))

    def cancel(self) -> None:
        """Handle cancel button click during OCR processing."""
        logger.info(_("OCR processing cancelled by user"))
        self.ui.show_toast(_("OCR processing cancelled"))
        self.reset_to_settings()

    def cleanup(self) -> None:
        """Stop controller timers and release processor resources."""
        self._closed = True
        self._clear_conclusion_timer()
        self._cleanup_ocr_processor()
