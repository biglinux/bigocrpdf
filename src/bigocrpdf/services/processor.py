"""Queue processing: runs OCR on each queued file and publishes the results."""

import errno
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from bigocrpdf.services.export_service import text_copy_path
from bigocrpdf.services.ocr.config import OCRConfig, OutputNote, ProcessingStats
from bigocrpdf.services.ocr.ocr_document_io import publish_ocr_pdfs
from bigocrpdf.services.ocr.pipeline_mixed_content_pages import omitted_pages
from bigocrpdf.services.settings import OcrSettings
from bigocrpdf.utils.checkpoint_manager import CheckpointManager, get_checkpoint_manager
from bigocrpdf.utils.durable_writes import numbered_path
from bigocrpdf.utils.history_manager import HistoryManager, get_history_manager
from bigocrpdf.utils.i18n import _, describe_error, ngettext
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import get_pdf_page_count, open_pdf
from bigocrpdf.utils.temp_manager import staging_directory, track_file

if TYPE_CHECKING:
    from bigocrpdf.services.ocr.backend import ProfessionalPDFOCR


def _pages_by_part[T](
    outputs: list[str], pages: dict[int, T], removed: set[int]
) -> dict[str, dict[int, T]]:
    """Each output file with the source ``pages`` it holds, numbered as in
    that file. The output leaves out the ``removed`` source pages, and a split
    document's parts hold consecutive runs of what remains."""
    pages = {
        page - sum(1 for gone in removed if gone < page): value for page, value in pages.items()
    }
    if len(outputs) == 1:
        return {outputs[0]: pages}

    parts = {}
    first = 1
    for output in outputs:
        with open_pdf(output) as pdf:
            count = len(pdf.pages)
        held = {
            page - first + 1: value
            for page, value in pages.items()
            if first <= page < first + count
        }
        if held:
            parts[output] = held
        first += count
    return parts


@dataclass(frozen=True)
class _RunOutput:
    """Where a run writes its files and how it names them."""

    # None writes each output beside its input.
    folder: str | None
    use_original_filename: bool
    suffix: str
    overwrite: bool
    # None writes each text copy beside its PDF.
    text_folder: str | None

    @classmethod
    def of(cls, settings: OcrSettings) -> Self:
        """The output location ``settings`` names now."""
        return cls(
            folder=None
            if settings.save_in_same_folder or not settings.destination_folder
            else settings.destination_folder,
            use_original_filename=settings.use_original_filename,
            suffix=settings.get_pdf_suffix() or "ocr",
            overwrite=settings.overwrite_existing,
            text_folder=settings.txt_folder if settings.separate_txt_folder else None,
        )


class OcrProcessor:
    """Runs OCR over the queued files, one at a time, on a background thread."""

    # Read once when a run starts: Reset Settings during a batch leaves the
    # rest of it as it began.
    _run_config: OCRConfig
    _run_output: _RunOutput

    def __init__(
        self,
        settings: OcrSettings,
        checkpoint_manager: CheckpointManager | None = None,
        history_manager: HistoryManager | None = None,
    ) -> None:
        """Initialize the OCR processor.

        Args:
            settings: The OcrSettings object containing processing settings
        """
        self.settings = settings
        self._checkpoint_manager = checkpoint_manager
        self._history_manager = history_manager
        self.on_file_complete: Callable[[str, list[str], str, list], None] | None = None
        self.on_all_complete: Callable[[], None] | None = None
        self.on_progress: Callable[[int, int, str], None] | None = None

        # Processing state
        self._is_processing = False
        self._processing_started = False
        self._stop_requested = False
        self._processing_thread: threading.Thread | None = None

        self._total_pages = 0
        self._total_files_at_start = 0
        self._completed_input_count = 0
        self._successful_input_count = 0
        self._failures: list[tuple[str, str]] = []
        # Published outputs and what the person should know about each: pages
        # left without their text, a PDF/A request that produced a regular PDF.
        self._output_notes: dict[str, list[OutputNote]] = {}
        # The pages of each output this run published, counted off the main loop.
        self._output_pages: dict[str, int] = {}
        # The outputs of the input whose completion callback is running: they
        # are published even when the callback fails.
        self._reporting_outputs: list[str] = []
        # Resolved path of each output and TXT copy this run has named, so two
        # inputs with one name never write the same file.
        self._run_output_paths: set[str] = set()
        # The ``-N`` names among them: overwrite applies only to the name the
        # settings produce, so these are published without replacing a file.
        self._numbered_output_paths: set[str] = set()

        # Progress tracking (simplified)
        self._file_progress = 0.0  # Progress within current file (0.0-1.0)
        self._current_status = ""  # Status message from backend
        self._current_filename = ""  # Current file being processed
        self._current_engine: ProfessionalPDFOCR | None = None
        self._engine_lock = threading.Lock()  # Protects _current_engine
        self._state_lock = threading.Lock()  # Protects progress/status fields
        self._run_lock = threading.Lock()  # Protects worker creation and ownership
        self._idle_callbacks: list[Callable[[], None]] = []

    @property
    def checkpoint_manager(self) -> CheckpointManager:
        """Resolve the shared checkpoint store only when first needed."""
        if self._checkpoint_manager is None:
            self._checkpoint_manager = get_checkpoint_manager()
        return self._checkpoint_manager

    @property
    def history_manager(self) -> HistoryManager:
        """Resolve the shared history store only when first needed."""
        if self._history_manager is None:
            self._history_manager = get_history_manager()
        return self._history_manager

    def process_with_api(self) -> bool:
        """Process the selected files.

        Returns:
            True if processing started successfully, False otherwise
        """
        session_started = False
        try:
            with self._run_lock:
                if self._processing_thread is not None and self._processing_thread.is_alive():
                    logger.warning("OCR processing is already active")
                    return False
                if not self._validate_input_files():
                    return False

                self._setup_processing()
                session_started = True

                # Start processing in a background thread (non-daemon so
                # cleanup runs on exit instead of abrupt kill)
                self._processing_thread = threading.Thread(
                    target=self._process_all_files,
                )
                self._processing_thread.start()

            file_count = len(self.settings.selected_files)
            logger.info(
                ngettext(
                    "Started OCR processing for {count} file",
                    "Started OCR processing for {count} files",
                    file_count,
                ).format(count=file_count)
            )
            return True

        except MemoryError:
            if session_started:
                self._rollback_failed_start()
            raise

        except Exception as e:
            if session_started:
                self._rollback_failed_start()
            logger.exception(_("Error starting OCR processing: {0}").format(str(e)))  # noqa: TRY401  # the translated message names the error
            return False

    def _rollback_failed_start(self) -> None:
        """Undo state published before a processing thread failed to start."""
        self._is_processing = False
        self._processing_started = False
        self._processing_thread = None
        self.checkpoint_manager.discard_session()

    def _validate_input_files(self) -> bool:
        """Validate that we have files to process."""
        if not self.settings.selected_files:
            logger.error(_("No files to process"))
            return False
        return True

    def _setup_processing(self) -> None:
        """Reset state and prepare for a new processing run."""
        self._is_processing = True
        self._processing_started = True
        self._stop_requested = False
        with self._engine_lock:
            self._current_engine = None
        self._total_pages = 0
        with self._state_lock:
            self._file_progress = 0.0
            self._current_status = ""
            self._current_filename = ""
            self._completed_input_count = 0
            self._successful_input_count = 0
            self._failures = []
            self._output_notes = {}
            self._output_pages = {}
        self._reporting_outputs = []
        self._run_output_paths = set()
        self._numbered_output_paths = set()
        self._run_config = self.settings._snapshot_ocr_config()
        self._run_output = _RunOutput.of(self.settings)
        # Store original file count before processing removes files from queue
        self._total_files_at_start = len(self.settings.selected_files)
        self.settings.processed_files = []

        # Start checkpoint session for crash recovery
        checkpoint = self.checkpoint_manager
        settings_snapshot = {
            "dpi": self.settings.dpi,
            "destination_folder": self.settings.destination_folder,
            "save_in_same_folder": self.settings.save_in_same_folder,
        }
        checkpoint.start_session(
            self.settings.selected_files,
            settings_snapshot,
            self.settings.file_modifications,
            self.settings.original_file_paths,
        )
        # A resumed batch names its remaining outputs as one uninterrupted run
        # would have: the names its finished files took stay taken.
        originals = checkpoint.get_original_file_paths()
        taken = []
        for path in checkpoint.get_processed_files():
            try:
                taken.append(self._requested_output_path(originals.get(path, path)))
            except (OSError, ValueError) as error:
                logger.warning(f"No output name to keep for {path}: {error}")
        for outputs in checkpoint.get_output_files().values():
            for output in outputs:
                taken += [Path(output), text_copy_path(output, self._run_output.text_folder)]
        self._run_output_paths.update(os.path.realpath(path) for path in taken)

    def _process_all_files(self) -> None:
        """Process all selected files in sequence."""
        try:
            files_to_process = list(self.settings.selected_files)
            checkpoint = self.checkpoint_manager
            try:
                for file_path in files_to_process:
                    if self._stop_requested:
                        logger.info(_("Processing stopped by user"))
                        break

                    if not self._process_file_with_checkpoint(file_path, checkpoint):
                        break
            except Exception as error:
                logger.exception(_("Processing thread error: {0}").format(error))  # noqa: TRY401  # the translated message names the error
                self._fail_unfinished_inputs(files_to_process, error)
                self._is_processing = False
                if on_all_complete := self.on_all_complete:
                    on_all_complete()
            else:
                self._finish_processing_run(checkpoint)

        except Exception as e:
            logger.exception(_("Processing thread error: {0}").format(e))  # noqa: TRY401  # the translated message names the error
            self._is_processing = False
        finally:
            current_thread = threading.current_thread()
            with self._run_lock:
                if self._processing_thread is current_thread:
                    self._processing_thread = None
                idle_callbacks = self._idle_callbacks
                self._idle_callbacks = []
            for callback in idle_callbacks:
                callback()

    def _fail_unfinished_inputs(self, files: list[str], error: Exception) -> None:
        """Record as failed each input the run ends without, after ``error``
        stopped it. Their checkpoint entries stay pending, so the next start
        offers to resume them; an input whose output was already published
        stays completed there, so a resume does not write it twice."""
        with self._state_lock:
            # Inputs reach a terminal state in queue order, each counted once.
            unfinished = files[self._completed_input_count :]
            current = self._current_filename
        if isinstance(error, MemoryError):
            cause = _("Out of memory processing {0}").format(current)
        else:
            cause = describe_error(error) or type(error).__name__
        reason = _("Processing thread error: {0}").format(cause)
        published = self._reporting_outputs
        for index, file_path in enumerate(unfinished):
            self._record_terminal_input(success=False)
            if index == 0 and published:
                saved = _("Saved as {path}, but processing stopped: {error}")
                self._record_failure(file_path, saved.format(path=published[0], error=cause))
            else:
                self._record_failure(file_path, reason)

    def _process_file_with_checkpoint(self, file_path: str, checkpoint) -> bool:
        self._prepare_current_file(file_path)

        try:
            success, extracted_text, ocr_boxes, output_files = self._process_single_file(file_path)
        except InterruptedError:
            logger.info(_("Processing cancelled by user during file: {0}").format(file_path))
            return False
        except MemoryError:
            logger.critical(_("Out of memory processing {0}").format(file_path))
            raise
        except Exception as e:  # noqa: BLE001  # _record_file_processing_error logs the failure with its traceback and reports it
            self._record_terminal_input(success=False)
            self._record_failure(file_path, describe_error(e))
            self._record_file_processing_error(file_path, checkpoint, e)
            return True

        self._reset_file_progress()
        # The input reaches its terminal state only once on_file_complete
        # returns: a raising callback leaves it to _fail_unfinished_inputs.
        self._record_file_processing_result(
            file_path,
            output_files,
            success,
            extracted_text,
            ocr_boxes,
            checkpoint,
        )
        self._record_terminal_input(success=success)
        if not success:
            self._record_failure(file_path, _("No page could be processed."))
        return True

    def _prepare_current_file(self, file_path: str) -> None:
        with self._state_lock:
            self._current_filename = self.settings.display_name(file_path)
            self._file_progress = 0.0

    def _reset_file_progress(self) -> None:
        with self._state_lock:
            self._file_progress = 0.0

    def _record_terminal_input(self, *, success: bool) -> None:
        """Record one non-cancelled input after it reaches a terminal state."""
        with self._state_lock:
            self._completed_input_count += 1
            if success:
                self._successful_input_count += 1

    def _record_failure(self, file_path: str, reason: str) -> None:
        with self._state_lock:
            self._failures.append((self.settings.display_name(file_path), reason))

    def _record_file_processing_result(
        self,
        file_path: str,
        output_files: list[str],
        success: bool,
        extracted_text: str,
        ocr_boxes: list,
        checkpoint,
    ) -> None:
        if success:
            checkpoint.mark_file_completed(file_path, output_files)
            if on_file_complete := self.on_file_complete:
                self._reporting_outputs = output_files
                on_file_complete(file_path, output_files, extracted_text, ocr_boxes)
                self._reporting_outputs = []
        else:
            checkpoint.mark_file_failed(file_path, "Processing failed")

    def _record_file_processing_error(self, file_path: str, checkpoint, error: Exception) -> None:
        logger.error(_("Error processing {0}: {1}").format(file_path, error), exc_info=error)
        checkpoint.mark_file_failed(file_path, str(error))
        if on_file_complete := self.on_file_complete:
            on_file_complete(file_path, [], f"error: {error}", [])

    def _finish_processing_run(self, checkpoint) -> None:
        self._is_processing = False

        if not self._stop_requested:
            checkpoint.complete_session()

        if on_all_complete := self.on_all_complete:
            on_all_complete()

    def _process_single_file(self, file_path: str) -> tuple[bool, str, list, list[str]]:
        """Process a single file with OCR.

        Returns:
            Tuple of (success, extracted_text, ocr_boxes, published outputs in page order)

        Raises OSError when the input is gone or its output folder cannot be
        made, and ValueError when the input names no folder.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), file_path)

        requested_output = self._get_output_file_path(file_path)

        # Create OCR config from settings, including file-specific page range
        config = self._create_ocr_config(file_path)

        # The OCR engine loads OpenCV: it is imported with the first file,
        # not with the window.
        from bigocrpdf.services.ocr.backend import ProfessionalPDFOCR, failed_pages_message

        engine = ProfessionalPDFOCR(config)
        with self._engine_lock:
            self._current_engine = engine

        requested_output_path = Path(requested_output)
        with staging_directory(requested_output_path.parent, ".bigocr_stage_") as staging_dir:
            staged_output = Path(staging_dir) / requested_output_path.name
            stats = engine.process(
                Path(file_path),
                staged_output,
                self._make_progress_callback(),
            )
            success = stats.pages_processed > 0
            output_files = self._publish_successful_outputs(
                success,
                staged_output,
                requested_output_path,
                stats,
                Path(file_path),
            )
        if output_files and stats.failed_pages:
            logger.warning(
                "%s: %s", requested_output_path.name, failed_pages_message(stats.failed_pages)
            )
        if output_files:
            self._record_output_notes(output_files, stats, config)

        self._total_pages += stats.pages_total

        logger.info(
            _("Processed {filename}: Pages: {pages} · Words: {words}").format(
                filename=os.path.basename(file_path),
                pages=stats.pages_processed,
                words=len((stats.full_text or "").split()),
            )
        )

        extracted_text = stats.full_text or ""
        ocr_boxes = stats.ocr_boxes

        self._track_successful_outputs(output_files)
        primary_output = output_files[0] if output_files else ""
        self._record_processing_history(file_path, primary_output, stats, success)

        return success, extracted_text, ocr_boxes, output_files

    def _publish_successful_outputs(
        self,
        success: bool,
        staged_output: Path,
        requested_output: Path,
        stats: ProcessingStats,
        source: Path,
    ) -> list[str]:
        if not success:
            return []

        overwrite = (
            self._run_output.overwrite
            and os.path.realpath(requested_output) not in self._numbered_output_paths
        )
        if stats.split_output_files:
            published_parts = publish_ocr_pdfs(
                [
                    (Path(part), requested_output.parent / Path(part).name)
                    for part in stats.split_output_files
                ],
                overwrite=overwrite,
                family_root=requested_output,
                source=source,
            )
            stats.split_output_files = [str(part) for part in published_parts]
            return stats.split_output_files

        published_output = publish_ocr_pdfs(
            [(staged_output, requested_output)],
            overwrite=overwrite,
            family_root=requested_output,
            source=source,
        )[0]
        return [str(published_output)]

    def _record_output_notes(
        self, output_files: list[str], stats: ProcessingStats, config: OCRConfig
    ) -> None:
        """Note on each published file the pages it holds without text or left
        unchanged, and what else the person should know about it."""
        from bigocrpdf.services.ocr.backend import failed_pages_message, skipped_pages_message

        removed = omitted_pages(config.page_modifications)
        unread = (
            _pages_by_part(output_files, stats.failed_pages, removed) if stats.failed_pages else {}
        )
        skipped = (
            _pages_by_part(output_files, dict.fromkeys(stats.skipped_pages), removed)
            if stats.skipped_pages
            else {}
        )
        with self._state_lock:
            for output in output_files:
                notes = []
                if output in unread:
                    notes.append(OutputNote(failed_pages_message(unread[output]), missing=True))
                if output in skipped:
                    notes.append(
                        OutputNote(skipped_pages_message(set(skipped[output])), missing=False)
                    )
                notes += stats.output_notes
                # A path published again in this run is described by its last file alone.
                if notes:
                    self._output_notes[output] = notes
                else:
                    self._output_notes.pop(output, None)

    def _make_progress_callback(self) -> Callable[[int, int, str], None]:
        def progress_callback(current: int, total: int, message: str) -> None:
            with self._state_lock:
                self._file_progress = current / 100.0 if total > 0 else 0.0
                self._current_status = message
            if on_progress := self.on_progress:
                on_progress(current, total, message)

        return progress_callback

    def _track_successful_outputs(self, output_files: list[str]) -> None:
        for output_file in output_files:
            pages = get_pdf_page_count(output_file)
            with self._state_lock:
                self._output_pages[output_file] = pages
            if output_file not in self.settings.processed_files:
                self.settings.processed_files.append(output_file)

    def _record_processing_history(
        self,
        file_path: str,
        output_file: str,
        stats: ProcessingStats,
        success: bool,
    ) -> None:
        self.history_manager.add_entry(
            input_path=self.settings.original_file_paths.get(file_path, file_path),
            output_path=output_file,
            pages_processed=stats.pages_processed,
            processing_time_seconds=stats.processing_time_seconds,
            success=success,
        )

    def _create_ocr_config(self, file_path: str | None = None) -> OCRConfig:
        """Create OCR configuration from settings.

        Args:
            file_path: Optional file path to look up file-specific settings (the editor's pages)
        """
        page_modifications = None
        if file_path:
            resolved = os.path.realpath(file_path)
            # Try resolved path first, then original path
            state_dict = self.settings.file_modifications.get(
                resolved
            ) or self.settings.file_modifications.get(file_path)
            if not state_dict:
                # Try matching by resolved path against stored keys
                found_key = next(
                    (
                        k
                        for k in self.settings.file_modifications
                        if os.path.realpath(k) == resolved
                    ),
                    None,
                )
                if found_key:
                    state_dict = self.settings.file_modifications[found_key]

            if state_dict and "pages" in state_dict:
                page_modifications = state_dict["pages"]

        return replace(
            self._run_config,
            page_modifications=page_modifications,
            force_full_ocr=bool(file_path and file_path in self.settings.original_file_paths),
        )

    def _get_output_file_path(self, file_path: str) -> str:
        """Determine the output file path for a processed file.

        If the file was edited (merged by editor), uses the original file's
        name and directory for the output path.
        """
        # Resolve original path for edited files (editor creates temp files in /tmp)
        return self._claim_output_path_for(
            self.settings.original_file_paths.get(file_path, file_path)
        )

    def _claim_output_path_for(self, original_path: str) -> str:
        """Take the output path of the person's file *original_path* for this run."""
        return str(self._claim_output_path(self._requested_output_path(original_path)))

    def _requested_output_path(self, original_path: str) -> Path:
        """The output path the settings name for *original_path*."""
        base_name = os.path.splitext(os.path.basename(original_path))[0]
        output_dir = self._get_output_directory(original_path)
        if not output_dir:
            raise ValueError(
                _("Could not determine output directory for {0}").format(original_path)
            )
        return Path(self._create_output_file_path(output_dir, base_name))

    @property
    def overwrites_existing(self) -> bool:
        """Whether this run replaces a file that has the name its settings produce."""
        return self._run_output.overwrite

    def claim_text_copy_path(self, output_file: str) -> Path:
        """Take the path of the TXT copy of *output_file* for this run."""
        return self._claim_output_path(text_copy_path(output_file, self._run_output.text_folder))

    def _claim_output_path(self, requested: Path) -> Path:
        """Take *requested*, or its first free ``-N`` when an earlier file of this
        run took it or, without overwrite, a file has it."""
        counter = 0
        while True:
            claimed = numbered_path(requested, counter)
            resolved = os.path.realpath(claimed)
            replaceable = counter == 0 and self._run_output.overwrite
            if resolved not in self._run_output_paths and (
                replaceable or not os.path.lexists(claimed)
            ):
                break
            counter += 1
        self._run_output_paths.add(resolved)
        if counter:
            self._numbered_output_paths.add(resolved)
        return claimed

    def _get_output_directory(self, file_path: str) -> str:
        """Determine the output directory for a processed file."""
        folder = self._run_output.folder
        if folder is None:
            return os.path.dirname(file_path)
        os.makedirs(folder, exist_ok=True)
        return folder

    def _create_output_file_path(self, output_dir: str, base_name: str) -> str:
        """Create the output file path based on settings."""
        suffix = "" if self._run_output.use_original_filename else f"-{self._run_output.suffix}"
        # NAME_MAX is 255 bytes; the rest leaves room for a collision number
        # and a split part's number. A suffix takes at most half of it.
        room = 255 - len("-9999-999") - len(".pdf")
        while len(os.fsencode(suffix)) > room // 2:
            suffix = suffix[:-1]
        while len(os.fsencode(base_name + suffix)) > room:
            base_name = base_name[:-1]
        return os.path.join(output_dir, f"{base_name}{suffix}.pdf")

    def get_progress(self) -> float:
        """Get the current OCR processing progress.

        Returns:
            Float between 0.0 and 1.0 representing completion percentage
        """
        if not self._processing_started:
            return 0.0
        elif not self._is_processing:
            return 1.0

        total_files = self._total_files_at_start
        if total_files == 0:
            return 0.0

        with self._state_lock:
            completed_files = self._completed_input_count
            current_file_contribution = self._file_progress / total_files

        # Calculate progress: completed inputs + current input progress.
        base_progress = completed_files / total_files
        return min(1.0, base_progress + current_file_contribution)

    def get_completed_input_count(self) -> int:
        """Get the number of non-cancelled inputs that reached a terminal state."""
        with self._state_lock:
            return self._completed_input_count

    def get_failures(self) -> list[tuple[str, str]]:
        """Get (file name, reason) for each input of this run that failed."""
        with self._state_lock:
            return list(self._failures)

    def get_output_notes(self) -> dict[str, list[OutputNote]]:
        """What the person should know about each published file, by its path."""
        with self._state_lock:
            return {output: list(notes) for output, notes in self._output_notes.items()}

    def get_successful_input_count(self) -> int:
        """Get the number of inputs that produced at least one output PDF."""
        with self._state_lock:
            return self._successful_input_count

    def get_total_count(self) -> int:
        """Get the total number of files to process.

        During processing, this returns the count from start to avoid
        incorrect counts as files are removed from the queue.
        """
        if self._total_files_at_start > 0:
            return self._total_files_at_start
        return len(self.settings.selected_files) if self.settings.selected_files else 0

    def get_output_page_count(self, output_file: str) -> int:
        """The pages of an output this run published; 0 when they could not be counted."""
        with self._state_lock:
            return self._output_pages[output_file]

    def get_total_pages(self) -> int:
        """Get the total number of pages processed."""
        return self._total_pages

    def get_current_file_info(self) -> dict[str, Any]:
        """Get information about the currently processing file."""
        if not self._is_processing:
            return {}

        with self._state_lock:
            return {
                "filename": self._current_filename,
                "file_number": self._completed_input_count + 1,
                "total_files": self._total_files_at_start,
                "status_message": self._current_status,
                "file_progress": self._file_progress,
            }

    def register_callbacks(
        self,
        on_file_complete: Callable[[str, list[str], str, list], None] | None = None,
        on_all_complete: Callable[[], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        """Register callbacks for OCR processing events."""
        self.on_file_complete = on_file_complete
        self.on_all_complete = on_all_complete
        self.on_progress = on_progress

    def remove_processed_file(self, input_file: str) -> None:
        """Remove a processed file from the selected files list."""
        if self.settings._remove_file(input_file):
            logger.info(
                _("Removed processed file from queue: {0}").format(os.path.basename(input_file))
            )

    def force_cleanup(self) -> None:
        """Force cleanup of all resources and stop processing.

        Returns at once: it signals the backend to stop, so the GTK main
        thread stays responsive.
        The processing thread will exit on its own after finishing the
        current page.
        """
        self._stop_requested = True

        # Signal the backend to stop between pages
        with self._engine_lock:
            if self._current_engine is not None:
                self._current_engine.cancel()
                logger.info("Cancelled the current OCR job")

        self._is_processing = False
        self._processing_started = False

        # A cancelled run must not call back into a page the user has left.
        self.on_file_complete = None
        self.on_all_complete = None
        self.on_progress = None

        logger.info("OCR processor cleanup completed (non-blocking)")

    def is_processing(self) -> bool:
        """Check if processing is currently active."""
        return self._is_processing

    def has_active_worker(self) -> bool:
        """Return whether a previous processing thread still owns the processor."""
        with self._run_lock:
            return self._processing_thread is not None and self._processing_thread.is_alive()

    def run_when_idle(self, callback: Callable[[], None]) -> None:
        """Run a callback after the current worker releases shared state."""
        with self._run_lock:
            if self._processing_thread is not None and self._processing_thread.is_alive():
                self._idle_callbacks.append(callback)
                return
        callback()

    def has_resumable_session(self) -> bool:
        """Check if there's a previous incomplete session that can be resumed.

        Returns:
            True if an incomplete session exists with pending files
        """
        return self.checkpoint_manager.has_incomplete_session()

    def get_resumable_session_info(self) -> dict[str, Any] | None:
        """Get information about a resumable session.

        Returns:
            Dictionary with session info, or None if no session to resume
        """
        return self.checkpoint_manager.get_incomplete_session_info()

    def resume_previous_session(self) -> bool:
        """Resume processing from an incomplete session.

        This restores the list of pending files from the checkpoint and
        optionally restores relevant settings.

        Returns:
            True if session was resumed, False if nothing to resume
        """
        result = self.checkpoint_manager.resume_session()

        if not result:
            return False

        pending_files, settings_snapshot = result

        self.settings.selected_files = list(pending_files)
        restored_modifications = self.checkpoint_manager.get_file_modifications()
        self.settings.file_modifications = {
            path: modifications
            for path, modifications in restored_modifications.items()
            if path in pending_files
        }
        # A generated input names its output after the person's file, and
        # this process now owns the temporary file it was converted into.
        restored_originals = self.checkpoint_manager.get_original_file_paths()
        self.settings.original_file_paths.clear()
        for path, original in restored_originals.items():
            if path in pending_files:
                self.settings.original_file_paths[path] = original
                track_file(path)

        # Restore settings from snapshot if available
        if settings_snapshot:
            if "dpi" in settings_snapshot:
                self.settings.dpi = settings_snapshot["dpi"]
            if "destination_folder" in settings_snapshot:
                self.settings.destination_folder = settings_snapshot["destination_folder"]
            if "save_in_same_folder" in settings_snapshot:
                self.settings.save_in_same_folder = settings_snapshot["save_in_same_folder"]

        logger.info(f"Resumed session with {len(pending_files)} pending files")
        return True

    def discard_previous_session(self) -> bool:
        """Discard a previous incomplete session.

        Returns:
            True if session was discarded
        """
        return self.checkpoint_manager.discard_session()
