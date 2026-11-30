"""Application settings, queue state, and persistence."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import fields
from typing import Any

from bigocrpdf.services.ocr.config import (
    DEFAULT_AUTO_DETECT_QUALITY,
    DEFAULT_BOX_THRESH,
    DEFAULT_DETECTION_FULL_RESOLUTION,
    DEFAULT_DPI,
    DEFAULT_ENABLE_AUTO_BRIGHTNESS,
    DEFAULT_ENABLE_AUTO_CONTRAST,
    DEFAULT_ENABLE_BASELINE_DEWARP,
    DEFAULT_ENABLE_BILEVEL_COMPRESSION,
    DEFAULT_ENABLE_BORDER_CLEAN,
    DEFAULT_ENABLE_DENOISE,
    DEFAULT_ENABLE_DESKEW,
    DEFAULT_ENABLE_ORIENTATION_DETECTION,
    DEFAULT_ENABLE_PERSPECTIVE_CORRECTION,
    DEFAULT_ENABLE_PREPROCESSING,
    DEFAULT_ENABLE_SCANNER_EFFECT,
    DEFAULT_ENABLE_VINTAGE_LOOK,
    DEFAULT_FORCE_BILEVEL_COMPRESSION,
    DEFAULT_IMAGE_EXPORT_FORMAT,
    DEFAULT_IMAGE_EXPORT_QUALITY,
    DEFAULT_MAX_FILE_SIZE_MB,
    DEFAULT_PAGE_LAYOUT,
    DEFAULT_SCANNER_EFFECT_STRENGTH,
    DEFAULT_TEXT_SCORE_THRESHOLD,
    DEFAULT_USE_GPU,
    DEFAULT_VINTAGE_BW,
    DEFAULT_WORKERS,
    OCRConfig,
    OutputNote,
)
from bigocrpdf.utils.config_manager import DEFAULT_CONFIG, get_config_manager
from bigocrpdf.utils.i18n import _, display_text, ngettext
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import is_image_file

DEFAULT_SUFFIX = "ocr"


def is_queueable_file(file_path: str, *, images: bool = False) -> bool:
    """Whether the queue takes ``file_path``: an existing regular PDF or, with
    ``images``, an image it turns into one. The log says why when not."""
    if not file_path:
        logger.warning(_("Empty file path provided"))
        return False
    if not (file_path.lower().endswith(".pdf") or (images and is_image_file(file_path))):
        logger.warning(_("Unsupported file type: {0}").format(file_path))
        return False
    # A directory or a FIFO named like a PDF would fail or block the run.
    if not os.path.isfile(file_path):
        logger.warning(_("Not an existing regular file: {0}").format(file_path))
        return False
    return True


DEFAULT_DATE_FORMAT = {"year": 1, "month": 2, "day": 3}


# Flat attributes remain the compatibility API, but each persisted preference is
# declared once instead of repeated across initialization, loading, and saving.
_PERSISTED_SETTINGS: dict[str, tuple[str, Any]] = {
    "replace_existing_ocr": ("ocr.replace_existing_ocr", False),
    "enhance_embedded_images": ("ocr.enhance_embedded_images", False),
    "pdf_suffix": ("output.suffix", DEFAULT_SUFFIX),
    "use_original_filename": ("output.use_original_filename", False),
    "overwrite_existing": ("output.overwrite_existing", False),
    "save_in_same_folder": (
        "output.save_in_same_folder",
        DEFAULT_CONFIG["output"]["save_in_same_folder"],
    ),
    "destination_folder": ("output.destination_folder", ""),
    "include_date": ("date.include_date", False),
    "include_year": ("date.include_year", False),
    "include_month": ("date.include_month", False),
    "include_day": ("date.include_day", False),
    "include_time": ("date.include_time", False),
    "date_format_order": ("date.format_order", DEFAULT_DATE_FORMAT),
    "save_txt": ("text_extraction.save_txt", False),
    "separate_txt_folder": ("text_extraction.separate_folder", False),
    "txt_folder": ("text_extraction.txt_folder", ""),
    "save_odf": ("odf_export.save_odf", False),
    "odf_include_images": ("odf_export.include_images", True),
    "odf_open_after_export": ("odf_export.open_after_export", False),
    "md_include_front_matter": ("md_export.include_front_matter", False),
    "md_open_after_export": ("md_export.open_after_export", False),
    "dpi": ("rapidocr.dpi", DEFAULT_DPI),
    "enable_preprocessing": ("rapidocr.enable_preprocessing", DEFAULT_ENABLE_PREPROCESSING),
    "enable_deskew": ("rapidocr.enable_deskew", DEFAULT_ENABLE_DESKEW),
    "enable_baseline_dewarp": (
        "rapidocr.enable_baseline_dewarp",
        DEFAULT_ENABLE_BASELINE_DEWARP,
    ),
    "enable_perspective_correction": (
        "rapidocr.enable_perspective_correction",
        DEFAULT_ENABLE_PERSPECTIVE_CORRECTION,
    ),
    "enable_orientation_detection": (
        "rapidocr.enable_orientation_detection",
        DEFAULT_ENABLE_ORIENTATION_DETECTION,
    ),
    "enable_auto_contrast": ("rapidocr.enable_auto_contrast", DEFAULT_ENABLE_AUTO_CONTRAST),
    "enable_auto_brightness": (
        "rapidocr.enable_auto_brightness",
        DEFAULT_ENABLE_AUTO_BRIGHTNESS,
    ),
    "enable_denoise": ("rapidocr.enable_denoise", DEFAULT_ENABLE_DENOISE),
    "enable_scanner_effect": (
        "rapidocr.enable_scanner_effect",
        DEFAULT_ENABLE_SCANNER_EFFECT,
    ),
    "scanner_effect_strength": (
        "rapidocr.scanner_effect_strength",
        DEFAULT_SCANNER_EFFECT_STRENGTH,
    ),
    "enable_border_clean": ("rapidocr.enable_border_clean", DEFAULT_ENABLE_BORDER_CLEAN),
    "enable_vintage_look": ("rapidocr.enable_vintage_look", DEFAULT_ENABLE_VINTAGE_LOOK),
    "vintage_bw": ("rapidocr.vintage_bw", DEFAULT_VINTAGE_BW),
    "text_score_threshold": (
        "rapidocr.text_score_threshold",
        DEFAULT_TEXT_SCORE_THRESHOLD,
    ),
    "box_thresh": ("rapidocr.box_thresh", DEFAULT_BOX_THRESH),
    "detection_full_resolution": (
        "rapidocr.detection_full_resolution",
        DEFAULT_DETECTION_FULL_RESOLUTION,
    ),
    "use_gpu": ("rapidocr.use_gpu", DEFAULT_USE_GPU),
    "image_export_format": ("image_export.format", DEFAULT_IMAGE_EXPORT_FORMAT),
    "image_export_quality": ("image_export.quality", DEFAULT_IMAGE_EXPORT_QUALITY),
    "image_export_preserve_original": ("image_export.preserve_original", True),
    "auto_detect_quality": ("image_export.auto_detect_quality", DEFAULT_AUTO_DETECT_QUALITY),
    "convert_to_pdfa": ("output.convert_to_pdfa", True),
    "max_file_size_mb": ("output.max_file_size_mb", DEFAULT_MAX_FILE_SIZE_MB),
    "enable_bilevel_compression": (
        "output.enable_bilevel_compression",
        DEFAULT_ENABLE_BILEVEL_COMPRESSION,
    ),
    "force_bilevel_compression": (
        "output.force_bilevel_compression",
        DEFAULT_FORCE_BILEVEL_COMPRESSION,
    ),
    "quick_start_mode": ("ui.quick_start_mode", True),
}

_PAGE_LAYOUT_KEY = "output.page_layout"


class OcrSettings:
    """Flat application settings and transient document state."""

    destination_folder: str
    save_in_same_folder: bool
    pdf_suffix: str
    use_original_filename: bool
    overwrite_existing: bool
    include_date: bool
    include_year: bool
    include_month: bool
    include_day: bool
    include_time: bool
    date_format_order: dict[str, int]
    save_txt: bool
    separate_txt_folder: bool
    txt_folder: str
    save_odf: bool
    odf_include_images: bool
    odf_open_after_export: bool
    md_include_front_matter: bool
    md_open_after_export: bool
    image_export_format: str
    image_export_quality: int
    image_export_preserve_original: bool
    auto_detect_quality: bool
    convert_to_pdfa: bool
    max_file_size_mb: int
    enable_bilevel_compression: bool
    force_bilevel_compression: bool
    dpi: int
    enable_preprocessing: bool
    enable_deskew: bool
    enable_baseline_dewarp: bool
    enable_perspective_correction: bool
    enable_orientation_detection: bool
    enable_auto_contrast: bool
    enable_auto_brightness: bool
    enable_denoise: bool
    enable_scanner_effect: bool
    scanner_effect_strength: float
    enable_border_clean: bool
    enable_vintage_look: bool
    vintage_bw: bool
    text_score_threshold: float
    box_thresh: float
    detection_full_resolution: bool
    use_gpu: bool
    replace_existing_ocr: bool
    enhance_embedded_images: bool
    quick_start_mode: bool

    def __init__(self) -> None:
        self.selected_files: list[str] = []
        self.processed_files: list[str] = []
        self.original_file_paths: dict[str, str] = {}
        # Every image a queued PDF was made from, which counts as queued with it.
        self.generated_sources: dict[str, tuple[str, ...]] = {}
        # The temporary PNG of each pasted image, and the file its output is named after.
        self._pasted_image_names: dict[str, str] = {}
        self.file_modifications: dict[str, dict[str, Any]] = {}

        self.parallel_workers = DEFAULT_WORKERS
        for attribute, (_key, default) in _PERSISTED_SETTINGS.items():
            setattr(self, attribute, deepcopy(default))

        self._config = get_config_manager()

        # Attributes that stay directly on OcrSettings (cross-cutting / transient)
        self.extracted_text: dict[str, str] = {}
        self.comparison_results: list[Any] = []
        # Output file -> what the person should know about it.
        self.result_notes: dict[str, list[OutputNote]] = {}

        self.load_settings()

    def load_settings(self) -> None:
        """Load all settings from JSON configuration; a file that cannot be read
        leaves the settings in memory, with the cause in ``save_error``."""
        self._config.reload()
        self._load_persisted_settings()
        self.file_modifications = {}
        logger.info("Settings loaded from JSON configuration")

    def _snapshot_ocr_config(self) -> OCRConfig:
        """Snapshot the persisted OCR preferences for one processing request.

        Every persisted setting named like an OCRConfig field passes through, so a new
        preference reaches OCR by being named like its field.
        """
        shared = {item.name for item in fields(OCRConfig)} & _PERSISTED_SETTINGS.keys()
        return OCRConfig(
            **{name: getattr(self, name) for name in sorted(shared)},
            page_layout=self.page_layout,
            workers=self.parallel_workers,
        )

    @property
    def page_layout(self) -> str:
        """The viewer page layout. The PDF editor sets it too, in its own
        window, so it is read from the configuration rather than kept here."""
        return self._config.get(_PAGE_LAYOUT_KEY, DEFAULT_PAGE_LAYOUT, str)

    @page_layout.setter
    def page_layout(self, layout: str) -> None:
        self._config.set(_PAGE_LAYOUT_KEY, layout, save_immediately=False)

    def _load_persisted_settings(self) -> None:
        for attribute, (key, default) in _PERSISTED_SETTINGS.items():
            value = self._config.get(key)
            # Types compare exactly because bool is an int; a float setting accepts an int.
            if type(value) is not type(default) and not (
                type(default) is float and type(value) is int
            ):
                if value is not None:
                    logger.warning(f"Ignoring setting {key}: {type(value).__name__} value")
                value = deepcopy(default)
            setattr(self, attribute, value)
        # What the configuration holds for each attribute: a save writes only
        # the attributes that differ, so a value never edited here never
        # replaces a newer one another process saved.
        self._persisted_values = {
            attribute: deepcopy(getattr(self, attribute)) for attribute in _PERSISTED_SETTINGS
        }
        # Loaded while the file could not be read or lagged behind memory: the
        # first save that reaches the file loads what it holds.
        self._loaded_before_sync = self._config.save_error is not None
        if not self.destination_folder:
            self._initialize_destination_folder()

    def add_files(self, file_paths: list[str]) -> int:
        """Add files to the selected files list

        Args:
            file_paths: List of file paths to add

        Returns:
            Number of files successfully added
        """
        if not file_paths:
            return 0

        logger.info(
            ngettext(
                "Attempting to add {count} file",
                "Attempting to add {count} files",
                len(file_paths),
            ).format(count=len(file_paths))
        )

        # Filter and collect the PDFs not queued yet
        valid_files = self._filter_valid_files(file_paths)

        if valid_files:
            self.selected_files.extend(valid_files)

            # Only initialize destination if it's not already set by the user
            if not self.destination_folder:
                self._initialize_destination_folder()

            logger.info(
                ngettext(
                    "Successfully added {count} file",
                    "Successfully added {count} files",
                    len(valid_files),
                ).format(count=len(valid_files))
            )
        else:
            logger.warning(_("No valid files were found to add"))

        return len(valid_files)

    def _name_pasted_image(self, png_path: str, original_path: str) -> None:
        """Name the output of the image pasted into the temporary *png_path*
        after *original_path*, a file that need not exist."""
        self._pasted_image_names[png_path] = original_path

    def _add_generated_file(
        self, file_path: str, original_path: str, sources: Sequence[str] = ()
    ) -> bool:
        """Queue a generated PDF and publish its display-name source atomically,
        with the ``sources`` it was made from."""
        was_queued = any(
            os.path.realpath(queued_path) == os.path.realpath(file_path)
            for queued_path in self.selected_files
        )
        # Recorded first: the default destination is the folder of the person's file.
        previous_original = self.original_file_paths.get(file_path)
        self.original_file_paths[file_path] = self._pasted_image_names.pop(
            original_path, original_path
        )
        if self.add_files([file_path]) != 1:
            if previous_original is None:
                self.original_file_paths.pop(file_path)
            else:
                self.original_file_paths[file_path] = previous_original
            if not was_queued:
                from bigocrpdf.utils.temp_manager import remove_tracked_file

                remove_tracked_file(file_path)
            return False
        self.generated_sources[file_path] = tuple(sources)
        return True

    def _remove_file(self, file_path: str) -> bool:
        """Remove a queued file and all state owned by that queue entry."""
        was_generated = file_path in self.original_file_paths
        try:
            self.selected_files.remove(file_path)
        except ValueError:
            return False
        self.file_modifications.pop(file_path, None)
        self.original_file_paths.pop(file_path, None)
        self.generated_sources.pop(file_path, None)
        if was_generated:
            from bigocrpdf.utils.temp_manager import remove_tracked_file

            remove_tracked_file(file_path)
        return True

    def _replace_file(self, file_path: str, replacement_path: str) -> bool:
        """Replace an edited queue entry with its materialized PDF."""
        try:
            index = self.selected_files.index(file_path)
        except ValueError:
            return False
        was_generated = file_path in self.original_file_paths
        self.selected_files[index] = replacement_path
        original_path = self.original_file_paths.pop(file_path, file_path)
        self.original_file_paths[replacement_path] = original_path
        if file_path in self.generated_sources:
            self.generated_sources[replacement_path] = self.generated_sources.pop(file_path)
        self.file_modifications.pop(file_path, None)
        if was_generated and replacement_path != file_path:
            from bigocrpdf.utils.temp_manager import remove_tracked_file

            remove_tracked_file(file_path)
        return True

    def _move_file(self, source_index: int, target_index: int) -> bool:
        """Move a queued file; False when either index is out of range or they are equal."""
        file_count = len(self.selected_files)
        if (
            source_index == target_index
            or not 0 <= source_index < file_count
            or not 0 <= target_index < file_count
        ):
            return False

        file_path = self.selected_files.pop(source_index)
        self.selected_files.insert(target_index, file_path)
        return True

    def _clear_files(self) -> bool:
        """Clear the queue and all state owned by its entries."""
        had_queue_state = bool(
            self.selected_files or self.file_modifications or self.original_file_paths
        )
        if not had_queue_state:
            return False
        generated_files = tuple(self.original_file_paths)
        self.selected_files.clear()
        self.file_modifications.clear()
        self.original_file_paths.clear()
        self.generated_sources.clear()
        if generated_files:
            from bigocrpdf.utils.temp_manager import remove_tracked_file

            for file_path in generated_files:
                remove_tracked_file(file_path)
        return True

    def _filter_valid_files(self, file_paths: list[str]) -> list[str]:
        """Filter a list of paths to the existing PDFs not queued yet.

        Args:
            file_paths: List of file paths to filter

        Returns:
            List of valid file paths
        """
        valid_files: list[str] = []
        queued_identities = {os.path.realpath(path) for path in self.selected_files}

        for file_path in file_paths:
            # OCR opens every queued file as a PDF: an image is queued as the
            # PDF made from it.
            if not is_queueable_file(file_path):
                continue

            # Skip duplicate filesystem identities, including aliases in this batch.
            identity = os.path.realpath(file_path)
            if identity in queued_identities:
                logger.info(_("File already in list: {0}").format(file_path))
                continue

            # File is valid, add it
            logger.info(_("Adding valid file: {0}").format(file_path))
            valid_files.append(file_path)
            queued_identities.add(identity)

        return valid_files

    def save_settings(self, destination_folder: str, save_in_same_folder: bool = False) -> bool:
        """Set the output destination and save every setting; False when the file
        could not be written, with the cause in ``save_error``."""
        self.destination_folder = destination_folder
        self.save_in_same_folder = save_in_same_folder
        return self._save_all_settings()

    @property
    def save_error(self) -> str | None:
        """Why the settings file lags behind memory or could not be read, until a
        read, save or reset reaches it."""
        return self._config.save_error

    def _save_all_settings(self) -> bool:
        """Save the settings edited since they were loaded; False when the file
        could not be written, with the cause in ``save_error``."""
        for attribute, (key, _default) in _PERSISTED_SETTINGS.items():
            value = getattr(self, attribute)
            if value != self._persisted_values[attribute]:
                self._config.set(key, value, save_immediately=False)
                self._persisted_values[attribute] = deepcopy(value)
        if not self._config.save():
            return False
        if self._loaded_before_sync:
            self._load_persisted_settings()
        logger.debug("All settings saved to JSON configuration")
        return True

    def get_pdf_suffix(self) -> str:
        """Get the formatted PDF suffix with date elements if enabled

        Returns:
            The formatted suffix string for PDF files
        """
        suffix = self.pdf_suffix or DEFAULT_SUFFIX

        # If date inclusion is not enabled, return just the suffix
        if not self.include_date:
            return suffix

        now = time.localtime()

        date_components: list[tuple[int, str]] = []

        if self.include_year:
            date_components.append(
                (
                    self.date_format_order.get("year", 1),
                    f"{now.tm_year}",
                )
            )
        if self.include_month:
            date_components.append(
                (
                    self.date_format_order.get("month", 2),
                    f"{now.tm_mon:02d}",
                )
            )
        if self.include_day:
            date_components.append(
                (
                    self.date_format_order.get("day", 3),
                    f"{now.tm_mday:02d}",
                )
            )

        # Sort components by their position value
        date_components.sort(key=lambda x: x[0])

        # Extract ordered date parts
        date_parts = [component[1] for component in date_components]

        # Add time separately (always comes last)
        if self.include_time:
            date_parts.append(f"{now.tm_hour:02d}{now.tm_min:02d}")

        # If we have date parts, add them to the suffix
        if date_parts:
            date_str = "-".join(date_parts)
            return f"{suffix}-{date_str}"

        # Otherwise just return the suffix
        return suffix

    def _initialize_destination_folder(self) -> None:
        """Initialize the destination folder path based on selected files"""
        if not self.selected_files:
            self.destination_folder = ""
            return

        first_file = self.selected_files[0]
        file_folder = os.path.dirname(self.original_file_paths.get(first_file, first_file))

        # Check if folder is writable, if not use home directory
        if not os.access(file_folder, os.W_OK):
            file_folder = os.path.expanduser("~")

        self.destination_folder = file_folder

    def reset_processing_state(self, *, full: bool = False) -> None:
        """Reset processing-related state for a new OCR run.

        Args:
            full: If True, also clears the file queue and its per-file state.
                  Use ``full=True``
                  when the user cancels processing and returns to the
                  settings page to start from scratch.
        """
        self.processed_files: list[str] = []
        self.comparison_results: list[Any] = []
        self.result_notes = {}

        # Clear extracted text to free memory
        if self.extracted_text:
            text_count = len(self.extracted_text)
            total_chars = sum(len(text) for text in self.extracted_text.values())
            self.extracted_text.clear()
            logger.info(
                f"Cleared {text_count} extracted texts ({total_chars} characters) from memory"
            )

        # Full reset also clears the input file queue
        if full:
            self._clear_files()

        logger.info(_("Processing state reset successfully"))

    def display_name(self, file_path: str) -> str:
        """Return a user-friendly display name for a queued file."""
        original = self.original_file_paths.get(file_path)
        return display_text(os.path.basename(original or file_path))

    def reset_to_defaults(self) -> None:
        """Reset all settings to their default values and save; the file queue
        and the results of the current run stay. Raises OSError, nothing
        changed, when the settings file cannot be written."""
        self._config.reset_to_defaults()
        self._load_persisted_settings()
        logger.info("All settings have been reset to defaults")
