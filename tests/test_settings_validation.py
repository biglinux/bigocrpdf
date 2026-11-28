"""Behavioral contracts for the flat OcrSettings API."""

import errno
import json
import os
from dataclasses import fields
from pathlib import Path

import pytest

from bigocrpdf.services import settings as settings_module
from bigocrpdf.services.ocr.config import (
    DEFAULT_DETECTION_FULL_RESOLUTION,
    DEFAULT_ENABLE_BILEVEL_COMPRESSION,
    DEFAULT_FORCE_BILEVEL_COMPRESSION,
    DEFAULT_PAGE_LAYOUT,
    OCRConfig,
)
from bigocrpdf.services.settings import OcrSettings
from bigocrpdf.utils import config_manager as config_manager_module
from bigocrpdf.utils.config_manager import ConfigManager
from bigocrpdf.utils.i18n import describe_error


@pytest.fixture
def settings_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, ConfigManager]]:
    """Isolate the JSON settings."""
    config_path = tmp_path / "settings.json"
    monkeypatch.setattr(config_manager_module, "LEGACY_PATHS", {})

    managers = {"current": ConfigManager(str(config_path))}
    monkeypatch.setattr(
        settings_module,
        "get_config_manager",
        lambda: managers["current"],
    )
    return config_path, managers


def test_settings_round_trip_preserves_flat_owner_values(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    config_path, managers = settings_environment
    output_dir = tmp_path / "output"
    settings = OcrSettings()
    settings.pdf_suffix = "searchable"
    settings.md_include_front_matter = True
    settings.md_open_after_export = True
    settings.page_layout = "two-pages"
    settings.enable_bilevel_compression = True
    settings.force_bilevel_compression = True
    settings.detection_full_resolution = True
    settings.use_gpu = False
    settings.enable_deskew = False
    settings.quick_start_mode = False

    settings.save_settings(str(output_dir), save_in_same_folder=True)

    managers["current"] = ConfigManager(str(config_path))
    reloaded = OcrSettings()

    assert reloaded.destination_folder == str(output_dir)
    assert reloaded.save_in_same_folder is True
    assert reloaded.pdf_suffix == "searchable"
    assert reloaded.md_include_front_matter is True
    assert reloaded.md_open_after_export is True
    assert reloaded.page_layout == "two-pages"
    assert reloaded.enable_bilevel_compression is True
    assert reloaded.force_bilevel_compression is True
    assert reloaded.detection_full_resolution is True
    assert reloaded.use_gpu is False
    assert reloaded._snapshot_ocr_config().use_gpu is False
    assert reloaded.enable_deskew is False
    assert reloaded.quick_start_mode is False


def test_first_run_uses_versioned_same_folder_default(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    settings = OcrSettings()

    assert settings.save_in_same_folder is True


def _refuse_settings_writes(monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    error = OSError(errno.EROFS, "Read-only file system", str(config_path))

    def refuse(_manager: ConfigManager, _config: object) -> None:
        raise error

    monkeypatch.setattr(ConfigManager, "_write_config_file", refuse)


def test_unsaved_first_run_still_loads(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, managers = settings_environment
    config_path.unlink()
    _refuse_settings_writes(monkeypatch, config_path)
    managers["current"] = ConfigManager(str(config_path))

    settings = OcrSettings()

    assert settings.save_in_same_folder is True
    assert settings.save_error == f"Read-only file system: {config_path}"
    assert not config_path.exists()


def test_unsaved_edits_survive_load_settings(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, _managers = settings_environment
    settings = OcrSettings()
    settings._config.set("rapidocr.box_thresh", 0.7, save_immediately=False)
    _refuse_settings_writes(monkeypatch, config_path)

    settings.load_settings()

    assert settings.box_thresh == 0.7
    assert settings.save_error == f"Read-only file system: {config_path}"


@pytest.mark.parametrize(
    ("key", "stored", "attribute", "expected"),
    [
        ("rapidocr.use_gpu", "no", "use_gpu", settings_module.DEFAULT_USE_GPU),
        ("rapidocr.use_gpu", 1, "use_gpu", settings_module.DEFAULT_USE_GPU),
        ("rapidocr.dpi", "high", "dpi", settings_module.DEFAULT_DPI),
        ("rapidocr.dpi", True, "dpi", settings_module.DEFAULT_DPI),
        ("rapidocr.box_thresh", "0.7", "box_thresh", settings_module.DEFAULT_BOX_THRESH),
        ("rapidocr.box_thresh", 1, "box_thresh", 1),
        ("rapidocr.dpi", 450, "dpi", 450),
    ],
)
def test_persisted_setting_type_checked(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    key: str,
    stored: object,
    attribute: str,
    expected: object,
) -> None:
    config_path, _managers = settings_environment
    ConfigManager(str(config_path)).set(key, stored)

    settings = OcrSettings()

    assert getattr(settings, attribute) == expected
    assert type(getattr(settings, attribute)) is type(expected)


def test_load_settings_refreshes_preferences_written_by_other_process(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    config_path, _managers = settings_environment
    settings = OcrSettings()
    external = ConfigManager(str(config_path))
    external.set("rapidocr.box_thresh", 0.7)

    settings.load_settings()

    assert settings.box_thresh == 0.7
    assert settings._snapshot_ocr_config().box_thresh == 0.7


def test_reset_to_defaults_reinitializes_owners_and_preserves_queue(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    input_pdf = tmp_path / "input.pdf"
    input_pdf.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(input_pdf)]) == 1
    settings.pdf_suffix = "custom"
    settings.md_include_front_matter = True
    settings.page_layout = "custom-layout"
    settings.detection_full_resolution = not DEFAULT_DETECTION_FULL_RESOLUTION
    settings.save_settings(str(tmp_path), save_in_same_folder=False)

    settings.reset_to_defaults()

    assert settings.selected_files == [str(input_pdf)]
    assert settings.pdf_suffix == "ocr"
    assert settings.save_in_same_folder is True
    assert settings.md_include_front_matter is False
    assert settings.page_layout == DEFAULT_PAGE_LAYOUT
    assert settings.enable_bilevel_compression is DEFAULT_ENABLE_BILEVEL_COMPRESSION
    assert settings.force_bilevel_compression is DEFAULT_FORCE_BILEVEL_COMPRESSION
    assert settings.detection_full_resolution is DEFAULT_DETECTION_FULL_RESOLUTION


def test_failed_reset_names_its_cause(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, _managers = settings_environment
    settings = OcrSettings()
    settings.pdf_suffix = "custom"
    _refuse_settings_writes(monkeypatch, config_path)

    with pytest.raises(OSError) as raised:
        settings.reset_to_defaults()

    assert describe_error(raised.value) == f"Read-only file system: {config_path}"

    assert settings.pdf_suffix == "custom"
    assert settings.save_error is None
    monkeypatch.undo()
    settings.reset_to_defaults()
    assert settings.save_error is None


def _unreadable_file(config_path: Path) -> Path:
    config_path.chmod(0o000)
    return config_path


def _file_in_place_of_folder(config_path: Path) -> Path:
    blocker = config_path.parent / "config"
    blocker.write_text("", encoding="utf-8")
    return blocker / "bigocrpdf" / "settings.json"


def _folder_in_place_of_file(config_path: Path) -> Path:
    config_path.unlink()
    config_path.mkdir()
    return config_path


@pytest.mark.parametrize(
    "make_unreachable", [_unreadable_file, _file_in_place_of_folder, _folder_in_place_of_file]
)
def test_unreachable_settings_open_with_defaults(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    make_unreachable,
) -> None:
    config_path, managers = settings_environment
    managers["current"].set("output.suffix", "searchable")
    unreachable = make_unreachable(config_path)
    try:
        managers["current"] = ConfigManager(str(unreachable))

        settings = OcrSettings()
        settings.pdf_suffix = "edited"

        assert settings.pdf_suffix == "edited"
        assert settings._save_all_settings() is False
        assert settings.save_error is not None
    finally:
        config_path.chmod(0o700 if config_path.is_dir() else 0o600)
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8"))["output"]["suffix"] == (
            "searchable"
        )


def test_retry_after_unreadable_file_keeps_saved_settings(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    config_path, managers = settings_environment
    saved = {
        "version": 1,
        "output": {"suffix": "ocr", "max_file_size_mb": 7},
        "rapidocr": {"dpi": 600, "use_gpu": False},
        "odf_export": {"include_images": False},
    }
    config_path.write_text(json.dumps(saved), encoding="utf-8")
    config_path.chmod(0o000)
    try:
        managers["current"] = ConfigManager(str(config_path))
        settings = OcrSettings()
        assert settings.save_error == f"Permission denied: {config_path}"
        assert settings.dpi == settings_module.DEFAULT_DPI
        settings.pdf_suffix = "searchable"
        assert settings._save_all_settings() is False
    finally:
        config_path.chmod(0o600)

    # Try Again, once the person has fixed the file.
    assert settings._save_all_settings() is True

    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["rapidocr"] == {"dpi": 600, "use_gpu": False}
    assert persisted["output"]["max_file_size_mb"] == 7
    assert persisted["output"]["suffix"] == "searchable"
    assert persisted["odf_export"] == {"include_images": False}
    assert (settings.dpi, settings.use_gpu, settings.max_file_size_mb) == (600, False, 7)
    assert settings.odf_include_images is False
    assert settings.pdf_suffix == "searchable"
    assert settings.save_error is None


def test_save_keeps_values_another_process_saved_since(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    config_path, _managers = settings_environment
    settings = OcrSettings()
    ConfigManager(str(config_path)).set("rapidocr.dpi", 600)
    settings.pdf_suffix = "searchable"
    settings.box_thresh = 0.6

    assert settings._save_all_settings()

    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["rapidocr"]["dpi"] == 600
    assert persisted["rapidocr"]["box_thresh"] == 0.6
    assert persisted["output"]["suffix"] == "searchable"


def test_setting_returned_to_its_loaded_value_is_saved(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    config_path, _managers = settings_environment
    settings = OcrSettings()
    settings.dpi = 450
    assert settings._save_all_settings()

    settings.dpi = settings_module.DEFAULT_DPI
    assert settings._save_all_settings()

    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["rapidocr"]["dpi"] == settings_module.DEFAULT_DPI


def test_reset_to_defaults_keeps_the_queue_and_the_run_results(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    queued = tmp_path / "queued.pdf"
    queued.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(queued)]) == 1
    settings.original_file_paths = {str(queued): str(tmp_path / "photo.png")}
    settings.file_modifications = {str(queued): {"rotation": 90}}
    settings.processed_files = [str(tmp_path / "done-ocr.pdf")]
    settings.extracted_text = {str(tmp_path / "done-ocr.pdf"): "text"}
    settings.result_notes = {str(tmp_path / "done-ocr.pdf"): "note"}
    settings.comparison_results = ["comparison"]
    settings.pdf_suffix = "custom"

    settings.reset_to_defaults()

    assert settings.pdf_suffix == "ocr"
    assert settings.selected_files == [str(queued)]
    assert settings.original_file_paths == {str(queued): str(tmp_path / "photo.png")}
    assert settings.file_modifications == {str(queued): {"rotation": 90}}
    assert settings.processed_files == [str(tmp_path / "done-ocr.pdf")]
    assert settings.extracted_text == {str(tmp_path / "done-ocr.pdf"): "text"}
    assert settings.result_notes == {str(tmp_path / "done-ocr.pdf"): "note"}
    assert settings.comparison_results == ["comparison"]


def test_save_settings_reports_persistence_failure(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    settings = OcrSettings()
    settings._config.save = lambda: False

    assert settings.save_settings(str(tmp_path)) is False
    # The destination applies to this session even though it reached no file.
    assert settings.destination_folder == str(tmp_path)


def test_queue_mutations_drop_the_state_of_removed_entries(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    replacement = tmp_path / "replacement.pdf"
    for path in (first, second, replacement):
        path.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(first), str(second)]) == 2
    settings.file_modifications = {str(first): {"pages": []}, str(second): {"pages": []}}
    settings.original_file_paths = {str(first): "first.png", str(second): "second.png"}

    assert settings._remove_file(str(first)) is True
    assert str(first) not in settings.file_modifications
    assert str(first) not in settings.original_file_paths
    assert settings._replace_file(str(second), str(replacement)) is True
    assert settings.selected_files == [str(replacement)]
    assert str(second) not in settings.file_modifications
    assert settings.original_file_paths == {str(replacement): "second.png"}

    assert settings._clear_files() is True
    assert settings.file_modifications == {}
    assert settings.original_file_paths == {}
    assert settings.selected_files == []


def test_queue_deduplicates_aliases_within_batches(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    alias = tmp_path / "alias.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    alias.symlink_to(source)
    settings = OcrSettings()

    assert settings.add_files([str(alias), str(source), str(alias)]) == 1
    assert settings.selected_files == [str(alias)]


def test_full_processing_reset_clears_all_queue_state(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(source)]) == 1
    settings.file_modifications[str(source)] = {"pages": []}
    settings.original_file_paths[str(source)] = "source.png"

    settings.reset_processing_state(full=True)

    assert settings.selected_files == []
    assert settings.file_modifications == {}
    assert settings.original_file_paths == {}


def test_rejected_generated_file_preserves_existing_queue_ownership(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    generated = tmp_path / "generated.pdf"
    generated.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(generated)]) == 1

    assert not settings._add_generated_file(str(generated), "source.png")
    assert generated.exists()
    assert settings.original_file_paths == {}


def test_invalid_generated_file_is_removed_without_publishing_name(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils import temp_manager

    generated = tmp_path / "generated.txt"
    generated.write_text("temporary", encoding="utf-8")
    temp_manager.track_file(str(generated))
    settings = OcrSettings()

    assert not settings._add_generated_file(str(generated), "source.png")
    assert not generated.exists()
    assert settings.original_file_paths == {}


def test_invalid_untracked_file_is_preserved_when_generation_is_rejected(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    user_file = tmp_path / "user-not-generated.txt"
    user_file.write_text("keep", encoding="utf-8")
    settings = OcrSettings()

    assert not settings._add_generated_file(str(user_file), "source.png")

    assert user_file.read_text(encoding="utf-8") == "keep"
    assert settings.original_file_paths == {}


def test_removing_generated_queue_entry_deletes_only_tracked_input(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils import temp_manager

    generated = tmp_path / "bigocr_merge_owned.pdf"
    generated.write_bytes(b"%PDF-1.4\n")
    temp_manager.track_file(str(generated))
    settings = OcrSettings()
    assert settings._add_generated_file(str(generated), str(tmp_path / "source.pdf"))

    assert settings._remove_file(str(generated))

    assert not generated.exists()
    assert settings.original_file_paths == {}


def test_removing_queue_entry_preserves_untracked_file_despite_generated_name(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    user_file = tmp_path / "bigocr_merge_user_document.pdf"
    user_file.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(user_file)]) == 1
    settings.original_file_paths = {str(user_file): str(tmp_path / "source.pdf")}

    assert settings._remove_file(str(user_file))

    assert user_file.read_bytes() == b"%PDF-1.4\n"
    assert settings.original_file_paths == {}


def test_partial_batch_releases_success_and_preserves_pending_generated_input(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils import temp_manager

    successful = tmp_path / "successful-generated.pdf"
    pending = tmp_path / "pending-generated.pdf"
    for path in (successful, pending):
        path.write_bytes(b"%PDF-1.4\n")
        temp_manager.track_file(str(path))
    settings = OcrSettings()
    assert settings._add_generated_file(str(successful), "successful.png")
    assert settings._add_generated_file(str(pending), "pending.png")

    assert settings._remove_file(str(successful))

    assert not successful.exists()
    assert pending.exists()
    assert settings.selected_files == [str(pending)]
    assert settings.original_file_paths == {str(pending): "pending.png"}

    assert settings._remove_file(str(pending))


def test_replacing_generated_entry_releases_only_previous_tracked_file(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils import temp_manager

    first = tmp_path / "first-generated.pdf"
    replacement = tmp_path / "replacement-generated.pdf"
    for path in (first, replacement):
        path.write_bytes(b"%PDF-1.4\n")
        temp_manager.track_file(str(path))
    settings = OcrSettings()
    assert settings._add_generated_file(str(first), "original.png")

    assert settings._replace_file(str(first), str(replacement))

    assert not first.exists()
    assert replacement.exists()
    assert settings.selected_files == [str(replacement)]
    assert settings.original_file_paths == {str(replacement): "original.png"}

    assert settings._remove_file(str(replacement))


def test_move_file_reorders_the_queue(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    files = [tmp_path / f"{name}.pdf" for name in ("first", "second", "third")]
    for file_path in files:
        file_path.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    assert settings.add_files([str(file_path) for file_path in files]) == 3

    assert settings._move_file(0, 2)

    expected = [str(files[1]), str(files[2]), str(files[0])]
    assert settings.selected_files == expected


def test_clear_removes_only_tracked_generated_inputs(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils import temp_manager

    generated = tmp_path / "generated.pdf"
    user_file = tmp_path / "user.pdf"
    for path in (generated, user_file):
        path.write_bytes(b"%PDF-1.4\n")
    temp_manager.track_file(str(generated))
    settings = OcrSettings()
    assert settings.add_files([str(user_file)]) == 1
    assert settings._add_generated_file(str(generated), "source.png")

    assert settings._clear_files()

    assert not generated.exists()
    assert user_file.exists()
    assert settings.selected_files == []
    assert settings.original_file_paths == {}


def test_snapshot_passes_shared_preferences(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    settings = OcrSettings()
    shared = {item.name for item in fields(OCRConfig)} & settings_module._PERSISTED_SETTINGS.keys()
    for name in shared:
        setattr(settings, name, ("marked", name))
    settings.parallel_workers = 7

    config = settings._snapshot_ocr_config()

    assert {name: getattr(config, name) for name in shared} == {
        name: ("marked", name) for name in shared
    }
    assert config.workers == 7


def test_page_layout_set_by_the_editor_survives_main_window_save(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
) -> None:
    config_path, managers = settings_environment
    settings = OcrSettings()

    # The PDF editor writes the shared configuration of the same process.
    managers["current"].set("output.page_layout", "two_page", save_immediately=True)

    assert settings._snapshot_ocr_config().page_layout == "two_page"
    assert settings._save_all_settings()
    assert ConfigManager(str(config_path)).get("output.page_layout") == "two_page"


def test_queue_refuses_an_image_file(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"png")
    settings = OcrSettings()

    assert settings.add_files([str(image)]) == 0
    assert settings.selected_files == []


def test_queue_changes_write_nothing_to_the_config_folder(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    queued = inputs / "queued.pdf"
    queued.write_bytes(b"%PDF-1.4\n")
    settings = OcrSettings()
    tmp_path.chmod(0o500)
    try:
        assert settings.add_files([str(queued)]) == 1
        assert settings._remove_file(str(queued))
    finally:
        tmp_path.chmod(0o700)
    assert settings.selected_files == []


def test_generated_input_destination_is_original_folder(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    photos, scratch = tmp_path / "photos", tmp_path / "scratch"
    photos.mkdir()
    scratch.mkdir()
    generated = scratch / "bigocrpdf_images_1.pdf"
    generated.write_bytes(b"%PDF-1.7\n")
    settings = OcrSettings()
    settings.destination_folder = ""

    assert settings._add_generated_file(str(generated), str(photos / "receipt.png")) is True

    assert settings.destination_folder == str(photos)
    settings.reset_to_defaults()
    assert settings.destination_folder == str(photos)


def test_queue_takes_only_regular_files(
    settings_environment: tuple[Path, dict[str, ConfigManager]], tmp_path: Path
) -> None:
    document = tmp_path / "scan.pdf"
    document.write_bytes(b"%PDF-1.7\n")
    folder = tmp_path / "folder.pdf"
    folder.mkdir()
    fifo = tmp_path / "fifo.pdf"
    os.mkfifo(fifo)
    settings = OcrSettings()

    added = settings.add_files([str(folder), str(fifo), str(document)])

    assert added == 1
    assert settings.selected_files == [str(document)]


def test_generated_pdf_keeps_its_images(
    settings_environment: tuple[Path, dict[str, ConfigManager]],
    tmp_path: Path,
) -> None:
    from bigocrpdf.utils import temp_manager

    merged = tmp_path / "bigocr_images_merged.pdf"
    merged.write_bytes(b"%PDF-1.4\n")
    temp_manager.track_file(str(merged))
    images = [str(tmp_path / f"page{number}.png") for number in (1, 2, 3)]
    settings = OcrSettings()

    assert settings._add_generated_file(str(merged), images[0], images)
    assert settings.generated_sources == {str(merged): tuple(images)}

    replacement = tmp_path / "edited.pdf"
    replacement.write_bytes(b"%PDF-1.4\n")
    assert settings._replace_file(str(merged), str(replacement))
    assert settings.generated_sources == {str(replacement): tuple(images)}

    assert settings._remove_file(str(replacement))
    assert settings.generated_sources == {}


@pytest.mark.parametrize(
    ("name", "kind", "images", "queued"),
    (
        ("scan.pdf", "file", False, True),
        ("SCAN.PDF", "file", False, True),
        ("photo.png", "file", True, True),
        ("photo.png", "file", False, False),
        ("notes.txt", "file", True, False),
        ("folder.pdf", "directory", False, False),
        ("pipe.png", "fifo", True, False),
        ("missing.pdf", "missing", False, False),
        ("", "missing", True, False),
    ),
)
def test_queue_takes_regular_pdfs_and_images(
    tmp_path: Path, name: str, kind: str, images: bool, queued: bool
) -> None:
    from bigocrpdf.services.settings import is_queueable_file

    path = tmp_path / name if name else None
    if path is not None and kind == "file":
        path.write_bytes(b"content")
    elif path is not None and kind == "directory":
        path.mkdir()
    elif path is not None and kind == "fifo":
        os.mkfifo(path)

    assert is_queueable_file(str(path) if path else "", images=images) is queued
