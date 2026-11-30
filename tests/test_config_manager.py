"""Tests for config_manager module."""

import errno
import fcntl
import json
import os
import tempfile
import threading
from pathlib import Path

import pytest

from bigocrpdf import config
from bigocrpdf.utils import config_manager as config_manager_module
from bigocrpdf.utils.config_manager import DEFAULT_CONFIG, ConfigManager


class TestConfigManager:
    def test_default_window_width_and_saved_override(self, tmp_path):
        manager = ConfigManager(str(tmp_path / "config.json"))
        assert manager.get("window.width") == 960

        manager.set("window.width", 820)
        restored = ConfigManager(str(tmp_path / "config.json"))
        assert restored.get("window.width") == 820

    def _make_manager(self, tmp_dir, initial=None):
        path = os.path.join(tmp_dir, "config.json")
        if initial:
            with open(path, "w") as f:
                json.dump(initial, f)
        return ConfigManager(config_path=path)

    def test_get_default_value(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            assert cm.get("nonexistent.key", "fallback") == "fallback"

    def test_set_and_get(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.set("ocr.language", "deu", save_immediately=False)
            assert cm.get("ocr.language") == "deu"

    # A folder whose name is not UTF-8 decodes to surrogates, which UTF-8 refuses.
    @pytest.mark.parametrize("value", ["value123", "/home/ana/Relatórios", "/mnt/relat\udcf3rios"])
    def test_save_and_reload(self, value: str):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "config.json")
            cm = ConfigManager(config_path=path)
            cm.set("test.key", value)
            # Reload from disk
            cm2 = ConfigManager(config_path=path)
            assert cm2.get("test.key") == value

    def test_relative_filename_uses_current_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)

        manager = ConfigManager("settings.json")
        manager.set("ocr.language", "latin")

        assert ConfigManager("settings.json").get("ocr.language") == "latin"

    def test_stale_instances_merge_independent_updates(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        pdf_app = ConfigManager(str(config_path))
        image_app = ConfigManager(str(config_path))

        pdf_app.set("rapidocr.language", "english")
        image_app.set("image_window.width", 1024)

        reloaded = ConfigManager(str(config_path))
        assert reloaded.get("rapidocr.language") == "english"
        assert reloaded.get("image_window.width") == 1024

    def test_reload_observes_another_process_update(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        long_lived = ConfigManager(str(config_path))
        external = ConfigManager(str(config_path))
        external.set("rapidocr.language", "english")

        assert long_lived.get("rapidocr.language") is None
        assert long_lived.reload() is True
        assert long_lived.get("rapidocr.language") == "english"

    def test_reload_read_failure_preserves_memory_and_reports_failure(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        config_path = tmp_path / "settings.json"
        manager = ConfigManager(str(config_path))
        manager.set("rapidocr.language", "english")
        real_read = config_manager_module.read_program_state_bytes

        def fail_config_read(path):
            if Path(path) == config_path:
                raise OSError("temporary read failure")
            return real_read(path)

        monkeypatch.setattr(config_manager_module, "read_program_state_bytes", fail_config_read)

        assert manager.reload() is False
        assert manager.get("rapidocr.language") == "english"
        assert (
            json.loads(config_path.read_text(encoding="utf-8"))["rapidocr"]["language"] == "english"
        )

    def test_nested_key_path(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.set("a.b.c", 42, save_immediately=False)
            assert cm.get("a.b.c") == 42

    def test_default_config_ocr_language_absent(self):
        # Language is omitted from defaults so Settings can
        # auto-detect from system locale on first run; see config_manager
        # DEFAULT_CONFIG and services.settings._load_language_settings.
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            assert cm.get("ocr.language") is None

    def test_load_existing_config(self):
        with tempfile.TemporaryDirectory() as d:
            initial = {"ocr": {"language": "jpn"}}
            cm = self._make_manager(d, initial=initial)
            assert cm.get("ocr.language") == "jpn"

    def test_save_returns_true(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            assert cm.save() is True

    def test_save_error_names_last_failure(self, tmp_path: Path, monkeypatch):
        cm = ConfigManager(config_path=str(tmp_path / "settings.json"))

        error = OSError(errno.ENOSPC, "No space left on device", cm.config_path)

        def refuse(_config):
            raise error

        monkeypatch.setattr(cm, "_write_config_file", refuse)
        assert cm.save() is False
        assert cm.save_error == f"No space left on device: {cm.config_path}"

        monkeypatch.undo()
        assert cm.save() is True
        assert cm.save_error is None

    def test_set_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.set("ocr.language", "fra", save_immediately=False)
            cm.set("ocr.language", "deu", save_immediately=False)
            assert cm.get("ocr.language") == "deu"

    def test_symlinked_settings_are_read_and_saved_through_the_link(self, tmp_path: Path):
        dotfiles = tmp_path / "dotfiles"
        dotfiles.mkdir()
        target = dotfiles / "settings.json"
        target.write_text(json.dumps({"version": 1, "ocr": {"quality": "mine"}}), encoding="utf-8")
        config_path = tmp_path / "settings.json"
        config_path.symlink_to(target)

        manager = ConfigManager(config_path=str(config_path))
        assert manager.get("ocr.quality") == "mine"
        manager.set("ocr.language", "latin")

        assert config_path.is_symlink()
        saved = json.loads(target.read_text(encoding="utf-8"))
        assert saved["ocr"] == {**saved["ocr"], "quality": "mine", "language": "latin"}
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "dotfiles",
            "settings.json",
            "settings.json.lock",
        ]

    def test_settings_link_whose_folder_appears_later_keeps_its_values(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setattr(config_manager_module, "LEGACY_PATHS", {})
        vault = tmp_path / "vault"
        config_path = tmp_path / "settings.json"
        config_path.symlink_to(vault / "settings.json")

        manager = ConfigManager(str(config_path))
        assert manager.save_error is not None
        vault.mkdir()
        mine = {"version": 1, "output": {"suffix": "MINE"}}
        (vault / "settings.json").write_text(json.dumps(mine), encoding="utf-8")

        assert manager.reload() is True
        assert manager.get("output.suffix") == "MINE"
        manager.set("ocr.quality", "best")

        saved = json.loads((vault / "settings.json").read_text(encoding="utf-8"))
        assert saved["output"]["suffix"] == "MINE"
        assert saved["ocr"]["quality"] == "best"
        assert config_path.is_symlink()

    @pytest.mark.parametrize(
        "raw_config",
        [
            "[]",
            "null",
            "42",
            '{"version": "1"}',
            '{"version": 1, "output": []}',
            '{"version": 1, "rapidocr": "fast"}',
            '{"version": 1, "window": {"width": "wide"}}',
        ],
    )
    def test_semantically_invalid_config_is_backed_up_and_replaced(
        self, tmp_path: Path, raw_config: str
    ):
        config_path = tmp_path / "settings.json"
        config_path.write_text(raw_config, encoding="utf-8")

        manager = ConfigManager(config_path=str(config_path))

        assert manager.get("version") == DEFAULT_CONFIG["version"]
        assert manager.get("window.width") == DEFAULT_CONFIG["window"]["width"]
        backups = list(tmp_path.glob("settings.json.corrupt*"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == raw_config
        assert json.loads(config_path.read_text(encoding="utf-8"))["version"] == 1

    def test_undecodable_config_backed_up_verbatim(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        raw_config = b'{"version": 1, "ocr": {"quality": "\xff"}}'
        config_path.write_bytes(raw_config)

        manager = ConfigManager(config_path=str(config_path))

        assert manager.get("ocr.quality") == DEFAULT_CONFIG["ocr"]["quality"]
        assert (tmp_path / "settings.json.corrupt").read_bytes() == raw_config
        assert json.loads(config_path.read_text(encoding="utf-8")) == DEFAULT_CONFIG

    def test_undecodable_legacy_file_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / "lang").write_bytes(b"\xff\xfe")
        (tmp_path / "quality").write_text("best", encoding="utf-8")
        monkeypatch.setattr(
            config_manager_module,
            "LEGACY_PATHS",
            {"lang": str(tmp_path / "lang"), "quality": str(tmp_path / "quality")},
        )

        manager = ConfigManager(config_path=str(tmp_path / "settings.json"))

        assert manager.get("ocr.language") is None
        assert manager.get("ocr.quality") == "best"

    def test_malformed_config_backup_never_overwrites_existing_backup(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        config_path.write_text('{"version":', encoding="utf-8")
        first_backup = tmp_path / "settings.json.corrupt"
        first_backup.write_text("older corrupt config", encoding="utf-8")

        ConfigManager(config_path=str(config_path))

        assert first_backup.read_text(encoding="utf-8") == "older corrupt config"
        assert (tmp_path / "settings.json.corrupt.1").read_text(encoding="utf-8") == '{"version":'
        assert json.loads(config_path.read_text(encoding="utf-8")) == DEFAULT_CONFIG

    def test_future_config_version_is_preserved_before_defaults_are_published(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        future_config = {"version": DEFAULT_CONFIG["version"] + 1, "future": {"mode": True}}
        raw_config = json.dumps(future_config)
        config_path.write_text(raw_config, encoding="utf-8")

        manager = ConfigManager(config_path=str(config_path))

        assert manager.get("future.mode") is None
        assert json.loads(config_path.read_text(encoding="utf-8")) == DEFAULT_CONFIG
        assert (tmp_path / "settings.json.corrupt").read_text(encoding="utf-8") == raw_config

    def test_partial_current_config_is_deep_merged_and_persisted(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        config_path.write_text(
            json.dumps({"version": 1, "ocr": {"quality": "custom"}, "date": {}}),
            encoding="utf-8",
        )

        manager = ConfigManager(config_path=str(config_path))

        assert manager.get("ocr.quality") == "custom"
        assert manager.get("ocr.alignment") == DEFAULT_CONFIG["ocr"]["alignment"]
        assert manager.get("date.format_order.year") == 1
        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        assert persisted["window"] == DEFAULT_CONFIG["window"]

        manager.get("date.format_order")["year"] = 99
        other = ConfigManager(config_path=str(tmp_path / "other.json"))
        assert other.get("date.format_order.year") == 1

    def test_backup_failure_preserves_corrupt_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        config_path = tmp_path / "settings.json"
        raw_config = '{"version":'
        config_path.write_text(raw_config, encoding="utf-8")

        def fail_backup(*_args: object, **_kwargs: object) -> None:
            raise OSError("simulated backup failure")

        monkeypatch.setattr(config_manager_module, "write_file_atomically", fail_backup)

        manager = ConfigManager(config_path=str(config_path))

        assert manager.get("window.width") == DEFAULT_CONFIG["window"]["width"]
        assert config_path.read_text(encoding="utf-8") == raw_config
        assert list(tmp_path.glob("settings.json.corrupt*")) == []

    def test_recovery_keeps_concurrent_writer_document(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        config_path = tmp_path / "settings.json"
        config_path.write_text('{"version":', encoding="utf-8")
        concurrent = {"version": 1, "ocr": {"quality": "best"}, "rapidocr": {"dpi": 600}}
        real_backup = config_manager_module.write_file_atomically

        def backup_then_concurrent_write(*args, **kwargs):
            published = real_backup(*args, **kwargs)
            config_path.write_text(json.dumps(concurrent), encoding="utf-8")
            return published

        monkeypatch.setattr(
            config_manager_module, "write_file_atomically", backup_then_concurrent_write
        )

        manager = ConfigManager(config_path=str(config_path))

        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        assert persisted["ocr"]["quality"] == "best"
        assert persisted["rapidocr"] == {"dpi": 600}
        assert manager.get("rapidocr.dpi") == 600
        assert manager.save_error is None

    def test_recovering_instance_saves_after_another_published(self, tmp_path: Path, monkeypatch):
        config_path = tmp_path / "settings.json"
        config_path.write_text('{"version":', encoding="utf-8")
        error = OSError(errno.EROFS, "Read-only file system", str(config_path))

        def refuse(_manager, _config):
            raise error

        # The first instance preserves the invalid file but cannot publish defaults.
        monkeypatch.setattr(ConfigManager, "_write_config_file", refuse)
        first = ConfigManager(config_path=str(config_path))
        monkeypatch.undo()
        assert first.save_error is not None
        second = ConfigManager(config_path=str(config_path))
        second.set("output.suffix", "searchable")

        first.set("ocr.quality", "best")

        assert first.save_error is None
        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        assert persisted["ocr"]["quality"] == "best"
        assert persisted["output"]["suffix"] == "searchable"
        first.set("ocr.alignment", "none")
        assert first.reload() is True
        assert first.get("ocr.alignment") == "none"

    def test_uncreatable_folder_keeps_defaults_in_memory(self, tmp_path: Path):
        blocker = tmp_path / "config"
        blocker.write_text("", encoding="utf-8")
        config_path = blocker / "bigocrpdf" / "settings.json"

        manager = ConfigManager(config_path=str(config_path))

        assert manager.get("ocr.quality") == DEFAULT_CONFIG["ocr"]["quality"]
        assert manager.save_error == f"Not a directory: {config_path}"
        with pytest.raises(NotADirectoryError):
            manager.reset_to_defaults()
        assert manager.save_error == f"Not a directory: {config_path}"
        assert blocker.read_text(encoding="utf-8") == ""

    def test_save_refuses_merge_into_invalid_document(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        manager = ConfigManager(config_path=str(config_path))
        future = json.dumps({"version": DEFAULT_CONFIG["version"] + 1, "future": {"mode": True}})
        config_path.write_text(future, encoding="utf-8")

        manager.set("ocr.quality", "best")

        assert manager.save_error is not None
        assert config_path.read_text(encoding="utf-8") == future

    def test_save_waits_for_writer_lock(self, tmp_path: Path):
        config_path = tmp_path / "settings.json"
        manager = ConfigManager(config_path=str(config_path))
        manager.set("ocr.quality", "best", save_immediately=False)
        lock_fd = os.open(f"{config_path}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            saver = threading.Thread(target=manager.save)
            saver.start()
            saver.join(timeout=0.5)
            assert saver.is_alive()
            assert json.loads(config_path.read_text(encoding="utf-8"))["ocr"]["quality"] != "best"
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        saver.join()
        assert json.loads(config_path.read_text(encoding="utf-8"))["ocr"]["quality"] == "best"


def test_startup_removes_the_queue_earlier_versions_saved(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "CONFIG_DIR", str(tmp_path))
    saved_queue = tmp_path / "selected-file"
    saved_queue.write_text("/home/person/private.pdf\n", encoding="utf-8")

    config.init_config()
    assert not saved_queue.exists()
    config.init_config()
    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_unpreservable_invalid_settings_raise_banner(tmp_path: Path) -> None:
    folder = tmp_path / "bigocrpdf"
    folder.mkdir()
    config_path = folder / "settings.json"
    config_path.write_text('{"version": "one"}', encoding="utf-8")
    folder.chmod(0o555)
    try:
        manager = ConfigManager(config_path=str(config_path))
    finally:
        folder.chmod(0o755)

    assert manager.get("ocr.quality") == DEFAULT_CONFIG["ocr"]["quality"]
    assert manager.save_error is not None
    assert str(folder) in manager.save_error
    assert config_path.read_text(encoding="utf-8") == '{"version": "one"}'


def test_reset_of_unreadable_settings_saves_later(tmp_path: Path) -> None:
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(DEFAULT_CONFIG), encoding="utf-8")
    config_path.chmod(0o000)
    manager = ConfigManager(config_path=str(config_path))
    assert manager.save_error is not None

    manager.reset_to_defaults()
    manager.set("ocr.quality", "best")

    assert manager.save_error is None
    assert json.loads(config_path.read_text(encoding="utf-8"))["ocr"]["quality"] == "best"


def test_startup_survives_uncreatable_config_folder(tmp_path: Path, monkeypatch) -> None:
    blocker = tmp_path / "config"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_DIR", str(blocker / "bigocrpdf"))

    config.init_config()

    assert blocker.read_text(encoding="utf-8") == ""


def test_linked_queue_removed_at_target(tmp_path: Path, monkeypatch) -> None:
    folder, dotfiles = tmp_path / "bigocrpdf", tmp_path / "dotfiles"
    folder.mkdir()
    dotfiles.mkdir()
    target = dotfiles / "selected-file"
    target.write_text("/home/person/private.pdf\n", encoding="utf-8")
    (folder / "selected-file").symlink_to(target)
    monkeypatch.setattr(config, "CONFIG_DIR", str(folder))

    config.init_config()

    assert not target.exists()
