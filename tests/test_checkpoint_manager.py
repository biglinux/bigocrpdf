"""Tests for checkpoint_manager module."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from bigocrpdf.utils.checkpoint_manager import CheckpointManager


class TestCheckpointManager:
    def _make_manager(self, tmp_dir):
        return CheckpointManager(checkpoint_dir=Path(tmp_dir))

    def test_no_incomplete_session_initially(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            assert cm.has_incomplete_session() is False

    def test_start_session(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            sid = cm.start_session(["file1.pdf", "file2.pdf"])
            assert isinstance(sid, str)
            assert len(sid) > 0

    def test_incomplete_session_after_start(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.start_session(["file1.pdf"])
            assert cm.has_incomplete_session() is True

    def test_complete_session_clears_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.start_session(["file1.pdf"])
            cm.mark_file_completed("file1.pdf", ["output1.pdf"])
            cm.complete_session()
            assert cm.has_incomplete_session() is False

    def test_mark_file_completed(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.start_session(["a.pdf", "b.pdf"])
            cm.mark_file_completed("a.pdf", ["a_out.pdf"])
            info = cm.get_incomplete_session_info()
            assert info is not None
            assert info.get("completed_files", 0) == 1

    def test_mark_file_failed(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.start_session(["a.pdf", "b.pdf"])
            cm.mark_file_failed("a.pdf", "disk full")
            info = cm.get_incomplete_session_info()
            assert info is not None
            assert info.get("failed_files", 0) == 1

    def test_resume_session(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.start_session(["a.pdf", "b.pdf"])
            cm.mark_file_completed("a.pdf", ["a_out.pdf"])
            result = cm.resume_session()
            assert result is not None
            remaining, _ = result
            assert "b.pdf" in remaining

    def test_discard_session(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            cm.start_session(["a.pdf"])
            assert cm.discard_session() is True
            assert cm.has_incomplete_session() is False

    def test_discard_no_session(self):
        with tempfile.TemporaryDirectory() as d:
            cm = self._make_manager(d)
            assert cm.discard_session() is False

    def test_discard_active_session_without_checkpoint_file(self, tmp_path: Path):
        manager = self._make_manager(tmp_path)
        manager.start_session(["file.pdf"])
        (tmp_path / "checkpoint.json").unlink()

        assert manager.discard_session() is True
        assert manager._current_checkpoint is None

    def test_session_persists_across_instances(self):
        with tempfile.TemporaryDirectory() as d:
            cm1 = self._make_manager(d)
            cm1.start_session(["file.pdf"])
            cm2 = self._make_manager(d)
            assert cm2.has_incomplete_session() is True

    def test_session_of_any_file_name_persists(self, tmp_path: Path):
        """A name that is not UTF-8 comes back as the same file."""
        name = os.fsdecode(b"/scans/relat\xf3rio.pdf")
        self._make_manager(tmp_path).start_session([name])

        resumed = self._make_manager(tmp_path).resume_session()

        assert resumed is not None
        assert resumed[0] == [name]

    def test_file_modifications_persist_across_instances(self, tmp_path: Path):
        first = self._make_manager(tmp_path)
        modifications = {"pages": [{"page_number": 1, "rotation": 90}]}
        first.start_session(["file.pdf"], file_modifications={"file.pdf": modifications})

        second = self._make_manager(tmp_path)
        assert second.resume_session() is not None
        restored = second.get_file_modifications()
        assert restored == {"file.pdf": modifications}
        restored["file.pdf"]["pages"][0]["rotation"] = 180
        assert second.get_file_modifications() == {"file.pdf": modifications}

    def test_resumed_settings_are_a_defensive_copy(self, tmp_path: Path):
        first = self._make_manager(tmp_path)
        settings = {"ocr": {"language": "eng"}}
        first.start_session(["file.pdf"], settings=settings)

        second = self._make_manager(tmp_path)
        result = second.resume_session()
        assert result is not None
        _pending, restored_settings = result
        restored_settings["ocr"]["language"] = "por"

        assert second._current_checkpoint is not None
        assert second._current_checkpoint.settings_snapshot == settings

    def test_checkpoint_temp_symlink_cannot_overwrite_target(self, tmp_path: Path):
        victim = tmp_path / "victim.txt"
        victim.write_text("KEEP", encoding="utf-8")
        predictable_temp = tmp_path / "checkpoint.tmp"
        predictable_temp.symlink_to(victim)

        manager = self._make_manager(tmp_path)
        manager.start_session(["file.pdf"])

        assert victim.read_text(encoding="utf-8") == "KEEP"
        assert predictable_temp.is_symlink()

    def test_completed_and_failed_transitions_are_coherent_and_idempotent(self, tmp_path: Path):
        manager = self._make_manager(tmp_path)
        manager.start_session(["file.pdf", "other.pdf"])
        manager.mark_file_failed("file.pdf", "first failure")
        manager.mark_file_completed("file.pdf", ["output.pdf"])

        checkpoint = manager._current_checkpoint
        assert checkpoint is not None
        assert checkpoint.files_completed == ["file.pdf"]
        assert checkpoint.files_failed == []
        assert checkpoint.output_files == {"file.pdf": ["output.pdf"]}
        assert checkpoint.file_errors == {}

        checkpoint_path = tmp_path / "checkpoint.json"
        completed_state = checkpoint_path.read_text(encoding="utf-8")
        manager.mark_file_completed("file.pdf", ["output.pdf"])
        assert checkpoint_path.read_text(encoding="utf-8") == completed_state

        manager.mark_file_failed("file.pdf", "retry failed")
        assert checkpoint.files_completed == []
        assert checkpoint.files_failed == ["file.pdf"]
        assert checkpoint.output_files == {}
        assert checkpoint.file_errors == {"file.pdf": "retry failed"}

        failed_state = checkpoint_path.read_text(encoding="utf-8")
        manager.mark_file_failed("file.pdf", "retry failed")
        assert checkpoint_path.read_text(encoding="utf-8") == failed_state

    def test_file_error_persists_and_old_checkpoint_without_errors_migrates(self, tmp_path: Path):
        checkpoint_path = tmp_path / "checkpoint.json"
        checkpoint_path.write_text(
            json.dumps(
                {
                    "session_id": "old-session",
                    "files_to_process": ["failed.pdf", "pending.pdf"],
                    "files_completed": [],
                    "files_failed": ["failed.pdf"],
                    "output_files": {},
                    "settings_snapshot": {},
                    "start_time": 1,
                    "last_update": 2,
                    "is_complete": False,
                }
            ),
            encoding="utf-8",
        )
        manager = self._make_manager(tmp_path)

        assert manager.resume_session() == (["pending.pdf"], {})
        assert manager._current_checkpoint is not None
        assert manager._current_checkpoint.file_errors == {}

        manager.mark_file_failed("pending.pdf", "disk full")
        reloaded = self._make_manager(tmp_path)
        info = reloaded.get_incomplete_session_info()
        assert info is None
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        assert data["file_errors"] == {"pending.pdf": "disk full"}

    def test_complete_session_refuses_to_hide_pending_files(self, tmp_path: Path):
        manager = self._make_manager(tmp_path)
        manager.start_session(["done.pdf", "pending.pdf"])
        manager.mark_file_completed("done.pdf", ["done-output.pdf"])

        manager.complete_session()

        assert manager._current_checkpoint is not None
        assert manager._current_checkpoint.is_complete is False
        assert manager.has_incomplete_session() is True

    def test_complete_flag_with_pending_files_resumes(self, tmp_path: Path):
        (tmp_path / "checkpoint.json").write_text(
            json.dumps(
                {
                    "session_id": "session",
                    "files_to_process": ["done.pdf", "pending.pdf"],
                    "files_completed": ["done.pdf"],
                    "output_files": {"done.pdf": "done-output.pdf"},
                    "is_complete": True,
                }
            ),
            encoding="utf-8",
        )
        manager = self._make_manager(tmp_path)

        assert manager.has_incomplete_session() is True
        assert manager.resume_session() == (["pending.pdf"], {})

    def test_unqueued_file_transitions_are_refused(self, tmp_path: Path):
        manager = self._make_manager(tmp_path)
        manager.start_session(["file.pdf"])
        checkpoint_path = tmp_path / "checkpoint.json"
        started_state = checkpoint_path.read_text(encoding="utf-8")

        manager.mark_file_completed("other.pdf", ["other-output.pdf"])
        manager.mark_file_failed("other.pdf", "failure")

        assert checkpoint_path.read_text(encoding="utf-8") == started_state
        assert self._make_manager(tmp_path).resume_session() == (["file.pdf"], {})

    @pytest.mark.parametrize(
        "payload",
        [
            [],
            {"session_id": 42, "files_to_process": ["file.pdf"]},
            {"session_id": "session", "files_to_process": "file.pdf"},
            {
                "session_id": "session",
                "files_to_process": ["file.pdf"],
                "settings_snapshot": [],
            },
            {"session_id": "s", "files_to_process": ["file.pdf"], "files_completed": ["x.pdf"]},
            {"session_id": "s", "files_to_process": ["file.pdf"], "files_failed": ["x.pdf"]},
            {"session_id": "s", "files_to_process": ["file.pdf"], "is_complete": "yes"},
            {"session_id": "s", "files_to_process": ["file.pdf"], "start_time": -1},
            {"session_id": "s", "files_to_process": ["file.pdf"], "last_update": math.inf},
            {"session_id": "s", "files_to_process": ["file.pdf"], "last_update": math.nan},
            {"session_id": "s", "files_to_process": ["file.pdf"], "start_time": 10**400},
        ],
    )
    def test_invalid_checkpoint_schema_is_never_restored(self, tmp_path: Path, payload):
        (tmp_path / "checkpoint.json").write_text(json.dumps(payload), encoding="utf-8")
        manager = self._make_manager(tmp_path)

        assert manager.resume_session() is None
        assert manager._current_checkpoint is None

    def test_invalid_checkpoint_json_is_never_restored(self, tmp_path: Path):
        (tmp_path / "checkpoint.json").write_text('{"session_id":', encoding="utf-8")
        manager = self._make_manager(tmp_path)

        assert manager.resume_session() is None
        assert manager._current_checkpoint is None

    def test_legacy_conflicting_state_is_normalized_using_output_evidence(self, tmp_path: Path):
        (tmp_path / "checkpoint.json").write_text(
            json.dumps(
                {
                    "session_id": "session",
                    "files_to_process": ["file.pdf", "pending.pdf"],
                    "files_completed": ["file.pdf"],
                    "files_failed": ["file.pdf"],
                    "output_files": {"file.pdf": "output.pdf"},
                    "settings_snapshot": {},
                    "is_complete": False,
                }
            ),
            encoding="utf-8",
        )
        manager = self._make_manager(tmp_path)

        assert manager.resume_session() == (["pending.pdf"], {})
        assert manager._current_checkpoint is not None
        assert manager._current_checkpoint.files_completed == ["file.pdf"]
        assert manager._current_checkpoint.files_failed == []

    def test_symlinked_checkpoint_is_read_and_saved_through_the_link(self, tmp_path: Path):
        target = tmp_path / "elsewhere.json"
        target.write_text(
            json.dumps(
                {
                    "session_id": "linked-session",
                    "files_to_process": ["file.pdf"],
                    "settings_snapshot": {},
                }
            ),
            encoding="utf-8",
        )
        checkpoint_path = tmp_path / "checkpoint.json"
        checkpoint_path.symlink_to(target)

        assert self._make_manager(tmp_path).resume_session() == (["file.pdf"], {})

        self._make_manager(tmp_path).start_session(["other.pdf"])

        assert checkpoint_path.is_symlink()
        assert json.loads(target.read_text(encoding="utf-8"))["files_to_process"] == ["other.pdf"]

    def test_discarding_a_linked_checkpoint_removes_its_target(self, tmp_path: Path):
        target = tmp_path / "dotfiles" / "checkpoint.json"
        target.parent.mkdir()
        checkpoint_path = tmp_path / "checkpoint.json"
        checkpoint_path.symlink_to(target)
        manager = self._make_manager(tmp_path)
        manager.start_session(["file.pdf"])

        assert manager.discard_session() is True

        assert checkpoint_path.is_symlink()
        assert not target.exists()
        assert self._make_manager(tmp_path).has_incomplete_session() is False


def test_resume_drops_removed_generated_inputs(tmp_path: Path) -> None:
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(b"%PDF-1.7\n")
    removed = tmp_path / "bigocrpdf_images_1.pdf"
    not_mounted = tmp_path / "usb" / "letter.pdf"
    manager = CheckpointManager(tmp_path / "state")
    manager.start_session(
        [str(removed), str(scan), str(not_mounted)],
        original_file_paths={str(removed): str(tmp_path / "photo.png")},
    )
    restarted = CheckpointManager(tmp_path / "state")

    info = restarted.get_incomplete_session_info()

    assert info is not None
    assert info["pending_file_list"] == [str(scan), str(not_mounted)]
    assert restarted.resume_session() == ([str(scan), str(not_mounted)], {})


def test_empty_resumed_session_is_discarded(tmp_path: Path) -> None:
    removed = tmp_path / "bigocrpdf_images_1.pdf"
    CheckpointManager(tmp_path / "state").start_session(
        [str(removed)], original_file_paths={str(removed): str(tmp_path / "photo.png")}
    )
    restarted = CheckpointManager(tmp_path / "state")

    assert restarted.has_incomplete_session() is False
    assert not (tmp_path / "state" / "checkpoint.json").exists()


@pytest.mark.parametrize(
    ("queue", "carried"),
    [
        (["b.pdf"], ["a.pdf"]),
        # The person replaced the resumed queue: the old batch is over.
        (["other.pdf"], []),
    ],
)
def test_resume_continues_only_its_batch(
    tmp_path: Path, queue: list[str], carried: list[str]
) -> None:
    interrupted = CheckpointManager(tmp_path)
    interrupted.start_session(["a.pdf", "b.pdf"])
    interrupted.mark_file_completed("a.pdf", ["a-ocr.pdf"])
    resumed = CheckpointManager(tmp_path)
    assert resumed.resume_session() == (["b.pdf"], {})

    resumed.start_session(queue)

    assert resumed.get_processed_files() == carried
    assert list(resumed.get_output_files()) == carried


@pytest.mark.parametrize(
    ("state_home", "folder"),
    [
        # The XDG base directory specification: an empty or relative value is ignored.
        ("", ".local/state/bigocrpdf"),
        ("relative", ".local/state/bigocrpdf"),
        ("{home}/state", "state/bigocrpdf"),
    ],
)
def test_checkpoint_folder_follows_the_xdg_rule(
    tmp_path: Path, state_home: str, folder: str
) -> None:
    environment = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_STATE_HOME": state_home.format(home=tmp_path),
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    printed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from bigocrpdf.utils.checkpoint_manager import CHECKPOINT_DIR; print(CHECKPOINT_DIR)",
        ],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        check=True,
        encoding="utf-8",
        timeout=60,
    ).stdout

    assert printed.strip() == str(tmp_path / folder)


@pytest.mark.parametrize(
    ("output_files", "completed", "failed"),
    [
        # An output is the only evidence that the completion came last.
        ({"file.pdf": "output.pdf"}, 1, 0),
        ({}, 0, 1),
    ],
)
def test_doubly_listed_file_counts_once(
    tmp_path: Path, output_files: dict[str, str], completed: int, failed: int
) -> None:
    (tmp_path / "checkpoint.json").write_text(
        json.dumps(
            {
                "session_id": "session",
                "files_to_process": ["file.pdf", "pending.pdf"],
                "files_completed": ["file.pdf"],
                "files_failed": ["file.pdf"],
                "output_files": output_files,
            }
        ),
        encoding="utf-8",
    )

    info = CheckpointManager(tmp_path).get_incomplete_session_info()

    assert info is not None
    assert (info["completed_files"], info["failed_files"]) == (completed, failed)
