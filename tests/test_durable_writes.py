"""Tests for atomic publication of documents and program state."""

import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from bigocrpdf.utils import durable_writes
from bigocrpdf.utils.durable_writes import (
    copy_file_atomically,
    publish_file_exclusively,
    write_file_atomically,
    write_text_atomically,
    write_text_file_atomically,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _subprocess_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(_REPO_ROOT / "src")
    return environment


def test_unwritable_folder_error_names_target(tmp_path: Path) -> None:
    folder = tmp_path / "read-only"
    folder.mkdir()
    folder.chmod(0o555)
    target = folder / "document.txt"

    with pytest.raises(PermissionError) as raised:
        write_text_atomically(target, "text")

    assert raised.value.filename == str(target)


def test_writer_failure_preserves_target_and_removes_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text("original", encoding="utf-8")

    def fail_after_partial_write(stream) -> None:
        stream.write("partial")
        raise OSError("simulated disk failure")

    with pytest.raises(OSError, match="simulated disk failure"):
        write_text_file_atomically(target, fail_after_partial_write)

    assert target.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.glob(".settings.json.*.tmp")) == []


@pytest.mark.parametrize("overwrite", [False, True])
def test_atomic_write_accepts_overlay_directory_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool
) -> None:
    target = tmp_path / "settings.json"
    if overwrite:
        target.write_text("original", encoding="utf-8")
    real_stat = Path.stat

    def overlay_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == tmp_path:
            fields = list(result)
            fields[2] += 1  # OverlayFS can report distinct directory and file devices.
            return os.stat_result(fields)
        return result

    monkeypatch.setattr(Path, "stat", overlay_stat)

    published = write_text_atomically(target, '{"language": "pt"}', overwrite=overwrite)

    assert published == target
    assert json.loads(target.read_text(encoding="utf-8")) == {"language": "pt"}
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_copy_publishes_complete_file_and_preserves_source(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"complete pdf payload")
    source.chmod(0o644)
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    target = output_directory / "copy.pdf"

    published = copy_file_atomically(source, target, overwrite=True)

    assert published == target
    assert source.read_bytes() == b"complete pdf payload"
    assert target.read_bytes() == b"complete pdf payload"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert list(output_directory.iterdir()) == [target]


def test_atomic_copy_failure_preserves_existing_target(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"new payload")
    target = tmp_path / "target.pdf"
    target.write_bytes(b"original payload")

    with (
        patch(
            "bigocrpdf.utils.durable_writes.shutil.copyfileobj",
            side_effect=OSError("simulated copy failure"),
        ),
        pytest.raises(OSError, match="simulated copy failure"),
    ):
        copy_file_atomically(source, target, overwrite=True)

    assert source.read_bytes() == b"new payload"
    assert target.read_bytes() == b"original payload"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "source.pdf",
        "target.pdf",
    ]


def test_atomic_copy_refuses_device_source(tmp_path: Path) -> None:
    target = tmp_path / "target.pdf"
    target.write_bytes(b"original payload")

    with pytest.raises(ValueError, match="not a regular file"):
        copy_file_atomically(os.devnull, target, overwrite=True)

    assert target.read_bytes() == b"original payload"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["target.pdf"]


def test_atomic_copy_refuses_fifo_without_blocking(tmp_path: Path) -> None:
    import threading

    fifo = tmp_path / "source.pdf"
    os.mkfifo(fifo)
    target = tmp_path / "target.pdf"
    outcome: list[BaseException] = []

    def copy() -> None:
        try:
            copy_file_atomically(fifo, target, overwrite=True)
        except BaseException as error:  # noqa: BLE001  # the test inspects what the copy raised
            outcome.append(error)

    worker = threading.Thread(target=copy, daemon=True)
    worker.start()
    worker.join(5)

    assert not worker.is_alive(), "opening a FIFO with no writer blocked the copy"
    assert isinstance(outcome[0], ValueError)
    assert not target.exists()


def test_state_read_refuses_fifo_with_content(tmp_path: Path) -> None:
    fifo = tmp_path / "state.json"
    os.mkfifo(fifo)
    writer = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    try:
        os.write(writer, b'{"planted": true}')
        with pytest.raises(OSError, match="Not a regular file"):
            durable_writes.read_regular_file_bytes(fifo)
    finally:
        os.close(writer)


def test_state_read_refuses_device() -> None:
    with pytest.raises(OSError, match="Not a regular file"):
        durable_writes.read_regular_file_bytes(os.devnull)


@pytest.mark.parametrize(
    ("overwrite", "source_mode", "existing_mode"),
    (
        (False, 0o644, None),
        (True, 0o664, 0o640),
    ),
)
def test_publication_preserves_regular_source_access_mode(
    tmp_path: Path,
    overwrite: bool,
    source_mode: int,
    existing_mode: int | None,
) -> None:
    source = tmp_path / ".source"
    source.write_text("new payload", encoding="utf-8")
    source.chmod(source_mode | stat.S_ISUID)
    target = tmp_path / "output.pdf"
    if existing_mode is not None:
        target.write_text("old payload", encoding="utf-8")
        target.chmod(existing_mode)

    durable_writes.publish_file_atomically(source, target, overwrite=overwrite)

    assert target.read_text(encoding="utf-8") == "new payload"
    assert stat.S_IMODE(target.stat().st_mode) == source_mode


@pytest.mark.parametrize("existing_mode", (0o644, 0o640, 0o664))
def test_rewritten_document_keeps_replaced_mode(tmp_path: Path, existing_mode: int) -> None:
    pdf_target = tmp_path / "scan.pdf"
    text_target = tmp_path / "scan.txt"
    for target in (pdf_target, text_target):
        target.write_text("old payload", encoding="utf-8")
        target.chmod(existing_mode)

    write_file_atomically(pdf_target, lambda staged: staged.write_bytes(b"%PDF-1.7"))
    write_text_atomically(text_target, "new payload")

    assert pdf_target.read_bytes() == b"%PDF-1.7"
    assert text_target.read_text(encoding="utf-8") == "new payload"
    for target in (pdf_target, text_target):
        assert stat.S_IMODE(target.stat().st_mode) == existing_mode


@pytest.mark.parametrize(
    ("umask", "document_mode"), ((0o022, 0o644), (0o027, 0o640), (0o077, 0o600))
)
def test_new_document_follows_umask_and_new_program_state_stays_private(
    tmp_path: Path, umask: int, document_mode: int
) -> None:
    previous_umask = os.umask(umask)
    try:
        document = write_text_atomically(tmp_path / "scan.txt", "text")
        numbered = write_text_atomically(tmp_path / "scan.txt", "text", overwrite=False)
        state = write_text_atomically(tmp_path / "settings.json", "{}", durable=False)
    finally:
        os.umask(previous_umask)

    assert numbered == tmp_path / "scan-1.txt"
    assert stat.S_IMODE(document.stat().st_mode) == document_mode
    assert stat.S_IMODE(numbered.stat().st_mode) == document_mode
    assert stat.S_IMODE(state.stat().st_mode) == 0o600


def test_program_state_is_published_through_a_symbolic_link(tmp_path: Path) -> None:
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    target = dotfiles / "settings.json"
    target.write_text("old", encoding="utf-8")
    link = tmp_path / "settings.json"
    link.symlink_to(target)

    published = write_text_atomically(link, "new", durable=False)

    assert published == target
    assert link.is_symlink()
    assert durable_writes.read_program_state_bytes(link) == b"new"
    assert sorted(path.name for path in dotfiles.iterdir()) == ["settings.json"]
    with pytest.raises(OSError):
        durable_writes.read_regular_file_bytes(link)


def test_valid_posix_filename_with_backslash_completes_transaction(
    tmp_path: Path,
) -> None:
    source = tmp_path / ".source"
    source.write_text("payload", encoding="utf-8")
    target = tmp_path / "page\\scan.pdf"

    published = durable_writes.publish_file_atomically(
        source,
        target,
        overwrite=True,
    )

    assert published == target
    assert target.read_text(encoding="utf-8") == "payload"


def test_concurrent_non_overwriting_publishers_choose_unique_names(
    tmp_path: Path,
) -> None:
    child_code = """
import sys
from pathlib import Path
from bigocrpdf.utils.durable_writes import publish_file_atomically

root = Path(sys.argv[1])
index = sys.argv[2]
source = root / f".source-{index}"
source.write_text(f"payload {index}", encoding="utf-8")
published = publish_file_atomically(source, root / "output.pdf", overwrite=False)
print(published.name)
"""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", child_code, str(tmp_path), str(index)],
            cwd=_REPO_ROOT,
            env=_subprocess_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(4)
    ]
    results = [process.communicate(timeout=10) for process in processes]

    assert [process.returncode for process in processes] == [0, 0, 0, 0]
    published_names = [stdout.strip() for stdout, _stderr in results]
    assert len(set(published_names)) == 4
    assert {path.read_text(encoding="utf-8") for path in tmp_path.glob("output*.pdf")} == {
        "payload 0",
        "payload 1",
        "payload 2",
        "payload 3",
    }


def test_program_state_is_replaced_without_syncing(tmp_path: Path) -> None:
    target = tmp_path / "config.json"
    target.write_text("{}", encoding="utf-8")

    with patch.object(durable_writes.os, "fsync") as fsync:
        write_text_atomically(target, '{"language": "pt"}', durable=False)

    assert fsync.call_count == 0
    assert json.loads(target.read_text(encoding="utf-8")) == {"language": "pt"}


def test_a_document_is_synced_before_and_after_its_rename(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    synced: list[str] = []
    real_fsync = os.fsync

    def record(descriptor: int) -> None:
        synced.append("directory" if stat.S_ISDIR(os.fstat(descriptor).st_mode) else "file")
        real_fsync(descriptor)

    with patch.object(durable_writes.os, "fsync", side_effect=record):
        write_text_atomically(target, "text")

    assert synced == ["file", "directory"]


@pytest.mark.parametrize("kill_after", [1, 2, 3, 4])
def test_a_kill_at_any_rename_leaves_the_old_or_the_new_target(
    tmp_path: Path, kill_after: int
) -> None:
    """A settings file that went missing after a crash reset every setting."""
    target = tmp_path / "config.json"
    target.write_text("original", encoding="utf-8")
    child_code = """
import os, signal, sys
from bigocrpdf.utils import durable_writes

kill_after = int(sys.argv[2])
calls = 0

def counted(real):
    def run(*args, **kwargs):
        global calls
        result = real(*args, **kwargs)
        calls += 1
        if calls == kill_after:
            os.kill(os.getpid(), signal.SIGKILL)
        return result
    return run

durable_writes.os.replace = counted(os.replace)
durable_writes._rename_without_replacement = counted(durable_writes._rename_without_replacement)
durable_writes.write_text_atomically(sys.argv[1], "new")
"""
    subprocess.run(
        [sys.executable, "-c", child_code, str(target), str(kill_after)],
        cwd=_REPO_ROOT,
        env=_subprocess_environment(),
        check=False,
    )

    assert target.read_text(encoding="utf-8") in {"original", "new"}


@pytest.mark.parametrize("unsupported", [errno.EINVAL, errno.ENOSYS])
def test_no_replace_install_falls_back_where_rename_flags_are_unsupported(
    tmp_path: Path, unsupported: int
) -> None:
    source = tmp_path / ".staged"
    source.write_text("new", encoding="utf-8")
    taken = tmp_path / "taken.pdf"
    taken.write_text("existing", encoding="utf-8")

    with patch.object(
        durable_writes,
        "_rename_without_replacement",
        side_effect=OSError(unsupported, "unsupported"),
    ):
        with pytest.raises(FileExistsError):
            publish_file_exclusively(source, taken)
        publish_file_exclusively(source, tmp_path / "free.pdf")

    assert taken.read_text(encoding="utf-8") == "existing"
    assert (tmp_path / "free.pdf").read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_linkless_no_replace_keeps_existing_target(tmp_path: Path) -> None:
    source = tmp_path / ".staged"
    source.write_text("new", encoding="utf-8")
    taken = tmp_path / "taken.pdf"
    taken.write_text("existing", encoding="utf-8")

    with (
        patch.object(
            durable_writes,
            "_rename_without_replacement",
            side_effect=OSError(errno.EINVAL, "unsupported"),
        ),
        patch.object(durable_writes.os, "link", side_effect=OSError(errno.EPERM, "no links")),
        pytest.raises(FileExistsError),
    ):
        publish_file_exclusively(source, taken)

    assert taken.read_text(encoding="utf-8") == "existing"
    assert source.read_text(encoding="utf-8") == "new"


def test_no_replace_install_works_without_hard_links(tmp_path: Path) -> None:
    source = tmp_path / ".staged"
    source.write_text("new", encoding="utf-8")
    target = tmp_path / "out.pdf"

    with (
        patch.object(
            durable_writes,
            "_rename_without_replacement",
            side_effect=OSError(errno.EINVAL, "unsupported"),
        ),
        patch.object(durable_writes.os, "link", side_effect=OSError(errno.EPERM, "no links")),
    ):
        publish_file_exclusively(source, target)

    assert target.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_a_staged_file_on_another_filesystem_is_copied_beside_the_target(
    tmp_path: Path,
) -> None:
    source = tmp_path / ".staged"
    source.write_text("new", encoding="utf-8")
    source.chmod(0o640)
    target = tmp_path / "out.pdf"
    real_replace = os.replace

    def cross_device_once(src, dst):
        if Path(src) == source:
            raise OSError(errno.EXDEV, "cross-device link")
        real_replace(src, dst)

    with patch.object(durable_writes.os, "replace", side_effect=cross_device_once):
        published = durable_writes.publish_file_atomically(source, target, overwrite=True)

    assert published == target
    assert target.read_text(encoding="utf-8") == "new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.pdf"]


@pytest.mark.parametrize("name", ("a" * 251 + ".txt", "é" * 125 + "a.txt"))
def test_longest_valid_name_is_published(tmp_path: Path, name: str) -> None:
    # NAME_MAX, 255 bytes, is the longest name a Linux filesystem takes.
    assert len(os.fsencode(name)) == 255
    target = tmp_path / name

    assert write_text_atomically(target, "text") == target

    assert target.read_text(encoding="utf-8") == "text"
    assert [path.name for path in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize("existing_mode", (0o000, 0o200))
def test_owner_unreadable_document_is_replaced(tmp_path: Path, existing_mode: int) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    target.chmod(existing_mode)

    assert write_text_atomically(target, "new") == target

    assert stat.S_IMODE(target.stat().st_mode) == existing_mode
    target.chmod(0o600)
    assert target.read_text(encoding="utf-8") == "new"
    assert [path.name for path in tmp_path.iterdir()] == ["out.txt"]


def test_temporary_name_never_reuses_existing(tmp_path: Path, monkeypatch) -> None:
    """A name already taken, a link planted toward another file among them, is
    skipped, never opened: the write would land in what it names."""
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (tmp_path / ".out.txt.aaaaaaaa.tmp").symlink_to(victim)
    (tmp_path / ".out.txt.bbbbbbbb.tmp").write_text("other", encoding="utf-8")
    names = iter(["aaaaaaaa", "bbbbbbbb", "cccccccc"])
    monkeypatch.setattr(durable_writes.secrets, "token_hex", lambda _size: next(names))

    assert write_text_atomically(tmp_path / "out.txt", "new") == tmp_path / "out.txt"

    assert victim.read_text(encoding="utf-8") == "keep"
    assert (tmp_path / ".out.txt.bbbbbbbb.tmp").read_text(encoding="utf-8") == "other"
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "new"
    assert not (tmp_path / ".out.txt.cccccccc.tmp").exists()
