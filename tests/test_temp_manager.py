"""Ownership tests for temporary resource cleanup."""

import errno
import fcntl
import os
import shutil
import time
from pathlib import Path

from bigocrpdf.utils import temp_manager


def test_cleanup_removes_only_what_this_process_made(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(temp_manager.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(temp_manager, "_cleanup_registered", True)
    temp_manager._tracked_files.clear()
    temp_manager._tracked_dirs.clear()
    unrelated = tmp_path / "bigocrpdf_other.pdf"
    unrelated.write_bytes(b"active")
    descriptor, owned_file = temp_manager.mkstemp()
    os.close(descriptor)
    owned_dir = temp_manager.mkdtemp()

    temp_manager.cleanup_all()

    assert not Path(owned_file).exists()
    assert not Path(owned_dir).exists()
    assert unrelated.read_bytes() == b"active"


def test_missing_destination_measured_at_parent(tmp_path: Path) -> None:
    destination = tmp_path / "missing" / "sub"

    assert temp_manager.check_disk_space({str(destination): 1}) == (True, "")
    assert temp_manager.check_disk_space({str(destination): 1 << 62})[0] is False


def test_one_filesystem_room_is_shared(tmp_path: Path) -> None:
    first, second = str(tmp_path / "first"), str(tmp_path / "second")
    share = shutil.disk_usage(tmp_path).free * 3 // 5

    assert temp_manager.check_disk_space({first: share}) == (True, "")
    assert temp_manager.check_disk_space({first: share, second: share})[0] is False


def test_each_filesystem_measured_apart(tmp_path: Path, monkeypatch) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
    real_stat = os.stat

    def stat(path, *args, **kwargs) -> os.stat_result:
        result = real_stat(path, *args, **kwargs)
        if Path(path) != second:
            return result
        # The second folder reports another device, as a mount point does.
        fields = list(result)
        fields[2] = result.st_dev + 1
        return os.stat_result(fields)

    monkeypatch.setattr(temp_manager.os, "stat", stat)
    share = shutil.disk_usage(tmp_path).free * 3 // 5

    assert temp_manager.check_disk_space({str(first): share, str(second): share}) == (True, "")


def test_unmeasurable_destination_names_cause(tmp_path: Path, monkeypatch) -> None:
    def fail_statvfs(path: str | Path) -> os.statvfs_result:
        raise OSError(errno.EIO, "Input/output error", os.fspath(path))

    monkeypatch.setattr(temp_manager.os, "statvfs", fail_statvfs)

    ok, message = temp_manager.check_disk_space({str(tmp_path / "missing"): 1})

    assert ok is False
    assert f"Input/output error: {tmp_path}" in message


def test_remove_file_retries_after_transient_failure(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "temporary.pdf"
    path.write_bytes(b"data")
    temp_manager._tracked_files.clear()
    temp_manager.track_file(str(path))
    real_unlink = os.unlink
    attempts = 0

    def unlink(file_path: str) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("busy")
        real_unlink(file_path)

    monkeypatch.setattr(temp_manager.os, "unlink", unlink)

    temp_manager.remove_file(str(path))

    assert path.exists()
    assert str(path) in temp_manager._tracked_files

    temp_manager.cleanup_all()

    assert not path.exists()
    assert str(path) not in temp_manager._tracked_files


def test_remove_dir_retries_after_transient_failure(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "temporary"
    path.mkdir()
    (path / "file").write_bytes(b"data")
    temp_manager._tracked_dirs.clear()
    temp_manager.track_dir(str(path))
    real_rmtree = temp_manager.shutil.rmtree
    attempts = 0

    def rmtree(directory: str) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("busy")
        real_rmtree(directory)

    monkeypatch.setattr(temp_manager.shutil, "rmtree", rmtree)

    temp_manager.remove_dir(str(path))

    assert path.exists()
    assert str(path) in temp_manager._tracked_dirs

    temp_manager.cleanup_all()

    assert not path.exists()
    assert str(path) not in temp_manager._tracked_dirs


def test_sweep_keeps_other_users_runs(tmp_path: Path, monkeypatch) -> None:
    import socket
    import subprocess
    import sys

    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait(timeout=30)
    foreign = tmp_path / f".bigocr_ocr_bundle_{dead.pid}@{socket.gethostname()}@abc"
    foreign.mkdir()
    an_hour_ago = time.time() - 3600
    os.utime(foreign, (an_hour_ago, an_hour_ago))
    real_uid = os.getuid()
    monkeypatch.setattr(temp_manager.os, "getuid", lambda: real_uid + 1)

    with temp_manager.staging_directory(tmp_path, ".bigocr_stage_"):
        pass

    assert foreign.exists()


def test_staging_sweep_removes_only_dead_runs_of_this_user(tmp_path: Path) -> None:
    import socket
    import subprocess
    import sys

    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait(timeout=30)
    host = socket.gethostname()
    crashed = tmp_path / f".bigocr_ocr_bundle_{dead.pid}@{host}@abc"
    (crashed / "nested").mkdir(parents=True)
    (crashed / "nested" / "0-payload.pdf").write_bytes(b"%PDF")
    running = tmp_path / f".bigocr_stage_{os.getpid()}@{host}@def"
    running.mkdir()
    other_host = tmp_path / f".bigocr_stage_{dead.pid}@elsewhere.{host}@ghi"
    other_host.mkdir()
    target = tmp_path / "linked"
    target.mkdir()
    linked = tmp_path / f".bigocr_ocr_{dead.pid}@{host}@jkl"
    linked.symlink_to(target)
    document = tmp_path / "scan.pdf"
    document.write_bytes(b"%PDF")
    crashed_scratch = tmp_path / f"bigocrpdf_imgs_{dead.pid}@{host}@mno"
    (crashed_scratch / "chunk_imgs").mkdir(parents=True)
    running_scratch = tmp_path / f"bigocrpdf_imgs_{os.getpid()}@{host}@pqr"
    running_scratch.mkdir()
    # A PID from another namespace that looks dead here, its lock still held.
    foreign = tmp_path / f"bigocrpdf_imgs_{dead.pid}@{host}@stu"
    foreign.mkdir()
    held = os.open(foreign, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(held, fcntl.LOCK_EX)
    overlong = tmp_path / f"bigocrpdf_imgs_{'9' * 25}@{host}@vwx"
    overlong.mkdir()
    an_hour_ago = time.time() - 3600
    for path in tmp_path.iterdir():
        os.utime(path, (an_hour_ago, an_hour_ago), follow_symlinks=False)
    # Just made by a run in another PID namespace, not locked yet.
    unlocked = tmp_path / f"bigocrpdf_imgs_{dead.pid}@{host}@yza"
    unlocked.mkdir()

    with temp_manager.staging_directory(tmp_path, ".bigocr_stage_") as staging:
        assert Path(staging).name.startswith(f".bigocr_stage_{os.getpid()}@{host}@")
        survivors = {path.name for path in tmp_path.iterdir()}

    os.close(held)
    assert survivors == {
        running.name,
        running_scratch.name,
        foreign.name,
        unlocked.name,
        overlong.name,
        other_host.name,
        target.name,
        linked.name,
        document.name,
        Path(staging).name,
    }


def test_sweep_keeps_held_directory_of_unseen_pid(tmp_path: Path) -> None:
    """A run in another PID namespace or on a host sharing the folder looks
    dead to the PID check; the lock its directory holds keeps it."""
    import socket
    import subprocess
    import sys

    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait(timeout=30)
    live = temp_manager._HeldDirectory(
        prefix=f".bigocr_stage_{dead.pid}@{socket.gethostname()}@", dir=tmp_path
    )
    try:
        (Path(live.name) / "part.pdf").write_bytes(b"%PDF")
        an_hour_ago = time.time() - 3600
        os.utime(live.name, (an_hour_ago, an_hour_ago))

        with temp_manager.staging_directory(tmp_path, ".bigocr_stage_"):
            pass

        assert (Path(live.name) / "part.pdf").exists()
    finally:
        live.cleanup()


_HOLD_OCR_IMAGE = """
import time
from bigocrpdf.services.ocr.ppocr_native import temp_file

with temp_file(".ppm") as path:
    print(path, flush=True)
    time.sleep(60)
"""


def test_killed_run_ocr_image_swept(tmp_path: Path) -> None:
    """A page image a killed run held for OCR goes with the next job's sweep;
    one whose run holds it stays."""
    import subprocess
    import sys

    run = subprocess.Popen(
        [sys.executable, "-c", _HOLD_OCR_IMAGE],
        env={
            **os.environ,
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        },
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    killed_image = Path(run.stdout.readline().strip())
    run.kill()
    run.wait(timeout=30)
    run.stdout.close()
    an_hour_ago = time.time() - 3600
    os.utime(killed_image, (an_hour_ago, an_hour_ago))

    # A run in another PID namespace looks dead here; its lock keeps the image.
    foreign_image = killed_image.with_name(killed_image.stem + "x.ppm")
    foreign_image.write_bytes(b"P6")
    os.utime(foreign_image, (an_hour_ago, an_hour_ago))
    held = os.open(foreign_image, os.O_RDONLY)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        with temp_manager.staging_directory(tmp_path, "bigocrpdf_imgs_"):
            pass
    finally:
        os.close(held)

    assert killed_image.parent == tmp_path
    assert not killed_image.exists()
    assert foreign_image.exists()


_LATE_SIGTERM = """
import sys, threading, time
from bigocrpdf import run_quitting_on_termination
from bigocrpdf.utils.temp_manager import track_file

open(sys.argv[1], "w").close()
track_file(sys.argv[1])


class App:
    def run(self, argv):
        return 0


# A job's thread still finishing after the window closed.
threading.Thread(target=time.sleep, args=(30,)).start()
run_quitting_on_termination(App())
print("closed", flush=True)
"""


def test_sigterm_after_close_removes_tracked_files(tmp_path: Path) -> None:
    import signal
    import subprocess
    import sys

    tracked = tmp_path / "clipboard.tiff"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    gui = subprocess.Popen(
        [sys.executable, "-c", _LATE_SIGTERM, str(tracked)],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert gui.stdout is not None
        assert gui.stdout.readline() == "closed\n"
        gui.send_signal(signal.SIGTERM)
        assert gui.wait(timeout=10) == -signal.SIGTERM
    finally:
        gui.kill()
        gui.wait()
    assert not tracked.exists()
