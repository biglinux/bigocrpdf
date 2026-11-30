"""
Centralized temporary file management.

Temporary files and directories go to the system temporary directory, tracked
and removed at exit; staging directories beside published outputs are swept
when the run that made them is gone.
"""

import atexit
import contextlib
import fcntl
import os
import re
import shutil
import socket
import stat
import tempfile
import time
import weakref
from collections.abc import Generator, Mapping
from pathlib import Path

from bigocrpdf.utils.logger import logger

# A staging directory this recent may belong to a run, in another PID
# namespace, that made it and has not locked it yet.
_STAGING_GRACE_SECONDS = 60

# Paths this process created, removed at exit.
_tracked_files: set[str] = set()
_tracked_dirs: set[str] = set()
_cleanup_registered = False


def _register_cleanup() -> None:
    """Register the exit cleanup exactly once. SIGTERM reaches it through
    each entry point's own handler, which exits normally or, once the GUI's
    main loop has returned, calls ``cleanup_all`` itself."""
    global _cleanup_registered
    if not _cleanup_registered:
        _cleanup_registered = True
        atexit.register(cleanup_all)


def get_free_space(path: str | Path) -> int:
    """Return free bytes on the filesystem containing *path*."""
    try:
        st = os.statvfs(str(path))
        return st.f_bavail * st.f_frsize
    except OSError:
        return 0


def _nearest_existing_folder(path: str | Path) -> Path:
    """Return *path*, or the nearest parent that exists, where a missing folder will be made."""
    folder = Path(path)
    while not folder.exists():
        folder = folder.parent
    return folder


def check_disk_space(needs: Mapping[str, int]) -> tuple[bool, str]:
    """Check whether each filesystem has room for the bytes *needs* puts in
    its folders (or their nearest existing parents), summed per filesystem.

    Returns:
        (ok, message); *ok* is False when space is insufficient or cannot be measured.
    """
    from bigocrpdf.utils.i18n import _, describe_error

    needed_by_device: dict[int, tuple[Path, int]] = {}
    try:
        for path, needed in needs.items():
            folder = _nearest_existing_folder(path)
            device = os.stat(folder).st_dev
            measured, total = needed_by_device.get(device, (folder, 0))
            needed_by_device[device] = (measured, total + needed)
        for folder, needed_bytes in needed_by_device.values():
            stats = os.statvfs(folder)
            free = stats.f_bavail * stats.f_frsize
            if free < needed_bytes:
                needed_mb = needed_bytes / (1024 * 1024)
                free_mb = free / (1024 * 1024)
                return False, _(
                    "Not enough disk space. Need {needed:.0f} MB but only {free:.0f} MB available."
                ).format(needed=needed_mb, free=free_mb)
    except OSError as error:
        return False, _("Cannot determine free space: {error}").format(error=describe_error(error))
    return True, ""


def check_writable(path: str | Path) -> tuple[bool, str]:
    """Check whether *path* (or its nearest existing parent) is writable."""
    folder = _nearest_existing_folder(path)
    if not os.access(folder, os.W_OK):
        from bigocrpdf.utils.i18n import _

        return False, _("No write permission for folder: {path}").format(path=str(folder))
    return True, ""


def mkstemp(suffix: str = "", prefix: str = "bigocrpdf_") -> tuple[int, str]:
    """Create a temp file, tracked for cleanup."""
    _register_cleanup()
    fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix)
    _tracked_files.add(path)
    return fd, path


def mkdtemp(suffix: str = "", prefix: str = "bigocrpdf_") -> str:
    """Create a temp directory, tracked for cleanup."""
    _register_cleanup()
    path = tempfile.mkdtemp(suffix=suffix, prefix=prefix)
    _tracked_dirs.add(path)
    return path


def reserve_output_pdf(output_dir: Path, role: str) -> Path:
    """Reserve a private, unpredictable PDF path on the output filesystem."""
    descriptor, path = tempfile.mkstemp(
        prefix=f".bigocr_{role}_",
        suffix=".pdf",
        dir=output_dir,
    )
    os.close(descriptor)
    return Path(path)


class _HeldDirectory(tempfile.TemporaryDirectory):
    """A temporary directory whose owner holds a lock on it until cleanup, so
    a sweep in another PID namespace or on another host sharing the folder
    can tell it is in use."""

    def __init__(self, prefix: str, dir: Path) -> None:
        super().__init__(prefix=prefix, dir=dir)
        lock = os.open(self.name, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError:
            # NFS and SMB may refuse a lock on a directory: the PID check
            # still guards it, and a sweep that cannot lock it leaves it.
            os.close(lock)
            self._unlock = lambda: None
            return
        self._unlock = weakref.finalize(self, os.close, lock)

    def cleanup(self) -> None:
        self._unlock()
        super().cleanup()


def staging_directory(directory: Path, prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create a private directory in ``directory``: a hidden staging folder for
    outputs published there, or a job's scratch space in the temp directory.

    The name records this process's PID and host, and the process holds a lock
    on it, so a later call can remove the ones a crashed or killed run left
    behind, and the files ``held_temp_file`` made: entries owned by this user,
    unchanged for a minute, whose process on this host is gone and whose lock
    nobody holds.
    """
    host = socket.gethostname()
    # pid_max is at most 2**22, seven digits.
    stale = re.compile(rf"(?:\.bigocr|bigocrpdf)_[a-z_]+_(\d{{1,7}})@{re.escape(host)}@")
    with os.scandir(directory) as entries:
        for entry in entries:
            match = stale.match(entry.name)
            if match is None or not _staging_owner_gone(entry, int(match[1])):
                continue
            logger.info(f"Removing staging entry left by an interrupted run: {entry.path}")
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                Path(entry.path).unlink(missing_ok=True)
    return _HeldDirectory(prefix=f"{prefix}{os.getpid()}@{host}@", dir=directory)


@contextlib.contextmanager
def held_temp_file(prefix: str, suffix: str) -> Generator[str]:
    """A private file in the temp directory, removed on exit.

    Named and locked as ``staging_directory`` names its directories, so the
    next job's sweep of the temp directory removes it after a SIGKILL.
    """
    fd, path = tempfile.mkstemp(
        suffix=suffix, prefix=f"{prefix}{os.getpid()}@{socket.gethostname()}@"
    )
    try:
        # NFS and SMB may refuse the lock; the PID check still guards the file.
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield path
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        finally:
            os.close(fd)


def _staging_owner_gone(entry: os.DirEntry[str], pid: int) -> bool:
    try:
        info = entry.stat(follow_symlinks=False)
    except OSError:
        return False
    is_dir = stat.S_ISDIR(info.st_mode)
    if not (is_dir or stat.S_ISREG(info.st_mode)) or info.st_uid != os.getuid():
        return False
    if time.time() - info.st_mtime < _STAGING_GRACE_SECONDS:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    except OSError:
        return False
    else:
        return False
    try:
        held = os.open(entry.path, os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if is_dir else 0))
    except OSError:
        return False
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    finally:
        os.close(held)
    return True


def track_file(path: str) -> None:
    """Add an existing file to the cleanup registry."""
    _register_cleanup()
    _tracked_files.add(path)


def track_dir(path: str) -> None:
    """Add an existing directory to the cleanup registry."""
    _register_cleanup()
    _tracked_dirs.add(path)


def remove_tracked_file(path: str) -> bool:
    """Remove an exact file only when this process registered its ownership."""
    if path not in _tracked_files:
        return False
    try:
        os.unlink(path)
    except FileNotFoundError:
        _tracked_files.discard(path)
        return True
    except OSError:
        return False
    _tracked_files.discard(path)
    return True


def remove_file(path: str) -> None:
    """Remove a tracked temp file immediately."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        _tracked_files.discard(path)
    except OSError:
        return
    else:
        _tracked_files.discard(path)


def remove_dir(path: str) -> None:
    """Remove a tracked temp directory immediately."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        _tracked_dirs.discard(path)
    except OSError:
        return
    else:
        _tracked_dirs.discard(path)


def _cleanup_tracked_files() -> None:
    """Remove tracked temporary files."""
    for path in list(_tracked_files):
        try:
            os.unlink(path)
        except FileNotFoundError:
            _tracked_files.discard(path)
        except OSError:
            continue
        else:
            _tracked_files.discard(path)
            logger.debug(f"Cleaned temp file: {path}")


def _cleanup_tracked_dirs() -> None:
    """Remove tracked temporary directories."""
    for path in list(_tracked_dirs):
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            _tracked_dirs.discard(path)
        except OSError:
            continue
        else:
            _tracked_dirs.discard(path)
            logger.debug(f"Cleaned temp dir: {path}")


def cleanup_all() -> None:
    """Remove all tracked temp files and directories.

    Safe to call multiple times (idempotent).
    """
    _cleanup_tracked_files()
    _cleanup_tracked_dirs()
