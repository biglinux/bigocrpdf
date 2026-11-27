"""
Centralized temporary file management.

Provides smart temp directory selection based on available space, automatic
cleanup on exit, and tracking of all temp files and directories to prevent
orphaned files.
"""

import atexit
import fcntl
import os
import re
import shutil
import socket
import stat
import tempfile
import time
import weakref
from pathlib import Path

from bigocrpdf.utils.logger import logger

_APP_CACHE_DIR = Path.home() / ".cache" / "bigocrpdf"
_TMPFS_HEADROOM_RATIO = 0.50  # Use /tmp only if needed < 50% of free RAM
_MIN_FREE_BYTES = 100 * 1024 * 1024  # 100 MB absolute minimum
# A staging directory this recent may belong to a run, in another PID
# namespace, that made it and has not locked it yet.
_STAGING_GRACE_SECONDS = 60

# Paths this process created, removed at exit.
_tracked_files: set[str] = set()
_tracked_dirs: set[str] = set()
_cleanup_registered = False
_run_cache_dir: Path | None = None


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


def check_disk_space(path: str | Path, needed_bytes: int) -> tuple[bool, str]:
    """Check whether the folder *path*, or its nearest existing parent, has at
    least *needed_bytes* free.

    Returns:
        (ok, message); *ok* is False when space is insufficient or cannot be measured.
    """
    from bigocrpdf.utils.i18n import _, describe_error

    try:
        stats = os.statvfs(_nearest_existing_folder(path))
    except OSError as error:
        return False, _("Cannot determine free space: {error}").format(error=describe_error(error))
    free = stats.f_bavail * stats.f_frsize
    if free < needed_bytes:
        needed_mb = needed_bytes / (1024 * 1024)
        free_mb = free / (1024 * 1024)
        return False, _(
            "Not enough disk space. Need {needed:.0f} MB but only {free:.0f} MB available."
        ).format(needed=needed_mb, free=free_mb)
    return True, ""


def check_writable(path: str | Path) -> tuple[bool, str]:
    """Check whether *path* (or its nearest existing parent) is writable."""
    folder = _nearest_existing_folder(path)
    if not os.access(folder, os.W_OK):
        from bigocrpdf.utils.i18n import _

        return False, _("No write permission for folder: {path}").format(path=str(folder))
    return True, ""


def choose_temp_base(needed_bytes: int = 0) -> Path:
    """Choose the best base directory for temporary files.

    Strategy:
      1. If *needed_bytes* < 50 % of free space on the system temp dir → use it.
      2. Otherwise try ~/.cache/bigocrpdf if it has enough room.
      3. Fall back to the system temp dir regardless (let the OS handle it).
    """
    system_temp_dir = tempfile.gettempdir()
    tmp_free = get_free_space(system_temp_dir)

    # Prefer /tmp when plenty of headroom
    if needed_bytes == 0 or (tmp_free > 0 and needed_bytes < tmp_free * _TMPFS_HEADROOM_RATIO):
        return Path(tempfile.gettempdir())

    # Try persistent cache dir
    cache_free = get_free_space(str(_APP_CACHE_DIR.parent))
    if cache_free > needed_bytes + _MIN_FREE_BYTES:
        return _get_run_cache_dir()

    # Fallback: the system temp dir is best-effort
    return Path(system_temp_dir)


def _get_run_cache_dir() -> Path:
    """Return this process's private cache namespace."""
    global _run_cache_dir
    if _run_cache_dir is not None and _run_cache_dir.is_dir():
        return _run_cache_dir

    _APP_CACHE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_dir = Path(
        tempfile.mkdtemp(
            prefix=f"run-{os.getpid()}-",
            dir=_APP_CACHE_DIR,
        )
    )
    _tracked_dirs.add(str(run_dir))
    _run_cache_dir = run_dir
    return run_dir


def mkstemp(
    suffix: str = "",
    prefix: str = "bigocrpdf_",
    needed_bytes: int = 0,
) -> tuple[int, str]:
    """Create a temp file in the best directory, tracked for cleanup."""
    _register_cleanup()
    base = choose_temp_base(needed_bytes)
    fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=str(base))
    _tracked_files.add(path)
    return fd, path


def mkdtemp(
    suffix: str = "",
    prefix: str = "bigocrpdf_",
    needed_bytes: int = 0,
) -> str:
    """Create a temp directory in the best location, tracked for cleanup."""
    _register_cleanup()
    base = choose_temp_base(needed_bytes)
    path = tempfile.mkdtemp(suffix=suffix, prefix=prefix, dir=str(base))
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
    behind: directories owned by this user, unchanged for a minute, whose
    process on this host is gone and whose lock nobody holds.
    """
    host = socket.gethostname()
    # pid_max is at most 2**22, seven digits.
    stale = re.compile(rf"(?:\.bigocr|bigocrpdf)_[a-z_]+_(\d{{1,7}})@{re.escape(host)}@")
    with os.scandir(directory) as entries:
        for entry in entries:
            match = stale.match(entry.name)
            if match is None or not _staging_owner_gone(entry, int(match[1])):
                continue
            logger.info(f"Removing staging directory left by an interrupted run: {entry.path}")
            shutil.rmtree(entry.path, ignore_errors=True)
    return _HeldDirectory(prefix=f"{prefix}{os.getpid()}@{host}@", dir=directory)


def _staging_owner_gone(entry: os.DirEntry[str], pid: int) -> bool:
    try:
        info = entry.stat(follow_symlinks=False)
    except OSError:
        return False
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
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
        held = os.open(entry.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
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
    global _run_cache_dir
    _cleanup_tracked_files()
    _cleanup_tracked_dirs()
    _run_cache_dir = None
