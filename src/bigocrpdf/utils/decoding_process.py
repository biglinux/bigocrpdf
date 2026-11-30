"""The app's side of the confined decoding process (``decoding_child``): every
image from outside the app is decoded there, never in this process, and its
answers are read within a deadline and refused unless they describe what the
request allows."""

import contextlib
import json
import os
import select
import shutil
import signal
import site
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Self

from PIL import Image

import bigocrpdf
from bigocrpdf.constants import IMAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import confined

# Bits per pixel of the modes a decoded image may come in; any other is refused.
MODE_BITS = {
    "1": 1,
    "L": 8,
    "P": 8,
    "LA": 16,
    "I;16": 16,
    "I;16B": 16,
    "RGB": 24,
    "LAB": 24,
    "CMYK": 32,
    "RGBA": 32,
    "I": 32,
}
_MAX_HEADER_BYTES = 64 << 10
# How often a request in progress looks at the cancel event.
_POLL_MS = 100

_STATE_LOCK = threading.Lock()
_state: str | None = None


class ImageDecodeError(ValueError):
    """An image the decoding process refused, or did not answer for within
    its limits; ``too_large`` when it is past the pixel budget."""

    def __init__(self, reason: str, too_large: bool = False) -> None:
        super().__init__(reason)
        self.too_large = too_large


@dataclass
class Frame:
    """One answer of the decoding process: its header, and the bytes it implies."""

    header: dict[str, Any]
    body: bytearray

    def image(self) -> Image.Image:
        """The decoded image an image frame carries."""
        image = Image.frombytes(self.header["mode"], tuple(self.header["size"]), self.body)
        if self.header.get("palette") is not None:
            image.putpalette(self.header["palette"])
        return image


class DecodingProcess:
    """The confined decoding process of one job or one image file: started
    at its first request and ended by ``close``. One thread uses it at a
    time; a set ``cancel_event`` ends a request in progress with
    InterruptedError."""

    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self._cancel_event = cancel_event or threading.Event()
        self._process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def raise_if_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise InterruptedError("image decode cancelled")

    def close(self) -> None:
        """End the decoding process, and with it any decode it runs."""
        if self._process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, signal.SIGKILL)
        self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout):
            if pipe is not None:
                pipe.close()
        self._process = None

    def frames(
        self, fields: dict[str, Any], payload: bytes | int, modes: Collection[str]
    ) -> Iterator[Frame]:
        """Each frame the process answers the request ``fields`` with, its
        payload given as bytes or as a file descriptor read from its start,
        an image frame in one of ``modes``.

        Raises ImageDecodeError for a refusal, a timeout, a process that
        ended, or an answer that describes no frame the request allows; and
        InterruptedError once cancelled. Leaving a request before its last
        frame, by any exception or by closing the iterator, ends the process,
        so the next request starts a new one.
        """
        self.raise_if_cancelled()
        length = len(payload) if isinstance(payload, bytes) else os.fstat(payload).st_size
        finished = False
        try:
            self._send(json.dumps({**fields, "length": length}).encode() + b"\n", payload, length)
            while True:
                deadline = time.monotonic() + IMAGE_DECODE_TIMEOUT_SECS
                header = self._header(deadline)
                if header.get("done") is True:
                    finished = True
                    return
                if "refused" in header:
                    finished = True
                    # Its text comes from the image's bytes: quoted, so it forges no log line.
                    reason = repr(str(header["refused"]))
                    raise ImageDecodeError(reason, header.get("too_large") is True)
                body_length = _body_length(header, fields, modes, length)
                yield Frame(header, self._read(body_length, deadline))
        except (ImageDecodeError, InterruptedError):
            raise
        except TimeoutError as error:
            raise ImageDecodeError(f"no answer within {IMAGE_DECODE_TIMEOUT_SECS} s") from error
        except (EOFError, BrokenPipeError) as error:
            raise ImageDecodeError(f"the decoding process ended: {error}") from error
        except OSError as error:
            raise ImageDecodeError(f"the decoding process cannot run: {error}") from error
        except (TypeError, ValueError) as error:
            raise ImageDecodeError(f"a malformed answer: {error}") from error
        finally:
            if not finished:
                self.close()

    def _send(self, request: bytes, payload: bytes | int, length: int) -> None:
        """Write a request, starting the process when none runs; one that
        ended between requests is started again once."""
        deadline = time.monotonic() + IMAGE_DECODE_TIMEOUT_SECS
        for attempt in range(2):
            if self._process is None or self._process.poll() is not None:
                self.close()
                self._process = _start()
            try:
                self._write(request, deadline)
                if isinstance(payload, bytes):
                    self._write(payload, deadline)
                else:
                    self._write_file(payload, length, deadline)
                return
            except BrokenPipeError:
                self.close()
                if attempt:
                    raise

    def _write(self, data: bytes, deadline: float) -> None:
        assert self._process is not None and self._process.stdin is not None
        fd = self._process.stdin.fileno()
        view = memoryview(data)
        while view:
            self._wait(fd, select.POLLOUT, deadline)
            with contextlib.suppress(BlockingIOError):
                view = view[os.write(fd, view) :]

    def _write_file(self, source: int, length: int, deadline: float) -> None:
        assert self._process is not None and self._process.stdin is not None
        fd = self._process.stdin.fileno()
        offset = 0
        while offset < length:
            self._wait(fd, select.POLLOUT, deadline)
            try:
                sent = os.sendfile(fd, source, offset, length - offset)
            except BlockingIOError:
                continue
            if not sent:
                raise ImageDecodeError("the image file shrank while it was read")
            offset += sent

    def _header(self, deadline: float) -> dict[str, Any]:
        length = int.from_bytes(self._read(8, deadline), "big")
        if length > _MAX_HEADER_BYTES:
            raise ValueError(f"a {length}-byte answer header")
        header = json.loads(self._read(length, deadline))
        if not isinstance(header, dict):
            raise TypeError("an answer that is no JSON object")
        return header

    def _read(self, count: int, deadline: float) -> bytearray:
        """``count`` bytes of the process's answer, read as they come."""
        assert self._process is not None and self._process.stdout is not None
        fd = self._process.stdout.fileno()
        data = bytearray(count)
        view = memoryview(data)
        while view:
            self._wait(fd, select.POLLIN, deadline)
            read = os.readv(fd, [view])
            if not read:
                raise EOFError("its output closed")
            view = view[read:]
        return data

    def _wait(self, fd: int, event: int, deadline: float) -> None:
        """Wait until ``fd`` is ready for ``event``: TimeoutError past
        ``deadline``, InterruptedError, with the process ended, once cancelled."""
        poller = select.poll()
        poller.register(fd, event)
        while True:
            if self._cancel_event.is_set():
                self.close()
                self.raise_if_cancelled()
            if time.monotonic() > deadline:
                raise TimeoutError
            if poller.poll(_POLL_MS):
                return


def _body_length(
    header: dict[str, Any], fields: dict[str, Any], modes: Collection[str], payload_length: int
) -> int:
    """How many bytes follow ``header``: ValueError unless it is the frame the
    request ``fields`` asks for, a page count for ``count`` within its
    ``max_pages``, a stored JPEG for ``jpeg`` no larger than the file, and
    otherwise an image within its pixels and ``fit`` in one of ``modes``."""
    action = fields.get("action")
    if action == "count":
        expected = "pages"
    elif action == "jpeg":
        expected = "stored"
    else:
        expected = "mode"
    if expected not in header:
        raise ValueError(f"an answer without {expected!r}: {sorted(header)!r}")
    if expected == "mode":
        mode, size, palette = header["mode"], header.get("size"), header.get("palette")
        if mode not in modes:
            raise ValueError(f"an image in mode {mode!r}")
        max_pixels = max(fields["max_pixels"], fields.get("reduced_pixels", 0))
        fit = fields.get("fit") or (sys.maxsize, sys.maxsize)
        if not (
            isinstance(size, list)
            and len(size) == 2
            and all(
                type(side) is int and 0 < side <= limit
                for side, limit in zip(size, fit, strict=True)
            )
            and size[0] * size[1] <= max_pixels
        ):
            raise ValueError(f"an image of size {size!r}")
        if (palette is None) is (mode == "P"):
            raise ValueError(f"an image in mode {mode!r} with palette {palette is not None}")
        if palette is not None and not (
            isinstance(palette, list)
            and len(palette) <= 768
            and len(palette) % 3 == 0
            and all(type(entry) is int and 0 <= entry <= 255 for entry in palette)
        ):
            raise ValueError("a malformed palette")
        return -(-size[0] * MODE_BITS[mode] // 8) * size[1]
    if expected == "pages":
        pages, size = header["pages"], header.get("size")
        if not (type(pages) is int and 0 < pages <= fields["max_pages"]):
            raise ValueError(f"{pages!r} pages")
        if not (
            isinstance(size, list)
            and len(size) == 2
            and all(type(side) is int and side > 0 for side in size)
        ):
            raise ValueError(f"a first page of size {size!r}")
        return 0
    length = header.get("length", 0)
    if header["stored"] is not None and not (type(length) is int and 0 < length <= payload_length):
        raise ValueError(f"a stored JPEG of {length!r} bytes")
    return 0 if header["stored"] is None else length


def _start() -> subprocess.Popen[bytes]:
    """``decoding_child`` in the Poppler tools' sandbox, in a session of its
    own so ``close`` ends its forks with it, importing what this process
    imports (``_import_path``)."""
    jbig2dec = shutil.which("jbig2dec")
    import_path = _import_path()
    env = {"LANG": "C.UTF-8"}
    if import_path:
        env["PYTHONPATH"] = os.pathsep.join(import_path)
    read = [*import_path, *([jbig2dec] if jbig2dec else [])]
    argv = [sys.executable, "-P", "-m", "bigocrpdf.utils.decoding_child", jbig2dec or ""]
    process = subprocess.Popen(
        confined(argv, read=read, env=env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
        env=env,
        start_new_session=True,
    )
    assert process.stdin is not None
    os.set_blocking(process.stdin.fileno(), False)
    return process


def _import_path() -> list[str]:
    """The directories this process imports from that the interpreter does not
    search by itself: this package's tree when it runs from a checkout, and
    the site-packages a virtual environment, the user or a Nix wrapper adds.
    The child is given them first, so it runs this code, not an installed copy."""
    root = os.path.dirname(os.path.dirname(bigocrpdf.__file__))
    found = [root]
    found += [p for p in sys.path if os.path.basename(p) in ("site-packages", "dist-packages")]
    # The sandbox runs the base interpreter (``confined`` resolves the
    # executable), so a virtual environment's site-packages are not its own.
    own = set(site.getsitepackages([sys.base_prefix, sys.base_exec_prefix]))
    return [p for p in dict.fromkeys(found) if p not in own and os.path.isdir(p)]


def decoder_state() -> str:
    """``"ready"`` when the decoding process decodes an image of our own,
    else ``"unavailable (<why>)"``, warned once: then every image from
    outside the app is refused. Probed once per process."""
    global _state
    with _STATE_LOCK:
        if _state is None:
            _state = _probe()
        return _state


def _probe() -> str:
    buffer = BytesIO()
    Image.new("L", (8, 8)).save(buffer, "JPEG")
    fields = {"kind": "jpeg", "max_pixels": 64, "reduced_pixels": 0}
    try:
        with DecodingProcess() as process:
            [frame] = process.frames(fields, buffer.getvalue(), ("L",))
    except (ImageDecodeError, OSError, ValueError) as error:
        logger.warning(f"No image from outside the app can be decoded: {error}")
        return f"unavailable ({str(error)[:200]})"
    if frame.header["size"] != [8, 8]:
        return f"unavailable (the probe decoded to {frame.header['size']!r})"
    return "ready"
