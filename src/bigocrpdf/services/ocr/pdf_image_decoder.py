"""Decode the images a user's PDF stores, outside the application process.

A few kilobytes of Flate or JPEG can decode to gigabytes whatever /Width and
/Height say, and the decoders are C code reading hostile bytes. So a gray or
RGB JPEG or JPEG 2000 stream goes to glycin's sandboxed loaders, and every
other image (Flate and LZW samples with their color space and /Decode, CCITT,
JBIG2, a CMYK JPEG) to ``pdf_image_child``: a process confined like the Poppler
tools that forks one decoder per image, limited in memory and CPU time. Where
glycin cannot run, JPEG and JPEG 2000 go there too. The pixels come back raw;
nothing here decodes them in process.
"""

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
from io import BytesIO
from typing import Self

import gi
import pikepdf
from PIL import Image

import bigocrpdf
from bigocrpdf.constants import PDF_IMAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.services.ocr.pdf_image_child import stores_its_format
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import confined

gi.require_version("Gly", "2")
from gi.repository import Gio, GLib, Gly

GLYCIN = "glycin"
_ASCII_FILTERS = frozenset({"/ASCIIHexDecode", "/ASCII85Decode"})
# Color spaces a JPEG's own decode gives: glycin decodes CMYK to RGB, and the
# rest (Indexed, Separation, DeviceN, Lab) need the PDF image model the child
# applies.
_GLYCIN_COLOR_SPACES = frozenset({"/DeviceGray", "/DeviceRGB", "/CalGray", "/CalRGB"})
_GLYCIN_MIME_TYPES = {
    "/DCTDecode": frozenset({"image/jpeg"}),
    "/JPXDecode": frozenset({"image/jp2", "image/x-jp2-codestream"}),
}
_GLYCIN_MODES = {Gly.MemoryFormat.G8: "L", Gly.MemoryFormat.R8G8B8: "RGB"}
# Named, never AUTO: where bwrap cannot make its namespaces, AUTO runs the
# loaders unconfined; a named sandbox fails instead, and the child decodes.
_GLYCIN_SANDBOX = (
    Gly.SandboxSelector.FLATPAK_SPAWN if os.environ.get("FLATPAK_ID") else Gly.SandboxSelector.BWRAP
)
# What the child keeps of the image dictionary: its masks are never decoded.
_IMAGE_KEYS = frozenset(
    {
        "/Type",
        "/Subtype",
        "/Width",
        "/Height",
        "/BitsPerComponent",
        "/ColorSpace",
        "/Decode",
        "/DecodeParms",
        "/Filter",
        "/ImageMask",
        "/Length",
    }
)
# Bits per pixel of the modes the child may answer with; anything else is refused.
_MODE_BITS = {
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
# How often a decode in progress looks at the job's cancel event.
_POLL_MS = 100

_GLYCIN_LOCK = threading.Lock()
_glycin_state: str | None = None


class _TooLarge(ValueError):
    """An image whose header states more pixels than the caller decodes."""


class PdfImageDecoder:
    """Decodes the images of a user's PDF for one job: in glycin, or in a fork
    of the job's decoding process, started at its first image and ended by
    ``close``. One thread uses it at a time; a set ``cancel_event`` ends a
    decode in progress with InterruptedError."""

    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self._cancel_event = cancel_event or threading.Event()
        self._process: subprocess.Popen | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def open(self, xobject: pikepdf.Stream, max_pixels: float) -> Image.Image | None:
        """The image XObject's own samples as PIL, without its masks, or None
        when it is larger than ``max_pixels`` or cannot be decoded within the
        decoders' memory and time limits. Never raises for the image's content."""
        self._raise_if_cancelled()
        try:
            width, height = int(xobject.get("/Width", 0)), int(xobject.get("/Height", 0))
        except (TypeError, ValueError):
            logger.info("Skipping an image whose size is not a number")
            return None
        if width <= 0 or height <= 0 or width * height > max_pixels:
            logger.info(f"Skipping a {width}x{height} image: past {max_pixels:.0f} pixels")
            return None
        try:
            filters = _filters(xobject)
            if _stored_as_is(xobject, filters):
                data = _without_ascii_filters(xobject, filters)
                if not stores_its_format(filters[-1], data):
                    raise ValueError(f"the {filters[-1]} stream holds another format")
                if jpeg_decoder_state() == GLYCIN:
                    return _decode_with_glycin(data, filters[-1], max_pixels, self._cancel_event)
            return self._decode_in_child("image", _standalone_pdf(xobject), max_pixels)
        except InterruptedError:
            raise
        except (pikepdf.PikepdfError, OSError, ValueError) as error:
            logger.info(f"Skipping an image that cannot be read: {error}")
            return None

    def open_stored(
        self, data: bytes, filter_name: str, max_pixels: float, reduced_pixels: float = 0
    ) -> Image.Image | None:
        """A JPEG (``/DCTDecode``) or JPEG 2000 (``/JPXDecode``) stream as a
        PDF stores it and ``pdfimages -j -jp2`` writes it, read as stored,
        whatever its Exif orientation says: within ``max_pixels``, or a JPEG
        past it at the largest 1/2, 1/4 or 1/8 scale within ``reduced_pixels``,
        which only the child decodes. None when it cannot be decoded so."""
        self._raise_if_cancelled()
        kind = "jpeg" if filter_name == "/DCTDecode" else "jpx"
        try:
            if not stores_its_format(filter_name, data):
                raise ValueError(f"the {filter_name} stream holds another format")
            if jpeg_decoder_state() == GLYCIN:
                try:
                    return _decode_with_glycin(data, filter_name, max_pixels, self._cancel_event)
                except _TooLarge:
                    if kind != "jpeg" or reduced_pixels <= 0:
                        raise
            return self._decode_in_child(kind, data, max_pixels, reduced_pixels)
        except InterruptedError:
            raise
        except (OSError, ValueError) as error:
            logger.info(f"Skipping an image that cannot be read: {error}")
            return None

    def _raise_if_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise InterruptedError("PDF image decode cancelled")

    def close(self) -> None:
        """End the decoding process, and with it any decode it runs."""
        if self._process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, signal.SIGKILL)
        self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout):
            # A request left unsent would be flushed into the closed pipe.
            if pipe is not None:
                with contextlib.suppress(BrokenPipeError):
                    pipe.close()
        self._process = None

    def _decode_in_child(
        self, kind: str, payload: bytes, max_pixels: float, reduced_pixels: float = 0
    ) -> Image.Image | None:
        fields = {"max_pixels": int(max_pixels), "reduced_pixels": int(reduced_pixels)}
        request = {"kind": kind, **fields, "length": len(payload)}
        self._send(json.dumps(request).encode() + b"\n", payload)
        deadline = time.monotonic() + PDF_IMAGE_DECODE_TIMEOUT_SECS
        try:
            length = int.from_bytes(self._receive(8, deadline), "big")
            if length > _MAX_HEADER_BYTES:
                raise ValueError(f"a {length}-byte answer header")
            answer = json.loads(self._receive(length, deadline))
            if not isinstance(answer, dict):
                raise TypeError("an answer that is no JSON object")
            if "refused" in answer:
                # Its text comes from the image's bytes: quoted, so it forges no log line.
                logger.info(f"Skipping an image the decoder refused: {str(answer['refused'])!r}")
                return None
            mode, size, palette = _answer_fields(answer, max_pixels)
            row = -(-size[0] * _MODE_BITS[mode] // 8)
            image = Image.frombytes(mode, size, self._receive(row * size[1], deadline))
        except TimeoutError:
            self.close()
            logger.info(f"Skipping an image that took over {PDF_IMAGE_DECODE_TIMEOUT_SECS} s")
            return None
        except (EOFError, TypeError, ValueError) as error:
            self.close()
            logger.info(f"Skipping an image the decoder did not answer for: {error}")
            return None
        if palette is not None:
            image.putpalette(palette)
        return image

    def _send(self, request: bytes, payload: bytes) -> None:
        """Write a request, starting the decoding process when none runs; one
        that ended between images is started again once."""
        for attempt in range(2):
            if self._process is None or self._process.poll() is not None:
                self.close()
                self._process = _start_decoding_process()
            assert self._process.stdin is not None
            try:
                self._process.stdin.write(request)
                self._process.stdin.write(payload)
                self._process.stdin.flush()
                return
            except BrokenPipeError:
                self.close()
                if attempt:
                    raise

    def _receive(self, count: int, deadline: float) -> bytearray:
        """``count`` bytes of the decoding process's answer, read as they come
        until ``deadline`` (TimeoutError) or the job's cancellation."""
        assert self._process is not None and self._process.stdout is not None
        fd = self._process.stdout.fileno()
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        data = bytearray(count)
        view = memoryview(data)
        while view:
            if self._cancel_event.is_set():
                self.close()
                self._raise_if_cancelled()
            if time.monotonic() > deadline:
                raise TimeoutError
            if not poller.poll(_POLL_MS):
                continue
            read = os.readv(fd, [view])
            if not read:
                raise EOFError("the decoding process ended")
            view = view[read:]
        return data


def jpeg_decoder_state() -> str:
    """``GLYCIN`` when glycin's sandboxed loaders decode JPEG and JPEG 2000 in
    this process, else ``"pdf_image_child (<why glycin cannot>)"``; probed once
    per process by decoding a JPEG of our own."""
    global _glycin_state
    with _GLYCIN_LOCK:
        if _glycin_state is None:
            _glycin_state = _probe_glycin()
        return _glycin_state


def _probe_glycin() -> str:
    buffer = BytesIO()
    Image.new("L", (8, 8)).save(buffer, "JPEG")
    try:
        _decode_with_glycin(buffer.getvalue(), "/DCTDecode", 64, threading.Event())
    except ValueError as error:
        logger.warning(f"JPEG and JPEG 2000 decode in the limited child: {error}")
        return f"pdf_image_child ({str(error)[:200]})"
    return GLYCIN


def _start_decoding_process() -> subprocess.Popen:
    """``pdf_image_child`` in the Poppler tools' sandbox, in a session of its
    own so ``close`` ends its forks with it, importing what this process
    imports (``_import_path``)."""
    jbig2dec = shutil.which("jbig2dec")
    import_path = _import_path()
    env = {"LANG": "C.UTF-8"}
    if import_path:
        env["PYTHONPATH"] = os.pathsep.join(import_path)
    read = [*import_path, *([jbig2dec] if jbig2dec else [])]
    argv = [sys.executable, "-P", "-m", "bigocrpdf.services.ocr.pdf_image_child", jbig2dec or ""]
    return subprocess.Popen(
        confined(argv, read=read, env=env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )


def _import_path() -> list[str]:
    """The directories this process imports from that the interpreter does not
    search by itself: this package's tree when it runs from a checkout, and
    the site-packages a virtual environment, the user or a Nix wrapper adds.
    The child is given them first, so it runs this code, not an installed copy."""
    root = os.path.dirname(os.path.dirname(bigocrpdf.__file__))
    found = [root]
    found += [p for p in sys.path if os.path.basename(p) in ("site-packages", "dist-packages")]
    own = set(site.getsitepackages())
    return [p for p in dict.fromkeys(found) if p not in own and os.path.isdir(p)]


def _answer_fields(
    answer: dict, max_pixels: float
) -> tuple[str, tuple[int, int], list[int] | None]:
    """The mode, size and palette of a decoded image, refused (ValueError)
    unless they describe an image within ``max_pixels`` in a known mode."""
    mode, size, palette = answer.get("mode"), answer.get("size"), answer.get("palette")
    if mode not in _MODE_BITS:
        raise ValueError(f"an image in mode {mode!r}")
    if not (
        isinstance(size, list)
        and len(size) == 2
        and all(type(side) is int and side > 0 for side in size)
        and size[0] * size[1] <= max_pixels
    ):
        raise ValueError(f"an image of size {size!r}")
    if palette is not None and not (
        isinstance(palette, list)
        and len(palette) <= 1024
        and all(type(entry) is int and 0 <= entry <= 255 for entry in palette)
    ):
        raise ValueError("a malformed palette")
    return mode, (size[0], size[1]), palette


def _filters(xobject: pikepdf.Stream) -> list[str]:
    filters = xobject.get("/Filter")
    if isinstance(filters, pikepdf.Array):
        return [str(name) for name in filters]
    return [] if filters is None else [str(filters)]


def _stored_as_is(xobject: pikepdf.Stream, filters: list[str]) -> bool:
    """Whether the image is a gray or RGB JPEG or JPEG 2000 stream, behind
    ASCII filters at most, whose own decode gives its pixels."""
    if not filters or filters[-1] not in _GLYCIN_MIME_TYPES:
        return False
    if not set(filters[:-1]) <= _ASCII_FILTERS:
        return False
    space = xobject.get("/ColorSpace")
    if isinstance(space, pikepdf.Array) and len(space) and space[0] == "/ICCBased":
        profile = space[1] if len(space) > 1 else None
        return isinstance(profile, pikepdf.Stream) and profile.get("/N") in (1, 3)
    return space is None or str(space) in _GLYCIN_COLOR_SPACES


def _without_ascii_filters(xobject: pikepdf.Stream, filters: list[str]) -> bytes:
    """The JPEG or JPEG 2000 bytes from under the ASCII filters ReportLab
    writes its JPEGs with."""
    raw = xobject.read_raw_bytes()
    if len(filters) == 1:
        return raw
    with pikepdf.new() as scratch:
        text = pikepdf.Stream(scratch, raw)
        text.Filter = pikepdf.Array([pikepdf.Name(name) for name in filters[:-1]])
        return text.read_bytes()


def _decode_with_glycin(
    data: bytes, filter_name: str, max_pixels: float, cancel_event: threading.Event
) -> Image.Image:
    """The image glycin decodes from ``data``: refused (ValueError) unless
    glycin read it as the format ``filter_name`` names, ``_TooLarge`` past
    ``max_pixels``; InterruptedError once ``cancel_event`` is set."""
    loader = Gly.Loader.new_for_bytes(GLib.Bytes.new(data))
    loader.set_sandbox_selector(_GLYCIN_SANDBOX)
    loader.set_accepted_memory_formats(
        Gly.MemoryFormatSelection.G8 | Gly.MemoryFormatSelection.R8G8B8
    )
    # A PDF draws a JPEG as stored, whatever its Exif orientation says.
    loader.set_apply_transformations(False)
    context = GLib.MainContext.new()
    context.push_thread_default()
    cancellable = Gio.Cancellable()
    deadline = time.monotonic() + PDF_IMAGE_DECODE_TIMEOUT_SECS
    watch = GLib.timeout_source_new(min(_POLL_MS, PDF_IMAGE_DECODE_TIMEOUT_SECS * 1000))
    watch.set_callback(_stop_glycin, (cancellable, cancel_event, deadline))
    watch.attach(context)
    try:
        image = loader.load_finish(_finished(context, loader.load_async, cancellable))
        if image.get_mime_type() not in _GLYCIN_MIME_TYPES[filter_name]:
            raise ValueError(f"the {filter_name} stream holds {image.get_mime_type()}")
        if image.get_width() * image.get_height() > max_pixels:
            raise _TooLarge(f"the image holds {image.get_width()}x{image.get_height()} pixels")
        frame = image.next_frame_finish(_finished(context, image.next_frame_async, cancellable))
    except GLib.Error as error:
        if cancel_event.is_set():
            raise InterruptedError("PDF image decode cancelled") from error
        if time.monotonic() >= deadline:
            raise ValueError(f"glycin took over {PDF_IMAGE_DECODE_TIMEOUT_SECS} s") from error
        cause = error.message.splitlines()[0] if error.message else str(error.code)
        raise ValueError(f"glycin cannot decode it: {cause}") from error
    finally:
        watch.destroy()
        context.pop_thread_default()
    mode = _GLYCIN_MODES[frame.get_memory_format()]
    size = (frame.get_width(), frame.get_height())
    pixels = frame.get_buf_bytes().get_data()
    return Image.frombytes(mode, size, pixels, "raw", mode, frame.get_stride())


def _stop_glycin(stop: tuple[Gio.Cancellable, threading.Event, float]) -> bool:
    cancellable, cancel_event, deadline = stop
    if cancel_event.is_set() or time.monotonic() >= deadline:
        cancellable.cancel()
        return GLib.SOURCE_REMOVE
    return GLib.SOURCE_CONTINUE


def _finished(context: GLib.MainContext, start, cancellable: Gio.Cancellable) -> Gio.AsyncResult:
    """Run glycin's asynchronous ``start`` on ``context`` until it finishes,
    which a cancellation also does."""
    results: list[Gio.AsyncResult] = []
    start(cancellable, lambda _source, result: results.append(result))
    while not results:
        context.iteration(True)
    return results[0]


def _standalone_pdf(xobject: pikepdf.Stream) -> bytes:
    """A PDF whose /Root /Image is the image, its streams copied raw."""
    with pikepdf.new() as scratch:
        image = scratch.copy_foreign(xobject)
        for key in set(image.keys()) - _IMAGE_KEYS:
            del image[key]
        scratch.Root.Image = image
        buffer = BytesIO()
        scratch.save(
            buffer, stream_decode_level=pikepdf.StreamDecodeLevel.none, compress_streams=False
        )
        return buffer.getvalue()
