"""Decode an image XObject from a user's PDF outside the application process.

A few megabytes of Flate or JPEG can decode to gigabytes whatever /Width and
/Height say, and the decoders are C code reading hostile bytes. So a JPEG or
JPEG 2000 stream goes to glycin's sandboxed loaders, and every other image
(Flate and LZW samples with their color space, /Decode, CCITT, JBIG2) to
``pdf_image_child``, a process limited in memory and time. The pixels come
back raw; nothing here decodes them in process.
"""

import json
import os
import site
import subprocess
import sys
from io import BytesIO

import gi
import pikepdf
from PIL import Image

import bigocrpdf
from bigocrpdf.constants import PDF_IMAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.utils.logger import logger

gi.require_version("Gly", "2")
from gi.repository import Gio, GLib, Gly

_ASCII_FILTERS = frozenset({"/ASCIIHexDecode", "/ASCII85Decode"})
# Color spaces whose meaning a JPEG's own decode carries; the rest (Indexed,
# Separation, DeviceN, Lab) need the PDF image model the child applies.
_GLYCIN_COLOR_SPACES = frozenset(
    {"/DeviceGray", "/DeviceRGB", "/DeviceCMYK", "/CalGray", "/CalRGB", "/ICCBased"}
)
_GLYCIN_MODES = {Gly.MemoryFormat.G8: "L", Gly.MemoryFormat.R8G8B8: "RGB"}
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
# Bytes per pixel of the child's copies of a 16-bit CMYK image, the largest
# sample, and room for the interpreter's own allocations.
_CHILD_BYTES_PER_PIXEL = 40
_CHILD_SLACK_BYTES = 64 << 20


def open_pdf_image(xobject: pikepdf.Stream, max_pixels: float) -> Image.Image | None:
    """The image XObject's own samples as PIL, without its masks, or None
    when it is larger than ``max_pixels`` or cannot be decoded within the
    decoders' memory and time limits. Never raises for the image's content."""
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
        if _glycin_decodes(xobject, filters):
            return _decode_with_glycin(_without_ascii_filters(xobject, filters), max_pixels)
        return _decode_in_child(_standalone_pdf(xobject), width * height, max_pixels)
    except (pikepdf.PikepdfError, OSError, ValueError) as error:
        logger.info(f"Skipping an image that cannot be read: {error}")
        return None


def _filters(xobject: pikepdf.Stream) -> list[str]:
    filters = xobject.get("/Filter")
    if isinstance(filters, pikepdf.Array):
        return [str(name) for name in filters]
    return [] if filters is None else [str(filters)]


def _glycin_decodes(xobject: pikepdf.Stream, filters: list[str]) -> bool:
    if not filters or filters[-1] not in ("/DCTDecode", "/JPXDecode"):
        return False
    if not set(filters[:-1]) <= _ASCII_FILTERS:
        return False
    color_space = xobject.get("/ColorSpace")
    if isinstance(color_space, pikepdf.Array):
        color_space = color_space[0] if len(color_space) else None
    return color_space is None or str(color_space) in _GLYCIN_COLOR_SPACES


def _without_ascii_filters(xobject: pikepdf.Stream, filters: list[str]) -> bytes:
    """The JPEG or JPEG 2000 bytes: ReportLab writes its JPEGs as ASCII85
    text, which decodes to fewer bytes than it holds."""
    raw = xobject.read_raw_bytes()
    if len(filters) == 1:
        return raw
    with pikepdf.new() as scratch:
        text = pikepdf.Stream(scratch, raw)
        text.Filter = pikepdf.Array([pikepdf.Name(name) for name in filters[:-1]])
        return text.read_bytes()


def _decode_with_glycin(data: bytes, max_pixels: float) -> Image.Image | None:
    loader = Gly.Loader.new_for_bytes(GLib.Bytes.new(data))
    loader.set_accepted_memory_formats(
        Gly.MemoryFormatSelection.G8 | Gly.MemoryFormatSelection.R8G8B8
    )
    # A PDF draws a JPEG as stored, whatever its Exif orientation says.
    loader.set_apply_transformations(False)
    context = GLib.MainContext.new()
    context.push_thread_default()
    cancellable = Gio.Cancellable()
    deadline = GLib.timeout_source_new(PDF_IMAGE_DECODE_TIMEOUT_SECS * 1000)
    deadline.set_callback(_cancel, cancellable)
    deadline.attach(context)
    try:
        image = loader.load_finish(_finished(context, loader.load_async, cancellable))
        if image.get_width() * image.get_height() > max_pixels:
            logger.info(f"Skipping a JPEG of {image.get_width()}x{image.get_height()} pixels")
            return None
        frame = image.next_frame_finish(_finished(context, image.next_frame_async, cancellable))
    except GLib.Error as error:
        logger.info(f"Skipping a JPEG glycin cannot decode: {error.message}")
        return None
    finally:
        deadline.destroy()
        context.pop_thread_default()
    mode = _GLYCIN_MODES[frame.get_memory_format()]
    size = (frame.get_width(), frame.get_height())
    pixels = frame.get_buf_bytes().get_data()
    return Image.frombytes(mode, size, pixels, "raw", mode, frame.get_stride())


def _cancel(cancellable: Gio.Cancellable) -> bool:
    cancellable.cancel()
    return GLib.SOURCE_REMOVE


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


def _decode_in_child(pdf: bytes, declared_pixels: int, max_pixels: float) -> Image.Image | None:
    budget = _CHILD_SLACK_BYTES + 3 * len(pdf) + _CHILD_BYTES_PER_PIXEL * declared_pixels
    argv = [sys.executable, "-P", "-m", "bigocrpdf.services.ocr.pdf_image_child"]
    try:
        child = subprocess.run(  # noqa: TID251  # our own decoder, not a Poppler tool
            [*argv, str(budget), str(int(max_pixels))],
            input=pdf,
            capture_output=True,
            timeout=PDF_IMAGE_DECODE_TIMEOUT_SECS,
            check=False,
            env=_child_environment(),
        )
    except subprocess.TimeoutExpired:
        logger.info(f"Skipping an image that took over {PDF_IMAGE_DECODE_TIMEOUT_SECS} s to decode")
        return None
    if child.returncode:
        reason = child.stderr.decode("utf-8", "replace").strip().splitlines()
        logger.info(
            f"Skipping an image the decoder refused: {reason[-1] if reason else child.returncode!r}"
        )
        return None
    header, _, pixels = child.stdout.partition(b"\n")
    fields = json.loads(header)
    width, height = fields["size"]
    if width * height > max_pixels:
        return None
    image = Image.frombytes(fields["mode"], (width, height), pixels)
    if fields["palette"] is not None:
        image.putpalette(fields["palette"])
    return image


def _child_environment() -> dict[str, str] | None:
    """This environment, with PYTHONPATH leading to this package when it is
    imported from outside site-packages (a source checkout, a test run), so
    the child runs the same code rather than an installed copy."""
    root = os.path.dirname(os.path.dirname(bigocrpdf.__file__))
    if root in (*site.getsitepackages(), site.getusersitepackages()):
        return None
    path = os.environ.get("PYTHONPATH")
    return {**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{path}" if path else root}
