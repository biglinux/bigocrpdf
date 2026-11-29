"""The confined process that decodes every image the app takes from outside:
the image XObjects of a user's PDF, the JPEG and JPEG 2000 streams pdfimages
writes from one, and the image files a person adds. ``DecodingProcess``
starts it in the Poppler tools' sandbox and speaks its protocol.

Each request on stdin is a JSON line naming its ``kind`` and the ``length``
of the payload that follows. A process forked from this one, its modules
already imported, answers it, its address space limited to what the image
declares, its CPU time to the decode timeout per image, and no core dump. The
answer on stdout is a series of frames, each an 8-byte big-endian length, a
JSON header of that length and the bytes the header implies; the last one is
``{"done": true}`` or ``{"refused": <why>, "too_large": <past the budget>}``.

- ``image``: a PDF whose /Root /Image is an image XObject, decoded by the
  PDF image model (``pdf_image_child``) without its masks: one image frame.
- ``jpeg``, ``jpx``: a stream as a PDF stores it, decoded as stored within
  ``max_pixels``, a JPEG past it at the largest 1/2, 1/4 or 1/8 scale within
  ``reduced_pixels``: one image frame.
- ``file``: an image file of the Pillow ``format`` its name gives. Action
  ``count`` answers ``{"pages": N}``; ``pages`` an image frame per page from
  ``first``, ``count`` of them (-1: to the last), upright, in mode 1, L or
  RGB, within ``fit``, with whether its format was ``lossy``; ``jpeg`` the
  frame ``{"stored": {...}, "length": N}`` and the JPEG's data without its
  metadata, or ``{"stored": null}`` when a PDF cannot draw it as stored.

An image frame's header holds ``mode`` and ``size`` (and ``palette`` for
mode P); the raw pixels follow.
"""

import importlib
import json
import os
import re
import resource
import struct
import sys
from collections.abc import Callable, Iterator
from functools import cache
from io import BytesIO
from typing import Any, cast

from PIL import Image, ImageMath, ImageOps, Jpeg2KImagePlugin, JpegImagePlugin

from bigocrpdf.constants import IMAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.utils.pdf_utils import open_jpeg_within

# What a PDF reader decodes under each filter: nothing else, whatever another
# format's decoder would make of the bytes.
_SIGNATURES = {
    "/DCTDecode": (b"\xff\xd8\xff",),
    "/JPXDecode": (b"\x00\x00\x00\x0cjP  \r\n\x87\n", b"\xff\x4f\xff\x51"),
}
# Room for the interpreter's own allocations and the decoders' tables.
_SLACK_BYTES = 64 << 20
# Bytes per pixel of an image file's largest page and the copies normalizing
# it makes: a float sample, its scaled copy and 8 bits.
_PAGE_BYTES_PER_PIXEL = 16
_ORIENTATION = 0x0112
# Exif orientations a PDF draws by turning the stored JPEG; the mirrored ones
# are decoded instead.
_TURNED = frozenset({1, 3, 6, 8})
_DCT_MODES = frozenset({"L", "RGB", "CMYK"})
# Segments a JPEG decoder reads: the frame headers (SOF0-SOF15 but the
# reserved JPG), Huffman and arithmetic tables, quantization tables, DNL, DRI
# and the scans; APP0 and APP14 only as JFIF and Adobe, which name the color
# model.
_DECODER_SEGMENTS = frozenset(range(0xC0, 0xD0)) - {0xC8} | {0xDA, 0xDB, 0xDC, 0xDD}
_COLOR_MODEL_SEGMENTS = {0xE0: b"JFIF\x00", 0xEE: b"Adobe"}
# The marker that ends a scan's entropy-coded data: stuffed zeros, restart
# markers and fill bytes are part of it.
_END_OF_SCAN = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")


# The Pillow plugin of each image file format the app reads.
_PLUGINS = {
    "JPEG": "PIL.JpegImagePlugin",
    "PNG": "PIL.PngImagePlugin",
    "WEBP": "PIL.WebPImagePlugin",
    "GIF": "PIL.GifImagePlugin",
    "BMP": "PIL.BmpImagePlugin",
    "AVIF": "PIL.AvifImagePlugin",
    "TIFF": "PIL.TiffImagePlugin",
    "PPM": "PIL.PpmImagePlugin",
}


class _TooLarge(ValueError):
    """A page past the pixel budget that its format cannot decode reduced."""


def stores_its_format(filter_name: str, data: bytes) -> bool:
    """Whether ``data`` starts as the format ``/DCTDecode`` or ``/JPXDecode`` names."""
    return data.startswith(_SIGNATURES[filter_name])


def limit_memory(extra_bytes: int) -> None:
    """Hold this process to its size now, room for the interpreter and ``extra_bytes``."""
    with open("/proc/self/statm", encoding="ascii") as statm:
        address_space = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    limit = address_space + _SLACK_BYTES + extra_bytes
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _limit_cpu() -> None:
    """Allow the decode starting now the decode timeout of CPU time."""
    used = resource.getrusage(resource.RUSAGE_SELF)
    limit = int(used.ru_utime + used.ru_stime) + IMAGE_DECODE_TIMEOUT_SECS
    resource.setrlimit(resource.RLIMIT_CPU, (limit, resource.RLIM_INFINITY))


def _write_frame(header: dict[str, Any], body: bytes = b"") -> None:
    encoded = json.dumps(header).encode()
    for part in (len(encoded).to_bytes(8, "big") + encoded, body):
        view = memoryview(part)
        while view:
            view = view[os.write(sys.stdout.fileno(), view) :]


def _write_image(image: Image.Image, **fields: Any) -> None:
    palette = image.getpalette() if image.mode == "P" else None
    header = {"mode": image.mode, "size": image.size, "palette": palette, **fields}
    _write_frame(header, image.tobytes())


def _decode_stored(kind: str, payload: bytes, max_pixels: int, reduced_pixels: int) -> Image.Image:
    """A JPEG within ``max_pixels``, or decoded at the largest 1/2, 1/4 or 1/8
    scale within ``reduced_pixels``; a JPEG 2000 image within ``max_pixels``."""
    if kind == "jpeg":
        image, _scale = open_jpeg_within(BytesIO(payload), max_pixels, reduced_pixels)
    else:
        image = Jpeg2KImagePlugin.Jpeg2KImageFile(BytesIO(payload))
        if image.width * image.height > max_pixels:
            raise ValueError(f"the image holds {image.width}x{image.height} pixels")
    # Its samples counted at 16 bits four times (a progressive JPEG keeps a
    # 16-bit coefficient per sample, JPEG 2000 decodes into 32-bit planes),
    # Pillow's image and its raw copy at 4 bytes a pixel, the payload's copies.
    pixels = image.width * image.height
    limit_memory(8 * pixels * len(image.getbands()) + 8 * pixels + 3 * len(payload))
    image.load()
    return image


def _answer_file(request: dict[str, Any], payload: bytes) -> None:
    max_pixels = request["max_pixels"]
    limit_memory(len(payload) + _PAGE_BYTES_PER_PIXEL * max_pixels)
    # The budget is checked per page below; Pillow's own check is another limit.
    Image.MAX_IMAGE_PIXELS = None
    if request["action"] == "jpeg":
        _answer_stored_jpeg(payload, max_pixels)
        return
    with Image.open(BytesIO(payload), formats=[request["format"]]) as image:
        pages = _page_count(image, request["max_pages"]) if image.format == "TIFF" else 1
        if request["action"] == "count":
            image.seek(0)
            width, height = image.size
            # Pillow gives a TIFF's size as shown already. A PNG without an
            # eXIf chunk before its pixels would decode them to look for one.
            stored_size = image.format != "TIFF" and (image.format != "PNG" or "exif" in image.info)
            if stored_size and _orientation(image) in (5, 6, 7, 8):
                width, height = height, width
            _write_frame({"pages": pages, "size": [width, height]})
            return
        first, count = request["first"], request["count"]
        stop = pages if count < 0 else first + count
        if not 0 <= first <= stop <= pages:
            raise ValueError(f"the file has {pages} pages")
        box = request["fit"]
        fit = (box[0], box[1]) if box else None
        for index in range(first, stop):
            image.seek(index)
            _limit_cpu()
            # Before the resolution: a PNG's Exif lookup decodes its pixels.
            if image.format != "JPEG" and image.width * image.height > max_pixels:
                raise _TooLarge(f"page {index + 1} has {image.width}x{image.height} pixels")
            # Read before loading: Pillow turns a TIFF as it loads it and drops its orientation.
            dpi = _upright_dpi(image)
            if image.format == "JPEG":
                page, scale = _jpeg_page(payload, max_pixels, fit)
            else:
                page, scale = _page(image, fit), 1
            with page:
                _write_image(page, scale=scale, lossy=_lossy(image, payload), dpi=dpi)


def _upright_dpi(image: Image.Image) -> list[float] | None:
    """The resolution the file states, across and down the page as shown,
    or None when it states none."""
    dpi = image.info.get("dpi")
    if not (isinstance(dpi, tuple) and len(dpi) == 2):
        return None
    across, down = float(dpi[0]), float(dpi[1])
    if _orientation(image) in (5, 6, 7, 8):
        across, down = down, across
    return [across, down]


def _orientation(image: Image.Image) -> int:
    """The Exif orientation; 1, as viewers show the file, when its Exif block does not parse."""
    try:
        return image.getexif().get(_ORIENTATION, 1)
    except (SyntaxError, struct.error):
        return 1


def _page_count(image: Image.Image, max_pages: int) -> int:
    """A TIFF's pages, counted before any is decoded; past ``max_pages`` it is refused."""
    pages = 1
    while True:
        try:
            image.seek(pages)
        except EOFError:
            return pages
        pages += 1
        if pages > max_pages:
            raise ValueError(f"the TIFF has more than {max_pages} pages")


def _jpeg_page(
    payload: bytes, max_pixels: int, fit: tuple[int, int] | None
) -> tuple[Image.Image, int]:
    """A JPEG file's page within ``max_pixels``, decoded at the smallest of
    libjpeg's scales that still covers ``fit``, and that scale's divisor."""
    divisor, reduced = 1, max_pixels
    if fit is not None:
        with JpegImagePlugin.JpegImageFile(BytesIO(payload)) as header:
            width, height = header.size
            # ``fit`` boxes the page upright; these orientations store it on its side.
            on_side = _orientation(header) in (5, 6, 7, 8)
        divisor = divisor_covering(width, height, (fit[1], fit[0]) if on_side else fit)
        reduced = min(reduced, -(-width // divisor) * -(-height // divisor))
    try:
        image, scale = open_jpeg_within(BytesIO(payload), max_pixels, reduced)
    except ValueError as error:
        raise _TooLarge(str(error)) from error
    with image:
        if scale == 1 and divisor > 1:
            # Within the budget whole, progressive or not: decoded at the fit's scale.
            image.draft(image.mode, (image.width // divisor, image.height // divisor))
            scale = divisor
        return _page(image, fit), scale


def _answer_stored_jpeg(payload: bytes, max_pixels: int) -> None:
    """Answer how a PDF draws the JPEG file as stored, after decoding it once
    to know it reads, or ``{"stored": null}`` when it cannot: a mirrored
    orientation, a sample depth or color model the DCT filter lacks, or
    segments that do not parse."""
    with JpegImagePlugin.JpegImageFile(BytesIO(payload)) as header:
        stored_size, mode, bits = header.size, header.mode, header.bits
        adobe = "adobe" in header.info
        orientation = _orientation(header)
    data = _without_metadata(payload)
    if orientation not in _TURNED or mode not in _DCT_MODES or bits != 8 or data is None:
        _write_frame({"stored": None})
        return
    try:
        image, scale = open_jpeg_within(BytesIO(payload), max_pixels, max_pixels)
    except ValueError as error:
        raise _TooLarge(str(error)) from error
    with image:
        image.load()
        width, height = image.size
    stored = {
        "mode": mode,
        "size": stored_size,
        "page": (height, width) if orientation in (6, 8) else (width, height),
        # The page's pixels are the photo's decoded at 1/scale.
        "scale": scale,
        "orientation": orientation,
        "adobe": adobe,
        "dpi": _upright_dpi(image),
    }
    _write_frame({"stored": stored, "length": len(data)}, data)


def _without_metadata(data: bytes) -> bytes | None:
    """The JPEG's segments a decoder reads and its scans, through its EOI:
    no Exif, XMP, ICC profile, comment, thumbnail or bytes after it. None
    when its segments do not parse."""
    kept = [b"\xff\xd8"]
    position = 2
    while True:
        marker_at = position
        while data[position : position + 1] == b"\xff":
            position += 1
        if position == marker_at or position >= len(data):
            return None
        marker = data[position]
        if marker == 0xD9:
            kept.append(b"\xff\xd9")
            return b"".join(kept)
        end = position + 1 + int.from_bytes(data[position + 1 : position + 3], "big")
        if end > len(data) or end < position + 3:
            return None
        signature = _COLOR_MODEL_SEGMENTS.get(marker)
        if marker in _DECODER_SEGMENTS or (
            signature is not None and data.startswith(signature, position + 3)
        ):
            kept.append(b"\xff" + data[position:end])
        position = end
        if marker == 0xDA:
            scan_end = _END_OF_SCAN.search(data, position)
            if scan_end is None:
                return None
            kept.append(data[position : scan_end.start()])
            position = scan_end.start()


def _lossy(image: Image.Image, payload: bytes) -> bool:
    """Whether the page was stored lossily: a JPEG or AVIF file, a WebP one
    of VP8 data, a TIFF page of JPEG data."""
    if image.format == "WEBP":
        return _webp_is_lossy(payload)
    if image.format == "TIFF":
        return image.info.get("compression") in ("jpeg", "tiff_jpeg")
    return image.format in ("JPEG", "AVIF")


def _webp_is_lossy(data: bytes) -> bool:
    """Whether a WebP file's first image is VP8 (lossy) data, not VP8L."""
    position = 12
    while position + 8 <= len(data):
        kind = data[position : position + 4]
        if kind in (b"VP8 ", b"VP8L"):
            return kind == b"VP8 "
        if kind == b"ANMF":
            # An animation frame: its chunks follow a 16-byte frame header.
            position += 8 + 16
            continue
        size = int.from_bytes(data[position + 4 : position + 8], "little")
        position += 8 + size + (size & 1)
    # A chunk layout Pillow reads and this does not: lossy, as WebP mostly is.
    return True


def divisor_covering(width: int, height: int, fit: tuple[int, int]) -> int:
    """The largest of libjpeg's 8, 4 and 2 whose scale still covers the size
    a ``width`` x ``height`` page takes inside ``fit``; 1 when none does."""
    shrink = min(fit[0] / width, fit[1] / height, 1.0)
    for divisor in (8, 4, 2):
        if width // divisor >= width * shrink and height // divisor >= height * shrink:
            return divisor
    return 1


def _page(image: Image.Image, fit: tuple[int, int] | None) -> Image.Image:
    """The loaded page upright, in mode 1, L or RGB, within ``fit``."""
    image.load()
    # Pillow turns some TIFFs by their orientation as it loads them, and then
    # drops the tag: a page still carrying it has not been turned.
    if _orientation(image) != 1:
        with ImageOps.exif_transpose(image) as upright:
            page = as_page_mode(upright)
    else:
        page = as_page_mode(image)
    if fit is None:
        return page
    if page.mode == "1":
        with page:
            page = page.convert("L")
    page.thumbnail(fit, Image.Resampling.LANCZOS)
    return page


def as_page_mode(image: Image.Image) -> Image.Image:
    """A new image of ``image`` in mode 1, L or RGB, as a page shows it: wide
    samples scaled to 8 bits and transparency laid on white. Every reader of
    decoded pixels brings them to a page mode this way."""
    if image.mode in ("1", "L", "RGB") and not image.has_transparency_data:
        return image.copy()
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        page = _scaled(image, _full_scale(image))
        key = image.info.get("transparency")
        if isinstance(key, int):
            # A gray color key, which a wide mode carries as a sample value.
            with (
                image.convert("I") as wide,
                ImageMath.lambda_eval(
                    lambda ops: ops["convert"](ops["equal"](ops["wide"], key) * 255, "L"),
                    wide=wide,
                ) as keyed,
            ):
                page.paste(255, mask=keyed)
        return page
    if image.has_transparency_data:
        gray = image.mode in ("1", "L", "LA", "La")
        mode = "L" if gray else "RGB"
        page = Image.new(mode, image.size, "white")
        with (
            image.convert("LA" if gray else "RGBA") as layered,
            layered.convert(mode) as color,
            layered.getchannel("A") as alpha,
        ):
            page.paste(color, mask=alpha)
        return page
    return image.convert("RGB")


def _full_scale(image: Image.Image) -> float:
    """The sample value a wide-mode image shows as white."""
    if image.mode.startswith("I;16"):
        return 65535
    # Modes I and F name no range, and writers use each of these.
    _low, high = cast(tuple[float, float], image.getextrema())
    return next((top for top in (1, 255, 65535) if high <= top), high)


def _scaled(image: Image.Image, full_scale: float) -> Image.Image:
    """``image``'s samples from 0..``full_scale`` to 8-bit gray, rounded."""
    factor = 255 / full_scale
    with image.point(lambda value: value * factor + 0.5) as scaled:
        return scaled.convert("L")


@cache
def _pdf_image_model(jbig2dec: str) -> Callable[[bytes, int], Image.Image]:
    """The PDF image model's decode, imported before the forks so they share
    it; a process that only reads image files never imports pikepdf."""
    from bigocrpdf.services.ocr import pdf_image_child

    pdf_image_child.use_jbig2dec(jbig2dec)
    return pdf_image_child.decode_image


def _answer(request: dict[str, Any], payload: bytes, jbig2dec: str) -> int:
    """Decode one request and write its frames: 0 when done, 1 when refused."""
    _limit_cpu()
    try:
        match request["kind"]:
            case "image":
                with _pdf_image_model(jbig2dec)(payload, request["max_pixels"]) as image:
                    _write_image(image)
            case "jpeg" | "jpx":
                limits = (request["max_pixels"], request["reduced_pixels"])
                with _decode_stored(request["kind"], payload, *limits) as image:
                    _write_image(image)
            case "file":
                _answer_file(request, payload)
            case kind:
                raise ValueError(f"no request kind {kind!r}")
    except Exception as error:  # noqa: BLE001  # every failure on the image's bytes is its refusal
        refusal = f"{type(error).__name__}: {error}"[:500]
        _write_frame({"refused": refusal, "too_large": isinstance(error, _TooLarge)})
        return 1
    _write_frame({"done": True})
    return 0


def _requests() -> Iterator[tuple[dict[str, Any], bytes]]:
    stream = sys.stdin.buffer
    while line := stream.readline():
        request = json.loads(line)
        payload = stream.read(request["length"])
        if len(payload) < request["length"]:
            return
        yield request, payload


def main() -> None:
    # A crashing decoder would otherwise leave the document's data in a core dump.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jbig2dec = sys.argv[1]
    for request, payload in _requests():
        if request["kind"] == "image":
            _pdf_image_model(jbig2dec)
        elif plugin := _PLUGINS.get(request.get("format", "")):
            # Before the fork's memory limit: AVIF's codecs alone map more than it allows.
            importlib.import_module(plugin)
        pid = os.fork()
        if pid == 0:
            status = 2
            try:
                status = _answer(request, payload, jbig2dec)
            finally:
                os._exit(status)
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        if status not in (0, 1):
            _write_frame({"refused": f"the decoder ended with status {status}", "too_large": False})


if __name__ == "__main__":
    main()
