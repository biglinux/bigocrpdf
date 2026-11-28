"""The decoder for image XObjects read from a user's PDF: a confined, memory-
and time-limited child process for every image."""

import base64
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageCms

from bigocrpdf.services.ocr.bilevel_optimizer import _embed_ccitt, _embed_jbig2
from bigocrpdf.services.ocr.config import OCRConfig, ProcessingStats
from bigocrpdf.services.ocr.jbig2_encoder import (
    encode_ccitt_g4,
    encode_jbig2,
    jbig2enc_available,
)
from bigocrpdf.services.ocr.ocr_runtime_diagnostics import record_ocr_runtime_diagnostics
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.utils import decoding_process
from bigocrpdf.utils.decoding_process import decoder_state
from bigocrpdf.utils.pdf_utils import sandbox_state

_MAX_PIXELS = 128_000_000
# What the application process may grow by while a bomb is refused.
_MAX_GROWTH_BYTES = 64 << 20

Name = pikepdf.Name
_CHILD_MODULE = b"bigocrpdf.utils.decoding_child"
needs_sandbox = pytest.mark.skipif(sandbox_state()[0] is None, reason="no usable bwrap")


@pytest.fixture(scope="module")
def decoder():
    with PdfImageDecoder() as module_decoder:
        yield module_decoder


@cache
def _deflated_zeros(size: int) -> bytes:
    """``size`` zero bytes deflated, built without holding them."""
    packer = zlib.compressobj(1)
    chunk = bytes(1 << 20)
    return b"".join(packer.compress(chunk) for _ in range(size >> 20)) + packer.flush()


def _bomb(pdf: pikepdf.Pdf, **fields) -> pikepdf.Stream:
    """A stream inflating to 256 MiB."""
    return pdf.make_stream(_deflated_zeros(256 << 20), Filter=Name.FlateDecode, **fields)


def _samples(size: int) -> bytes:
    return zlib.compress((bytes(range(256)) * (size // 256 + 1))[:size])


def _image(pdf: pikepdf.Pdf, color_space, components: int = 1, **fields) -> pikepdf.Stream:
    """A 100x100 Flate image whose samples count up byte by byte."""
    fields = {"Width": 100, "Height": 100, "BitsPerComponent": 8, **fields}
    if color_space is not None:
        fields["ColorSpace"] = color_space
    # Each row starts on a byte boundary.
    size = 100 * -(-100 * components * fields["BitsPerComponent"] // 8)
    return pdf.make_stream(
        _samples(size), Type=Name.XObject, Subtype=Name.Image, Filter=Name.FlateDecode, **fields
    )


def _srgb_profile(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return pdf.make_stream(zlib.compress(profile), Filter=Name.FlateDecode, N=3)


def _jpeg(mode: str, size: tuple[int, int], claimed: tuple[int, int] | None = None) -> bytes:
    """A JPEG of ``size`` holding gradients, as a scan's smooth tones;
    ``claimed`` rewrites the size its frame header states."""
    bands = [Image.linear_gradient("L"), Image.radial_gradient("L")] * 2
    picture = Image.merge(mode, bands[: len(mode)]).resize(size)
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=90)
    data = bytearray(buffer.getvalue())
    if claimed is not None:
        frame = data.index(b"\xff\xc0")
        data[frame + 5 : frame + 9] = claimed[1].to_bytes(2) + claimed[0].to_bytes(2)
    return bytes(data)


def _dct(pdf: pikepdf.Pdf, data: bytes, color_space, size=(100, 100), **fields) -> pikepdf.Stream:
    if color_space is not None:
        fields["ColorSpace"] = color_space
    fields.setdefault("Filter", Name.DCTDecode)
    return pdf.make_stream(
        data,
        Type=Name.XObject,
        Subtype=Name.Image,
        Width=size[0],
        Height=size[1],
        BitsPerComponent=8,
        **fields,
    )


def _peak_growth(call):
    """``call()`` and how far it raised this process's peak resident size."""

    def peak() -> int:
        with open("/proc/self/status", encoding="ascii") as status:
            line = next(line for line in status if line.startswith("VmHWM:"))
        return int(line.split()[1]) * 1024

    with open("/proc/self/clear_refs", "w", encoding="ascii") as clear_refs:
        clear_refs.write("5")
    before = peak()
    result = call()
    return result, peak() - before


# The bombs the review measured, each inflating to 256 MiB: the child's
# memory limit, sized from the declared pixels, stops it far below that.
def _samples_bomb(pdf):
    return _bomb(
        pdf,
        Type=Name.XObject,
        Subtype=Name.Image,
        Width=100,
        Height=100,
        BitsPerComponent=8,
        ColorSpace=Name.DeviceGray,
    )


def _soft_mask_bomb(pdf):
    mask = _bomb(pdf, Width=64, Height=64, BitsPerComponent=8, ColorSpace=Name.DeviceGray)
    return _image(pdf, Name.DeviceGray, SMask=mask)


def _mask_icc_bomb(pdf):
    mask = _image(pdf, pikepdf.Array([Name.ICCBased, _bomb(pdf, N=1)]))
    return _image(pdf, Name.DeviceGray, SMask=mask)


def _icc_bomb(pdf):
    return _image(pdf, pikepdf.Array([Name.ICCBased, _bomb(pdf, N=3)]), 3)


def _lookup_bomb(pdf):
    return _image(pdf, pikepdf.Array([Name.Indexed, Name.DeviceRGB, 255, _bomb(pdf)]))


def _indexed_icc_bomb(pdf):
    base = pikepdf.Array([Name.ICCBased, _bomb(pdf, N=3)])
    return _image(pdf, pikepdf.Array([Name.Indexed, base, 1, b"\0" * 6]))


def _jbig2_globals_bomb(pdf):
    image = _image(pdf, Name.DeviceGray, BitsPerComponent=1)
    image.write(b"\0" * 16, filter=Name.JBIG2Decode)
    image.DecodeParms = pikepdf.Dictionary(JBIG2Globals=_bomb(pdf))
    return image


def _nested_color_space(pdf):
    inner = pdf.make_indirect(pikepdf.Array([_srgb_profile(pdf)] * 2000))
    return _image(pdf, pikepdf.Array([inner] * 2000))


def _deep_samples_bomb(pdf):
    return _bomb(
        pdf,
        Type=Name.XObject,
        Subtype=Name.Image,
        Width=1000,
        Height=1000,
        BitsPerComponent=9000,
        ColorSpace=Name.DeviceGray,
    )


def _many_components_bomb(pdf):
    return _bomb(
        pdf,
        Type=Name.XObject,
        Subtype=Name.Image,
        Width=1000,
        Height=1000,
        BitsPerComponent=8,
        ColorSpace=pikepdf.Array([Name.ICCBased, pdf.make_stream(b"", N=9000)]),
    )


def _claimed_jpeg_with_mask(pdf):
    mask = _bomb(pdf, Width=100, Height=100, BitsPerComponent=8, ColorSpace=Name.DeviceGray)
    jpeg = _jpeg("RGB", (16, 16), claimed=(12000, 12000))
    return _dct(pdf, jpeg, Name.DeviceRGB, SMask=mask)


def _claimed_ascii_jpeg_with_mask(pdf):
    mask = _bomb(pdf, Width=100, Height=100, BitsPerComponent=8, ColorSpace=Name.DeviceGray)
    text = base64.a85encode(_jpeg("RGB", (16, 16), claimed=(12000, 12000))) + b"~>"
    filters = pikepdf.Array([Name.ASCII85Decode, Name.DCTDecode])
    return _dct(pdf, text, Name.DeviceRGB, SMask=mask, Filter=filters)


@pytest.mark.parametrize(
    ("build", "opens"),
    [
        (_samples_bomb, False),
        (_soft_mask_bomb, True),
        (_mask_icc_bomb, True),
        (_icc_bomb, False),
        (_lookup_bomb, False),
        (_indexed_icc_bomb, False),
        (_jbig2_globals_bomb, False),
        (_nested_color_space, False),
        (_deep_samples_bomb, False),
        (_many_components_bomb, False),
        (_claimed_jpeg_with_mask, False),
        (_claimed_ascii_jpeg_with_mask, False),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_bomb_stays_out_of_process(decoder, build, opens: bool) -> None:
    """Guards: security refusal: no image decodes into the application."""
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        started = time.monotonic()
        decoded, growth = _peak_growth(lambda: decoder.open(image, _MAX_PIXELS))

    assert time.monotonic() - started < decoding_process.IMAGE_DECODE_TIMEOUT_SECS
    assert growth < _MAX_GROWTH_BYTES
    assert (decoded is not None) == opens
    if decoded is not None:
        assert decoded.size == (100, 100)


def _self_containing_color_space(pdf):
    color_space = pdf.make_indirect(pikepdf.Array([Name.Indexed]))
    color_space.append(color_space)
    return _image(pdf, color_space)


@pytest.mark.parametrize(
    "build",
    [
        lambda pdf: _image(pdf, pikepdf.Array([Name.ICCBased, 5])),
        lambda pdf: _image(pdf, pikepdf.Array([Name.ICCBased])),
        lambda pdf: _image(pdf, pikepdf.Array([Name.DeviceN])),
        lambda pdf: _image(pdf, Name.Pattern),
        lambda pdf: _image(pdf, None, Width=320, Height=320),
        _self_containing_color_space,
        lambda pdf: _image(pdf, Name.DeviceGray, Width=Name.Foo),
        lambda pdf: _image(pdf, Name.DeviceGray, Height=-4),
        lambda pdf: _dct(pdf, b"\xff\xd8\xff\xe0 not a JPEG", Name.DeviceGray),
    ],
)
def test_malformed_image_refused(decoder, build) -> None:
    with pikepdf.Pdf.new() as pdf:
        assert decoder.open(build(pdf), _MAX_PIXELS) is None


def _bilevel_pixels() -> np.ndarray:
    pixels = np.full((100, 200), 255, np.uint8)
    pixels[10:20, 10:50] = 0
    pixels[30:40, 20:80] = 0
    return pixels


def _ccitt(pdf):
    encoded = encode_ccitt_g4(_bilevel_pixels())
    assert encoded is not None
    xobjects = pikepdf.Dictionary()
    _embed_ccitt(pdf, xobjects, "/Im0", *encoded)
    return xobjects["/Im0"]


def _jbig2(pdf):
    encoded = encode_jbig2(_bilevel_pixels())
    assert encoded is not None
    xobjects = pikepdf.Dictionary()
    _embed_jbig2(pdf, xobjects, "/Im0", encoded, 200, 100)
    return xobjects["/Im0"]


_JBIG2_TOOLS = jbig2enc_available() and shutil.which("jbig2dec") is not None


@pytest.mark.parametrize(
    "build",
    [
        lambda pdf: _image(pdf, Name.DeviceGray),
        lambda pdf: _image(pdf, Name.DeviceRGB, 3),
        lambda pdf: _image(pdf, Name.DeviceCMYK, 4),
        lambda pdf: _image(pdf, Name.DeviceGray, BitsPerComponent=1),
        lambda pdf: _image(pdf, Name.DeviceGray, BitsPerComponent=4),
        lambda pdf: _image(pdf, Name.DeviceGray, BitsPerComponent=16),
        lambda pdf: _image(pdf, Name.DeviceGray, Decode=[1, 0]),
        lambda pdf: _image(pdf, None, BitsPerComponent=1, ImageMask=True),
        lambda pdf: _image(pdf, pikepdf.Array([Name.ICCBased, _srgb_profile(pdf)]), 3),
        lambda pdf: _image(pdf, pikepdf.Array([Name.Indexed, Name.DeviceRGB, 255, _samples(768)])),
        lambda pdf: _image(
            pdf,
            pikepdf.Array(
                [
                    Name.Indexed,
                    pikepdf.Array([Name.ICCBased, _srgb_profile(pdf)]),
                    255,
                    bytes(range(256)) * 3,
                ]
            ),
        ),
        _ccitt,
        pytest.param(_jbig2, marks=pytest.mark.skipif(not _JBIG2_TOOLS, reason="no jbig2 tools")),
    ],
)
def test_samples_match_pikepdf(decoder, build) -> None:
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        expected = pikepdf.PdfImage(image).as_pil_image(apply_mask=False)
        decoded = decoder.open(image, _MAX_PIXELS)

    assert decoded is not None
    assert (decoded.mode, decoded.size) == (expected.mode, expected.size)
    assert decoded.tobytes() == expected.tobytes()
    assert decoded.getpalette() == expected.getpalette()


def _jpeg2000() -> bytes:
    buffer = io.BytesIO()
    Image.radial_gradient("L").convert("RGB").resize((120, 80)).save(buffer, "JPEG2000")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "build",
    [
        lambda pdf: _dct(pdf, _jpeg("L", (120, 80)), Name.DeviceGray, (120, 80)),
        lambda pdf: _dct(pdf, _jpeg("RGB", (120, 80)), Name.DeviceRGB, (120, 80)),
        lambda pdf: _dct(pdf, _jpeg("CMYK", (120, 80)), Name.DeviceCMYK, (120, 80)),
        lambda pdf: _dct(
            pdf,
            base64.a85encode(_jpeg("RGB", (120, 80))) + b"~>",
            Name.DeviceRGB,
            (120, 80),
            Filter=pikepdf.Array([Name.ASCII85Decode, Name.DCTDecode]),
        ),
        lambda pdf: _dct(pdf, _jpeg2000(), None, (120, 80), Filter=Name.JPXDecode),
    ],
)
def test_jpeg_matches_pillow(decoder, build) -> None:
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        with pikepdf.PdfImage(image).as_pil_image() as pillow:
            expected = np.asarray(pillow.convert("RGB"), dtype=int)
        decoded = decoder.open(image, _MAX_PIXELS)

    assert decoded is not None
    assert np.array_equal(np.asarray(decoded.convert("RGB"), dtype=int), expected)


def _jpeg_drawn_through(pdf: pikepdf.Pdf, mode: str, decode: list[int]) -> pikepdf.Stream:
    buffer = io.BytesIO()
    Image.new(mode, (40, 20), 30 if mode == "L" else (30, 30, 30)).save(buffer, "JPEG")
    space = Name.DeviceGray if mode == "L" else Name.DeviceRGB
    return pdf.make_stream(
        buffer.getvalue(),
        Type=Name.XObject,
        Subtype=Name.Image,
        Width=40,
        Height=20,
        BitsPerComponent=8,
        ColorSpace=space,
        Filter=Name.DCTDecode,
        Decode=pikepdf.Array(decode),
    )


@pytest.mark.parametrize(("mode", "decode"), [("L", [1, 0]), ("RGB", [1, 0, 1, 0, 1, 0])])
def test_jpeg_read_through_its_decode(decoder, mode: str, decode: list[int]) -> None:
    """A JPEG is read as the page shows it: stored samples of 30 drawn
    through a /Decode of [1 0] show 255 - 30 (ISO 32000-2, 8.9.5.2)."""
    with pikepdf.Pdf.new() as pdf:
        decoded = decoder.open(_jpeg_drawn_through(pdf, mode, decode), _MAX_PIXELS)

    assert decoded is not None
    assert np.asarray(decoded, dtype=float).mean() == pytest.approx(225, abs=2)


def test_nothing_decoded_in_process(decoder) -> None:
    """Guards: security refusal: the application process never runs a
    decoder, nor undoes a stream's filters, ASCII ones included."""
    with pikepdf.Pdf.new() as pdf:
        ascii_jpeg = _dct(
            pdf,
            base64.a85encode(_jpeg("L", (100, 100))) + b"~>",
            Name.DeviceGray,
            Filter=pikepdf.Array([Name.ASCII85Decode, Name.DCTDecode]),
        )
        with (
            patch.object(pikepdf.PdfImage, "as_pil_image", side_effect=AssertionError),
            patch.object(pikepdf.Object, "read_bytes", side_effect=AssertionError),
            patch.object(Image, "open", side_effect=AssertionError),
        ):
            flate = decoder.open(_image(pdf, Name.DeviceGray), _MAX_PIXELS)
            jpeg = decoder.open(_dct(pdf, _jpeg("L", (100, 100)), Name.DeviceGray), _MAX_PIXELS)
            ascii_jpeg = decoder.open(ascii_jpeg, _MAX_PIXELS)

    assert flate is not None
    assert jpeg is not None
    assert ascii_jpeg is not None


def test_past_max_pixels_refused(decoder) -> None:
    with pikepdf.Pdf.new() as pdf:
        assert decoder.open(_image(pdf, Name.DeviceGray), 99 * 100) is None
        # The JPEG's own size counts, not the one the dictionary declares.
        jpeg = _dct(pdf, _jpeg("L", (120, 80)), Name.DeviceGray, size=(10, 10))
        assert decoder.open(jpeg, 120 * 80 - 1) is None


@pytest.mark.parametrize(
    "build",
    [
        lambda pdf: _image(pdf, Name.DeviceGray),
        lambda pdf: _dct(pdf, _jpeg("L", (100, 100)), Name.DeviceGray),
    ],
)
def test_decode_past_timeout_refused(decoder, build) -> None:
    with (
        pikepdf.Pdf.new() as pdf,
        patch.object(decoding_process, "IMAGE_DECODE_TIMEOUT_SECS", 0),
    ):
        assert decoder.open(build(pdf), _MAX_PIXELS) is None
        assert decoder.open(build(pdf), _MAX_PIXELS) is None


def test_bilevel_bomb_refused_within_its_samples(decoder) -> None:
    """Guards: security refusal: a 1-bit image's decode may hold a few bytes
    per pixel, not the forty a 16-bit CMYK one needs."""
    with pikepdf.Pdf.new() as pdf:
        image = pdf.make_stream(
            _deflated_zeros(512 << 20),
            Type=Name.XObject,
            Subtype=Name.Image,
            Width=10_000,
            Height=10_000,
            BitsPerComponent=1,
            ColorSpace=Name.DeviceGray,
            Filter=Name.FlateDecode,
        )

        assert decoder.open(image, _MAX_PIXELS) is None


def test_dithered_fax_page_decodes(decoder) -> None:
    """A CCITT A4 page scanned at 600 dpi as a 50% dither, the most runs a
    fax page holds, decodes within the budget."""
    width, height = 4960, 7016
    dither = np.where(np.random.default_rng(0).random((height, width)) < 0.5, 0, 255)
    pixels = dither.astype(np.uint8)
    with pikepdf.Pdf.new() as pdf:
        xobjects = pikepdf.Dictionary(Im0=pikepdf.Stream(pdf, b""))
        _embed_ccitt(pdf, xobjects, "/Im0", *encode_ccitt_g4(pixels))
        del dither, pixels

        decoded = decoder.open(xobjects.Im0, _MAX_PIXELS)

    assert decoded is not None
    assert decoded.size == (width, height)


def _svg() -> bytes:
    return b'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><text>X</text></svg>'


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (100, 100), 90).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "build",
    [
        lambda pdf: _dct(pdf, _png(), Name.DeviceGray),
        lambda pdf: _dct(pdf, _svg(), Name.DeviceGray),
        lambda pdf: _dct(pdf, _jpeg("L", (100, 100)), None, Filter=Name.JPXDecode),
        lambda pdf: _dct(
            pdf,
            base64.a85encode(_png()) + b"~>",
            Name.DeviceGray,
            Filter=pikepdf.Array([Name.ASCII85Decode, Name.DCTDecode]),
        ),
        lambda pdf: _dct(
            pdf,
            zlib.compress(_png()),
            Name.DeviceGray,
            Filter=pikepdf.Array([Name.FlateDecode, Name.DCTDecode]),
        ),
    ],
    ids=["png", "svg", "jpeg as jpx", "ascii85 png", "flate png"],
)
def test_other_format_under_jpeg_filter_refused(decoder, build) -> None:
    """A PDF reader shows nothing for it, so OCR must not read text there."""
    with pikepdf.Pdf.new() as pdf:
        assert decoder.open(build(pdf), _MAX_PIXELS) is None


def test_jpeg_read_as_stored(decoder) -> None:
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    Image.linear_gradient("L").resize((120, 80)).save(buffer, "JPEG", exif=exif)
    with pikepdf.Pdf.new() as pdf:
        decoded = decoder.open(_dct(pdf, buffer.getvalue(), Name.DeviceGray, (120, 80)), 1e6)
    stored = decoder.open_stored(buffer.getvalue(), "/DCTDecode", 1e6)

    assert decoded is not None and stored is not None
    assert decoded.size == stored.size == (120, 80)


@pytest.mark.parametrize("data", [_png(), _svg()], ids=["png", "svg"])
def test_stored_file_of_other_format_refused(decoder, data) -> None:
    assert decoder.open_stored(data, "/DCTDecode", 1e6) is None
    assert decoder.open_stored(data, "/JPXDecode", 1e6) is None


def test_stored_photo_past_budget_decodes_reduced(decoder) -> None:
    photo = _jpeg("RGB", (400, 300))

    reduced = decoder.open_stored(photo, "/DCTDecode", 400 * 300 - 1, 30_000)

    assert reduced is not None and reduced.size == (200, 150)
    assert decoder.open_stored(photo, "/DCTDecode", 400 * 300 - 1) is None
    assert decoder.open_stored(_jpeg2000(), "/JPXDecode", 120 * 80 - 1, 1e6) is None


@cache
def _slow_jpeg2000() -> bytes:
    buffer = io.BytesIO()
    Image.radial_gradient("L").resize((5000, 5000)).convert("RGB").save(buffer, "JPEG2000")
    return buffer.getvalue()


def test_cancel_stops_a_decode() -> None:
    """A cancelled job does not wait for the image being decoded."""
    cancel = threading.Event()
    with pikepdf.Pdf.new() as pdf, PdfImageDecoder(cancel) as decoder:
        image = _dct(pdf, _slow_jpeg2000(), None, (5000, 5000), Filter=Name.JPXDecode)
        started = time.monotonic()
        threading.Timer(0.2, cancel.set).start()
        with pytest.raises(InterruptedError):
            decoder.open(image, _MAX_PIXELS)
        stopped = time.monotonic() - started

    assert stopped < 0.6


def _decoding_processes() -> set[int]:
    """This process's descendants running the decoding child's interpreter,
    without the bwrap processes around it."""
    processes = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = Path(f"/proc/{entry}/stat").read_text()
                cmdline = Path(f"/proc/{entry}/cmdline").read_bytes()
            except OSError:
                continue
            processes[int(entry)] = (int(stat.rpartition(")")[2].split()[1]), cmdline)
    found, frontier = set(), {os.getpid()}
    while frontier:
        frontier = {pid for pid, (ppid, _) in processes.items() if ppid in frontier}
        found |= {
            pid
            for pid in frontier
            if _CHILD_MODULE in processes[pid][1]
            and os.path.basename(processes[pid][1].split(b"\0")[0]).startswith(b"python")
        }
    return found


def test_one_decoding_process_serves_the_job() -> None:
    """Images after the first cost a fork of a running process, not a new one."""
    others = _decoding_processes()
    seen = []
    with pikepdf.Pdf.new() as pdf, PdfImageDecoder() as decoder:
        for value in range(3):
            image = pdf.make_stream(
                zlib.compress(bytes([value]) * 10_000),
                Type=Name.XObject,
                Subtype=Name.Image,
                Width=100,
                Height=100,
                BitsPerComponent=8,
                ColorSpace=Name.DeviceGray,
                Filter=Name.FlateDecode,
            )
            assert decoder.open(image, _MAX_PIXELS) is not None
            seen.append(_decoding_processes() - others)

    assert len(seen[0]) == 1
    assert seen == [seen[0]] * 3
    assert _decoding_processes() == others


@needs_sandbox
def test_decoding_process_runs_confined(monkeypatch) -> None:
    """Guards: security refusal: the decoders see none of the session's
    environment and no network."""
    monkeypatch.setenv("BIGOCRPDF_CANARY", "leaked")
    others = _decoding_processes()
    with pikepdf.Pdf.new() as pdf, PdfImageDecoder() as decoder:
        assert decoder.open(_image(pdf, Name.DeviceGray), _MAX_PIXELS) is not None
        [process] = _decoding_processes() - others
        environment = Path(f"/proc/{process}/environ").read_bytes().split(b"\0")
        network = os.readlink(f"/proc/{process}/ns/net")

    assert not any(entry.startswith(b"BIGOCRPDF_CANARY=") for entry in environment)
    assert network != os.readlink("/proc/self/ns/net")


def test_decoding_process_ends_with_its_parent() -> None:
    """A job killed mid-run leaves no decoder running."""
    script = (
        "import time, zlib, pikepdf\n"
        "from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder\n"
        "decoder = PdfImageDecoder()\n"
        "with pikepdf.Pdf.new() as pdf:\n"
        "    image = pdf.make_stream(zlib.compress(bytes(100)), Subtype=pikepdf.Name.Image,\n"
        "        Width=10, Height=10, BitsPerComponent=8, ColorSpace=pikepdf.Name.DeviceGray,\n"
        "        Filter=pikepdf.Name.FlateDecode)\n"
        "    print(decoder.open(image, 1e6) is not None, flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
    )
    others = _decoding_processes()
    with parent:
        try:
            assert parent.stdout.readline().strip() == "True"
            started = _decoding_processes() - others
        finally:
            parent.kill()

    assert started
    deadline = time.monotonic() + 5
    while (left := {pid for pid in started if os.path.exists(f"/proc/{pid}")}) and (
        time.monotonic() < deadline
    ):
        time.sleep(0.05)
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    assert not left


def _ppm(size: tuple[int, int]) -> bytes:
    bands = [Image.linear_gradient("L"), Image.radial_gradient("L"), Image.linear_gradient("L")]
    buffer = io.BytesIO()
    Image.merge("RGB", bands).rotate(30).resize(size).save(buffer, "PPM")
    return buffer.getvalue()


def _libjpeg(*argv: str, data: bytes) -> bytes:
    return subprocess.run(argv, input=data, capture_output=True, check=True).stdout


@pytest.mark.parametrize(
    "encode",
    [
        lambda ppm: _libjpeg("jpegtran", "-arithmetic", data=_libjpeg("cjpeg", data=ppm)),
        lambda ppm: _libjpeg("cjpeg", "-sample", "3x1", data=ppm),
        lambda ppm: _libjpeg("cjpeg", "-sample", "3x2", data=ppm),
        lambda ppm: _libjpeg("cjpeg", "-sample", "1x1,2x2,2x2", data=ppm),
    ],
    ids=["arithmetic", "3x1", "3x2", "luma below chroma"],
)
def test_unusual_jpeg_decodes_like_libjpeg(decoder, encode) -> None:
    data = encode(_ppm((120, 80)))
    # The oracle: libjpeg itself, through Pillow in this test process.
    with Image.open(io.BytesIO(data)) as libjpeg:
        expected = np.asarray(libjpeg.convert("RGB"))
    with pikepdf.Pdf.new() as pdf:
        drawn = decoder.open(_dct(pdf, data, Name.DeviceRGB, (120, 80)), _MAX_PIXELS)
    stored = decoder.open_stored(data, "/DCTDecode", _MAX_PIXELS)

    assert drawn is not None and stored is not None
    assert np.array_equal(np.asarray(drawn.convert("RGB")), expected)
    assert np.array_equal(np.asarray(stored.convert("RGB")), expected)


def test_decoding_process_dumps_no_core() -> None:
    """Guards: security refusal: a crashing decoder leaves no core dump
    holding the document's data."""
    others = _decoding_processes()
    with pikepdf.Pdf.new() as pdf, PdfImageDecoder() as own:
        assert own.open(_image(pdf, Name.DeviceGray), _MAX_PIXELS) is not None
        [process] = _decoding_processes() - others
        limits = Path(f"/proc/{process}/limits").read_text()

    [core] = [line for line in limits.splitlines() if line.startswith("Max core file size")]
    assert core.split()[4:6] == ["0", "0"]


def test_interrupted_request_leaves_next_answered() -> None:
    """An exception while an answer is read, as KeyboardInterrupt or
    MemoryError, leaves no answer for the next request to take as its own."""
    read_header = decoding_process.DecodingProcess._header
    calls = []

    def interrupted_once(self, deadline):
        calls.append(deadline)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return read_header(self, deadline)

    with (
        pikepdf.Pdf.new() as pdf,
        PdfImageDecoder() as decoder,
        patch.object(decoding_process.DecodingProcess, "_header", interrupted_once),
    ):
        with pytest.raises(KeyboardInterrupt):
            decoder.open(_image(pdf, Name.DeviceGray), _MAX_PIXELS)
        decoded = decoder.open(_dct(pdf, _jpeg("L", (60, 40)), Name.DeviceGray), _MAX_PIXELS)

    assert decoded is not None and decoded.size == (60, 40)


def test_unstartable_decoder_is_diagnosed_once(monkeypatch, caplog) -> None:
    """A decoding process that cannot run refuses every image, and the job's
    diagnostics and one warning say so."""
    monkeypatch.setattr(decoding_process, "_state", None)
    monkeypatch.setattr(decoding_process, "confined", lambda *_args, **_kwargs: ["false"])

    stats = ProcessingStats()
    for _ in range(2):
        record_ocr_runtime_diagnostics(
            stats, OCRConfig(), 0, SimpleNamespace(gpu_fallback={}, threads=1), 1
        )
    with pikepdf.Pdf.new() as pdf, PdfImageDecoder() as decoder:
        decoded = decoder.open(_image(pdf, Name.DeviceGray), _MAX_PIXELS)

    state = stats.ocr_document.diagnostics["ocr_runtime"]["image_decoder"]
    assert state.startswith("unavailable (")
    assert decoded is None
    warnings = [r for r in caplog.records if "No image from outside" in r.getMessage()]
    assert len(warnings) == 1


def test_decoder_ready_where_it_runs() -> None:
    assert decoder_state() == "ready"


_ANSWER_ONE_FRAME = """
import json, os, sys
request = json.loads(sys.stdin.buffer.readline())
sys.stdin.buffer.read(request["length"])
for answer in (json.loads(sys.argv[1]), {"done": True}):
    header = json.dumps(answer).encode()
    os.write(1, len(header).to_bytes(8, "big") + header)
"""


@pytest.mark.parametrize(
    ("fields", "answer"),
    [
        ({"kind": "image", "max_pixels": 100}, {"pages": 1}),
        ({"kind": "image", "max_pixels": 100}, {"stored": None}),
        ({"kind": "file", "action": "count", "max_pixels": 100, "max_pages": 9}, {"stored": None}),
        (
            {"kind": "file", "action": "count", "max_pixels": 100, "max_pages": 9},
            {"mode": "L", "size": [1, 1]},
        ),
        (
            {"kind": "file", "action": "jpeg", "max_pixels": 100, "max_pages": 9},
            {"pages": 1},
        ),
        (
            {"kind": "file", "action": "pages", "max_pixels": 100, "max_pages": 9},
            {"pages": 1},
        ),
        ({"kind": "image", "max_pixels": 100}, {"mode": "L", "size": [1, 1], "palette": [0] * 3}),
        ({"kind": "image", "max_pixels": 100}, {"mode": "P", "size": [1, 1]}),
        ({"kind": "image", "max_pixels": 100}, {"mode": "L", "size": [11, 10]}),
        (
            {"kind": "jpeg", "max_pixels": 100, "reduced_pixels": 0},
            {"mode": "L", "size": [11, 10]},
        ),
        (
            {"kind": "image", "max_pixels": 100},
            {"mode": "P", "size": [1, 1], "palette": [256, 0, 0]},
        ),
        ({"kind": "image", "max_pixels": 100}, {"mode": "P", "size": [1, 1], "palette": [0, 0]}),
        (
            {"kind": "image", "max_pixels": 100},
            {"mode": "P", "size": [1, 1], "palette": [0] * 771},
        ),
        ({"kind": "image", "max_pixels": 100}, {"mode": "L", "size": [1, 1], "pad": "x" * 70_000}),
    ],
)
def test_answer_of_another_request_refused(monkeypatch, fields, answer) -> None:
    """Guards: security refusal: a decoding process answering with a frame
    its request does not ask for, an image past its pixels, a malformed
    palette or a header past 64 KiB is refused like any malformed answer."""
    monkeypatch.setattr(
        decoding_process,
        "confined",
        lambda *_args, **_kwargs: [sys.executable, "-c", _ANSWER_ONE_FRAME, json.dumps(answer)],
    )
    with (
        decoding_process.DecodingProcess() as process,
        pytest.raises(decoding_process.ImageDecodeError, match="malformed answer"),
    ):
        list(process.frames(fields, b"payload", decoding_process.MODE_BITS))


def test_parent_refuses_without_asking_child() -> None:
    """Guards: security refusal: a declared size past the budget and a stream
    of another format under a JPEG filter never reach the decoding process."""
    with (
        PdfImageDecoder() as decoder,
        patch.object(decoder._process, "frames", side_effect=AssertionError),
        pikepdf.Pdf.new() as pdf,
    ):
        assert decoder.open(_image(pdf, Name.DeviceGray), 99 * 100) is None
        assert decoder.open_stored(_png(), "/DCTDecode", 1e6) is None
        assert decoder.open_stored(_png(), "/JPXDecode", 1e6) is None


def _decoded_in_child(monkeypatch, image: pikepdf.Stream, max_pixels: int):
    """``pdf_image_child.decode_image`` of the image, here without its memory limit."""
    from bigocrpdf.services.ocr import pdf_image_child
    from bigocrpdf.services.ocr.pdf_image_decoder import _standalone_pdf

    monkeypatch.setattr(pdf_image_child, "limit_memory", lambda _extra: None)
    return pdf_image_child.decode_image(_standalone_pdf(image), max_pixels)


@pytest.mark.parametrize(
    ("build", "max_pixels", "refusal", "match"),
    [
        (lambda pdf: _dct(pdf, _png(), Name.DeviceGray), _MAX_PIXELS, ValueError, "another format"),
        (
            lambda pdf: _image(pdf, Name.DeviceGray, BitsPerComponent=32),
            _MAX_PIXELS,
            ValueError,
            "32 bits per component",
        ),
        # Pillow's bomb check refuses past twice its limit, before decoding.
        (lambda pdf: _image(pdf, Name.DeviceGray), 4999, Image.DecompressionBombError, "exceeds"),
        (
            lambda pdf: _dct(pdf, _jpeg("L", (120, 80)), Name.DeviceGray, size=(10, 10)),
            120 * 80 - 1,
            ValueError,
            "decodes to 120x80",
        ),
    ],
    ids=["other format", "sample depth", "declared size", "decoded size"],
)
def test_child_refusal_holds_alone(monkeypatch, build, max_pixels, refusal, match) -> None:
    """Guards: security refusal: each of the decoding fork's own checks refuses
    its image when the parent's checks are bypassed."""
    with pikepdf.Pdf.new() as pdf, pytest.raises(refusal, match=match):
        _decoded_in_child(monkeypatch, build(pdf), max_pixels)


def _icc_jpeg(pdf: pikepdf.Pdf, mode: str, profile: pikepdf.Stream) -> pikepdf.Stream:
    """A flat JPEG in ``mode`` under the ICCBased space of ``profile``, drawn
    through an inverting /Decode."""
    buffer = io.BytesIO()
    Image.new(mode, (40, 20), (30,) * len(mode)).save(buffer, "JPEG")
    return _dct(
        pdf,
        buffer.getvalue(),
        pikepdf.Array([Name.ICCBased, profile]),
        size=(40, 20),
        Decode=pikepdf.Array([1, 0] * len(mode)),
    )


def test_icc_rgb_jpeg_drawn_through_decode(decoder) -> None:
    """An ICCBased space of three components reads as RGB: its /Decode
    inverts the stored 30 to 225 (ISO 32000-2, 8.9.5.2)."""
    with pikepdf.Pdf.new() as pdf:
        decoded = decoder.open(_icc_jpeg(pdf, "RGB", _srgb_profile(pdf)), _MAX_PIXELS)

    assert decoded is not None
    assert np.asarray(decoded.convert("RGB"), dtype=float).mean() == pytest.approx(225, abs=2)


_CMYK_PROFILE = Path("/usr/share/color/icc/colord/FOGRA39L_coated.icc")


@pytest.mark.skipif(not _CMYK_PROFILE.is_file(), reason="colord's CMYK profiles are not installed")
def test_icc_cmyk_jpeg_read_as_stored(decoder) -> None:
    """Four components read as CMYK, whose /Decode undoes the Adobe inversion
    the JPEG decoder already undid: the pixels are the JPEG's own."""
    with pikepdf.Pdf.new() as pdf:
        profile = pdf.make_stream(_CMYK_PROFILE.read_bytes(), N=4)
        image = _icc_jpeg(pdf, "CMYK", profile)
        with pikepdf.PdfImage(image).as_pil_image() as stored:
            expected = np.asarray(stored.convert("RGB"), dtype=int)
        decoded = decoder.open(image, _MAX_PIXELS)

    assert decoded is not None
    assert np.abs(np.asarray(decoded.convert("RGB"), dtype=int) - expected).max() <= 2
