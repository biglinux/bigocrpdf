"""The decoder for image XObjects read from a user's PDF: glycin for JPEG and
JPEG 2000, a memory- and time-limited child process for the rest."""

import base64
import io
import shutil
import time
import zlib
from functools import cache
from unittest.mock import patch

import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageCms

from bigocrpdf.services.ocr import pdf_image_child, pdf_image_decoder
from bigocrpdf.services.ocr.bilevel_optimizer import _embed_ccitt, _embed_jbig2
from bigocrpdf.services.ocr.jbig2_encoder import (
    encode_ccitt_g4,
    encode_jbig2,
    jbig2enc_available,
)
from bigocrpdf.services.ocr.pdf_image_decoder import open_pdf_image
from bigocrpdf.utils.pdf_utils import PdfToolError

_MAX_PIXELS = 128_000_000
# What the application process may grow by while a bomb is refused.
_MAX_GROWTH_BYTES = 64 << 20

Name = pikepdf.Name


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
def test_bomb_stays_out_of_process(build, opens: bool) -> None:
    """Guards: security refusal: no image decodes into the application."""
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        started = time.monotonic()
        decoded, growth = _peak_growth(lambda: open_pdf_image(image, _MAX_PIXELS))

    assert time.monotonic() - started < pdf_image_decoder.PDF_IMAGE_DECODE_TIMEOUT_SECS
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
def test_malformed_image_refused(build) -> None:
    with pikepdf.Pdf.new() as pdf:
        assert open_pdf_image(build(pdf), _MAX_PIXELS) is None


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
def test_samples_match_pikepdf(build) -> None:
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        expected = pikepdf.PdfImage(image).as_pil_image(apply_mask=False)
        decoded = open_pdf_image(image, _MAX_PIXELS)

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
def test_jpeg_matches_pillow(build) -> None:
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        with pikepdf.PdfImage(image).as_pil_image() as pillow:
            expected = np.asarray(pillow.convert("RGB"), dtype=int)
        decoded = open_pdf_image(image, _MAX_PIXELS)

    assert decoded is not None
    # Glycin's decoders round their transforms and chroma upsampling a few
    # levels apart from libjpeg's.
    assert np.abs(np.asarray(decoded.convert("RGB"), dtype=int) - expected).max() <= 4


def test_nothing_decoded_in_process() -> None:
    """Guards: security refusal: the application process never runs a decoder."""
    with (
        pikepdf.Pdf.new() as pdf,
        patch.object(pikepdf.PdfImage, "as_pil_image", side_effect=AssertionError),
        patch.object(Image, "open", side_effect=AssertionError),
    ):
        flate = open_pdf_image(_image(pdf, Name.DeviceGray), _MAX_PIXELS)
        jpeg = open_pdf_image(_dct(pdf, _jpeg("L", (100, 100)), Name.DeviceGray), _MAX_PIXELS)

    assert flate is not None
    assert jpeg is not None


def test_past_max_pixels_refused() -> None:
    with pikepdf.Pdf.new() as pdf:
        assert open_pdf_image(_image(pdf, Name.DeviceGray), 99 * 100) is None
        # The JPEG's own size counts, not the one the dictionary declares.
        jpeg = _dct(pdf, _jpeg("L", (120, 80)), Name.DeviceGray, size=(10, 10))
        assert open_pdf_image(jpeg, 120 * 80 - 1) is None


@pytest.mark.parametrize(
    "build",
    [
        lambda pdf: _image(pdf, Name.DeviceGray),
        lambda pdf: _dct(pdf, _jpeg("L", (100, 100)), Name.DeviceGray),
    ],
)
def test_decode_past_timeout_refused(build) -> None:
    with (
        pikepdf.Pdf.new() as pdf,
        patch.object(pdf_image_decoder, "PDF_IMAGE_DECODE_TIMEOUT_SECS", 0),
    ):
        assert open_pdf_image(build(pdf), _MAX_PIXELS) is None


def test_jbig2dec_runs_confined() -> None:
    """Guards: security refusal: jbig2dec reads the PDF only in the sandbox."""
    calls = []

    def refuse(argv, **kwargs):
        calls.append((argv, kwargs))
        raise PdfToolError(1, argv, "", "jbig2dec: bad segment")

    with (
        patch.object(pdf_image_child, "run_confined", refuse),
        pytest.raises(pikepdf.DataDecodingError, match="bad segment"),
    ):
        pdf_image_child.ConfinedJBIG2Decoder().decode_jbig2(b"image", b"globals")

    [(argv, kwargs)] = calls
    assert argv[:5] == ["jbig2dec", "--embedded", "--format", "png", "--output"]
    scratch = argv[5].rsplit("/", 1)[0]
    assert kwargs["read"] == argv[6:] == [f"{scratch}/globals", f"{scratch}/image"]
    assert kwargs["write"] == [scratch]
    assert kwargs["timeout"] == pdf_image_child.PDF_IMAGE_DECODE_TIMEOUT_SECS
