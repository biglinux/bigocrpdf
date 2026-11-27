"""The bounded decoder for image XObjects read from a user's PDF."""

import zlib
from unittest.mock import patch

import pikepdf
import pytest
from PIL import ImageCms

from bigocrpdf.services.ocr.pdf_image_analysis import open_pdf_image

_MAX_PIXELS = 128_000_000
# 64 MiB of zeros deflates to 64 KiB; pikepdf would inflate it whole.
_FLATE_BOMB = zlib.compress(b"\0" * (64 << 20))


def _flate(pdf: pikepdf.Pdf, data: bytes) -> pikepdf.Stream:
    return pdf.make_stream(zlib.compress(data), Filter=pikepdf.Name.FlateDecode)


def _bomb(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    return pdf.make_stream(_FLATE_BOMB, Filter=pikepdf.Name.FlateDecode)


def _srgb_profile(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    stream = _flate(pdf, profile)
    stream.N = 3
    return stream


def _image(pdf: pikepdf.Pdf, color_space, components: int, **fields) -> pikepdf.Stream:
    return pdf.make_stream(
        b"\x80" * (100 * 100 * components),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=100,
        Height=100,
        BitsPerComponent=8,
        ColorSpace=color_space,
        **fields,
    )


def _icc_bomb(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    profile = _bomb(pdf)
    profile.N = 3
    return _image(pdf, pikepdf.Array([pikepdf.Name.ICCBased, profile]), 3)


def _lookup_bomb(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    color_space = pikepdf.Array([pikepdf.Name.Indexed, pikepdf.Name.DeviceRGB, 255, _bomb(pdf)])
    return _image(pdf, color_space, 1)


def _indexed_icc_bomb(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    profile = _bomb(pdf)
    profile.N = 3
    base = pikepdf.Array([pikepdf.Name.ICCBased, profile])
    color_space = pikepdf.Array([pikepdf.Name.Indexed, base, 1, b"\0" * 6])
    return _image(pdf, color_space, 1)


def _jbig2_globals_bomb(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    image = pdf.make_stream(
        b"\0" * 16,
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=100,
        Height=100,
        BitsPerComponent=1,
        ColorSpace=pikepdf.Name.DeviceGray,
        Filter=pikepdf.Name.JBIG2Decode,
    )
    image.DecodeParms = pikepdf.Dictionary(JBIG2Globals=_bomb(pdf))
    return image


@pytest.mark.parametrize(
    "build",
    [_icc_bomb, _lookup_bomb, _indexed_icc_bomb, _jbig2_globals_bomb],
    ids=lambda b: b.__name__,
)
def test_inflating_side_stream_refused(build) -> None:
    with pikepdf.Pdf.new() as pdf:
        image = build(pdf)
        with patch.object(pikepdf.PdfImage, "as_pil_image") as decode:
            assert open_pdf_image(image, _MAX_PIXELS) is None
    decode.assert_not_called()


def _icc_image(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    return _image(pdf, pikepdf.Array([pikepdf.Name.ICCBased, _srgb_profile(pdf)]), 3)


def _indexed_image(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    lookup = _flate(pdf, bytes(range(256)) * 3)
    color_space = pikepdf.Array([pikepdf.Name.Indexed, pikepdf.Name.DeviceRGB, 255, lookup])
    return _image(pdf, color_space, 1)


def _indexed_icc_image(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    base = pikepdf.Array([pikepdf.Name.ICCBased, _srgb_profile(pdf)])
    color_space = pikepdf.Array([pikepdf.Name.Indexed, base, 255, bytes(range(256)) * 3])
    return _image(pdf, color_space, 1)


@pytest.mark.parametrize(
    "build", [_icc_image, _indexed_image, _indexed_icc_image], ids=lambda b: b.__name__
)
def test_ordinary_color_spaces_open(build) -> None:
    with pikepdf.Pdf.new() as pdf:
        image = open_pdf_image(build(pdf), _MAX_PIXELS)
        assert image is not None
        assert image.size == (100, 100)
