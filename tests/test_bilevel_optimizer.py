"""Tests for bilevel_optimizer module."""

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
import pikepdf
import pytest
from pikepdf import Name, PdfImage
from PIL import Image
from reportlab.pdfgen import canvas

from bigocrpdf.services.ocr.bilevel_optimizer import (
    _embed_ccitt,
    _embed_jbig2,
    _get_page_xobjects,
    optimize_bilevel_images,
)
from bigocrpdf.services.ocr.jbig2_encoder import jbig2enc_available

_MAX_PIXELS = 128_000_000


def _create_test_pdf(
    tmpdir: Path,
    num_pages: int = 2,
    width: int = 200,
    height: int = 100,
    bilevel: bool = True,
) -> Path:
    """Create a test PDF with standalone image pages."""
    pdf_path = tmpdir / "test.pdf"

    c = canvas.Canvas(str(pdf_path))
    for i in range(num_pages):
        if bilevel:
            # Black text on white background
            img = np.full((height, width, 3), 255, dtype=np.uint8)
            img[10:20, 10:50] = 0
            img[30:40, 20 + i * 10 : 80 + i * 10] = 0
        else:
            # Colorful gradient
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)
            img[:, :, 1] = np.linspace(255, 0, width, dtype=np.uint8)
            img[:, :, 2] = 128

        pil_img = Image.fromarray(img)
        # The pipeline draws a rebuilt page's image as a JPEG.
        img_path = tmpdir / f"page_{i}.jpg"
        pil_img.save(img_path, "JPEG", quality=95)

        w_pt = width / 150 * 72
        h_pt = height / 150 * 72
        c.setPageSize((w_pt, h_pt))
        c.drawImage(str(img_path), 0, 0, w_pt, h_pt)
        c.showPage()

    c.save()
    return pdf_path


class _PdfTestCase(unittest.TestCase):
    def create_test_pdf(self, **kwargs) -> Path:
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        return _create_test_pdf(tmpdir, **kwargs)


class TestOptimizeBilevelImages(_PdfTestCase):
    def test_nonexistent_pdf(self):
        result = optimize_bilevel_images(Path("/nonexistent.pdf"), {1}, _MAX_PIXELS)
        self.assertEqual(result, 0)

    @unittest.skipUnless(jbig2enc_available(), "jbig2enc not installed")
    def test_optimizes_bilevel_pages(self):
        pdf_path = self.create_test_pdf(num_pages=2, bilevel=True)
        bilevel_pages = {1, 2}

        before_size = pdf_path.stat().st_size
        count = optimize_bilevel_images(pdf_path, bilevel_pages, _MAX_PIXELS)
        after_size = pdf_path.stat().st_size

        self.assertEqual(count, 2)
        self.assertLess(after_size, before_size)

    @unittest.skipUnless(jbig2enc_available(), "jbig2enc not installed")
    def test_jbig2_filter_applied(self):
        pdf_path = self.create_test_pdf(num_pages=1, bilevel=True)
        optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS)

        with pikepdf.open(pdf_path) as pdf:
            page = pdf.pages[0]
            xobjects = cast(pikepdf.Dictionary, page.Resources.XObject)
            for obj in xobjects.values():
                if obj.get("/Subtype") == Name.Image:
                    self.assertEqual(obj.get("/Filter"), Name.JBIG2Decode)
                    self.assertEqual(int(obj.get("/BitsPerComponent", 0)), 1)

    @unittest.skipUnless(
        jbig2enc_available() and shutil.which("jbig2dec"), "jbig2enc or jbig2dec not installed"
    )
    def test_jbig2_page_keeps_every_pixel(self):
        """Glyphs one pixel apart, which a symbol coder draws from one shape, all survive."""
        rng = np.random.default_rng(7)
        glyph = np.zeros((16, 12), dtype=bool)
        glyph[2:14, 2:4] = glyph[2:14, 8:10] = glyph[2:4, 2:10] = glyph[7:9, 2:10] = True
        bitmap = np.full((20 * 24, 20 * 18), 255, dtype=np.uint8)
        for row in range(20):
            for col in range(20):
                variant = glyph.copy()
                variant[rng.integers(0, 16), rng.integers(0, 12)] ^= True
                bitmap[row * 24 : row * 24 + 16, col * 18 : col * 18 + 12][variant] = 0

        pdf_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "page.pdf"
        with pikepdf.new() as pdf:
            image = pikepdf.Stream(pdf, bitmap.tobytes())
            image["/Type"] = Name.XObject
            image["/Subtype"] = Name.Image
            image["/Width"] = bitmap.shape[1]
            image["/Height"] = bitmap.shape[0]
            image["/BitsPerComponent"] = 8
            image["/ColorSpace"] = Name.DeviceGray
            page = pdf.add_blank_page(page_size=(bitmap.shape[1], bitmap.shape[0]))
            page["/Resources"] = pikepdf.Dictionary(
                {"/XObject": pikepdf.Dictionary({"/Im0": image})}
            )
            pdf.save(pdf_path)

        self.assertEqual(optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS), 1)

        with pikepdf.open(pdf_path) as pdf:
            embedded = pdf.pages[0].Resources.XObject["/Im0"]
            self.assertEqual(embedded.get("/Filter"), Name.JBIG2Decode)
            with PdfImage(embedded).as_pil_image() as decoded, decoded.convert("L") as gray:
                np.testing.assert_array_equal(np.asarray(gray), bitmap)

    def test_optimizes_all_pages_regardless_of_flags(self):
        """Optimizer processes all pages, not just standalone ones."""
        pdf_path = self.create_test_pdf(num_pages=2, bilevel=True)
        bilevel_pages = {1, 2}

        count = optimize_bilevel_images(pdf_path, bilevel_pages, _MAX_PIXELS)
        # Both pages should be optimized
        self.assertEqual(count, 2)

    def test_falls_back_to_ccitt_without_jbig2enc(self):
        pdf_path = self.create_test_pdf(num_pages=1, bilevel=True)

        with patch(
            "bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available",
            return_value=False,
        ):
            count = optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS)

        self.assertEqual(count, 1)
        with pikepdf.open(pdf_path) as pdf:
            page = pdf.pages[0]
            xobjects = cast(pikepdf.Dictionary, page.Resources.XObject)
            for obj in xobjects.values():
                if obj.get("/Subtype") == Name.Image:
                    self.assertEqual(obj.get("/Filter"), Name.CCITTFaxDecode)
                    self.assertEqual(int(obj.get("/BitsPerComponent", 0)), 1)

    def test_skips_non_bilevel_without_force(self):
        pdf_path = self.create_test_pdf(num_pages=1, bilevel=False)
        bilevel_pages: set[int] = set()

        count = optimize_bilevel_images(pdf_path, bilevel_pages, _MAX_PIXELS)
        self.assertEqual(count, 0)

    @unittest.skipUnless(jbig2enc_available(), "jbig2enc not installed")
    def test_force_bilevel_converts_color(self):
        pdf_path = self.create_test_pdf(num_pages=1, bilevel=False)
        bilevel_pages: set[int] = set()

        count = optimize_bilevel_images(pdf_path, bilevel_pages, _MAX_PIXELS, force_bilevel=True)
        self.assertEqual(count, 1)

    def test_save_failure_reports_no_optimized_images(self):
        pdf_path = self.create_test_pdf(num_pages=1, bilevel=True)

        with (
            patch(
                "bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available",
                return_value=False,
            ),
            patch.object(pikepdf.Pdf, "save", side_effect=OSError("disk full")),
        ):
            count = optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS)

        self.assertEqual(count, 0)


class TestGetPageXobjects(_PdfTestCase):
    def test_returns_xobjects_for_pdf_page(self):
        pdf_path = self.create_test_pdf(num_pages=1)
        with pikepdf.open(pdf_path) as pdf:
            xobjects = _get_page_xobjects(pdf.pages[0])
            assert xobjects is not None
            self.assertGreater(len(xobjects), 0)


class TestEmbedFunctions(unittest.TestCase):
    def test_embed_jbig2(self):
        pdf = pikepdf.new()
        page = pdf.add_blank_page(page_size=(100, 100))
        page["/Resources"] = pikepdf.Dictionary({"/XObject": pikepdf.Dictionary()})
        xobjects = cast(pikepdf.Dictionary, page.Resources.XObject)

        # Create a dummy image first
        dummy_stream = pikepdf.Stream(pdf, b"\xff" * 100)
        dummy_stream["/Subtype"] = Name.Image
        dummy_stream["/Width"] = 10
        dummy_stream["/Height"] = 10
        xobjects["/Im0"] = dummy_stream

        _embed_jbig2(pdf, xobjects, "/Im0", b"\x00\x01\x02", 10, 10)

        obj = xobjects["/Im0"]
        self.assertEqual(obj.get("/Filter"), Name.JBIG2Decode)
        self.assertEqual(int(obj.get("/Width", 0)), 10)
        self.assertEqual(int(obj.get("/BitsPerComponent", 0)), 1)

    def test_embed_ccitt(self):
        pdf = pikepdf.new()
        page = pdf.add_blank_page(page_size=(100, 100))
        page["/Resources"] = pikepdf.Dictionary({"/XObject": pikepdf.Dictionary()})
        xobjects = cast(pikepdf.Dictionary, page.Resources.XObject)

        dummy_stream = pikepdf.Stream(pdf, b"\xff" * 100)
        dummy_stream["/Subtype"] = Name.Image
        xobjects["/Im0"] = dummy_stream

        _embed_ccitt(pdf, xobjects, "/Im0", b"\x00\x01\x02", 200, 100)

        obj = xobjects["/Im0"]
        self.assertEqual(obj.get("/Filter"), Name.CCITTFaxDecode)
        self.assertEqual(int(obj.get("/Width", 0)), 200)
        self.assertEqual(int(obj.get("/Height", 0)), 100)
        decode_parms = obj.get("/DecodeParms")
        assert decode_parms is not None
        self.assertEqual(int(decode_parms.get("/K", 0)), -1)
        self.assertEqual(int(decode_parms.get("/Columns", 0)), 200)
        self.assertTrue(bool(decode_parms.get("/BlackIs1", False)))


def test_malformed_image_skipped_alone(tmp_path: Path) -> None:
    """An image the optimizer cannot size or decode leaves the others to it."""
    pdf_path = _create_test_pdf(tmp_path, num_pages=1, bilevel=True)
    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        xobjects = pdf.pages[0].Resources.XObject
        fields = {"Subtype": Name.Image, "BitsPerComponent": 8, "ColorSpace": Name.DeviceGray}
        xobjects.BadSize = pdf.make_stream(b"\0" * 4096, Width=Name("/Foo"), Height=64, **fields)
        fields["ColorSpace"] = Name("/CS0")
        xobjects.BadSpace = pdf.make_stream(b"\0" * 4096, Width=64, Height=64, **fields)
        pdf.save(pdf_path)

    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        count = optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS)

    assert count == 1


def test_flate_bomb_kept(tmp_path: Path) -> None:
    """A 64x64 image inflating to 64 MiB is kept as it is, the page's scan re-encoded."""
    import zlib

    bomb = zlib.compress(b"\0" * (64 << 20))
    pdf_path = _create_test_pdf(tmp_path, num_pages=1, bilevel=True)
    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        pdf.pages[0].Resources.XObject.Bomb = pdf.make_stream(
            bomb,
            Subtype=Name.Image,
            Width=64,
            Height=64,
            BitsPerComponent=8,
            ColorSpace=Name.DeviceGray,
            Filter=Name.FlateDecode,
        )
        pdf.save(pdf_path)
    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        count = optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS)

    assert count == 1
    with pikepdf.open(pdf_path) as pdf:
        assert pdf.pages[0].Resources.XObject.Bomb.read_raw_bytes() == bomb


def test_masked_images_kept_even_forced(tmp_path: Path) -> None:
    """An opaque gray replacement would lose a soft mask, a stencil or a /Decode."""
    pdf_path = _create_test_pdf(tmp_path, num_pages=1, bilevel=True)
    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        xobjects = pdf.pages[0].Resources.XObject
        gray = {"Subtype": Name.Image, "Width": 64, "Height": 64, "BitsPerComponent": 8}
        gray["ColorSpace"] = Name.DeviceGray
        alpha = pdf.make_stream(b"\x80" * 4096, **gray)
        xobjects.Logo = pdf.make_stream(b"\0" * 4096, SMask=alpha, **gray)
        xobjects.Inverted = pdf.make_stream(b"\0" * 4096, Decode=[1, 0], **gray)
        xobjects.Stencil = pdf.make_stream(
            b"\0" * 512, Subtype=Name.Image, Width=64, Height=64, ImageMask=True
        )
        pdf.save(pdf_path)

    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        count = optimize_bilevel_images(pdf_path, set(), _MAX_PIXELS, force_bilevel=True)

    assert count == 1
    with pikepdf.open(pdf_path) as pdf:
        xobjects = pdf.pages[0].Resources.XObject
        assert "/SMask" in xobjects.Logo
        assert "/Decode" in xobjects.Inverted
        assert "/ImageMask" in xobjects.Stencil


def test_bilevel_image_never_reencoded(tmp_path: Path) -> None:
    pdf_path = _create_test_pdf(tmp_path, num_pages=1, bilevel=True)
    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        assert optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS) == 1
        encoded = pdf_path.read_bytes()

        assert optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS, force_bilevel=True) == 0

    assert pdf_path.read_bytes() == encoded


@pytest.mark.parametrize(
    ("width", "height", "optimized"), [(63, 200, 0), (200, 63, 0), (64, 64, 1)]
)
def test_image_under_minimum_size_kept(
    tmp_path: Path, width: int, height: int, optimized: int
) -> None:
    pdf_path = _create_test_pdf(tmp_path, num_pages=1, width=width, height=height)

    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        assert optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS) == optimized


def test_16_bit_scan_keeps_ink(tmp_path: Path) -> None:
    """A 16-bit scan is scaled to 8 bits before it is made black and white,
    not clipped, which would turn its paper and its ink white."""
    import zlib

    samples = np.full((400, 400), 60_000, dtype=">u2")
    samples[180:220, 40:360] = 3_000
    pdf_path = tmp_path / "scan16.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(400, 400))
        page.Resources = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(
                Im0=pdf.make_stream(
                    zlib.compress(samples.tobytes()),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    Width=400,
                    Height=400,
                    BitsPerComponent=16,
                    ColorSpace=Name.DeviceGray,
                    Filter=Name.FlateDecode,
                )
            )
        )
        page.Contents = pdf.make_stream(b"q 400 0 0 400 0 0 cm /Im0 Do Q")
        pdf.save(pdf_path)

    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        count = optimize_bilevel_images(pdf_path, set(), _MAX_PIXELS, force_bilevel=True)

    assert count == 1
    with pikepdf.open(pdf_path) as pdf:
        xobject = pdf.pages[0].Resources.XObject.Im0
        assert xobject.BitsPerComponent == 1
        shown = np.asarray(PdfImage(xobject).as_pil_image().convert("L"))
    assert shown[200, 200] == 0
    assert shown[50, 50] == 255


def _redrawn_fax_pdf(tmp_path: Path, mark: str) -> Path:
    """A page drawn, as the pipeline draws a corrected fax page, from a JPEG
    of its render: black text on white, turned a little, with ``mark``."""
    import cv2

    page = np.full((1754, 1240), 255, dtype=np.uint8)
    for row in range(30):
        cv2.putText(page, "Fax line of text " * 3, (60, 80 + row * 55), 0, 0.9, 0, 2)
    turn = cv2.getRotationMatrix2D((620, 877), 1.3, 1.0)
    page = cv2.cvtColor(
        cv2.warpAffine(page, turn, (1240, 1754), borderMode=cv2.BORDER_REPLICATE),
        cv2.COLOR_GRAY2BGR,
    )
    if mark == "red stamp":
        cv2.circle(page, (1000, 1550), 50, (40, 40, 200), 6)
    elif mark == "gray photo":
        gradient = np.tile(np.linspace(40, 220, 300).astype(np.uint8), (200, 1))
        page[1450:1650, 800:1100] = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
    image_path = tmp_path / "page.jpg"
    cv2.imwrite(str(image_path), page, [cv2.IMWRITE_JPEG_QUALITY, 85])
    pdf_path = tmp_path / "redrawn.pdf"
    pdf = canvas.Canvas(str(pdf_path), pagesize=(595, 842))
    pdf.drawImage(str(image_path), 0, 0, 595, 842)
    pdf.showPage()
    pdf.save()
    return pdf_path


@pytest.mark.parametrize(
    ("mark", "force", "optimized"),
    [("none", False, 1), ("red stamp", False, 0), ("gray photo", False, 0), ("red stamp", True, 1)],
)
def test_fax_page_bilevel_unless_marked(
    tmp_path: Path, mark: str, force: bool, optimized: int
) -> None:
    """A colored stamp or a photo drawn over a fax page keeps the page's
    image as it is, unless every image is to be made black and white."""
    pdf_path = _redrawn_fax_pdf(tmp_path, mark)

    with patch("bigocrpdf.services.ocr.bilevel_optimizer.jbig2enc_available", return_value=False):
        count = optimize_bilevel_images(pdf_path, {1}, _MAX_PIXELS, force_bilevel=force)

    assert count == optimized
    with pikepdf.open(pdf_path) as pdf:
        [xobject] = pdf.pages[0].Resources.XObject.values()
        assert (xobject.Filter == Name.CCITTFaxDecode) is bool(optimized)
