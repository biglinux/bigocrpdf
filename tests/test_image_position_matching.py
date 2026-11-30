"""Regression tests for image positions and the images read at them.

On a mixed-content page that carries BOTH a full-page scan and a small
decorative image (a logo, a signature stamp), the OCR text of the
full-page scan must land in the scan's display box, not in the logo's tiny
box: each position is read from the XObject it draws.
"""

import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import pikepdf

from bigocrpdf.services.ocr.backend_embedded_image_pipeline import (
    BackendEmbeddedImagePipelineMixin,
)
from bigocrpdf.services.ocr.config import OCRConfig, ProcessingStats
from bigocrpdf.services.ocr.pdf_extractor import (
    _get_page_xobjects,
    extract_image_positions,
)
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.services.ocr.pipeline_mixed_content import MixedContentMixin


def _two_image_page(path: str) -> None:
    """A page with a SMALL logo drawn first and a LARGE scan drawn second."""
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    def _png(w, h, shade):
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (shade, shade, shade)).save(buf, format="PNG")
        buf.seek(0)
        return ImageReader(buf)

    c = canvas.Canvas(path, pagesize=(612, 792))
    # Small logo first (top-left corner), then full-page scan.
    c.drawImage(_png(100, 120, 200), 20, 700, width=60, height=72)
    c.drawImage(_png(600, 800, 240), 0, 0, width=612, height=792)
    c.showPage()
    c.save()


class _RecordingBackend(BackendEmbeddedImagePipelineMixin, MixedContentMixin):
    """Records the size of the image each position was read from."""

    def __init__(self) -> None:
        self.config = OCRConfig(replace_existing_ocr=False, enhance_embedded_images=False)
        self.image_decoder = PdfImageDecoder()
        self._original_images = {}
        self.read: dict[str, tuple[int, int]] = {}

    def _ocr_via_persistent(self, image, ocr_worker, stats, page_num, image_of=(1, 1)):
        self.read[self._reading] = image.shape[1::-1]
        return []

    def _ocr_image_in_page(self, img_pos, *args, **kwargs):
        self._reading = img_pos.name
        return super()._ocr_image_in_page(img_pos, *args, **kwargs)

    def _raise_if_cancelled(self) -> None:
        pass


class TestPlacementWiring(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.pdf_path = os.path.join(self.tmp, "two_images.pdf")
        _two_image_page(self.pdf_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_scan_box_gets_scan_image_not_logo_image(self) -> None:
        positions = extract_image_positions(self.pdf_path)
        self.assertEqual(len(positions[1]), 2)

        with pikepdf.open(self.pdf_path) as pdf:
            xobjs = _get_page_xobjects(pdf.pages[0])
        sizes = {name: (data["width"], data["height"]) for name, data in xobjs.items()}

        host = _RecordingBackend()
        with pikepdf.open(self.pdf_path) as pdf, host.image_decoder:
            MixedContentMixin._ocr_image_pages(
                host, self.pdf_path, pdf, positions, 2, ProcessingStats(), [], None, None
            )

        self.assertEqual(host.read, sizes)
        self.assertEqual(sorted(sizes.values()), [(100, 120), (600, 800)])


def test_malformed_xobjects_skipped(tmp_path: Path) -> None:
    """A non-stream entry or a size that is no number is no image to place."""
    pdf_path = tmp_path / "malformed.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page(page_size=(200, 200))
        fields = {
            "Subtype": pikepdf.Name.Image,
            "BitsPerComponent": 8,
            "ColorSpace": pikepdf.Name.DeviceGray,
        }
        good = pdf.make_stream(b"\0" * 100, Width=10, Height=10, **fields)
        bad = pdf.make_stream(b"\0" * 100, Width=pikepdf.Name("/Foo"), Height=10, **fields)
        pdf.pages[0].Resources = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(Good=good, Bad=bad, Junk=5)
        )
        pdf.pages[0].Contents = pdf.make_stream(b"q 100 0 0 100 0 0 cm /Good Do /Bad Do /Junk Do Q")
        pdf.save(pdf_path)

    positions = extract_image_positions(pdf_path)

    assert [position.name for position in positions[1]] == ["/Good"]
