"""Choosing between an embedded page image and re-rendering the page."""

import io
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageOps

from bigocrpdf.services.ocr import page_worker, pdf_extractor, pdf_page_geometry
from bigocrpdf.services.ocr.backend_embedded_image_pipeline import (
    BackendEmbeddedImagePipelineMixin,
)
from bigocrpdf.services.ocr.config import OCRConfig, OCRResult, ProcessingStats
from bigocrpdf.services.ocr.page_worker import (
    detect_image_quality,
    detect_original_format,
)
from bigocrpdf.services.ocr.pdf_assembly import DisplayFrame, append_text_to_page
from bigocrpdf.services.ocr.pdf_extractor import (
    Extraction,
    PDFImageExtractor,
    _small_page_image_reason,
    load_image_with_exif_rotation,
)
from bigocrpdf.services.ocr.pdf_image_analysis import (
    ImagePosition,
    ListedImage,
    parse_pdfimages_line,
)
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.utils.pdf_utils import open_jpeg_within

# A page whose box maps one point per source pixel, as ImageMagick and phone
# photo converters produce: the image spans it at 72 ppi.
PHOTO_PAGE = (1920.0, 2560.0)
PHOTO_IMAGE = ListedImage(1, 0, "image", 1920, 2560, "icc", "jpeg", 72, 72, 8)


def test_full_page_image_at_72_ppi_is_used_as_is():
    """Re-rendering could only upscale it, so the embedded image wins."""
    assert _small_page_image_reason(PHOTO_PAGE, PHOTO_IMAGE) is None


def test_full_page_scan_at_300_ppi_is_used_as_is():
    scan = PHOTO_IMAGE._replace(width=2550, height=3300, x_ppi=300, y_ppi=300)
    assert _small_page_image_reason((612.0, 792.0), scan) is None


def test_logo_on_a_page_falls_back_to_rendering():
    logo = PHOTO_IMAGE._replace(width=600, height=600, x_ppi=300, y_ppi=300)
    reason = _small_page_image_reason((612.0, 792.0), logo)
    assert reason is not None
    assert "24%w" in reason


def test_unknown_placement_resolution_keeps_the_image():
    unplaced = PHOTO_IMAGE._replace(width=1920, height=2560, x_ppi=0, y_ppi=0)
    assert _small_page_image_reason(PHOTO_PAGE, unplaced) is None


def test_oversized_scan_is_rendered_instead(tmp_path: Path):
    """Decoding a 150 MP scan takes gigabytes; a page render stays in budget."""
    extractor = PDFImageExtractor(max_render_megapixels=45, max_image_megapixels=128)
    scan = PHOTO_IMAGE._replace(width=10_000, height=15_000, x_ppi=1210, y_ppi=1282)
    fallback_pages: list[int] = []
    extraction = Extraction([None])

    extractor._process_extracted_page(
        1,
        0,
        tmp_path,
        {1: [scan]},
        {1: (595.0, 842.0)},
        set(),
        fallback_pages,
        extraction,
        decoded_jpegs=set(),
    )

    assert fallback_pages == [1]
    assert extraction.oversized_pages == {1}


def _oversized_page(tmp_path: Path, suffix: str) -> tuple[list[int], Extraction]:
    """Page 1 holding a 400x300 image over a 0.01 MP decode limit."""
    Image.new("RGB", (400, 300), (90, 90, 90)).save(tmp_path / f"obj-000{suffix}")
    extractor = PDFImageExtractor(max_render_megapixels=45, max_image_megapixels=0.01)
    image = PHOTO_IMAGE._replace(width=400, height=300, x_ppi=72, y_ppi=72)
    fallback_pages: list[int] = []
    extraction = Extraction([None])
    extractor._process_extracted_page(
        1,
        0,
        tmp_path,
        {1: [image]},
        {1: (400.0, 300.0)},
        set(),
        fallback_pages,
        extraction,
        decoded_jpegs=set(),
    )
    return fallback_pages, extraction


def test_oversized_jpeg_takes_the_normal_path(tmp_path: Path):
    """It decodes at a reduced scale, so the page keeps its corrections."""
    fallback_pages, extraction = _oversized_page(tmp_path, ".jpg")

    assert fallback_pages == []
    assert extraction.oversized_pages == set()
    assert extraction.images == [tmp_path / "page_1.jpg"]


def test_oversized_png_is_rendered(tmp_path: Path):
    fallback_pages, extraction = _oversized_page(tmp_path, ".png")

    assert fallback_pages == [1]
    assert extraction.oversized_pages == {1}


def test_oversized_jpeg_loads_reduced(tmp_path: Path):
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (90, 90, 90)).save(path)

    assert load_image_with_exif_rotation(path, 0.05, 0.03).shape == (150, 200, 3)


def test_oversized_png_is_refused(tmp_path: Path):
    path = tmp_path / "page.png"
    Image.new("RGB", (400, 300)).save(path)

    with pytest.raises(ValueError, match="configured limit"):
        load_image_with_exif_rotation(path, 0.05, 0.03)


def test_mapping_line_reads_placement_resolution():
    line = "   1     0 image    1920  2560  icc     3   8  jpeg   no         8  0    72    72  550K 3.8%"

    assert parse_pdfimages_line(line) == PHOTO_IMAGE


@pytest.mark.parametrize("kind", ["mask", "smask", "stencil"])
def test_mapping_line_records_layer(kind: str):
    line = f"   2     3 {kind:<8} 1920  2560  gray    1   1  jbig2  no        11  0    72    72   12K 1.0%"

    assert parse_pdfimages_line(line) == ListedImage(
        2, 3, kind, 1920, 2560, "gray", "jbig2", 72, 72, 11
    )


def test_inline_image_line_read():
    """An inline image has no object number: its line is one field shorter."""
    line = "   1     0 image     100    40  gray    1   8  image  no   [inline]      72    72  4000B 100%"

    assert parse_pdfimages_line(line) == ListedImage(
        1, 0, "image", 100, 40, "gray", "image", 72, 72, None
    )


def _layered_pdf(path: Path) -> Path:
    """Page 1: a blank scan with its text in a page-wide stencil; page 2: the
    same stencil shrunk to a stamp; page 3: a scan with a soft mask."""
    import zlib

    import pikepdf
    from PIL import ImageDraw

    def image(pdf, pixels, **extra):
        return pikepdf.Stream(
            pdf,
            zlib.compress(pixels.tobytes()),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=pixels.width,
            Height=pixels.height,
            BitsPerComponent=1 if pixels.mode == "1" else 8,
            Filter=pikepdf.Name.FlateDecode,
            **extra,
        )

    text = Image.new("1", (1275, 1650), 1)
    ImageDraw.Draw(text).text((200, 300), "STENCILWORDS", fill=0)
    blank = Image.new("L", (1275, 1650), 255)
    gray = pikepdf.Name.DeviceGray
    with pikepdf.new() as pdf:
        for content, xobjects in (
            (
                b"q 612 0 0 792 0 0 cm /Bg Do Q q 0 g 612 0 0 792 0 0 cm /Fg Do Q",
                {
                    "/Bg": image(pdf, blank, ColorSpace=gray),
                    "/Fg": image(pdf, text, ImageMask=True),
                },
            ),
            (
                b"q 612 0 0 792 0 0 cm /Bg Do Q q 0 g 60 0 0 60 500 40 cm /Fg Do Q",
                {
                    "/Bg": image(pdf, blank, ColorSpace=gray),
                    "/Fg": image(pdf, text, ImageMask=True),
                },
            ),
            (
                b"q 612 0 0 792 0 0 cm /Im Do Q",
                {
                    "/Im": image(
                        pdf, blank, ColorSpace=gray, SMask=image(pdf, blank, ColorSpace=gray)
                    )
                },
            ),
        ):
            page = pdf.add_blank_page(page_size=(612, 792))
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(xobjects))
            page.Contents = pdf.make_stream(content)
        pdf.save(path)
    return path


def _renumber_generation(path: Path, generation: int) -> None:
    """Give the file's image object ``generation``, as an incremental update
    leaves an object it replaced; offsets stay, the edits keep each length."""
    with pikepdf.open(path) as pdf:
        [number] = [obj.objgen[0] for obj in pdf.objects if obj.get("/Subtype") == "/Image"]
    data = path.read_bytes()
    data = data.replace(f"\n{number} 0 obj".encode(), f"\n{number} {generation} obj".encode())
    data = data.replace(f" {number} 0 R".encode(), f" {number} {generation} R".encode())
    xref = data.rindex(b"\nxref\n")
    lines = data[xref:].split(b"\n")
    # "xref", "0 N", then one 20-byte entry per object from 0.
    entry = lines[3 + number]
    lines[3 + number] = entry[:11] + f"{generation:05d}".encode() + entry[16:]
    path.write_bytes(data[:xref] + b"\n".join(lines))


@pytest.mark.parametrize("generation", [0, 1])
@pytest.mark.parametrize("in_form", [False, True])
def test_jpeg_drawn_through_decode_is_rendered(tmp_path: Path, in_form: bool, generation: int):
    """pdfimages writes a JPEG as stored, so a page drawing it through a
    /Decode of [1 0], itself or from inside a form, is read from a render,
    which shows 255 - 30; also when an update left the image a later
    generation."""
    source = tmp_path / "negative.pdf"
    buffer = io.BytesIO()
    Image.new("L", (612, 792), 30).save(buffer, "JPEG")
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(612, 792))
        image = pdf.make_stream(
            buffer.getvalue(),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=612,
            Height=792,
            BitsPerComponent=8,
            ColorSpace=pikepdf.Name.DeviceGray,
            Filter=pikepdf.Name.DCTDecode,
            Decode=pikepdf.Array([1, 0]),
        )
        drawing = b"q 612 0 0 792 0 0 cm /Im0 Do Q"
        resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
        if in_form:
            form = pdf.make_stream(
                drawing,
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Form,
                BBox=pikepdf.Array([0, 0, 612, 792]),
                Resources=resources,
            )
            resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Fm0=form))
            drawing = b"/Fm0 Do"
        page.Resources = resources
        page.Contents = pdf.make_stream(drawing)
        pdf.save(
            source,
            object_stream_mode=pikepdf.ObjectStreamMode.disable,
            compress_streams=False,
        )
    if generation:
        _renumber_generation(source, generation)

    extraction = PDFImageExtractor().extract(source, tmp_path / "images")

    [page_image] = extraction.images
    assert extraction.rendered_pages == {1}
    assert np.asarray(Image.open(page_image).convert("L"), dtype=float).mean() == pytest.approx(
        225, abs=2
    )


def test_page_wide_layers_mark_page_masked(tmp_path: Path):
    """Text in a page-wide stencil or soft mask is missing from the extracted
    image, so the page is read from a render; a stamp-sized stencil is not."""
    source = _layered_pdf(tmp_path / "layered.pdf")

    extraction = PDFImageExtractor().extract(source, tmp_path / "images")

    assert extraction.masked_pages == {1, 3}


def test_pages_drawing_more_than_their_image_are_composite(tmp_path: Path):
    """A second image, visible text or a painted path beside the page's image
    would be lost from a page drawn anew from that image; a lone scan is not,
    nor a page already read from a render of the whole page."""
    import zlib

    import pikepdf

    def gray(pdf, size):
        return pikepdf.Stream(
            pdf,
            zlib.compress(bytes(size * size)),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=size,
            Height=size,
            BitsPerComponent=8,
            ColorSpace=pikepdf.Name.DeviceGray,
            Filter=pikepdf.Name.FlateDecode,
        )

    source = tmp_path / "composite.pdf"
    scan = b"q 612 0 0 792 0 0 cm /Bg Do Q "
    with pikepdf.new() as pdf:
        font = pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
        )
        stamp = b"q 60 0 0 60 500 40 cm /St Do Q"
        for drawing in (
            scan,
            scan + stamp,
            scan + b"BT /F1 12 Tf 72 40 Td (Typed note) Tj ET",
            scan + b"0 0 1 rg 72 40 120 30 re f",
            # Covering half the page, the scan is read from a render.
            b"q 306 0 0 396 0 0 cm /Bg Do Q " + stamp,
        ):
            page = pdf.add_blank_page(page_size=(612, 792))
            page.Resources = pikepdf.Dictionary(
                XObject=pikepdf.Dictionary(Bg=gray(pdf, 64), St=gray(pdf, 8)),
                Font=pikepdf.Dictionary(F1=font),
            )
            page.Contents = pdf.make_stream(drawing)
        # A second content stream that does not decode: what it draws is unknown.
        page = pdf.add_blank_page(page_size=(612, 792))
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Bg=gray(pdf, 64)))
        page.Contents = pikepdf.Array(
            [
                pdf.make_stream(scan),
                pdf.make_stream(b"not deflated", Filter=pikepdf.Name.FlateDecode),
            ]
        )
        pdf.save(source)

    extraction = PDFImageExtractor().extract(source, tmp_path / "images")

    assert 5 in extraction.rendered_pages
    assert extraction.composite_pages == {2, 3, 4, 6}


def test_any_layer_makes_a_page_composite(tmp_path: Path):
    """A stamp-sized stencil leaves the page readable from its image, but a
    page drawn anew from that image would lose it."""
    source = _layered_pdf(tmp_path / "layered.pdf")

    extraction = PDFImageExtractor().extract(source, tmp_path / "images")

    assert extraction.composite_pages == {1, 2, 3}


def _phone_jpeg_header(path: Path, width: int, height: int, **save) -> None:
    """A small JPEG whose frame header claims ``width`` x ``height``: its
    header reads like a phone photo's, which no decode needs here."""
    Image.new("RGB", (16, 16), (90, 90, 90)).save(path, **save)
    data = bytearray(path.read_bytes())
    frame = next(i for i in range(len(data) - 1) if data[i] == 0xFF and data[i + 1] in (0xC0, 0xC2))
    data[frame + 5 : frame + 9] = height.to_bytes(2, "big") + width.to_bytes(2, "big")
    path.write_bytes(bytes(data))


def test_phone_photo_quality_and_format_read(tmp_path: Path):
    path = tmp_path / "photo.jpg"
    _phone_jpeg_header(path, 16_000, 12_500, quality=92)

    assert detect_image_quality(str(path)) == 92
    assert detect_original_format(str(path)) == "jpeg"


def test_phone_photo_decodes_at_a_quarter(tmp_path: Path):
    path = tmp_path / "photo.jpg"
    _phone_jpeg_header(path, 16_384, 12_288)

    image, scale = open_jpeg_within(path, 128e6, 45e6)
    with image:
        assert (image.size, scale) == ((4096, 3072), 4)


def test_jpeg_storing_too_much_is_refused(tmp_path: Path):
    path = tmp_path / "photo.jpg"
    _phone_jpeg_header(path, 17_000, 16_000)

    with pytest.raises(ValueError, match="too large"):
        open_jpeg_within(path, 128e6, 45e6)


def test_large_progressive_jpeg_is_refused(tmp_path: Path):
    path = tmp_path / "photo.jpg"
    _phone_jpeg_header(path, 16_384, 12_288, progressive=True)

    with pytest.raises(ValueError, match="progressive"):
        open_jpeg_within(path, 128e6, 45e6)


def test_broken_reduced_jpeg_stays_reduced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A JPEG opened at a reduced scale never falls back to a full decode."""
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (90, 90, 90)).save(path)
    path.write_bytes(path.read_bytes()[:-200])
    transpose = MagicMock(wraps=ImageOps.exif_transpose)
    imread = MagicMock(return_value=None)
    monkeypatch.setattr(ImageOps, "exif_transpose", transpose)
    monkeypatch.setattr(cv2, "imread", imread)

    assert load_image_with_exif_rotation(path, 0.05, 0.03) is None
    assert transpose.call_args.args[0].size == (200, 150)
    imread.assert_not_called()


def test_reduced_jpeg_uses_render_budget(tmp_path: Path):
    """A render budget above the image budget lets a reduced JPEG past the image one."""
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (90, 90, 90)).save(path)

    image = load_image_with_exif_rotation(path, 0.02, 0.05)

    assert image is not None
    assert image.shape == (150, 200, 3)


_UPRIGHT_FRAME = DisplayFrame(0, pikepdf.Matrix(), 400, 300)
_READ_WORD = OCRResult("ZEBRAQUOTA", [[4, 4], [30, 4], [30, 14], [4, 14]], 0.9)


@pytest.mark.parametrize("turn", [(False, 90), (False, 180), (True, 0), (True, 270)])
def test_turned_image_written_back_as_stored(turn):
    """An image read as its drawing shows it is written back as it was stored."""
    stored = np.zeros((30, 40, 3), np.uint8)
    stored[:5, :10] = 255
    pdf = pikepdf.Pdf.new()
    image = pikepdf.Stream(pdf, stored.tobytes())
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = 40, 30, 8
    image.ColorSpace = pikepdf.Name.DeviceRGB
    pipeline = BackendEmbeddedImagePipelineMixin()
    pipeline.config = OCRConfig()
    pipeline.image_decoder = PdfImageDecoder()
    pipeline._original_images = {}
    read = []
    pipeline.preprocessor = SimpleNamespace(
        process=lambda img, cancel_check: read.append(img) or img,
        geometry_applied=False,
        crop_applied=False,
    )
    pipeline._raise_if_cancelled = lambda: None
    pipeline._enhanced_copy = MagicMock()
    pipeline._ocr_via_persistent = MagicMock(return_value=[_READ_WORD])
    position = ImagePosition("/Im0", 1, 0, 0, 40, 30, turn=turn)
    page = SimpleNamespace(Resources=SimpleNamespace(XObject={"/Im0": image}))

    with pipeline.image_decoder:
        pipeline._ocr_image_in_page(
            position, None, page, 1, _UPRIGHT_FRAME, ProcessingStats(), None
        )

    mirrored, degrees = turn
    shown = np.rot90(stored[:, ::-1] if mirrored else stored, -degrees // 90)
    assert np.array_equal(read[0], shown)
    assert np.array_equal(pipeline._enhanced_copy.call_args.args[2], stored)


def test_shared_image_written_back_once():
    """An image several pages draw is enhanced and written back once, and
    every draw reads it as the document stored it."""
    stored = np.full((30, 40, 3), 100, np.uint8)
    pdf = pikepdf.Pdf.new()
    image = pikepdf.Stream(pdf, stored.tobytes())
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = 40, 30, 8
    image.ColorSpace = pikepdf.Name.DeviceRGB
    pipeline = BackendEmbeddedImagePipelineMixin()
    pipeline.config = OCRConfig()
    pipeline.image_decoder = PdfImageDecoder()
    pipeline._original_images = {}
    read = []

    def brighten(img, cancel_check):
        read.append(img.copy())
        return np.clip(img.astype(int) + 60, 0, 255).astype(np.uint8)

    pipeline.preprocessor = SimpleNamespace(
        process=brighten, geometry_applied=False, crop_applied=False
    )
    pipeline._raise_if_cancelled = lambda: None
    pipeline._enhanced_copy = MagicMock(
        side_effect=BackendEmbeddedImagePipelineMixin._enhanced_copy
    )
    pipeline._ocr_via_persistent = MagicMock(return_value=[_READ_WORD])
    position = ImagePosition("/Im0", 1, 0, 0, 40, 30)
    page = _page_drawing(pdf, image)

    with pipeline.image_decoder:
        for page_num in (1, 2, 3):
            pipeline._ocr_image_in_page(
                position, None, page, page_num, _UPRIGHT_FRAME, ProcessingStats(), None
            )

    assert [np.array_equal(pixels, stored) for pixels in read] == [True] * 3
    assert pipeline._enhanced_copy.call_count == 1


def _turned_exif_jpeg() -> bytes:
    """A 40x30 JPEG whose Exif says to show it turned a quarter."""
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    Image.linear_gradient("L").resize((40, 30)).save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def test_embedded_jpeg_read_as_stored_whatever_its_exif():
    """A PDF draws a JPEG as stored: it is read, and written back, that way."""
    pdf = pikepdf.Pdf.new()
    image = pikepdf.Stream(pdf, _turned_exif_jpeg())
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = 40, 30, 8
    image.ColorSpace, image.Filter = pikepdf.Name.DeviceGray, pikepdf.Name.DCTDecode
    pipeline = BackendEmbeddedImagePipelineMixin()
    pipeline.config = OCRConfig()
    pipeline.image_decoder = PdfImageDecoder()
    pipeline._original_images = {}
    pipeline.preprocessor = SimpleNamespace(
        process=lambda img, cancel_check: img, geometry_applied=False, crop_applied=False
    )
    pipeline._raise_if_cancelled = lambda: None
    pipeline._enhanced_copy = MagicMock()
    pipeline._ocr_via_persistent = MagicMock(return_value=[_READ_WORD])
    position = ImagePosition("/Im0", 1, 0, 0, 40, 30)
    page = SimpleNamespace(Resources=SimpleNamespace(XObject={"/Im0": image}))

    with pipeline.image_decoder:
        pipeline._ocr_image_in_page(
            position, None, page, 1, _UPRIGHT_FRAME, ProcessingStats(), None
        )

    assert pipeline._ocr_via_persistent.call_args.args[0].shape == (30, 40, 3)
    assert pipeline._enhanced_copy.call_args.args[2].shape == (30, 40, 3)


def test_scanned_page_jpeg_read_as_stored_whatever_its_exif(tmp_path: Path):
    path = tmp_path / "page_1.jpg"
    path.write_bytes(_turned_exif_jpeg())

    image = page_worker._load_page_source_image(str(path), OCRConfig())

    assert image is not None and image.shape == (30, 40, 3)


def test_scanned_page_jpeg_of_other_format_refused(tmp_path: Path):
    """pdfimages writes a /DCTDecode stream as .jpg whatever it holds."""
    path = tmp_path / "page_1.jpg"
    Image.new("RGB", (40, 30)).save(path, "PNG")

    assert page_worker._load_page_source_image(str(path), OCRConfig()) is None


def _gray_image(pdf: pikepdf.Pdf, value: int, **keys) -> pikepdf.Stream:
    image = pikepdf.Stream(pdf, bytes([value]) * (40 * 20))
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = 40, 20, 8
    image.ColorSpace = pikepdf.Name.DeviceGray
    for key, item in keys.items():
        image[pikepdf.Name("/" + key)] = item
    return image


def _page_drawing(pdf: pikepdf.Pdf, image: pikepdf.Stream) -> pikepdf.Page:
    page = pdf.add_blank_page(page_size=(40, 20))
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
    return page


def test_replaced_image_draws_as_extracted():
    pdf = pikepdf.Pdf.new()
    soft_mask = _gray_image(pdf, 255)
    image = _gray_image(pdf, 40, Decode=pikepdf.Array([1, 0]), SMask=soft_mask)
    # The decoder applies /Decode to the samples it decodes: 255 - 40.
    extracted = np.full((20, 40, 3), 215, np.uint8)

    copy = BackendEmbeddedImagePipelineMixin._enhanced_copy(
        image, "/Im0", extracted, geometry_kept=True
    )

    assert copy.Filter == pikepdf.Name.DCTDecode
    assert pikepdf.Name.Decode not in copy
    assert copy.SMask.objgen == soft_mask.objgen
    drawn = np.asarray(pikepdf.PdfImage(copy).as_pil_image().convert("L"))
    assert abs(float(drawn.mean()) - 215) < 2


@pytest.mark.parametrize(
    ("keys", "extracted_size", "geometry_kept"),
    [
        ({"ImageMask": True}, (20, 40), True),
        ({"Mask": pikepdf.Array([30, 50])}, (20, 40), True),
        ({"Filter": pikepdf.Name.DCTDecode, "Decode": pikepdf.Array([1, 0])}, (20, 40), True),
        ({"SMask": "matte"}, (20, 40), True),
        ({"SMask": "plain"}, (20, 40), False),
        ({"SMask": "plain"}, (10, 20), True),
        ({"Filter": pikepdf.Name.JPXDecode, "SMaskInData": 1}, (20, 40), True),
    ],
    ids=[
        "stencil",
        "color key",
        "jpeg with decode",
        "matte",
        "moved pixels",
        "resized",
        "jpeg 2000 alpha",
    ],
)
def test_image_kept_when_jpeg_draws_differently(keys, extracted_size, geometry_kept):
    pdf = pikepdf.Pdf.new()
    if "SMask" in keys:
        matte = {"Matte": pikepdf.Array([0])} if keys["SMask"] == "matte" else {}
        keys = {"SMask": _gray_image(pdf, 255, **matte)}
    image = _gray_image(pdf, 40, **keys)
    stored = image.read_raw_bytes()

    copy = BackendEmbeddedImagePipelineMixin._enhanced_copy(
        image, "/Im0", np.full((*extracted_size, 3), 215, np.uint8), geometry_kept=geometry_kept
    )

    assert copy is None
    assert image.read_raw_bytes() == stored
    assert image.ColorSpace == pikepdf.Name.DeviceGray


@pytest.mark.parametrize(("read", "written"), [([], False), ([_READ_WORD], True)])
def test_image_written_back_only_with_text(read: list, written: bool):
    """A cropped image goes back into the page only with the text read from
    it: an earlier OCR layer kept for an image that gave none stays over the
    pixels it was read from."""
    pdf = pikepdf.Pdf.new()
    image = _gray_image(pdf, 40)
    page = _page_drawing(pdf, image)
    stored = image.read_raw_bytes()
    pipeline = BackendEmbeddedImagePipelineMixin()
    pipeline.config = OCRConfig()
    pipeline.image_decoder = PdfImageDecoder()
    pipeline._original_images = {}
    pipeline.preprocessor = SimpleNamespace(
        process=lambda img, cancel_check: img[2:-2, 2:-2],
        geometry_applied=False,
        crop_applied=True,
    )
    pipeline._raise_if_cancelled = lambda: None
    pipeline._ocr_via_persistent = MagicMock(return_value=read)
    position = ImagePosition("/Im0", 1, 0, 0, 40, 20)
    frame = DisplayFrame(0, pikepdf.Matrix(), 40, 20)

    with pipeline.image_decoder:
        commands = pipeline._ocr_image_in_page(
            position, None, page, 1, frame, ProcessingStats(), None
        )

    copy = pipeline._original_images.get(image.objgen)
    assert bool(commands) is written
    assert image.read_raw_bytes() == stored
    assert (copy is not None) is written
    if written:
        assert (int(copy.Width), int(copy.Height)) == (36, 16)


def test_unmasked_image_replaced_after_geometry_change():
    pdf = pikepdf.Pdf.new()
    image = _gray_image(pdf, 40)

    copy = BackendEmbeddedImagePipelineMixin._enhanced_copy(
        image, "/Im0", np.full((10, 20, 3), 215, np.uint8), geometry_kept=False
    )

    assert (int(copy.Width), int(copy.Height)) == (20, 10)
    assert copy.Filter == pikepdf.Name.DCTDecode


def test_unrenderable_page_fails_alone(tmp_path: Path):
    """A page too large even at 1 DPI fails alone; the extraction goes on."""
    source = tmp_path / "in.pdf"
    Image.new("RGB", (100, 100), "white").save(
        source, save_all=True, append_images=[Image.new("RGB", (100, 100), "white")]
    )
    extractor = PDFImageExtractor(dpi=72, max_render_megapixels=45, max_image_megapixels=128)
    extraction = Extraction([None, None])

    extractor._render_fallback_pages(
        source, tmp_path, [1, 2], extraction, 1, {1: (720_000.0, 720_000.0), 2: (72.0, 72.0)}
    )

    assert extraction.images == [None, tmp_path / "page_2.png"]
    assert extraction.rendered_pages == {2}
    assert extraction.unreadable_pages == {1: "the page could not be rendered"}


def test_fax_page_is_rendered(tmp_path: Path):
    """A CCITT page is read from a render, never from its .params sidecar."""
    source = tmp_path / "fax.pdf"
    fax = Image.new("1", (800, 1000), 1)
    fax.paste(0, (100, 100, 700, 200))
    fax.save(source, resolution=100)
    extractor = PDFImageExtractor(dpi=100, max_render_megapixels=45, max_image_megapixels=128)

    extraction = extractor.extract(source, tmp_path / "out")

    assert extraction.images == [tmp_path / "out" / "page_1.png"]
    assert extraction.rendered_pages == {1}


@pytest.mark.parametrize(
    "names", [("obj-000.params", "obj-000.ccitt"), ("obj-000.ccitt", "obj-000.params")]
)
def test_sidecar_never_taken_as_image(tmp_path: Path, names: tuple[str, str]):
    """Directory listing order follows creation on btrfs and tmpfs, in opposite senses."""
    for name in names:
        (tmp_path / name).write_bytes(b"x")

    found = PDFImageExtractor()._find_file_for_index(tmp_path, 0)

    assert found == tmp_path / "obj-000.ccitt"


def _plant_links_after(
    monkeypatch: pytest.MonkeyPatch, module, tool: str, pattern: str, private: Path
) -> None:
    """Make ``tool`` act compromised: each file it writes matching ``pattern``
    becomes a link to ``private``, another of the user's files."""
    real_run = module.run_confined

    def run(command, **kwargs):
        result = real_run(command, **kwargs)
        if command[0] == tool and "-list" not in command:
            for written in Path(kwargs["write"][0]).glob(pattern):
                written.unlink()
                written.symlink_to(private)
        return result

    monkeypatch.setattr(module, "run_confined", run)


def test_planted_image_link_is_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "photo.pdf"
    Image.new("RGB", (400, 300), (90, 90, 90)).save(source, resolution=72)
    private = tmp_path / "private.jpg"
    Image.new("RGB", (400, 300), (10, 200, 10)).save(private)
    _plant_links_after(monkeypatch, pdf_extractor, "pdfimages", "obj-*", private)
    extractor = PDFImageExtractor(dpi=72, max_render_megapixels=45, max_image_megapixels=128)

    extraction = extractor.extract(source, tmp_path / "out")

    assert extraction.images == [tmp_path / "out" / "page_1.png"]
    assert not extraction.images[0].is_symlink()
    assert extraction.rendered_pages == {1}


def test_planted_render_link_is_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "fax.pdf"
    Image.new("1", (800, 1000), 1).save(source, resolution=100)
    private = tmp_path / "private.png"
    Image.new("RGB", (8, 8)).save(private)
    _plant_links_after(monkeypatch, pdf_extractor, "pdftoppm", "render_*", private)
    extractor = PDFImageExtractor(dpi=100, max_render_megapixels=45, max_image_megapixels=128)

    extraction = extractor.extract(source, tmp_path / "out")

    assert extraction.images == [None]
    assert set(extraction.unreadable_pages) == {1}


def test_planted_page_render_link_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "page.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page(page_size=(72, 72))
        pdf.save(source)
    private = tmp_path / "private.ppm"
    Image.new("RGB", (8, 8)).save(private)
    renders = tmp_path / "renders"
    renders.mkdir()
    _plant_links_after(monkeypatch, pdf_page_geometry, "pdftoppm", "*.ppm", private)

    assert pdf_page_geometry.render_pdf_page_to_ppm(source, 1, 72, output_dir=renders) is None


@pytest.mark.parametrize("user_unit", [0, -2])
def test_invalid_user_unit_is_refused(tmp_path: Path, user_unit: int):
    source = tmp_path / "scan.pdf"
    Image.new("RGB", (400, 300), "white").save(source, resolution=72)
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        pdf.pages[0].obj.UserUnit = user_unit
        pdf.save(source)

    with pytest.raises(ValueError, match="UserUnit"):
        PDFImageExtractor(dpi=72).extract(source, tmp_path / "out")


@pytest.mark.skipif(
    shutil.which("pdftotext") is None, reason="poppler's pdftotext is not installed"
)
def test_kept_image_text_on_ink(tmp_path: Path):
    """An image whose soft mask cannot follow a crop stays as stored, so its
    text is read and placed where the page draws the word, not where the
    cropped copy held it. The oracle is pdftotext's box for the word."""
    pdf = pikepdf.Pdf.new()
    stored = np.full((300, 400), 255, np.uint8)
    stored[150:170, 200:260] = 0
    image = pikepdf.Stream(pdf, stored.tobytes())
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = 400, 300, 8
    image.ColorSpace = pikepdf.Name.DeviceGray
    mask = pikepdf.Stream(pdf, bytes([255]) * (400 * 300))
    mask.Type, mask.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    mask.Width, mask.Height, mask.BitsPerComponent = 400, 300, 8
    mask.ColorSpace = pikepdf.Name.DeviceGray
    image.SMask = mask
    page = pdf.add_blank_page(page_size=(400, 300))
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
    page.Contents = pdf.make_stream(b"q 400 0 0 300 0 0 cm /Im0 Do Q")
    stored_bytes = image.read_raw_bytes()

    def read_ink(picture, *_args):
        rows, columns = np.nonzero(picture.min(axis=2) < 128)
        left, top, right, bottom = columns.min(), rows.min(), columns.max(), rows.max()
        box = [[left, top], [right, top], [right, bottom], [left, bottom]]
        return [OCRResult("ZEBRAQUOTA", [[int(x), int(y)] for x, y in box], 0.9)]

    pipeline = BackendEmbeddedImagePipelineMixin()
    pipeline.config = OCRConfig()
    pipeline.image_decoder = PdfImageDecoder()
    pipeline._original_images = {}
    pipeline.preprocessor = SimpleNamespace(
        process=lambda img, cancel_check: img[75:225, 100:300],
        geometry_applied=False,
        crop_applied=True,
    )
    pipeline._raise_if_cancelled = lambda: None
    pipeline._ocr_via_persistent = read_ink
    with pipeline.image_decoder:
        commands = pipeline._ocr_image_in_page(
            ImagePosition("/Im0", 1, 0, 0, 400, 300),
            None,
            page,
            1,
            DisplayFrame(0, pikepdf.Matrix(), 400, 300),
            ProcessingStats(),
            None,
        )
    append_text_to_page(pdf, page, commands)
    merged = tmp_path / "merged.pdf"
    pdf.save(merged)

    shown = subprocess.run(
        ["pdftotext", "-bbox", str(merged), "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    word = re.search(r'xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)"[^>]*>ZEBRAQUOTA<', shown)
    assert image.read_raw_bytes() == stored_bytes
    assert word, shown
    left, top, right = (float(value) for value in word.groups())
    # The word's ink spans x 200..260 and y 150..170 pt from the top-left.
    assert (left, top, right) == pytest.approx((200, 150, 260), abs=6)


def test_missing_image_is_reported():
    """A drawn name the page's resources do not hold as an image is an image
    not read, reported, so the page keeps an earlier OCR layer over it."""
    pdf = pikepdf.Pdf.new()
    page = _page_drawing(pdf, pikepdf.Dictionary())
    pipeline = BackendEmbeddedImagePipelineMixin()
    stats = ProcessingStats()

    commands = pipeline._ocr_image_in_page(
        ImagePosition("/Im0", 1, 0, 0, 40, 20),
        None,
        page,
        1,
        DisplayFrame(0, pikepdf.Matrix(), 40, 20),
        stats,
        None,
    )

    assert commands == []
    assert 1 in stats.failed_pages
