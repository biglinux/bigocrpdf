"""Image files read as pages, and the PDF pages made of them."""

import errno
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageOps

from bigocrpdf.utils import decoding_process, image_pages
from bigocrpdf.utils.image_pages import (
    IMAGE_FILE_EXTENSIONS,
    MAX_PAGE_PIXELS,
    ImageFile,
    ImageTooLargeError,
    UnreadableImageError,
    UnreadableImagesError,
    images_to_pdf,
)
from bigocrpdf.utils.pdf_utils import IMAGE_EXTENSIONS

# Colors of the four quadrants of a test photo, top-left, top-right,
# bottom-left and bottom-right, far apart enough to survive JPEG.
_QUADRANTS = ((220, 30, 30), (30, 200, 30), (30, 30, 220), (240, 240, 240))


def _quadrant_photo(path: Path, size: tuple[int, int], orientation: int = 1) -> Image.Image:
    """A JPEG of four colored quadrants, stored as ``size``, that Exif
    ``orientation`` shows turned; the image as a viewer shows it."""
    width, height = size
    stored = Image.new("RGB", size)
    for index, color in enumerate(_QUADRANTS):
        left, top = (index % 2) * width // 2, (index // 2) * height // 2
        stored.paste(color, (left, top, left + width // 2, top + height // 2))
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored.save(path, "JPEG", exif=exif, quality=95)
    with Image.open(path) as saved:
        return ImageOps.exif_transpose(saved).convert("RGB")


def _render(pdf_path: Path, index: int = 0) -> Image.Image:
    """Page ``index`` as Poppler shows it, one pixel per point."""
    if shutil.which("pdftoppm") is None:
        pytest.skip("pdftoppm is required to render PDF pages")
    page = str(index + 1)
    rendered = subprocess.run(
        ["pdftoppm", "-r", "72", "-png", "-f", page, "-l", page, "-singlefile", str(pdf_path)],
        capture_output=True,
        check=True,
    ).stdout
    with tempfile.TemporaryFile() as buffer:
        buffer.write(rendered)
        buffer.seek(0)
        with Image.open(buffer) as image:
            return image.convert("RGB")


def _page_xobject(pdf: pikepdf.Pdf, index: int = 0) -> pikepdf.Stream:
    (xobject,) = pdf.pages[index].Resources.XObject.values()
    return xobject


def _quadrant_colors(image: Image.Image) -> list[tuple[int, ...]]:
    width, height = image.size
    points = ((width // 4, height // 4), (3 * width // 4, height // 4))
    points += ((width // 4, 3 * height // 4), (3 * width // 4, 3 * height // 4))
    return [tuple(image.getpixel(point)) for point in points]  # type: ignore[arg-type]


def _close(actual: list[tuple[int, ...]], expected: list[tuple[int, ...]]) -> bool:
    return all(
        max(abs(a - b) for a, b in zip(seen, wanted, strict=True)) <= 12
        for seen, wanted in zip(actual, expected, strict=True)
    )


def _holds_jpeg_without_metadata(xobject: pikepdf.Stream, photo: Path) -> bool:
    """Whether the page draws the photo's own JPEG data, every metadata
    segment left out."""
    data = xobject.read_raw_bytes()
    with Image.open(io.BytesIO(data)) as kept, Image.open(photo) as original:
        same_pixels = kept.tobytes() == original.tobytes()
    return same_pixels and b"Exif" not in data and len(data) < photo.stat().st_size


def test_png_pages_keep_every_pixel(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    color, gray = tmp_path / "color.png", tmp_path / "gray.png"
    Image.fromarray(rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)).save(color)
    Image.fromarray(rng.integers(0, 256, (41, 29), dtype=np.uint8)).save(gray)
    output = images_to_pdf([str(color), str(gray)])

    with pikepdf.open(output) as pdf:
        for index, source in enumerate((color, gray)):
            xobject = _page_xobject(pdf, index)
            assert xobject.Filter == pikepdf.Name.FlateDecode
            with Image.open(source) as expected:
                stored = pikepdf.PdfImage(xobject).as_pil_image()
                assert stored.mode == expected.mode
                assert stored.tobytes() == expected.tobytes()


def test_bilevel_pages_stay_ccitt_g4(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    pages = [Image.fromarray(rng.integers(0, 2, (64, 96), dtype=np.uint8) * 255).convert("1")]
    pages.append(Image.new("1", (40, 24), 1))
    pages[1].paste(0, (5, 5, 20, 12))
    fax = tmp_path / "fax.tiff"
    pages[0].save(fax, save_all=True, append_images=pages[1:], compression="group4")
    drawing = tmp_path / "drawing.png"
    pages[1].save(drawing)
    output = images_to_pdf([str(fax), str(drawing)])

    sources = (pages[0], pages[1], pages[1])
    with pikepdf.open(output) as pdf:
        for index, source in enumerate(sources):
            xobject = _page_xobject(pdf, index)
            assert xobject.Filter == pikepdf.Name.CCITTFaxDecode
            assert xobject.BitsPerComponent == 1
            stored = pikepdf.PdfImage(xobject).as_pil_image().convert("L")
            assert stored.tobytes() == source.convert("L").tobytes()
    # Poppler smooths the edges of a bilevel image: the block shows black inside.
    shown = _render(output, 1).convert("L")
    assert shown.getpixel((12, 8)) == 0
    assert shown.getpixel((30, 18)) == 255


def test_jpeg_page_keeps_the_file_data(tmp_path: Path) -> None:
    photo = tmp_path / "photo.jpg"
    _quadrant_photo(photo, (80, 60))
    output = images_to_pdf([str(photo)])

    with pikepdf.open(output) as pdf:
        xobject = _page_xobject(pdf)
        assert xobject.Filter == pikepdf.Name.DCTDecode
        assert _holds_jpeg_without_metadata(xobject, photo)
        assert list(pdf.pages[0].MediaBox) == [0, 0, 80, 60]


@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_turned_jpeg_page_shows_upright(tmp_path: Path, orientation: int) -> None:
    photo = tmp_path / "turned.jpg"
    shown = _quadrant_photo(photo, (80, 40), orientation)
    output = images_to_pdf([str(photo)])

    rendered = _render(output)
    assert rendered.size == shown.size
    assert _close(_quadrant_colors(rendered), _quadrant_colors(shown))
    with pikepdf.open(output) as pdf:
        assert _holds_jpeg_without_metadata(_page_xobject(pdf), photo)


def test_mirrored_jpeg_page_is_decoded_upright(tmp_path: Path) -> None:
    photo = tmp_path / "mirrored.jpg"
    shown = _quadrant_photo(photo, (80, 40), orientation=5)
    output = images_to_pdf([str(photo)])

    rendered = _render(output)
    assert rendered.size == shown.size
    assert _close(_quadrant_colors(rendered), _quadrant_colors(shown))


@pytest.mark.parametrize(
    "exif", [b"Exif\x00\x00NOT-TIFF-HEADER", b"Exif\x00\x00II*\x00"], ids=["signature", "truncated"]
)
def test_jpeg_with_damaged_exif_shows_as_stored(tmp_path: Path, exif: bytes) -> None:
    # Viewers show a photo whose Exif block does not parse as stored; so does the page.
    photo = tmp_path / "damaged-exif.jpg"
    Image.new("RGB", (80, 40), (220, 30, 30)).save(photo, "JPEG", dpi=(300, 300), exif=exif)
    output = images_to_pdf([str(photo)])

    with pikepdf.open(output) as pdf:
        assert [float(value) for value in pdf.pages[0].MediaBox] == [0, 0, 19.2, 9.6]


@pytest.mark.parametrize(
    ("size", "dpi", "points"),
    [
        # No stated resolution: a point a pixel of the photo as decoded, at
        # libjpeg's 1/4 scale, the largest within 1000 pixels: 25x20.
        ((100, 80), None, [0, 0, 25, 20]),
        # A stated one sizes the whole photo the page draws.
        ((100, 80), (72, 72), [0, 0, 100, 80]),
        ((100, 80), (300, 300), [0, 0, 24, 19.2]),
        # libjpeg rounds a scaled side up, 101 / 4 to 26: still the photo's
        # own pixels, not 104x84.
        ((101, 81), (72, 72), [0, 0, 101, 81]),
    ],
)
def test_jpeg_over_budget_keeps_its_data(tmp_path, monkeypatch, size, dpi, points) -> None:
    # A model of a 200 MP phone photo against the 128 MP page budget.
    monkeypatch.setattr(image_pages, "MAX_PAGE_PIXELS", 1_000)
    photo = tmp_path / "phone.jpg"
    stated = {"dpi": dpi} if dpi else {}
    # The comment is metadata the page leaves out.
    Image.new("RGB", size, (220, 30, 30)).save(photo, "JPEG", comment=b"phone", **stated)
    output = images_to_pdf([str(photo)])

    with pikepdf.open(output) as pdf:
        assert [float(value) for value in pdf.pages[0].MediaBox] == pytest.approx(points)
        assert _holds_jpeg_without_metadata(_page_xobject(pdf), photo)


def test_jpeg_thumbnail_over_budget_decodes_at_eighth_scale(tmp_path: Path) -> None:
    # The budget alone would decode it at 1/2; the thumbnail needs 1/8.
    photo = tmp_path / "phone.jpg"
    _quadrant_photo(photo, (400, 320))

    with ImageFile(str(photo)) as image:
        [frame] = image._frames("pages", 40_000, (40, 40), 0, 1)

    assert frame.header["scale"] == 8


@pytest.mark.parametrize("orientation", [1, 6])
def test_photo_thumbnail_is_upright_and_fits(tmp_path: Path, orientation: int) -> None:
    photo = tmp_path / "photo.jpg"
    shown = _quadrant_photo(photo, (1600, 800), orientation)
    box = (100, 400)

    with ImageFile(str(photo)) as image, image.page(0, 1e9, fit=box) as page:
        scale = min(box[0] / shown.width, box[1] / shown.height)
        assert page.size == (round(shown.width * scale), round(shown.height * scale))
        assert _close(_quadrant_colors(page), _quadrant_colors(shown))


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        # 16-bit samples, 0..65535 by their format.
        (np.array([0, 257, 32768, 65535], dtype=np.uint16), [0, 1, 128, 255]),
        # 32-bit samples that hold 8-bit values.
        (np.array([0, 1, 128, 255], dtype=np.int32), [0, 1, 128, 255]),
        (np.array([0.0, 1.0, 128.0, 255.0], dtype=np.float32), [0, 1, 128, 255]),
        # Float samples on the 0..1 scale.
        (np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float32), [0, 64, 128, 255]),
    ],
)
def test_wide_tiff_samples_scale_to_8_bits(tmp_path: Path, samples, expected) -> None:
    scan = tmp_path / "scan.tiff"
    Image.fromarray(samples.reshape(1, -1)).save(scan)

    with ImageFile(str(scan)) as image, image.page(0, 1e6) as page:
        assert page.mode == "L"
        assert list(page.tobytes()) == expected


def test_16_bit_png_scales_to_8_bits(tmp_path: Path) -> None:
    scan = tmp_path / "scan16.png"
    ramp = np.linspace(0, 65535, 64).astype(np.uint16)
    Image.fromarray(ramp.reshape(1, -1)).save(scan)

    with ImageFile(str(scan)) as image, image.page(0, 1e6) as page:
        assert list(page.tobytes()) == [round(value * 255 / 65535) for value in ramp.tolist()]


def test_transparent_16_bit_gray_sample_shows_white(tmp_path: Path) -> None:
    scan = tmp_path / "scan16.png"
    Image.fromarray(np.array([[0, 1000, 65535]], dtype=np.uint16)).save(scan, transparency=1000)

    with ImageFile(str(scan)) as image, image.page(0, 1e6) as page:
        assert list(page.tobytes()) == [0, 255, 255]


@pytest.mark.parametrize(("mode", "ink", "key"), [("RGB", (200, 10, 10), (0, 0, 0)), ("L", 200, 0)])
def test_color_key_shows_white(tmp_path: Path, mode: str, ink, key) -> None:
    scan = tmp_path / "keyed.png"
    stored = Image.new(mode, (2, 1), key)
    stored.putpixel((0, 0), ink)
    stored.save(scan, transparency=key)

    with ImageFile(str(scan)) as image, image.page(0, 1e6) as page:
        assert page.mode == mode
        assert page.getpixel((0, 0)) == ink
        assert page.getpixel((1, 0)) == Image.new(mode, (1, 1), "white").getpixel((0, 0))


@pytest.mark.parametrize("name", ["overlay.png", "overlay.tiff"])
def test_transparency_lies_on_white(tmp_path: Path, name: str) -> None:
    overlay = tmp_path / name
    Image.new("RGBA", (16, 16), (255, 0, 0, 0)).save(overlay)

    with ImageFile(str(overlay)) as image, image.page(0, 1e6) as page:
        assert page.mode == "RGB"
        assert page.getextrema() == ((255, 255), (255, 255), (255, 255))


def test_turned_tiff_page_takes_its_resolution_turned(tmp_path: Path) -> None:
    """Stored 60x30 at 200 dpi across and 400 down, shown turned: the page is
    30 px at 400 dpi across (5.4 pt) and 60 px at 200 dpi down (21.6 pt)."""
    scan = tmp_path / "turned.tiff"
    Image.new("L", (60, 30), 255).save(scan, tiffinfo={0x0112: 6}, dpi=(200, 400))

    with ImageFile(str(scan)) as image:
        [path] = image.write_pdf_pages(str(tmp_path), 1)

    with pikepdf.open(path) as pdf:
        assert [float(value) for value in pdf.pages[0].mediabox] == pytest.approx([0, 0, 5.4, 21.6])


@pytest.mark.parametrize("compression", [None, "tiff_lzw"])
def test_turned_tiff_page_is_turned_once(tmp_path: Path, compression: str | None) -> None:
    stored = Image.new("L", (60, 30), 255)
    stored.paste(0, (0, 0, 20, 30))
    scan = tmp_path / "turned.tiff"
    stored.save(scan, compression=compression, tiffinfo={0x0112: 6})

    with ImageFile(str(scan)) as image, image.page(0, 1e6) as page:
        # Orientation 6 shows the stored left edge at the top.
        assert image.first_page_size() == (30, 60)
        assert page.size == (30, 60)
        assert page.getpixel((15, 5)) == 0
        assert page.getpixel((15, 55)) == 255


@pytest.mark.parametrize(
    ("name", "content_format"),
    [("photo.png", "JPEG"), ("scan.tif", "PNG"), ("photo.webp", "PNG"), ("photo.jpg", "PNG")],
)
def test_extension_names_the_only_format_read(tmp_path, name, content_format) -> None:
    path = tmp_path / name
    Image.new("RGB", (8, 8), "white").save(path, content_format)

    with pytest.raises(UnreadableImageError), ImageFile(str(path)) as image:
        image.page_count()


def test_unknown_extension_and_fifo_are_refused(tmp_path: Path) -> None:
    unknown = tmp_path / "scan.unknown"
    Image.new("RGB", (8, 8)).save(unknown, "PNG")
    fifo = tmp_path / "pipe.png"
    os.mkfifo(fifo)

    for path in (unknown, fifo):
        with pytest.raises(UnreadableImageError):
            ImageFile(str(path))


def test_tiff_whose_next_page_is_past_its_end_is_unreadable(tmp_path: Path) -> None:
    scan = tmp_path / "broken.tiff"
    Image.new("L", (8, 8), 255).save(scan)
    data = bytearray(scan.read_bytes())
    (first_page,) = struct.unpack_from("<I", data, 4)
    (entries,) = struct.unpack_from("<H", data, first_page)
    struct.pack_into("<I", data, first_page + 2 + 12 * entries, len(data) + 4096)
    scan.write_bytes(data)

    with pytest.raises(UnreadableImagesError) as raised:
        images_to_pdf([str(scan)])

    assert raised.value.paths == [str(scan)]


def test_tiff_over_the_page_limit_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(image_pages, "DEFAULT_MAX_PDF_PAGES", 2)
    batch = tmp_path / "batch.tiff"
    Image.new("1", (8, 8)).save(batch, save_all=True, append_images=[Image.new("1", (8, 8))] * 2)

    with pytest.raises(UnreadableImageError), ImageFile(str(batch)) as image:
        image.page_count()
    with pytest.raises(UnreadableImagesError):
        images_to_pdf([str(batch)])


@pytest.mark.parametrize("name", ["poster.png", "poster.tiff"])
def test_page_over_the_pixel_budget_is_refused(tmp_path: Path, name: str) -> None:
    poster = tmp_path / name
    Image.new("L", (100, 100), 255).save(poster)

    with pytest.raises(ImageTooLargeError), ImageFile(str(poster)) as image:
        image.page(0, 9_999).close()


def test_fit_bounds_a_long_strip(tmp_path: Path) -> None:
    strip = tmp_path / "strip.png"
    Image.new("L", (1, 20_000), 0).save(strip)

    with ImageFile(str(strip)) as image, image.page(0, 1e6, fit=(50, 200)) as page:
        assert page.width <= 50
        assert page.height <= 200


def test_every_tiff_page_becomes_a_page(tmp_path: Path) -> None:
    batch, photo = tmp_path / "batch.tiff", tmp_path / "photo.png"
    Image.new("L", (40, 60), 255).save(
        batch, save_all=True, append_images=[Image.new("1", (50, 30))]
    )
    Image.new("RGB", (20, 10), "white").save(photo)
    output = images_to_pdf([str(batch), str(photo)])

    with pikepdf.open(output) as pdf:
        assert [tuple(page.mediabox[2:]) for page in pdf.pages] == [(40, 60), (50, 30), (20, 10)]


def test_unreadable_image_fails_the_merge(tmp_path: Path, monkeypatch) -> None:
    valid, garbage = tmp_path / "valid.png", tmp_path / "garbage.png"
    Image.new("RGB", (10, 10), "white").save(valid)
    garbage.write_bytes(b"not an image")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temp))

    with pytest.raises(UnreadableImagesError, match=r"garbage\.png"):
        images_to_pdf([str(valid), str(garbage)])

    assert list(temp.iterdir()) == []


def test_page_write_failure_is_no_unreadable_image(tmp_path: Path) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (10, 10), "white").save(image_path)
    disk_full = OSError(errno.ENOSPC, "No space left on device")

    with (
        patch.object(image_pages, "_write_page_pdf", side_effect=disk_full),
        pytest.raises(OSError) as raised,
    ):
        images_to_pdf([str(image_path)])

    assert raised.value.errno == errno.ENOSPC


def test_join_failure_removes_the_owned_output(tmp_path: Path) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (10, 10), "white").save(image_path)
    generated_path = ""

    def create_temp(*, prefix: str, suffix: str) -> tuple[int, str]:
        nonlocal generated_path
        fd, generated_path = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=tmp_path)
        return fd, generated_path

    with (
        patch("bigocrpdf.utils.temp_manager.mkstemp", side_effect=create_temp),
        patch.object(pikepdf.Job, "run", side_effect=OSError("disk write failed")),
        pytest.raises(RuntimeError, match="Failed to create PDF"),
    ):
        images_to_pdf([str(image_path)])

    assert generated_path
    assert not os.path.exists(generated_path)


def test_longest_file_name_converts(tmp_path: Path) -> None:
    # 255 bytes is the longest file name ext4, btrfs and tmpfs accept.
    image_path = tmp_path / f"{'é' * 125}x.png"
    assert len(image_path.name.encode()) == 255
    Image.new("RGB", (10, 10), "white").save(image_path)

    output = images_to_pdf([str(image_path)])

    try:
        with pikepdf.open(output) as pdf:
            assert len(pdf.pages) == 1
    finally:
        os.remove(output)


def test_queue_extensions_name_a_format() -> None:
    assert set(IMAGE_EXTENSIONS) <= set(IMAGE_FILE_EXTENSIONS)


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("long.png", (16_000, 1_000)),
        ("long.jpg", (16_000, 1_000)),
        ("tall.jpg", (1_080, 20_000)),
        ("icon.png", (2, 2)),
    ],
)
def test_page_takes_any_image_size(tmp_path: Path, name: str, size: tuple[int, int]) -> None:
    """A page is one point per pixel even past the 3 to 14400 units PDF
    readers are asked to support, as a long screenshot or an icon is."""
    image_path = tmp_path / name
    Image.new("RGB", size, "white").save(image_path)
    output = images_to_pdf([str(image_path)])

    with pikepdf.open(output) as pdf:
        assert list(pdf.pages[0].MediaBox) == [0, 0, *size]


def test_progressive_photo_thumbnail_fits(tmp_path: Path) -> None:
    photo = tmp_path / "progressive.jpg"
    Image.new("RGB", (1600, 1200), "gray").save(photo, progressive=True)

    with ImageFile(str(photo)) as image, image.page(0, MAX_PAGE_PIXELS, (200, 150)) as page:
        assert page.size == (200, 150)


def test_tiff_at_page_limit_converts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(image_pages, "DEFAULT_MAX_PDF_PAGES", 2)
    batch = tmp_path / "batch.tiff"
    Image.new("1", (8, 8)).save(batch, save_all=True, append_images=[Image.new("1", (8, 8))])
    output = images_to_pdf([str(batch)])

    with pikepdf.open(output) as pdf:
        assert len(pdf.pages) == 2


def test_tiff_past_limit_yields_nothing(tmp_path, monkeypatch) -> None:
    """A TIFF over the limit is refused before any of its pages is decoded."""
    monkeypatch.setattr(image_pages, "DEFAULT_MAX_PDF_PAGES", 2)
    batch = tmp_path / "batch.tiff"
    Image.new("1", (8, 8)).save(batch, save_all=True, append_images=[Image.new("1", (8, 8))] * 2)

    with ImageFile(str(batch)) as image, pytest.raises(UnreadableImageError):
        next(image.pages(1e6))


@pytest.mark.parametrize(
    ("name", "options", "stored_filter"),
    [
        ("lossless.webp", {"lossless": True}, pikepdf.Name.FlateDecode),
        ("lossy.webp", {"quality": 80}, pikepdf.Name.DCTDecode),
        ("jpeg.tiff", {"compression": "jpeg"}, pikepdf.Name.DCTDecode),
        ("lzw.tiff", {"compression": "tiff_lzw"}, pikepdf.Name.FlateDecode),
    ],
)
def test_page_lossy_as_its_data_was(tmp_path, name, options, stored_filter) -> None:
    """A page is stored lossily only when its own data was lossy, whatever
    its file name's format allows."""
    rng = np.random.default_rng(5)
    image_path = tmp_path / name
    Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(image_path, **options)
    output = images_to_pdf([str(image_path)])

    with pikepdf.open(output) as pdf:
        assert _page_xobject(pdf).Filter == stored_filter


def test_set_cancel_stops_the_conversion(tmp_path: Path) -> None:
    image_path = tmp_path / "scan.png"
    Image.new("L", (10, 10), 255).save(image_path)
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(InterruptedError):
        images_to_pdf([str(image_path)], cancel_event=cancel)
    with ImageFile(str(image_path), cancel_event=cancel) as image, pytest.raises(InterruptedError):
        image.page_count()


def test_photo_page_carries_no_photo_metadata(tmp_path: Path) -> None:
    """Guards: privacy: a PDF made of a photo publishes none of its Exif,
    such as where it was taken or the camera's serial number."""
    exif = Image.Exif()
    exif[0x010F] = "ZebraCamMaker"
    exif[0xA431] = "SERIAL-4821"
    exif.get_ifd(0x8825).update({1: "S", 2: (23.0, 33.0, 1.5), 3: "W", 4: (46.0, 37.0, 59.0)})
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 48), "teal").save(photo, exif=exif, comment=b"private note")
    output = Path(images_to_pdf([str(photo)]))

    data = output.read_bytes()
    for secret in (b"Exif", b"ZebraCamMaker", b"SERIAL-4821", b"private note"):
        assert secret not in data
    with pikepdf.open(output) as pdf:
        assert _holds_jpeg_without_metadata(_page_xobject(pdf), photo)


def _frame(header: dict) -> bytes:
    encoded = json.dumps(header).encode()
    return len(encoded).to_bytes(8, "big") + encoded


@pytest.mark.parametrize(
    "answer",
    [
        _frame({"mode": "RGB", "size": [100_000, 100_000], "palette": None}),
        _frame({"mode": "I", "size": [8, 8], "palette": None}),
        _frame({"mode": "RGB", "size": [8, "8"], "palette": None}),
        _frame({"mode": "RGB"}),
        _frame({"pages": 10**9}),
        _frame({"stored": {"mode": "RGB"}, "length": 10**9}),
        _frame({"hello": 1}),
        len(b"{not json").to_bytes(8, "big") + b"{not json",
        (1 << 40).to_bytes(8, "big"),
    ],
    ids=["huge", "mode", "size type", "no size", "pages", "stored length", "kind", "json"]
    + ["header length"],
)
def test_malformed_decoder_answer_is_unreadable(tmp_path, monkeypatch, answer: bytes) -> None:
    """Guards: security refusal: a decoder an image took over can neither
    make the app buffer what it claims nor raise past the image's refusal."""
    script = (
        f"import sys, time; sys.stdout.buffer.write({answer!r}); sys.stdout.flush(); time.sleep(30)"
    )
    monkeypatch.setattr(
        decoding_process, "confined", lambda *_args, **_kwargs: [sys.executable, "-c", script]
    )
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (8, 8)).save(photo)

    with ImageFile(str(photo)) as image:
        for read in (image.page_count, lambda: image.page(0, 1e6), lambda: list(image.pages(1e6))):
            with pytest.raises(UnreadableImageError):
                read()
    with pytest.raises(UnreadableImagesError):
        images_to_pdf([str(photo)])


def test_png_bomb_refused_out_of_process(tmp_path: Path) -> None:
    """Guards: security refusal: a file of a few kilobytes declaring 400 MP
    leaves the app's memory as it was."""
    bomb = tmp_path / "bomb.png"
    Image.new("1", (20_000, 20_000)).save(bomb)
    assert bomb.stat().st_size < 1 << 20

    with open("/proc/self/clear_refs", "w", encoding="ascii") as clear_refs:
        clear_refs.write("5")
    with pytest.raises(ImageTooLargeError), ImageFile(str(bomb)) as image:
        image.page(0, MAX_PAGE_PIXELS).close()
    status = Path("/proc/self/status").read_text(encoding="ascii").splitlines()
    peak, resident = (
        int(next(line for line in status if line.startswith(field)).split()[1])
        for field in ("VmHWM:", "VmRSS:")
    )

    assert (peak - resident) * 1024 < 64 << 20


@pytest.mark.parametrize(
    ("name", "options", "points"),
    [
        ("scan.png", {"dpi": (300, 300)}, (408.0, 528.0)),
        ("photo.jpg", {"dpi": (300, 300)}, (408.0, 528.0)),
        ("fax.tif", {"dpi": (200, 200)}, (612.0, 792.0)),
        ("unstated.png", {}, (1700.0, 2200.0)),
    ],
)
def test_page_takes_the_size_its_resolution_gives(tmp_path: Path, name, options, points) -> None:
    """A 300 dpi scan of 1700x2200 pixels is a 5.67 x 7.33 inch page, not a
    23.6 x 30.6 inch one; an image stating no resolution keeps a point a pixel."""
    image = tmp_path / name
    Image.new("RGB", (1700, 2200), "white").save(image, **options)

    with pikepdf.open(images_to_pdf([str(image)])) as pdf:
        box = [float(value) for value in pdf.pages[0].MediaBox]

    assert (box[2] - box[0], box[3] - box[1]) == points


def test_decoder_imports_from_a_virtual_environment(monkeypatch, tmp_path: Path) -> None:
    """The sandbox runs the base interpreter, which searches only its own
    site-packages: a virtual environment's reach it through the import path."""
    import site

    venv = tmp_path / "venv"
    packages = venv / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
    packages.mkdir(parents=True)
    monkeypatch.setattr(site, "PREFIXES", [str(venv)])
    monkeypatch.setattr(sys, "path", [*sys.path, str(packages)])

    assert str(packages) in decoding_process._import_path()
