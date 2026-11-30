"""Tests for pdf_operations module."""

import os
import stat
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pikepdf
import pytest

from bigocrpdf.services import pdf_operations
from bigocrpdf.services.pdf_operations import (
    PDFInfo,
    get_pdf_info,
    insert_pages,
    page_groups_within_size,
    rotate_pages,
)
from bigocrpdf.utils import durable_writes


def _create_test_pdf(path: str, num_pages: int = 3) -> str:
    """Create a simple test PDF with the given number of pages."""
    pdf = pikepdf.Pdf.new()
    for i in range(num_pages):
        page = pikepdf.Page(
            pikepdf.Dictionary(
                Type=pikepdf.Name.Page,
                MediaBox=[0, 0, 612, 792],
                Resources=pikepdf.Dictionary(),
                Contents=pdf.make_stream(f"BT /F1 12 Tf 100 700 Td (Page {i + 1}) Tj ET".encode()),
            )
        )
        pdf.pages.append(page)
    pdf.save(path)
    return path


class TestGetPdfInfo:
    def test_basic_info(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            path = f.name
        try:
            _create_test_pdf(path, 5)
            info = get_pdf_info(path)
            assert isinstance(info, PDFInfo)
            assert info.page_count == 5
            assert info.file_size_bytes > 0
            assert info.path == path
        finally:
            os.unlink(path)

    def test_nonexistent_file_raises(self):
        with pytest.raises((FileNotFoundError, OSError)):
            get_pdf_info("/nonexistent/file.pdf")


@pytest.mark.parametrize(
    ("xmp", "expected"),
    [
        (None, ("Info title", "Info author", "Info creator")),
        (
            {"dc:title": "XMP title", "dc:creator": ["Ann", "Bob"]},
            ("XMP title", "Ann, Bob", "Info creator"),
        ),
    ],
    ids=["info-dictionary", "xmp"],
)
def test_info_reads_document_metadata(tmp_path: Path, xmp, expected) -> None:
    path = tmp_path / "meta.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        if xmp is not None:
            with pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False) as meta:
                for key, value in xmp.items():
                    meta[key] = value
        pdf.docinfo["/Title"] = "Info title"
        pdf.docinfo["/Author"] = "Info author"
        pdf.docinfo["/Creator"] = "Info creator"
        pdf.save(path)

    info = get_pdf_info(path)

    assert (info.title, info.author, info.creator) == expected


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files whatever their mode")
def test_permission_error_says_which_file(tmp_path: Path) -> None:
    unreadable = Path(_create_test_pdf(str(tmp_path / "locked.pdf"), 2))
    unreadable.chmod(stat.S_IWUSR)
    readable = Path(_create_test_pdf(str(tmp_path / "open.pdf"), 2))
    read_only = tmp_path / "read-only"
    read_only.mkdir()
    read_only.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        refused_read = pdf_operations.extract_pages(unreadable, tmp_path / "out.pdf", [1])
        refused_write = pdf_operations.extract_pages(readable, read_only / "out.pdf", [1])
    finally:
        read_only.chmod(stat.S_IRWXU)
        unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)

    assert not refused_read.success
    assert "read locked.pdf" in refused_read.message
    assert not refused_write.success
    assert "write" in refused_write.message


def test_atomic_pdf_save_preserves_existing_destination_on_failure(tmp_path):
    destination = tmp_path / "existing.pdf"
    destination.write_bytes(b"existing")
    pdf = MagicMock()

    def fail_after_partial_write(path, **_options):
        Path(path).write_bytes(b"partial")
        raise OSError("simulated save failure")

    pdf.save.side_effect = fail_after_partial_write

    with pytest.raises(OSError, match="simulated save failure"):
        pdf_operations._save_pdf_atomically(pdf, destination)

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_pdf_save_publishes_the_pdf_and_nothing_else(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "output.pdf"
    _create_test_pdf(str(destination), 1)
    replacement = pikepdf.Pdf.new()
    replacement.add_blank_page()

    try:
        pdf_operations._save_pdf_atomically(replacement, destination)
    finally:
        replacement.close()

    assert [entry.name for entry in tmp_path.iterdir()] == ["output.pdf"]


def test_atomic_new_pdf_save_closes_document_on_failure(tmp_path):
    pdf = MagicMock()

    with (
        patch.object(pdf_operations, "_save_pdf_atomically", side_effect=OSError("failure")),
        pytest.raises(OSError, match="failure"),
    ):
        pdf_operations._save_and_close_pdf_atomically(pdf, tmp_path / "output.pdf")

    pdf.close.assert_called_once_with()


def test_atomic_pdf_save_preserves_existing_destination_mode(tmp_path: Path) -> None:
    destination = tmp_path / "existing.pdf"
    _create_test_pdf(str(destination), 1)
    destination.chmod(0o640)
    replacement = pikepdf.Pdf.new()
    replacement.add_blank_page()

    try:
        pdf_operations._save_pdf_atomically(replacement, destination)
    finally:
        replacement.close()

    assert stat.S_IMODE(destination.stat().st_mode) == 0o640


def test_rotate_duplicate_page_only_once(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    output = tmp_path / "rotated.pdf"
    _create_test_pdf(str(source), 1)

    result = rotate_pages(source, output, [1, 1], 90)

    assert result.success is True
    assert result.pages_affected == 1
    with pikepdf.open(output) as pdf:
        assert int(pdf.pages[0].get("/Rotate", 0)) == 90


@pytest.mark.parametrize("angle", [0, 90])
def test_rotate_refuses_pages_outside(tmp_path: Path, angle: int) -> None:
    source = tmp_path / "source.pdf"
    output = tmp_path / "rotated.pdf"
    _create_test_pdf(str(source), 3)

    result = rotate_pages(source, output, [2, 8], angle)

    assert result.success is False
    assert not output.exists()


def test_insert_empty_source_page_list_inserts_nothing(tmp_path: Path) -> None:
    target = tmp_path / "target.pdf"
    source = tmp_path / "source.pdf"
    output = tmp_path / "output.pdf"
    _create_test_pdf(str(target), 1)
    _create_test_pdf(str(source), 2)

    result = insert_pages(target, source, output, source_pages=[])

    assert result.success is False
    assert result.pages_affected == 0
    assert not output.exists()


def test_atomic_pdf_save_cleans_staged_file_when_mode_copy_fails(tmp_path: Path) -> None:
    destination = tmp_path / "existing.pdf"
    destination.write_bytes(b"existing")
    destination.chmod(0o640)
    pdf = MagicMock()

    with (
        patch.object(durable_writes.os, "chmod", side_effect=OSError("chmod failed")),
        pytest.raises(OSError, match="chmod failed"),
    ):
        pdf_operations._save_pdf_atomically(pdf, destination)

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def _pdf_with_image(path: Path, **fields) -> Path:
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(400, 400))
    stream = pdf.make_stream(fields.pop("data"), **fields)
    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=stream))
    pdf.pages[0].Contents = pdf.make_stream(b"q 400 0 0 400 0 0 cm /Im0 Do Q")
    pdf.save(path)
    return path


def test_compress_keeps_an_undecodable_image(tmp_path: Path) -> None:
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=b"\0" * (64 * 64 // 8),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=64,
        Height=64,
        ColorSpace=pikepdf.Name.DeviceRGB,
        BitsPerComponent=1,
    )

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf")

    assert result.success
    assert result.pages_affected == 0


def test_compress_skips_a_non_integer_width(tmp_path: Path) -> None:
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=b"\0" * (64 * 64),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=pikepdf.Name("/W"),
        Height=64,
        ColorSpace=pikepdf.Name.DeviceGray,
        BitsPerComponent=8,
    )

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf")

    assert result.success
    assert result.pages_affected == 0


def test_compress_skips_a_jpeg_larger_than_declared(tmp_path: Path) -> None:
    import io

    from PIL import Image

    jpeg = io.BytesIO()
    Image.new("L", (1200, 1000), 255).save(jpeg, "JPEG")
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=jpeg.getvalue(),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=400,
        Height=400,
        ColorSpace=pikepdf.Name.DeviceGray,
        BitsPerComponent=8,
        Filter=pikepdf.Name.DCTDecode,
    )

    with (
        patch.object(pdf_operations, "_MAX_COMPRESS_PIXELS", 1_000_000),
        patch.object(pdf_operations, "_encode_pdf_image_as_jpeg") as encode,
    ):
        result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf")

    assert result.success
    encode.assert_not_called()


def _grained_ramp(channels: int) -> np.ndarray:
    """A 200x200 ramp with grain, which Flate stores poorly and JPEG well."""
    grain = np.random.default_rng(0).integers(0, 8, (200, 200, channels))
    return (np.arange(200)[None, :, None] + grain).astype(np.uint8)


@pytest.mark.parametrize("stored_as", ["samples", "jpeg"])
def test_compress_writes_cmyk_as_cmyk(tmp_path: Path, stored_as: str) -> None:
    import io

    from PIL import Image

    samples = _grained_ramp(4)
    encoding = {}
    data = samples.tobytes()
    if stored_as == "jpeg":
        buffer = io.BytesIO()
        Image.fromarray(samples, "CMYK").save(buffer, "JPEG", quality=100)
        data, encoding = buffer.getvalue(), {"Filter": pikepdf.Name.DCTDecode}
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=data,
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=200,
        Height=200,
        ColorSpace=pikepdf.Name.DeviceCMYK,
        BitsPerComponent=8,
        **encoding,
    )

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf", image_dpi=600)

    assert result.pages_affected == 1
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        image = pdf.pages[0].Resources.XObject.Im0
        assert image.ColorSpace == pikepdf.Name.DeviceCMYK
        assert list(image.Decode) == [1, 0] * 4
        with Image.open(io.BytesIO(image.read_raw_bytes())) as jpeg:
            assert jpeg.mode == "CMYK"
            cyan = np.asarray(jpeg)[:, 140:160, 0].mean()
    assert cyan == pytest.approx(samples[:, 140:160, 0].mean(), abs=4)


@pytest.mark.parametrize("kind", ["soft-mask", "stencil-mask", "color-key-mask", "decode"])
def test_compress_keeps_masked_images(tmp_path: Path, kind: str) -> None:
    """A JPEG would drop the transparency or invert the samples these carry."""
    fields = {
        "Type": pikepdf.Name.XObject,
        "Subtype": pikepdf.Name.Image,
        "Width": 200,
        "Height": 200,
    }
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page(page_size=(400, 400))
        extra = {
            "soft-mask": lambda: {
                "SMask": pdf.make_stream(
                    b"\0" * (200 * 200),
                    ColorSpace=pikepdf.Name.DeviceGray,
                    BitsPerComponent=8,
                    **fields,
                )
            },
            "stencil-mask": lambda: {
                "Mask": pdf.make_stream(b"\0" * (200 * 200 // 8), ImageMask=True, **fields)
            },
            "color-key-mask": lambda: {"Mask": pikepdf.Array([0, 10, 0, 10, 0, 10])},
            "decode": lambda: {"Decode": pikepdf.Array([1, 0, 1, 0, 1, 0])},
        }[kind]()
        image = pdf.make_stream(
            _grained_ramp(3).tobytes(),
            ColorSpace=pikepdf.Name.DeviceRGB,
            BitsPerComponent=8,
            **extra,
            **fields,
        )
        pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
        pdf.pages[0].Contents = pdf.make_stream(b"q 400 0 0 400 0 0 cm /Im0 Do Q")
        pdf.save(tmp_path / "in.pdf")

    result = pdf_operations.compress_pdf(tmp_path / "in.pdf", tmp_path / "out.pdf", image_dpi=600)

    assert result.pages_affected == 0
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        assert f"/{next(iter(extra))}" in pdf.pages[0].Resources.XObject.Im0


def test_compress_keeps_stencil_images(tmp_path: Path) -> None:
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=bytes(range(256)) * (256 * 256 // 8 // 256),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=256,
        Height=256,
        ImageMask=True,
    )

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf", image_dpi=600)

    assert result.pages_affected == 0
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        assert pdf.pages[0].Resources.XObject.Im0.ImageMask is True


def test_compress_keeps_image_saving_under_a_tenth(tmp_path: Path) -> None:
    import io

    from PIL import Image

    noise = np.random.default_rng(0).integers(0, 256, (200, 200, 3)).astype(np.uint8)
    jpeg = io.BytesIO()
    Image.fromarray(noise).save(jpeg, "JPEG", quality=60, optimize=True)
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=jpeg.getvalue(),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=200,
        Height=200,
        ColorSpace=pikepdf.Name.DeviceRGB,
        BitsPerComponent=8,
        Filter=pikepdf.Name.DCTDecode,
    )
    reencoded = len(pdf_operations._encode_pdf_image_as_jpeg(Image.open(jpeg), 60))
    assert 0.9 <= reencoded / len(jpeg.getvalue()) < 1

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf", image_quality=60)

    assert result.pages_affected == 0
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        assert pdf.pages[0].Resources.XObject.Im0.read_raw_bytes() == jpeg.getvalue()


def test_delete_every_page_is_refused(tmp_path: Path) -> None:
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 2)

    result = pdf_operations.delete_pages(source, tmp_path / "out.pdf", [1, 2])

    assert not result.success
    assert not (tmp_path / "out.pdf").exists()


@pytest.mark.parametrize(
    ("split", "limit"),
    [
        (pdf_operations.split_by_pages, 0),
        (pdf_operations.split_by_pages, -1),
        (pdf_operations.split_by_size, 0),
        (pdf_operations.split_by_size, -1.5),
    ],
)
def test_split_refuses_a_limit_below_one_part(tmp_path: Path, split, limit) -> None:
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 2)
    output_dir = tmp_path / "parts"

    with pytest.raises(ValueError, match="must be"):
        split(source, output_dir, limit)

    assert not output_dir.exists()


def test_split_refuses_no_ranges(tmp_path: Path) -> None:
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 2)
    output_dir = tmp_path / "parts"

    with pytest.raises(ValueError, match="No page ranges"):
        pdf_operations.split_by_ranges(source, output_dir, [])

    assert not output_dir.exists()


def test_extract_refuses_no_pages(tmp_path: Path) -> None:
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 2)

    result = pdf_operations.extract_pages(source, tmp_path / "new" / "out.pdf", [])

    assert not result.success
    # A refused operation leaves no folder behind.
    assert not (tmp_path / "new").exists()


def test_extract_makes_the_output_folder(tmp_path: Path) -> None:
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 2)

    result = pdf_operations.extract_pages(source, tmp_path / "new" / "out.pdf", [2])

    assert result.success
    with pikepdf.open(tmp_path / "new" / "out.pdf") as pdf:
        assert len(pdf.pages) == 1


def test_merge_without_readable_input_is_refused(tmp_path: Path) -> None:
    result = pdf_operations.merge_pdfs(
        [tmp_path / "missing.pdf", tmp_path / "gone.pdf"], tmp_path / "merged.pdf"
    )

    assert not result.success
    assert "missing.pdf" in result.message
    assert not (tmp_path / "merged.pdf").exists()


def test_compress_keeps_flate_bombs(tmp_path: Path) -> None:
    import zlib

    bomb = zlib.compress(b"\0" * (64 << 20))
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=bomb,
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=100,
        Height=100,
        ColorSpace=pikepdf.Name.DeviceGray,
        BitsPerComponent=8,
        Filter=pikepdf.Name.FlateDecode,
    )

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf")

    assert result.success
    assert result.pages_affected == 0
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        assert pdf.pages[0].Resources.XObject.Im0.read_raw_bytes() == bomb


@pytest.mark.parametrize("encoding", [pikepdf.Name.JBIG2Decode, pikepdf.Name.CCITTFaxDecode])
def test_compress_never_decodes_bilevel_images(tmp_path: Path, encoding) -> None:
    """A JBIG2 or CCITT image decodes to 1-bit pixels no JPEG holds."""
    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=b"\0" * 64,
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=640,
        Height=640,
        ColorSpace=pikepdf.Name.DeviceGray,
        BitsPerComponent=1,
        Filter=encoding,
    )

    with patch.object(pdf_operations.PdfImageDecoder, "open") as decode:
        result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf")

    assert result.success
    decode.assert_not_called()


def test_compress_keeps_an_image_without_color_space(tmp_path: Path) -> None:
    import zlib

    source = _pdf_with_image(
        tmp_path / "in.pdf",
        data=zlib.compress(b"\x80" * (320 * 320)),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=320,
        Height=320,
        BitsPerComponent=8,
        Filter=pikepdf.Name.FlateDecode,
    )

    result = pdf_operations.compress_pdf(source, tmp_path / "out.pdf")

    assert result.success
    assert result.pages_affected == 0


@pytest.mark.parametrize(
    ("pages", "limit_in_pages", "expected"),
    (
        (0, 2.5, []),
        (5, 2.5, [[0, 1], [2, 3], [4]]),
        (3, 3.0, [[0, 1, 2]]),
        (3, 0.5, [[0], [1], [2]]),
    ),
)
def test_page_groups_within_size(pages: int, limit_in_pages: float, expected: list) -> None:
    pdf = pikepdf.Pdf.new()
    for _ in range(pages):
        pdf.add_blank_page(page_size=(200, 200))
    single = pikepdf.Pdf.new()
    single.add_blank_page(page_size=(200, 200))
    page_bytes = len(_saved(single))

    assert page_groups_within_size(pdf, int(page_bytes * limit_in_pages)) == expected


def _saved(pdf: pikepdf.Pdf) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    pdf.save(buffer)
    return buffer.getvalue()


def _pages_sharing_resources(path: Path, pages: int, image_bytes: int) -> None:
    """Pages that share one /Resources dictionary, each drawing its own image of it."""
    with pikepdf.Pdf.new() as pdf:
        images = {
            f"/Im{index}": pdf.make_stream(
                os.urandom(image_bytes),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=1,
                Height=1,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
            )
            for index in range(pages)
        }
        resources = pdf.make_indirect(pikepdf.Dictionary(XObject=pikepdf.Dictionary(images)))
        for index in range(pages):
            page = pdf.add_blank_page(page_size=(200, 200))
            page.obj.Resources = resources
            page.Contents = pdf.make_stream(f"q 200 0 0 200 0 0 cm /Im{index} Do Q".encode())
        pdf.save(path)


@pytest.mark.parametrize(
    "split",
    [
        lambda source, parts: pdf_operations.split_by_size(source, parts, 0.5),
        lambda source, parts: pdf_operations.split_by_pages(source, parts, 1),
        lambda source, parts: pdf_operations.split_by_ranges(source, parts, [(1, 2), (3, 4)]),
    ],
)
def test_split_parts_carry_only_their_pages_images(tmp_path: Path, split) -> None:
    """Pages sharing one resource dictionary leave the others' images behind."""
    source = tmp_path / "shared.pdf"
    _pages_sharing_resources(source, 4, 300 * 1024)

    result = split(source, tmp_path / "parts")

    sizes = [Path(part).stat().st_size for part in result.output_files]
    assert len(sizes) > 1
    assert max(sizes) < 0.7 * 1024 * 1024
    assert sum(sizes) < 1.2 * source.stat().st_size


def _rgb_image(pdf: pikepdf.Pdf, samples: np.ndarray, color_space) -> pikepdf.Stream:
    import zlib

    return pdf.make_stream(
        zlib.compress(samples.tobytes()),
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=samples.shape[1],
        Height=samples.shape[0],
        ColorSpace=color_space,
        BitsPerComponent=8,
        Filter=pikepdf.Name.FlateDecode,
    )


def test_compress_reaches_every_page_of_a_shared_image(tmp_path: Path) -> None:
    """A logo drawn on every page is one stream: all pages get its JPEG."""
    with pikepdf.Pdf.new() as pdf:
        image = _rgb_image(pdf, _grained_ramp(3), pikepdf.Name.DeviceRGB)
        for _ in range(3):
            page = pdf.add_blank_page(page_size=(400, 400))
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
            page.Contents = pdf.make_stream(b"q 400 0 0 400 0 0 cm /Im0 Do Q")
        pdf.save(tmp_path / "in.pdf")

    result = pdf_operations.compress_pdf(tmp_path / "in.pdf", tmp_path / "out.pdf", image_dpi=600)

    assert result.pages_affected == 1
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        filters = {page.Resources.XObject.Im0.Filter for page in pdf.pages}
    assert filters == {pikepdf.Name.DCTDecode}
    assert (tmp_path / "out.pdf").stat().st_size < (tmp_path / "in.pdf").stat().st_size


def test_compress_keeps_a_shared_image_sharp_on_every_page(tmp_path: Path) -> None:
    """A 200 px image shown 1/6 inch wide on one page and 2 inches on the
    next: 150 dpi on the second needs all 200 px, which the first page's
    1200 dpi would shrink."""
    with pikepdf.Pdf.new() as pdf:
        image = _rgb_image(pdf, _grained_ramp(3), pikepdf.Name.DeviceRGB)
        for side in (12, 144):
            page = pdf.add_blank_page(page_size=(side, side))
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
            page.Contents = pdf.make_stream(f"q {side} 0 0 {side} 0 0 cm /Im0 Do Q".encode())
        pdf.save(tmp_path / "in.pdf")

    result = pdf_operations.compress_pdf(tmp_path / "in.pdf", tmp_path / "out.pdf", image_dpi=150)

    assert result.pages_affected == 1
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        compressed = pdf.pages[1].Resources.XObject.Im0
        assert compressed.Filter == pikepdf.Name.DCTDecode
        assert (compressed.Width, compressed.Height) == (200, 200)


def test_compress_keeps_the_color_profile(tmp_path: Path) -> None:
    from PIL import ImageCms

    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    with pikepdf.Pdf.new() as pdf:
        icc = pdf.make_stream(profile, N=3)
        image = _rgb_image(pdf, _grained_ramp(3), pikepdf.Array([pikepdf.Name.ICCBased, icc]))
        page = pdf.add_blank_page(page_size=(400, 400))
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
        page.Contents = pdf.make_stream(b"q 400 0 0 400 0 0 cm /Im0 Do Q")
        pdf.save(tmp_path / "in.pdf")

    result = pdf_operations.compress_pdf(tmp_path / "in.pdf", tmp_path / "out.pdf", image_dpi=600)

    assert result.pages_affected == 1
    with pikepdf.open(tmp_path / "out.pdf") as pdf:
        color_space = pdf.pages[0].Resources.XObject.Im0.ColorSpace
        assert color_space[0] == pikepdf.Name.ICCBased
        assert color_space[1].read_bytes() == profile


def test_compress_never_publishes_a_larger_file(tmp_path: Path) -> None:
    """Saving again cannot beat a file already stored at the highest Flate level."""
    import random

    rng = random.Random(0)
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page()
        page.Contents = pdf.make_stream(
            " ".join(f"{rng.random():.4f}" for _ in range(20000)).encode()
        )
        pikepdf.settings.set_flate_compression_level(9)
        try:
            pdf.save(
                tmp_path / "in.pdf",
                compress_streams=True,
                recompress_flate=True,
                object_stream_mode=pikepdf.ObjectStreamMode.generate,
            )
        finally:
            pikepdf.settings.set_flate_compression_level(-1)

    result = pdf_operations.compress_pdf(tmp_path / "in.pdf", tmp_path / "out.pdf")

    assert result.success
    assert result.pages_affected == 0
    assert (tmp_path / "out.pdf").read_bytes() == (tmp_path / "in.pdf").read_bytes()


def test_refused_operation_leaves_no_folder(tmp_path: Path) -> None:
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 1)

    result = pdf_operations.extract_pages(source, tmp_path / "new" / "sub" / "out.pdf", [9])

    assert not result.success
    assert not (tmp_path / "new").exists()


def test_split_sweeps_staging_of_a_dead_run(tmp_path: Path) -> None:
    """Parts a killed split staged beside the output are removed by the next split."""
    import socket
    import subprocess
    import sys

    dead = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    parts = tmp_path / "parts"
    left = parts / f".bigocr_split_{dead}@{socket.gethostname()}@abc"
    left.mkdir(parents=True)
    (left / "in_part001.pdf").write_bytes(b"partial")
    os.utime(left, (0, 0))
    source = _create_test_pdf(str(tmp_path / "in.pdf"), 2)

    result = pdf_operations.split_by_pages(source, parts, 1)

    assert sorted(os.listdir(parts)) == ["in_part001.pdf", "in_part002.pdf"]
    assert result.parts == 2
