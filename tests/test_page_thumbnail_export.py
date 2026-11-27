"""Tests for crash-safe page-thumbnail exports."""

from unittest.mock import patch

from bigocrpdf.services.pdf_operations import OperationResult
from bigocrpdf.ui.pdf_editor.page_thumbnail_export import PageThumbnailExporter


def test_pdf_page_export_delegates_to_atomic_pdf_operation() -> None:
    result = OperationResult(
        success=True,
        output_path="/output/page.pdf",
        pages_affected=1,
    )

    with patch(
        "bigocrpdf.services.pdf_operations.extract_pages",
        return_value=result,
    ) as extract_pages:
        PageThumbnailExporter._extract_page_pdf(
            "/input/source.pdf",
            3,
            "/output/page.pdf",
        )

    extract_pages.assert_called_once_with(
        "/input/source.pdf",
        "/output/page.pdf",
        [3],
    )


def test_page_image_render_stays_within_megapixel_budget(tmp_path) -> None:
    import pikepdf

    # 40 x 40 inches: 144 megapixels at 300 DPI.
    source = tmp_path / "poster.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(2880, 2880))
        pdf.save(source)

    with patch("subprocess.run") as run:
        PageThumbnailExporter._render_page_image(str(source), 1, str(tmp_path))

    argv = run.call_args.args[0]
    dpi = int(argv[argv.index("-r") + 1])
    assert (40 * dpi) ** 2 <= 45_000_000


def test_image_page_saved_as_pdf_is_that_image(tmp_path) -> None:
    import pikepdf
    from PIL import Image

    image = tmp_path / "receipt.png"
    Image.new("RGB", (30, 20), "red").save(image)
    output = tmp_path / "receipt_page1.pdf"

    assert PageThumbnailExporter._extract_page_pdf(str(image), 1, str(output)) is None

    with pikepdf.open(output) as pdf:
        assert len(pdf.pages) == 1
        assert [float(value) for value in pdf.pages[0].MediaBox] == [0, 0, 30, 20]


def test_image_page_saved_as_image_is_the_original_file(tmp_path) -> None:
    from PIL import Image

    image = tmp_path / "receipt.jpg"
    Image.new("RGB", (30, 20), "red").save(image)
    exporter = PageThumbnailExporter.__new__(PageThumbnailExporter)

    with patch("subprocess.run") as run:
        extracted = exporter._extract_or_render_page_image(str(image), 1, str(tmp_path))

    assert extracted == (str(image), ".jpg")
    run.assert_not_called()


def test_tiff_frame_saved_as_image_is_that_frame(tmp_path) -> None:
    from PIL import Image

    image = tmp_path / "fax.tif"
    first, second = Image.new("L", (10, 10), 0), Image.new("L", (12, 8), 255)
    first.save(image, save_all=True, append_images=[second])
    exporter = PageThumbnailExporter.__new__(PageThumbnailExporter)

    path, ext = exporter._extract_or_render_page_image(str(image), 2, str(tmp_path))

    assert ext == ".png"
    assert path is not None
    with Image.open(path) as frame:
        assert frame.size == (12, 8)


def test_page_image_saved_as_shown_when_its_drawing_turns_it(tmp_path) -> None:
    import io

    import pikepdf
    from PIL import Image

    photo = io.BytesIO()
    Image.new("RGB", (40, 20), "red").save(photo, "JPEG")
    source = tmp_path / "scans.pdf"
    with pikepdf.new() as pdf:
        for placement, rotate in (
            ("40 0 0 20 0 0", 0),
            ("-40 0 0 -20 40 20", 0),
            ("40 0 0 20 0 0", 90),
        ):
            image = pdf.make_stream(
                photo.getvalue(),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=40,
                Height=20,
                ColorSpace=pikepdf.Name.DeviceRGB,
                BitsPerComponent=8,
                Filter=pikepdf.Name.DCTDecode,
            )
            page = pdf.add_blank_page(page_size=(40, 20))
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
            page.Contents = pdf.make_stream(f"q {placement} cm /Im0 Do Q".encode())
            if rotate:
                page.Rotate = rotate
        pdf.save(source)
    exporter = PageThumbnailExporter.__new__(PageThumbnailExporter)
    saved = []
    for page in (1, 2, 3):
        folder = tmp_path / str(page)
        folder.mkdir()
        saved.append(exporter._extract_or_render_page_image(str(source), page, str(folder)))

    # The stored JPEG as it is, then pages rendered as they show.
    assert [extension for _path, extension in saved] == [".jpg", ".png", ".png"]
    assert all(path is not None for path, _extension in saved)
