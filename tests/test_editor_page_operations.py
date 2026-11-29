import shutil
import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

import pikepdf
import pytest
from PIL import Image, ImageOps, features

from bigocrpdf.services.ocr.config import OcrDocument, OcrPage
from bigocrpdf.services.ocr.ocr_document_io import (
    load_ocr_document_json,
    ocr_document_json_path,
    write_ocr_document_json,
)
from bigocrpdf.ui.pdf_editor.page_model import PageState, PDFDocument
from bigocrpdf.ui.pdf_editor.page_operations import (
    _page_flip_matrix,
    apply_changes_to_pdf,
    publish_changes_to_pdf,
)


def _render_first_page(pdf_path: Path, output_prefix: Path) -> Image.Image:
    if shutil.which("pdftoppm") is None:
        pytest.skip("pdftoppm is required for rendered PDF regression tests")
    subprocess.run(
        [
            "pdftoppm",
            "-f",
            "1",
            "-l",
            "1",
            "-r",
            "72",
            "-cropbox",
            "-singlefile",
            "-png",
            str(pdf_path),
            str(output_prefix),
        ],
        check=True,
        capture_output=True,
    )
    with Image.open(output_prefix.with_suffix(".png")) as rendered:
        return rendered.convert("RGB")


@pytest.mark.parametrize(
    ("flip_horizontal", "flip_vertical"),
    ((True, False), (False, True)),
)
def test_saved_flip_matches_display_axis_after_rotation_and_preserves_vectors(
    tmp_path: Path,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> None:
    source_pdf = tmp_path / "quadrants.pdf"
    baseline_pdf = tmp_path / "baseline.pdf"
    flipped_pdf = tmp_path / "flipped.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(100, 60))
        page.contents_add(
            b"1 0 0 rg 0 0 50 30 re f "
            b"0 1 0 rg 50 0 50 30 re f "
            b"0 0 1 rg 0 30 50 30 re f "
            b"1 1 0 rg 50 30 50 30 re f"
        )
        pdf.save(source_pdf)

    baseline = PDFDocument(path=str(source_pdf), total_pages=1)
    baseline.pages[0].rotation = 90
    flipped = PDFDocument(path=str(source_pdf), total_pages=1)
    flipped.pages[0].rotation = 90
    flipped.pages[0].flip_horizontal = flip_horizontal
    flipped.pages[0].flip_vertical = flip_vertical

    assert apply_changes_to_pdf(baseline, str(baseline_pdf))
    assert apply_changes_to_pdf(flipped, str(flipped_pdf))

    baseline_image = _render_first_page(baseline_pdf, tmp_path / "baseline-render")
    flipped_image = _render_first_page(flipped_pdf, tmp_path / "flipped-render")
    expected = ImageOps.mirror(baseline_image) if flip_horizontal else ImageOps.flip(baseline_image)
    assert flipped_image.size == expected.size
    width, height = expected.size
    for x_fraction, y_fraction in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
        point = (int(width * x_fraction), int(height * y_fraction))
        actual_pixel = flipped_image.getpixel(point)
        expected_pixel = expected.getpixel(point)
        assert isinstance(actual_pixel, tuple)
        assert isinstance(expected_pixel, tuple)
        assert max(abs(a - b) for a, b in zip(actual_pixel, expected_pixel, strict=True)) <= 5

    with pikepdf.open(flipped_pdf) as saved:
        operators = {
            str(instruction.operator)
            for instruction in pikepdf.parse_content_stream(saved.pages[0])
        }
        assert {"cm", "re"} <= operators


@pytest.mark.parametrize(
    ("rotation", "horizontal", "vertical", "expected"),
    (
        (0, True, False, (-1.0, 0.0, 0.0, 1.0, 120.0, 0.0)),
        (90, True, False, (1.0, 0.0, 0.0, -1.0, 0.0, 100.0)),
        (180, True, False, (-1.0, 0.0, 0.0, 1.0, 120.0, 0.0)),
        (270, True, False, (1.0, 0.0, 0.0, -1.0, 0.0, 100.0)),
        (0, False, True, (1.0, 0.0, 0.0, -1.0, 0.0, 100.0)),
        (90, False, True, (-1.0, 0.0, 0.0, 1.0, 120.0, 0.0)),
        (180, False, True, (1.0, 0.0, 0.0, -1.0, 0.0, 100.0)),
        (270, False, True, (-1.0, 0.0, 0.0, 1.0, 120.0, 0.0)),
    ),
)
def test_page_flip_matrix_uses_displaced_page_box(
    rotation: int,
    horizontal: bool,
    vertical: bool,
    expected: tuple[float, ...],
) -> None:
    assert _page_flip_matrix(
        [10, 20, 110, 80],
        rotation,
        horizontal=horizontal,
        vertical=vertical,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("flip_horizontal", "flip_vertical"),
    ((True, False), (False, True)),
)
def test_saved_flip_uses_cropbox_and_preserves_page_boxes(
    tmp_path: Path,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> None:
    source_pdf = tmp_path / "cropped.pdf"
    baseline_pdf = tmp_path / "cropped-baseline.pdf"
    flipped_pdf = tmp_path / "cropped-flipped.pdf"
    media_box = [0, 0, 200, 100]
    crop_box = [20, 10, 120, 70]
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 100))
        page.CropBox = pikepdf.Array(crop_box)
        page.contents_add(
            b"1 0 0 rg 20 10 50 30 re f "
            b"0 1 0 rg 70 10 50 30 re f "
            b"0 0 1 rg 20 40 50 30 re f "
            b"1 1 0 rg 70 40 50 30 re f"
        )
        pdf.save(source_pdf)

    baseline = PDFDocument(path=str(source_pdf), total_pages=1)
    flipped = PDFDocument(path=str(source_pdf), total_pages=1)
    flipped.pages[0].flip_horizontal = flip_horizontal
    flipped.pages[0].flip_vertical = flip_vertical

    assert apply_changes_to_pdf(baseline, str(baseline_pdf))
    assert apply_changes_to_pdf(flipped, str(flipped_pdf))

    baseline_image = _render_first_page(baseline_pdf, tmp_path / "crop-baseline-render")
    flipped_image = _render_first_page(flipped_pdf, tmp_path / "crop-flipped-render")
    expected = ImageOps.mirror(baseline_image) if flip_horizontal else ImageOps.flip(baseline_image)
    assert flipped_image.size == expected.size
    assert flipped_image.tobytes() == expected.tobytes()

    with pikepdf.open(flipped_pdf) as saved:
        assert [float(value) for value in saved.pages[0].MediaBox] == media_box
        assert [float(value) for value in saved.pages[0].CropBox] == crop_box


def _add_asymmetric_stamp(
    pdf: pikepdf.Pdf,
    page,
    *,
    rect: tuple[int, int, int, int],
    appearance,
) -> None:
    annotation = pdf.make_indirect(
        pikepdf.Dictionary(
            {
                "/Type": pikepdf.Name("/Annot"),
                "/Subtype": pikepdf.Name("/Stamp"),
                "/Rect": pikepdf.Array(rect),
                "/F": 4,
                "/AP": pikepdf.Dictionary({"/N": appearance}),
            }
        )
    )
    if "/Annots" not in page:
        page.Annots = pikepdf.Array()
    page.Annots.append(annotation)


def test_saved_flip_mirrors_annotation_appearance_not_only_its_rect(tmp_path: Path) -> None:
    source_pdf = tmp_path / "stamp.pdf"
    baseline_pdf = tmp_path / "stamp-baseline.pdf"
    flipped_pdf = tmp_path / "stamp-flipped.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(100, 60))
        appearance = pdf.make_stream(b"1 0 0 rg 0 0 15 20 re f 0 0 1 rg 15 0 25 20 re f")
        appearance.Type = pikepdf.Name("/XObject")
        appearance.Subtype = pikepdf.Name("/Form")
        appearance.BBox = pikepdf.Array([0, 0, 40, 20])
        appearance.Matrix = pikepdf.Array([0, 1, -1, 0, 20, 0])
        _add_asymmetric_stamp(pdf, page, rect=(10, 10, 90, 50), appearance=appearance)
        pdf.save(source_pdf)

    baseline = PDFDocument(path=str(source_pdf), total_pages=1)
    flipped = PDFDocument(path=str(source_pdf), total_pages=1)
    flipped.pages[0].flip_horizontal = True

    assert apply_changes_to_pdf(baseline, str(baseline_pdf))
    assert apply_changes_to_pdf(flipped, str(flipped_pdf))

    baseline_image = _render_first_page(baseline_pdf, tmp_path / "stamp-baseline-render")
    flipped_image = _render_first_page(flipped_pdf, tmp_path / "stamp-flipped-render")
    expected = ImageOps.mirror(baseline_image)
    assert flipped_image.size == expected.size
    assert flipped_image.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    "malformed",
    [
        {"/Rect": 5},
        {"/QuadPoints": 5},
        {"/L": pikepdf.Array([1, pikepdf.Name.X])},
        {"/Vertices": pikepdf.String("ab")},
        {"/InkList": 5},
        {"/InkList": pikepdf.Array([5])},
    ],
)
def test_flip_saves_past_malformed_annotation(tmp_path: Path, malformed: dict) -> None:
    source_pdf = tmp_path / "malformed.pdf"
    output_pdf = tmp_path / "malformed-flipped.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(100, 60))
        annotation = pikepdf.Dictionary({"/Subtype": pikepdf.Name.Link, **malformed})
        page.Annots = pikepdf.Array([pdf.make_indirect(annotation), 5])
        pdf.save(source_pdf)

    document = PDFDocument(path=str(source_pdf), total_pages=1)
    document.pages[0].flip_horizontal = True

    assert apply_changes_to_pdf(document, str(output_pdf))
    with pikepdf.open(output_pdf) as pdf:
        [annotation, entry] = pdf.pages[0].Annots
        assert entry == 5
        assert {key: annotation[key] for key in malformed} == malformed


def test_annotation_state_appearances_are_wrapped_without_mutating_shared_stream(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "shared-appearance.pdf"
    output_pdf = tmp_path / "shared-appearance-flipped.pdf"
    original_bytes = b"1 0 0 rg 0 0 20 10 re f"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(100, 60))
        appearance = pdf.make_stream(original_bytes)
        appearance.Type = pikepdf.Name("/XObject")
        appearance.Subtype = pikepdf.Name("/Form")
        appearance.BBox = pikepdf.Array([0, 0, 20, 10])
        states = pikepdf.Dictionary({"/On": appearance, "/Off": appearance})
        shared_ap = pikepdf.Dictionary(
            {
                "/N": states,
                "/R": appearance,
                "/D": appearance,
            }
        )
        for rect in ((5, 5, 45, 25), (55, 35, 95, 55)):
            annotation = pdf.make_indirect(
                pikepdf.Dictionary(
                    {
                        "/Type": pikepdf.Name("/Annot"),
                        "/Subtype": pikepdf.Name("/Stamp"),
                        "/Rect": pikepdf.Array(rect),
                        "/AP": shared_ap,
                    }
                )
            )
            page.Annots = page.get("/Annots", pikepdf.Array())
            page.Annots.append(annotation)
        pdf.save(source_pdf)

    document = PDFDocument(path=str(source_pdf), total_pages=1)
    document.pages[0].flip_vertical = True
    assert apply_changes_to_pdf(document, str(output_pdf))

    with pikepdf.open(output_pdf) as saved:
        annotations = list(saved.pages[0].Annots)
        wrappers = []
        originals = []
        for annotation in annotations:
            for appearance in (
                annotation.AP.N.On,
                annotation.AP.N.Off,
                annotation.AP.R,
                annotation.AP.D,
            ):
                wrappers.append(appearance.objgen)
                original = appearance.Resources.XObject.Original
                originals.append(original.objgen)
                assert original.read_bytes() == original_bytes
                assert b"/Original Do" in appearance.read_bytes()
        assert len(set(wrappers)) == len(wrappers)
        assert len(set(originals)) == 1


def test_apply_changes_merges_pdf_and_image_pages(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_image = tmp_path / "source.png"
    output_pdf = tmp_path / "merged.pdf"

    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page(page_size=(200, 300))
        pdf.save(source_pdf)
    Image.new("RGBA", (80, 40), (255, 255, 255, 128)).save(source_image)

    document = PDFDocument(path=str(source_pdf), total_pages=0)
    document.pages = [
        PageState(page_number=1, position=0, source_file=str(source_pdf)),
        PageState(page_number=1, position=1, source_file=str(source_image), rotation=90),
    ]
    document.total_pages = len(document.pages)

    assert apply_changes_to_pdf(document, str(output_pdf))

    with pikepdf.open(output_pdf) as merged:
        assert len(merged.pages) == 2
        assert list(merged.pages[0].MediaBox) == [0, 0, 200, 300]
        assert list(merged.pages[1].MediaBox) == [0, 0, 80, 40]
        assert int(merged.pages[1].Rotate) == 90


def test_materialized_pdf_omits_pages_excluded_from_the_final_document(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    output_pdf = tmp_path / "edited.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.add_blank_page()
        pdf.save(source_pdf)
    document = PDFDocument(path=str(source_pdf), total_pages=2)
    document.pages[1].included_for_ocr = False

    assert apply_changes_to_pdf(document, str(output_pdf))

    with pikepdf.open(output_pdf) as edited:
        assert len(edited.pages) == 1


def test_atomic_apply_preserves_existing_destination_on_publication_failure(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    output_pdf = tmp_path / "edited.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source_pdf)
    output_pdf.write_bytes(b"existing destination")
    document = PDFDocument(path=str(source_pdf), total_pages=1)

    with (
        patch(
            "bigocrpdf.utils.durable_writes.publish_file_atomically",
            side_effect=OSError("simulated publication failure"),
        ),
        pytest.raises(OSError, match="simulated publication failure"),
    ):
        publish_changes_to_pdf(document, output_pdf)

    assert output_pdf.read_bytes() == b"existing destination"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "edited.pdf",
        "source.pdf",
    ]


def test_in_place_publish_keeps_file_mode(tmp_path: Path) -> None:
    document_pdf = tmp_path / "document.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.add_blank_page()
        pdf.save(document_pdf)
    document_pdf.chmod(0o640)
    document = PDFDocument(path=str(document_pdf), total_pages=2)
    document.pages[1].included_for_ocr = False

    publish_changes_to_pdf(document, document_pdf)

    assert stat.S_IMODE(document_pdf.stat().st_mode) == 0o640
    with pikepdf.open(document_pdf) as edited:
        assert len(edited.pages) == 1
    assert [path.name for path in tmp_path.iterdir()] == ["document.pdf"]


def test_structured_json_is_refused_after_the_pdf_it_describes_is_edited(
    tmp_path: Path,
) -> None:
    """Editing rewrites no companion file, so the reader must refuse.

    Structured OCR is bound to the PDF by SHA-256. Once the editor republishes
    the PDF, a JSON exported earlier describes a different document, and
    loading it returns nothing instead of stale text.
    """
    source_pdf = tmp_path / "source.pdf"
    output_pdf = tmp_path / "edited.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source_pdf)
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.add_blank_page()
        pdf.save(output_pdf)
    json_path = ocr_document_json_path(output_pdf)
    two_pages = OcrDocument(
        pages=[OcrPage(1, 100, 100, 300), OcrPage(2, 100, 100, 300)],
    )
    write_ocr_document_json(two_pages, output_pdf, json_path)
    assert load_ocr_document_json(json_path, output_pdf) is not None

    document = PDFDocument(path=str(source_pdf), total_pages=1)
    publish_changes_to_pdf(document, output_pdf)

    assert load_ocr_document_json(json_path, output_pdf) is None


@pytest.mark.parametrize("invalid_source", ["missing", "invalid_page", "no_source"])
def test_apply_changes_fails_instead_of_saving_partial_output(
    tmp_path: Path, invalid_source: str
) -> None:
    source_pdf = tmp_path / "source.pdf"
    output_pdf = tmp_path / "partial.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source_pdf)

    bad_page = PageState(
        page_number=1,
        position=1,
        source_file=str(tmp_path / "missing.pdf"),
    )
    if invalid_source == "invalid_page":
        bad_page.page_number = 2
        bad_page.source_file = str(source_pdf)
    elif invalid_source == "no_source":
        bad_page.source_file = ""

    document = PDFDocument(
        path="" if invalid_source == "no_source" else str(source_pdf),
        total_pages=0,
    )
    document.pages = [
        PageState(page_number=1, position=0, source_file=str(source_pdf)),
        bad_page,
    ]
    document.total_pages = len(document.pages)

    assert not apply_changes_to_pdf(document, str(output_pdf))
    assert not output_pdf.exists()


def _page_image(pdf: pikepdf.Pdf, index: int) -> Image.Image:
    (image,) = pdf.pages[index].Resources.XObject.values()
    return pikepdf.PdfImage(image).as_pil_image().convert("RGB")


def _exif_rotated_photo(path: Path) -> None:
    """A 600x300 stored photo, red band on its stored left, that EXIF
    orientation 6 shows turned clockwise: 300x600, band on top."""
    stored = Image.new("RGB", (600, 300), "white")
    stored.paste((255, 0, 0), (0, 0, 100, 300))
    exif = Image.Exif()
    exif[0x0112] = 6
    stored.save(path, "JPEG", exif=exif, quality=95)


def test_saved_image_page_is_upright_as_its_thumbnail(tmp_path: Path) -> None:
    from bigocrpdf.ui.pdf_editor.thumbnail_renderer import ThumbnailRenderer

    photo = tmp_path / "exif6.jpg"
    output_pdf = tmp_path / "out.pdf"
    _exif_rotated_photo(photo)

    thumbnail = ThumbnailRenderer._render_image_page(str(photo), 0, 100)
    document = PDFDocument(
        path=str(photo), pages=[PageState(page_number=1, position=0, source_file=str(photo))]
    )
    assert apply_changes_to_pdf(document, str(output_pdf))

    assert (thumbnail.get_width(), thumbnail.get_height()) == (100, 200)
    pixels = thumbnail.get_pixels()
    top = thumbnail.get_rowstride() * 10 + 50 * 3
    bottom = thumbnail.get_rowstride() * 190 + 50 * 3
    assert pixels[top] > 200 > pixels[top + 1]
    assert min(pixels[bottom : bottom + 3]) > 200
    with pikepdf.open(output_pdf) as saved:
        assert list(saved.pages[0].MediaBox) == [0, 0, 300, 600]
    page = _render_first_page(output_pdf, tmp_path / "render")
    red, green, _blue = page.getpixel((150, 30))
    assert red > 200 > green
    assert min(page.getpixel((150, 570))) > 200


def test_every_frame_of_a_multipage_tiff_becomes_a_page(tmp_path: Path) -> None:
    from bigocrpdf.ui.pdf_editor.thumbnail_renderer import ThumbnailRenderer

    tiff = tmp_path / "batch.tiff"
    output_pdf = tmp_path / "out.pdf"
    first = Image.new("RGB", (40, 60), "white")
    second = Image.new("RGB", (50, 30), "black")
    first.save(tiff, save_all=True, append_images=[second])

    page_count = ThumbnailRenderer().get_page_count(str(tiff))
    document = PDFDocument(
        path=str(tiff),
        pages=[
            PageState(page_number=index + 1, position=index, source_file=str(tiff))
            for index in range(page_count)
        ],
    )
    assert apply_changes_to_pdf(document, str(output_pdf))

    assert page_count == 2
    with pikepdf.open(output_pdf) as saved:
        assert [list(page.MediaBox) for page in saved.pages] == [[0, 0, 40, 60], [0, 0, 50, 30]]
        assert _page_image(saved, 1).getpixel((10, 10)) == (0, 0, 0)


@pytest.mark.skipif(not features.check("avif"), reason="Pillow is built without AVIF")
def test_avif_page_is_counted_and_saved(tmp_path: Path) -> None:
    from bigocrpdf.ui.pdf_editor.thumbnail_renderer import ThumbnailRenderer

    photo = tmp_path / "photo.avif"
    output_pdf = tmp_path / "out.pdf"
    Image.new("RGB", (64, 48), "white").save(photo)

    page_count = ThumbnailRenderer().get_page_count(str(photo))
    document = PDFDocument(
        path=str(photo), pages=[PageState(page_number=1, position=0, source_file=str(photo))]
    )

    assert page_count == 1
    assert apply_changes_to_pdf(document, str(output_pdf))
    with pikepdf.open(output_pdf) as saved:
        assert list(saved.pages[0].MediaBox) == [0, 0, 64, 48]


def test_document_without_an_included_page_is_never_written(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source_pdf)
    original = source_pdf.read_bytes()
    document = PDFDocument(path=str(source_pdf), total_pages=1)
    document.pages[0].included_for_ocr = False

    with pytest.raises(ValueError, match="no included page"):
        publish_changes_to_pdf(document, source_pdf)

    assert source_pdf.read_bytes() == original


def test_page_tree_whose_parent_chain_loops_is_saved(tmp_path: Path) -> None:
    import signal

    from bigocrpdf.services.ocr.rotation import extract_page_rotations

    source_pdf = tmp_path / "loop.pdf"
    output_pdf = tmp_path / "out.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        page = pdf.pages[0]
        node = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Pages, Count=1))
        node.Kids = pikepdf.Array([page.obj])
        node.Parent = node
        page.obj.Parent = node
        pdf.save(source_pdf)
    document = PDFDocument(path=str(source_pdf), total_pages=1)

    def interrupt(_signum: int, _frame: object) -> None:
        raise RuntimeError("the /Parent walk did not end")

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.alarm(5)
    try:
        assert apply_changes_to_pdf(document, str(output_pdf))
        assert [page.original_pdf_rotation for page in extract_page_rotations(source_pdf)] == [0]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
