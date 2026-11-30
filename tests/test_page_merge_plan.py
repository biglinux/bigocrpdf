"""A page redrawn from its processed image keeps its annotations on the content
they mark, or loses them when no affine map follows the correction.

The oracle is the rendered page: a link placed over a dark block on the scan
must still sit over that block once the pipeline turned, trimmed or rotated
the page, and a page whose content did not move must look as it did.
"""

import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pikepdf
import pytest
from reportlab.pdfgen import canvas

from bigocrpdf.services.ocr.backend import ProfessionalPDFOCR
from bigocrpdf.services.ocr.config import OCRConfig, ProcessingStats
from bigocrpdf.services.ocr.pdf_assembly import PageAction, merge_text_layer

requires_pdftoppm = pytest.mark.skipif(
    shutil.which("pdftoppm") is None, reason="poppler's pdftoppm is not installed"
)

WIDTH, HEIGHT = 200, 300
# The dark block on the scan, in pixels from its top-left corner, and the link
# over it in the page's user space (one pixel per point, y up).
BLOCK = (slice(20, 40), slice(20, 60))
LINK = [20, 260, 60, 280]


def _scan() -> np.ndarray:
    scan = np.full((HEIGHT, WIDTH), 255, np.uint8)
    scan[BLOCK] = 0
    return scan


def _original(path: Path, scan: np.ndarray, mediabox=(0, 0, WIDTH, HEIGHT), **page_keys) -> None:
    """One page drawing ``scan`` across its MediaBox, with a link at LINK
    moved by the MediaBox origin."""
    x0, y0, x1, y1 = mediabox
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(x1 - x0, y1 - y0))
        page.MediaBox = pikepdf.Array(mediabox)
        for key, value in page_keys.items():
            page.obj[f"/{key}"] = value
        image = pdf.make_stream(
            scan.tobytes(),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=scan.shape[1],
            Height=scan.shape[0],
            BitsPerComponent=8,
            ColorSpace=pikepdf.Name.DeviceGray,
        )
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Scan=image))
        page.Contents = pdf.make_stream(
            f"q {x1 - x0} 0 0 {y1 - y0} {x0} {y0} cm /Scan Do Q".encode()
        )
        rect = [LINK[0] + x0, LINK[1] + y0, LINK[2] + x0, LINK[3] + y0]
        link = pikepdf.Dictionary(
            Type=pikepdf.Name.Annot,
            Subtype=pikepdf.Name.Link,
            Rect=pikepdf.Array(rect),
            QuadPoints=pikepdf.Array(
                [rect[0], rect[3], rect[2], rect[3], rect[0], rect[1], rect[2], rect[1]]
            ),
            A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String("https://example.org")),
        )
        page.Annots = pdf.make_indirect(pikepdf.Array([pdf.make_indirect(link)]))
        pdf.save(path)


def _redraw(
    tmp_path: Path,
    original: Path,
    processed: np.ndarray,
    page_info: dict,
    **worker_result,
) -> Path:
    """Run the page through the text layer pass as the pool worker would hand
    it over, standalone, and merge it as planned."""
    drawn = tmp_path / "processed.png"
    cv2.imwrite(str(drawn), processed)
    result = {
        "page_num": 1,
        "success": True,
        "standalone": True,
        "temp_out_path": str(drawn),
        "proc_w": processed.shape[1],
        "proc_h": processed.shape[0],
        "orientation_angle": 0,
        "image_prerotated": False,
        "original_pdf_rotation": 0,
        "geometry_applied": False,
        "ocr_raw": {"boxes": [], "txts": [], "scores": []},
        **worker_result,
    }
    layer = tmp_path / "layer.pdf"
    page_canvas = canvas.Canvas(str(layer))
    _, plan = ProfessionalPDFOCR(OCRConfig(font_path=None))._process_page_result(
        page_canvas, result, {"img_path": "scan.png"}, [page_info], 1, ProcessingStats()
    )
    page_canvas.save()
    assert plan.action is PageAction.REDRAW
    merged = tmp_path / "merged.pdf"
    assert merge_text_layer(original, layer, merged, [plan]) == {}
    return merged


def _render(path: Path, out: Path) -> np.ndarray:
    subprocess.run(
        ["pdftoppm", "-r", "72", "-gray", "-singlefile", str(path), str(out)],
        check=True,
        timeout=60,
    )
    return cv2.imread(f"{out}.pgm", cv2.IMREAD_GRAYSCALE)


def _ink_under_link(merged: Path, tmp_path: Path) -> float:
    """Mean gray of the redrawn page under its link: 0 is black."""
    with pikepdf.open(merged) as pdf:
        page = pdf.pages[0]
        assert page.obj.get("/Rotate", 0) == 0
        height = float(page.mediabox[3])
        left, bottom, right, top = (float(value) for value in page.Annots[0].Rect)
        quad = [float(value) for value in page.Annots[0].QuadPoints]
    # The quadrilateral turns with the page: its points move, their order stays.
    assert (min(quad[::2]), min(quad[1::2]), max(quad[::2]), max(quad[1::2])) == pytest.approx(
        (left, bottom, right, top)
    )
    shown = _render(merged, tmp_path / "shown")
    rows = slice(round(height - top) + 2, round(height - bottom) - 2)
    columns = slice(round(left) + 2, round(right) - 2)
    return float(shown[rows, columns].mean())


@requires_pdftoppm
def test_link_follows_upside_down_page(tmp_path: Path) -> None:
    original = tmp_path / "in.pdf"
    _original(original, _scan())
    page_info = {"rotation": 0, "mediabox": [0, 0, WIDTH, HEIGHT]}

    merged = _redraw(
        tmp_path, original, cv2.rotate(_scan(), cv2.ROTATE_180), page_info, orientation_angle=180
    )

    assert _ink_under_link(merged, tmp_path) < 32


@requires_pdftoppm
@pytest.mark.parametrize("trimmed", [False, True])
def test_link_follows_page_read_other_way_up(tmp_path: Path, trimmed: bool) -> None:
    """The worker turned the page 90 degrees, then the reading turned 270
    won: the page draws the stored image upside down, 270 degrees in all."""
    original = tmp_path / "in.pdf"
    _original(original, _scan())
    page_info = {"rotation": 0, "mediabox": [0, 0, WIDTH, HEIGHT]}
    stored = cv2.rotate(_scan(), cv2.ROTATE_90_CLOCKWISE)
    trim = (
        {
            "crop_applied": True,
            "crop_offset_px": (15, 10),
            "crop_original_size_px": (HEIGHT, WIDTH),
        }
        if trimmed
        else {}
    )
    if trimmed:
        stored = stored[10:190, 15:285]

    merged = _redraw(
        tmp_path,
        original,
        stored,
        page_info,
        orientation_angle=270,
        image_upside_down=True,
        **trim,
    )

    assert _ink_under_link(merged, tmp_path) < 32


@requires_pdftoppm
def test_link_follows_trimmed_page(tmp_path: Path) -> None:
    """A border trim over 5% stretches the rest of the scan across the page."""
    original = tmp_path / "in.pdf"
    _original(original, _scan())
    page_info = {"rotation": 0, "mediabox": [0, 0, WIDTH, HEIGHT]}

    merged = _redraw(
        tmp_path,
        original,
        _scan()[15:285, 10:190],
        page_info,
        crop_applied=True,
        crop_offset_px=(10, 15),
        crop_original_size_px=(WIDTH, HEIGHT),
    )

    assert _ink_under_link(merged, tmp_path) < 32


@requires_pdftoppm
def test_link_follows_page_off_origin(tmp_path: Path) -> None:
    original = tmp_path / "in.pdf"
    mediabox = (100, 100, 100 + WIDTH, 100 + HEIGHT)
    _original(original, _scan(), mediabox)
    page_info = {"rotation": 0, "mediabox": list(mediabox), "image_rect": (100, 100, WIDTH, HEIGHT)}

    merged = _redraw(tmp_path, original, _scan(), page_info)

    assert _ink_under_link(merged, tmp_path) < 32


@requires_pdftoppm
def test_rotated_page_redrawn_looks_the_same(tmp_path: Path) -> None:
    """A page shown by /Rotate 90 and redrawn upright, its stamp included."""
    original = tmp_path / "in.pdf"
    _original(original, _scan(), Rotate=90)
    with pikepdf.open(original, allow_overwriting_input=True) as pdf:
        # A stamp drawing a bar along its left end, so a turn of its appearance shows.
        appearance = pdf.make_stream(
            b"0 g 0 0 10 20 re f",
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Form,
            BBox=pikepdf.Array([0, 0, 40, 20]),
        )
        stamp = pikepdf.Dictionary(
            Type=pikepdf.Name.Annot,
            Subtype=pikepdf.Name.Stamp,
            Rect=pikepdf.Array([100, 100, 140, 120]),
            AP=pikepdf.Dictionary(N=appearance),
        )
        pdf.pages[0].Annots.append(pdf.make_indirect(stamp))
        pdf.save(original)
    page_info = {"rotation": 90, "mediabox": [0, 0, WIDTH, HEIGHT]}

    merged = _redraw(
        tmp_path,
        original,
        cv2.rotate(_scan(), cv2.ROTATE_90_CLOCKWISE),
        page_info,
        image_prerotated=True,
        original_pdf_rotation=90,
    )

    assert _ink_under_link(merged, tmp_path) < 32
    before = _render(original, tmp_path / "before").astype(int)
    after = _render(merged, tmp_path / "after").astype(int)
    assert after.shape == before.shape
    # A turn left out of the stamp's appearance changes some 300 pixels.
    assert (np.abs(after - before) > 64).sum() < 20


def test_page_dewarped_drops_its_annotations(tmp_path: Path) -> None:
    """Dewarp, perspective and deskew move pixels no affine map follows."""
    original = tmp_path / "in.pdf"
    _original(original, _scan())
    page_info = {"rotation": 0, "mediabox": [0, 0, WIDTH, HEIGHT]}

    merged = _redraw(tmp_path, original, _scan(), page_info, geometry_applied=True)

    with pikepdf.open(merged) as pdf:
        assert "/Annots" not in pdf.pages[0].obj


def test_redrawn_page_keeps_its_user_unit(tmp_path: Path) -> None:
    """The text page is sized in the original's units, so the page keeps them."""
    original = tmp_path / "in.pdf"
    _original(original, _scan(), UserUnit=2)
    page_info = {"rotation": 0, "mediabox": [0, 0, WIDTH, HEIGHT]}

    merged = _redraw(tmp_path, original, _scan(), page_info)

    with pikepdf.open(merged) as pdf:
        page = pdf.pages[0]
        assert page.obj.UserUnit == 2
        assert [float(value) for value in page.mediabox] == [0, 0, WIDTH, HEIGHT]


def test_annotation_with_bad_coordinates_is_dropped(tmp_path: Path) -> None:
    """A malformed annotation is left out; the page and its other links stay."""
    original = tmp_path / "in.pdf"
    _original(original, _scan())
    with pikepdf.open(original, allow_overwriting_input=True) as pdf:
        broken = pikepdf.Dictionary(
            Type=pikepdf.Name.Annot,
            Subtype=pikepdf.Name.Link,
            Rect=pikepdf.Array([pikepdf.String("left"), 0, 10, 10]),
        )
        pdf.pages[0].Annots.append(pdf.make_indirect(broken))
        pdf.save(original)
    page_info = {"rotation": 0, "mediabox": [0, 0, WIDTH, HEIGHT]}

    merged = _redraw(
        tmp_path, original, cv2.rotate(_scan(), cv2.ROTATE_180), page_info, orientation_angle=180
    )

    with pikepdf.open(merged) as pdf:
        [link] = pdf.pages[0].Annots
        assert [float(value) for value in link.Rect] == pytest.approx([140, 20, 180, 40])


@pytest.mark.skipif(
    shutil.which("pdftotext") is None, reason="poppler's pdftotext is not installed"
)
@pytest.mark.parametrize("orientation", [0, 90])
@pytest.mark.parametrize("image_inset", [0, 40])
def test_overlay_text_off_origin_page(tmp_path: Path, image_inset: int, orientation: int) -> None:
    """Text laid over a page whose MediaBox starts away from (0, 0) lands on
    the word it reads, for a scan filling the page and one drawn inside it,
    also when the worker read the scan turned a quarter. The oracle is
    pdftotext's box for the word, from the page's top-left."""
    x0, y0 = 100, 200
    original = tmp_path / "original.pdf"
    _original(original, _scan(), mediabox=(x0, y0, x0 + WIDTH, y0 + HEIGHT))
    if image_inset:
        # The scan drawn at half size, inset from the page's bottom-left corner.
        with pikepdf.open(original, allow_overwriting_input=True) as pdf:
            pdf.pages[0].Contents = pdf.make_stream(
                f"q {WIDTH / 2} 0 0 {HEIGHT / 2} {x0 + image_inset} {y0 + image_inset} cm "
                "/Scan Do Q".encode()
            )
            pdf.save(original)
    scale = 0.5 if image_inset else 1.0
    image_rect = (x0 + image_inset, y0 + image_inset, WIDTH * scale, HEIGHT * scale)
    # BLOCK spans x 20..60 and y 20..40 pixels from the scan's top-left. Read
    # turned a quarter clockwise, the scan is 300x200 and a word 240..280 by
    # 20..40 of it; the page then shows it turned that way (/Rotate 90).
    box = [[20, 20], [60, 20], [60, 40], [20, 40]]
    proc_size = (WIDTH, HEIGHT)
    if orientation:
        box = [[240, 20], [280, 20], [280, 40], [240, 40]]
        proc_size = (HEIGHT, WIDTH)
    result = {
        "page_num": 1,
        "success": True,
        "standalone": False,
        "temp_out_path": None,
        "proc_w": proc_size[0],
        "proc_h": proc_size[1],
        "orientation_angle": orientation,
        "image_prerotated": False,
        "original_pdf_rotation": 0,
        "geometry_applied": False,
        "ocr_raw": {"boxes": [box], "txts": ["BLOCKWORD"], "scores": [0.99]},
    }
    page_info = {
        "rotation": 0,
        "mediabox": [x0, y0, x0 + WIDTH, y0 + HEIGHT],
        "image_rect": image_rect,
    }
    layer = tmp_path / "layer.pdf"
    page_canvas = canvas.Canvas(str(layer))
    _, plan = ProfessionalPDFOCR(OCRConfig(font_path=None))._process_page_result(
        page_canvas, result, {"img_path": "scan.png"}, [page_info], 1, ProcessingStats()
    )
    page_canvas.save()
    assert plan.action is PageAction.OVERLAY
    merged = tmp_path / "merged.pdf"
    assert merge_text_layer(original, layer, merged, [plan]) == {}

    shown = subprocess.run(
        ["pdftotext", "-bbox", str(merged), "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    word = re.search(
        r'xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">BLOCKWORD<', shown
    )
    assert word, shown
    left, top, right, bottom = (float(value) for value in word.groups())
    # The word's place on the page as shown, from its top-left corner, in
    # points. Turned, the shown page's left edge is the MediaBox's bottom and
    # its top the MediaBox's left: the image starts the inset from both.
    inset_top = image_inset if orientation else HEIGHT - HEIGHT * scale - image_inset
    (left_px, top_px), (right_px, bottom_px) = box[0], box[2]
    expected = (
        image_inset + left_px * scale,
        inset_top + top_px * scale,
        image_inset + right_px * scale,
        inset_top + bottom_px * scale,
    )
    assert (left, top, right, bottom) == pytest.approx(expected, abs=4 * scale + 2)
