"""Which way a page judged sideways is turned.

The line analysis tells that the text runs vertically, not which way it
faces; the pipeline reads both quarter turns and keeps the better reading,
with the page image drawn the same way up as the text laid over it. The
OCR worker here is a stand-in that reads the title only from an upright page.
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from reportlab.pdfgen import canvas

from bigocrpdf.services.ocr import preprocess_orientation
from bigocrpdf.services.ocr.backend import ProfessionalPDFOCR
from bigocrpdf.services.ocr.config import OCRConfig, ProcessingStats
from bigocrpdf.services.ocr.pipeline_chunked_ocr import ChunkedOCRMixin
from tests.positional_oracle import by_token, extract_words, requires_pdftotext

WIDTH, HEIGHT = 300, 400
TITLE = (slice(20, 60), slice(20, 140))


def _upright_page() -> np.ndarray:
    page = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    page[TITLE] = 0
    return page


class _TitleReader:
    """Reads the dark block as the title when it sits in the top-left
    quarter, where an upright page has it, and as noise anywhere else."""

    def __init__(self) -> None:
        self.reads = 0

    def recognize(self, image_path: str) -> dict:
        self.reads += 1
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(image < 128)
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        box = [[left, top], [right, top], [right, bottom], [left, bottom]]
        height, width = image.shape
        if xs.mean() < width / 2 and ys.mean() < height / 2:
            return {"boxes": [box], "txts": ["UPRIGHTTITLE"], "scores": [0.98]}
        return {"boxes": [box], "txts": ["x"], "scores": [0.4]}


def _worker_result(tmp_path: Path, image: np.ndarray, orientation_angle: int) -> dict:
    """A page as the pool worker hands it over: turned by its guess, standalone."""
    ocr_path = tmp_path / "page.ppm"
    out_path = tmp_path / "page.png"
    cv2.imwrite(str(ocr_path), image)
    cv2.imwrite(str(out_path), image)
    return {
        "page_num": 1,
        "success": True,
        "orientation_angle": orientation_angle,
        "standalone": True,
        "geometry_applied": False,
        "image_prerotated": False,
        "original_pdf_rotation": 0,
        "proc_w": image.shape[1],
        "proc_h": image.shape[0],
        "temp_ocr_path": str(ocr_path),
        "temp_out_path": str(out_path),
    }


@pytest.mark.parametrize(
    ("guessed", "pool_image", "expected_angle", "upside_down"),
    [
        # The scan needs 90 CW; a 270 guess leaves the page upside down.
        (270, cv2.rotate(_upright_page(), cv2.ROTATE_180), 90, True),
        (90, _upright_page(), 90, False),
    ],
)
def test_sideways_page_keeps_readable_turn(
    tmp_path: Path, guessed: int, pool_image: np.ndarray, expected_angle: int, upside_down: bool
) -> None:
    result = _worker_result(tmp_path, pool_image, guessed)
    reader = _TitleReader()

    ChunkedOCRMixin()._ocr_chunk_result(result, reader, [], scratch_dir=tmp_path)

    assert reader.reads == 2
    assert result["ocr_raw"]["txts"] == ["UPRIGHTTITLE"]
    assert result["orientation_angle"] == expected_angle
    assert result.get("image_upside_down", False) is upside_down


def test_upright_page_read_once(tmp_path: Path) -> None:
    result = _worker_result(tmp_path, cv2.rotate(_upright_page(), cv2.ROTATE_180), 0)
    reader = _TitleReader()

    ChunkedOCRMixin()._ocr_chunk_result(result, reader, [], scratch_dir=tmp_path)

    assert reader.reads == 1
    assert result["ocr_raw"]["txts"] == ["x"]
    assert "image_upside_down" not in result


@requires_pdftotext
def test_turned_image_matches_text_layer(tmp_path: Path) -> None:
    result = _worker_result(tmp_path, cv2.rotate(_upright_page(), cv2.ROTATE_180), 270)
    ChunkedOCRMixin()._ocr_chunk_result(result, _TitleReader(), [], scratch_dir=tmp_path)
    backend = ProfessionalPDFOCR(OCRConfig(font_path=None))
    pdf_path = tmp_path / "page.pdf"
    pdf = canvas.Canvas(str(pdf_path))
    # The scan was landscape: the page takes its turned size.
    page_info = {"rotation": 0, "mediabox": [0, 0, HEIGHT, WIDTH]}
    backend._process_page_result(
        pdf, result, {"img_path": "scan.png"}, [page_info], 1, ProcessingStats()
    )
    pdf.save()

    subprocess.run(
        ["pdftoppm", "-r", "72", "-gray", "-singlefile", str(pdf_path), str(tmp_path / "shown")],
        check=True,
        timeout=60,
    )
    shown = cv2.imread(str(tmp_path / "shown.pgm"), cv2.IMREAD_GRAYSCALE)
    assert shown.shape == (HEIGHT, WIDTH)
    assert shown[TITLE].mean() < 64
    assert shown[HEIGHT - 60 : HEIGHT - 20, WIDTH - 140 : WIDTH - 20].mean() > 192
    title = by_token(extract_words(pdf_path))["UPRIGHTTITLE"]
    center_x, center_y = title.center
    assert 20 <= center_x <= 140
    assert 20 <= center_y <= 60


def test_large_scan_analysed_bounded(monkeypatch) -> None:
    rng = np.random.default_rng(1)
    page = np.full((3400, 2400, 3), 255, dtype=np.uint8)
    for baseline in range(200, 3200, 70):
        left = 150
        while left < 2000:
            word = "".join(rng.choice(list("abcdefghij"), int(rng.integers(3, 10))))
            cv2.putText(page, word, (left, baseline), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
            left += 40 + 30 * len(word)
    edge_sizes = []
    canny = cv2.Canny

    def recording_canny(gray, *args, **kwargs):
        edge_sizes.append(gray.shape)
        return canny(gray, *args, **kwargs)

    monkeypatch.setattr(preprocess_orientation.cv2, "Canny", recording_canny)
    config = OCRConfig()

    assert preprocess_orientation.detect_orientation(page, config) == 0
    sideways = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
    assert preprocess_orientation.detect_orientation(sideways, config) in (90, 270)
    # A 1600 px long side; the short one is 2400 * 1600 / 3400, rounded.
    assert edge_sizes == [(1600, 1129), (1129, 1600)]
