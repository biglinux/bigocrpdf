"""How the text-layer PDF holds the page images drawn into it."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pikepdf
import pytest
from PIL import Image
from reportlab import rl_config

from bigocrpdf.services.ocr import page_worker
from bigocrpdf.services.ocr.config import ProcessingStats
from bigocrpdf.services.ocr.pipeline_chunked_ocr import ChunkedOCRMixin
from bigocrpdf.services.ocr.resource_manager import PipelineConfig, ResourceProfile, ResourceTier


def test_drawn_jpeg_is_embedded_unchanged(tmp_path: Path, monkeypatch) -> None:
    """The page JPEG is the image stream, DCTDecode alone, byte for byte."""
    monkeypatch.setattr(rl_config, "useA85", 1)  # reportlab's default
    jpeg = tmp_path / "page.jpg"
    Image.new("RGB", (40, 30), (200, 120, 40)).save(jpeg, "JPEG")
    mixin = ChunkedOCRMixin()
    mixin.config = SimpleNamespace()
    mixin._start_ocr_worker = MagicMock(return_value=MagicMock(threads=1))
    mixin._raise_if_cancelled = MagicMock()

    def draw_page(c, *_args) -> None:
        c.drawImage(str(jpeg), 0, 0, width=40, height=30)
        c.showPage()

    mixin._write_excluded_chunk = draw_page
    executor = MagicMock()
    executor.__enter__.return_value = executor
    ctx = {
        "total_pages": 1,
        "page_rotations": [SimpleNamespace(page_number=1, deleted=True, included_for_ocr=False)],
        "all_rotation_dicts": [{"mediabox": [0, 0, 40, 30]}],
        "native_text_pages": set(),
        "page_encodings": {},
    }
    text_layer = tmp_path / "text.pdf"

    with (
        patch(
            "bigocrpdf.services.ocr.pipeline_chunked_ocr.ProcessPoolExecutor", return_value=executor
        ),
        patch("bigocrpdf.services.ocr.pipeline_chunked_ocr.record_ocr_runtime_diagnostics"),
    ):
        mixin._run_chunked_ocr_pipeline(
            tmp_path / "input.pdf",
            text_layer,
            tmp_path / "images",
            tmp_path / "scratch",
            ctx,
            PipelineConfig(
                max_workers=1, chunk_size=1, ocr_threads=1, gc_after_page=False, downscale_probmap=0
            ),
            ResourceProfile(
                available_ram_mb=4096, total_ram_mb=8192, cpu_count=4, tier=ResourceTier.ABUNDANT
            ),
            ProcessingStats(),
            None,
        )

    with pikepdf.open(text_layer) as pdf:
        [image] = pdf.pages[0].get_images().values()
        assert pikepdf.PdfImage(image).filters == ["/DCTDecode"]
        assert image.read_raw_bytes() == jpeg.read_bytes()


@pytest.mark.parametrize(
    ("source_name", "source_quality", "export_format", "expected_quality"),
    [
        ("scan.png", None, "original", 95),
        ("scan.tif", None, "original", 95),
        ("photo.jpg", 90, "original", 90),
        ("photo.jpg", 40, "original", 75),
        ("scan.png", None, "jpeg", 60),
    ],
)
def test_worker_writes_the_drawn_page_as_jpeg(
    tmp_path: Path,
    source_name: str,
    source_quality: int | None,
    export_format: str,
    expected_quality: int,
) -> None:
    """The worker encodes the drawn page once, as the JPEG reportlab embeds."""
    source = tmp_path / source_name
    options = {"quality": source_quality} if source_quality else {}
    Image.new("RGB", (32, 24), (200, 120, 40)).save(source, **options)
    config = SimpleNamespace(
        image_export_format=export_format, image_export_quality=60, auto_detect_quality=True
    )

    quality = page_worker._page_jpeg_quality(str(source), config)
    page = Path(page_worker._save_page_jpeg(np.zeros((24, 32, 3), np.uint8), quality, tmp_path))

    assert quality == expected_quality
    with Image.open(page) as image:
        assert (page.suffix, image.format) == (".jpg", "JPEG")
