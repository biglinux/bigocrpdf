"""What the mixed-content and embedded-image pipelines record for each page."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pikepdf
import pytest

from bigocrpdf.services.ocr.backend import ProfessionalPDFOCR
from bigocrpdf.services.ocr.backend_embedded_image_pipeline import (
    BackendEmbeddedImagePipelineMixin,
)
from bigocrpdf.services.ocr.config import OCRConfig, OCRResult, OutputNote, ProcessingStats
from bigocrpdf.services.ocr.native_text_verification import _save_visible_text_page
from bigocrpdf.services.ocr.pdf_assembly import (
    DisplayFrame,
    append_text_to_page,
    create_text_layer_commands,
)
from bigocrpdf.services.ocr.pdf_image_analysis import (
    ImagePosition,
    ListedImage,
    extract_image_positions,
    parse_pdfimages_list,
)
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.services.ocr.pipeline_mixed_content import MixedContentMixin
from bigocrpdf.services.ocr.pipeline_mixed_content_pages import _mixed_render_candidates
from bigocrpdf.services.ocr.ppocr_native import ReadError
from bigocrpdf.services.ocr.rotation import extract_page_rotations
from bigocrpdf.utils.pdf_utils import open_pdf
from tests.positional_oracle import by_token, extract_words, requires_pdftotext


def _mixed_engine(config: OCRConfig, **steps) -> ProfessionalPDFOCR:
    """An OCR job whose named steps are replaced."""
    engine = ProfessionalPDFOCR(config)
    for name, step in steps.items():
        setattr(engine, name, step)
    return engine


def test_text_only_mixed_pdf_reports_copied_pages_as_processed(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    output = tmp_path / "output.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.add_blank_page()
        pdf.save(source)
    engine = _mixed_engine(OCRConfig())

    with (
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.extract_image_positions",
            return_value={},
        ),
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.parse_pdfimages_list",
            return_value=({}, set()),
        ),
    ):
        stats = engine._process_mixed_content_pdf(source, output)

    assert stats.pages_total == 2
    assert stats.pages_processed == 2
    with pikepdf.open(output) as copied:
        assert len(copied.pages) == 2


def test_mixed_content_records_reported_tier(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    output = tmp_path / "output.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source)
    worker = SimpleNamespace(
        threads=7,
        wait_ready=MagicMock(return_value=2),
        close=MagicMock(),
        gpu_fallback={},
    )
    engine = _mixed_engine(
        OCRConfig(),
        _start_ocr_worker=MagicMock(return_value=worker),
        _run_mixed_ocr_pass=MagicMock(),
    )

    with (
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.extract_image_positions",
            return_value={1: []},
        ),
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.parse_pdfimages_list",
            return_value=({}, set()),
        ),
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content._mixed_render_candidates",
            return_value=set(),
        ),
    ):
        stats = engine._process_mixed_content_pdf(source, output)

    runtime = stats.ocr_document.diagnostics["ocr_runtime"]
    assert (runtime["kernel_tier"], runtime["ocr_threads"]) == (2, 7)


def test_embedded_image_records_reported_tier(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source)
    worker = SimpleNamespace(
        threads=4,
        wait_ready=MagicMock(return_value=2),
        close=MagicMock(),
        gpu_fallback={},
    )
    engine = SimpleNamespace(
        config=OCRConfig(),
        _start_ocr_worker=MagicMock(return_value=worker),
        _ocr_native_text_page_image_overlays=MagicMock(),
    )
    stats = ProcessingStats()

    with patch(
        "bigocrpdf.services.ocr.backend_embedded_image_pipeline.extract_image_positions",
        return_value={1: [object()]},
    ):
        BackendEmbeddedImagePipelineMixin._ocr_native_text_page_images(
            engine,
            source,
            {1},
            stats,
        )

    runtime = stats.ocr_document.diagnostics["ocr_runtime"]
    assert (runtime["kernel_tier"], runtime["ocr_threads"]) == (2, 4)


def test_embedded_ocr_skips_worker_when_temp_write_fails() -> None:
    worker = SimpleNamespace(recognize=MagicMock())
    stats = ProcessingStats()

    with patch(
        "bigocrpdf.services.ocr.backend_embedded_image_pipeline.cv2.imwrite",
        return_value=False,
    ):
        result = BackendEmbeddedImagePipelineMixin._ocr_via_persistent(
            np.zeros((2, 2, 3), dtype=np.uint8), worker, stats, 3
        )

    assert result == []
    assert "could not write" in stats.failed_pages[3]
    worker.recognize.assert_not_called()


def test_unread_image_marks_its_page_failed() -> None:
    worker = SimpleNamespace(recognize=MagicMock(side_effect=ReadError("worker crashed")))
    stats = ProcessingStats()

    result = BackendEmbeddedImagePipelineMixin._ocr_via_persistent(
        np.zeros((8, 8, 3), dtype=np.uint8), worker, stats, 2
    )

    assert result == []
    assert stats.failed_pages == {2: "worker crashed"}


@pytest.mark.parametrize("rendered", [None, "unreadable.ppm"])
def test_unrendered_page_marks_it_failed(tmp_path: Path, rendered: str | None) -> None:
    if rendered is not None:
        rendered = str(tmp_path / rendered)
        Path(rendered).write_bytes(b"not an image")
    engine = SimpleNamespace(
        config=OCRConfig(),
        _raise_if_cancelled=lambda: None,
        _should_read_page=lambda *_args: True,
        _ocr_via_persistent=MagicMock(),
    )
    stats = ProcessingStats()
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        with patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.render_page_for_ocr",
            return_value=rendered,
        ):
            MixedContentMixin._ocr_rendered_page(
                engine, tmp_path / "in.pdf", pdf, 1, 0, 1, tmp_path, stats, None, None, 0, 10
            )

    assert stats.failed_pages == {1: "the page could not be rendered"}
    engine._ocr_via_persistent.assert_not_called()
    assert rendered is None or not Path(rendered).exists()


def test_cancel_during_an_image_stops_the_page() -> None:
    engine = SimpleNamespace(
        config=OCRConfig(),
        _ocr_image_in_page=MagicMock(side_effect=InterruptedError("cancelled")),
    )
    positions = [SimpleNamespace(name="/Im0", width=600, height=400)]

    with pytest.raises(InterruptedError):
        MixedContentMixin._ocr_positioned_images(
            engine, None, None, 1, None, positions, ProcessingStats(), None
        )


@requires_pdftotext
def test_image_text_lands_on_scaled_page(tmp_path: Path) -> None:
    """A page whose content ends under a scale still gets its image text in place."""
    word = OCRResult("ZEBRAQUOTA", [[0, 0], [200, 0], [200, 40], [0, 40]], 1.0)
    commands = create_text_layer_commands([word], 100, 500, 40, 1, 1)

    class Engine(BackendEmbeddedImagePipelineMixin):
        def _ocr_page_embedded_images(self, *_args) -> list[str]:
            return [command for command in commands if command not in ("q", "Q")]

    output = tmp_path / "scaled.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(612, 792))
        page.Contents = pdf.make_stream(b"0.5 0 0 0.5 0 0 cm")
        Engine()._ocr_native_text_page_image_overlays(
            pdf, {1: [object()]}, None, ProcessingStats(), None
        )
        pdf.save(output)

    placed = by_token(extract_words(output))["ZEBRAQUOTA"]
    # The image was placed at x 100 and 200 points wide, in default user space.
    assert placed.x0 == pytest.approx(100, abs=2)
    assert placed.x1 == pytest.approx(300, abs=2)


class _EmbeddedEngine(BackendEmbeddedImagePipelineMixin):
    def __init__(self, config: OCRConfig) -> None:
        self.config = config
        self.image_decoder = PdfImageDecoder()


def test_oversized_embedded_jpeg_is_skipped() -> None:
    import io

    from PIL import Image

    jpeg = io.BytesIO()
    Image.new("L", (1200, 1000), 255).save(jpeg, "JPEG")
    with pikepdf.Pdf.new() as pdf:
        image = pdf.make_stream(
            jpeg.getvalue(),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=400,
            Height=400,
            ColorSpace=pikepdf.Name.DeviceGray,
            BitsPerComponent=8,
            Filter=pikepdf.Name.DCTDecode,
        )
        engine = _EmbeddedEngine(OCRConfig(max_image_megapixels=1.0))

        with engine.image_decoder:
            assert engine._decode_xobject(image, "/Im0") is None
            engine.config.max_image_megapixels = 2.0
            pixels = engine._decode_xobject(image, "/Im0")
        assert pixels.shape == (1000, 1200, 3)


@pytest.mark.parametrize(
    "fields",
    [
        {"Width": pikepdf.Name.Foo, "ColorSpace": pikepdf.Name.DeviceGray},
        # No color space: pikepdf cannot tell what the samples mean.
        {"Width": 320},
    ],
)
def test_undecodable_embedded_image_is_skipped(fields) -> None:
    import zlib

    with pikepdf.Pdf.new() as pdf:
        image = pdf.make_stream(
            zlib.compress(b"\x80" * (320 * 320)),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Height=320,
            BitsPerComponent=8,
            Filter=pikepdf.Name.FlateDecode,
            **fields,
        )
        engine = _EmbeddedEngine(OCRConfig())
        with engine.image_decoder:
            assert engine._decode_xobject(image, "/Im0") is None


def test_flat_page_no_division() -> None:
    """Guards: regression: a malformed page of no area drawing two images is
    not measured against its area, which would divide by zero."""
    images = [ImagePosition(f"/Im{number}", 1, 0, 0, 600, 800) for number in range(2)]
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pdf.pages[0].MediaBox = pikepdf.Array([0, 0, 0, 792])

        assert _mixed_render_candidates(pdf, {1: images}, {}, set(), 128.0) == set()


def test_tiny_image_skipped_unread() -> None:
    """Guards: regression: an image stored in fewer pixels than a line of text
    needs is skipped whatever size the page draws it at."""
    engine = BackendEmbeddedImagePipelineMixin()
    engine.config = OCRConfig()
    engine._decode_xobject = MagicMock(return_value=None)
    with pikepdf.new() as pdf:
        icon = pdf.make_stream(
            bytes(40 * 20),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=40,
            Height=20,
            BitsPerComponent=8,
            ColorSpace=pikepdf.Name.DeviceGray,
        )
        frame = DisplayFrame(0, pikepdf.Matrix(), 612, 792)
        position = ImagePosition("/Im0", 1, 0, 0, 400, 200)
        stats = ProcessingStats()

        engine._ocr_page_embedded_images([position], {"/Im0": icon}, frame, None, stats, 1)

    engine._decode_xobject.assert_not_called()
    assert stats.failed_pages == {}


def test_page_with_oversized_image_is_rendered() -> None:
    position = ImagePosition(name="/Im0", page_num=1, x=0, y=0, width=595, height=842)
    scan = ListedImage(1, 0, "image", 10_000, 15_000, "gray", "jpeg", 300, 300, 5)

    candidates = _mixed_render_candidates(None, {1: [position]}, {1: [scan]}, set(), 128.0)

    assert candidates == {1}


def test_failed_images_are_named(tmp_path: Path) -> None:
    """The page keeps the read image's text; its cause names each failed one,
    counting the images large enough to read, not the icon."""
    engine = SimpleNamespace(
        config=OCRConfig(),
        _ocr_image_in_page=MagicMock(
            side_effect=[RuntimeError("truncated"), ["Hello"], RuntimeError("decoder broke")]
        ),
    )
    sizes = [(600, 400), (20, 20), (600, 400), (600, 400)]
    positions = [ImagePosition(f"/Im{i}", 4, 10 * i, 0, w, h) for i, (w, h) in enumerate(sizes)]
    stats = ProcessingStats()

    commands, read = MixedContentMixin._ocr_positioned_images(
        engine, None, None, 4, None, positions, stats, None
    )

    assert (commands, read) == (["Hello"], [positions[2]])
    assert stats.failed_pages == {4: "image 1 of 3: truncated; image 3 of 3: decoder broke"}
    assert engine._ocr_image_in_page.call_args_list[1].kwargs["image_of"] == (2, 3)


def test_small_text_label_reaches_ocr(tmp_path: Path) -> None:
    """A label image that compresses to a few kilobytes is read like any other."""
    from PIL import Image, ImageDraw
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    label = Image.new("L", (420, 60), 255)
    ImageDraw.Draw(label).text((10, 20), "ZEBRAQUOTA 4821", fill=0)
    source = tmp_path / "label.pdf"
    document = canvas.Canvas(str(source), pagesize=(612, 792))
    document.drawString(72, 740, "Typed heading")
    document.drawImage(ImageReader(label), 72, 500, width=420, height=60)
    document.save()

    class Engine(MixedContentMixin):
        config = OCRConfig()
        _ocr_image_in_page = MagicMock(return_value=["ZEBRAQUOTA 4821"])

        def __init__(self) -> None:
            self._original_images = {}

        def _raise_if_cancelled(self) -> None:
            pass

    image_positions = extract_image_positions(source)
    pdfimages_map, render_only_pages = parse_pdfimages_list(source)
    with pikepdf.open(source) as pdf:
        render_candidates = _mixed_render_candidates(
            pdf, image_positions, pdfimages_map, render_only_pages, OCRConfig().max_image_megapixels
        )
        Engine()._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            image_positions,
            render_candidates,
            set(),
            ProcessingStats(),
            None,
            None,
        )

    read_position = Engine._ocr_image_in_page.call_args.args[0]
    assert (read_position.width, read_position.height) == pytest.approx((420, 60))


@requires_pdftotext
def test_upside_down_page_keeps_its_text(tmp_path: Path) -> None:
    """A page whose scan is drawn turned 180 degrees, as the pipeline writes an
    upside-down page, is read upright and its text placed on the page."""
    import zlib

    from reportlab.pdfgen import canvas

    upright = np.full((200, 400), 255, np.uint8)
    upright[20:60, 20:200] = 0
    source = tmp_path / "turned.pdf"
    document = canvas.Canvas(str(source), pagesize=(400, 200))
    document.drawString(250, 20, "Typed")
    document.save()
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        page.Resources.XObject = pikepdf.Dictionary(
            Im0=pdf.make_stream(
                zlib.compress(np.rot90(upright, 2).tobytes()),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=400,
                Height=200,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
                Filter=pikepdf.Name.FlateDecode,
            )
        )
        page.contents_add(pdf.make_stream(b"q -400 0 0 -200 400 200 cm /Im0 Do Q"))
        pdf.save(source)

    read: list[np.ndarray] = []

    def recognize(image, *_args):
        read.append(image)
        box = [[20, 20], [200, 20], [200, 60], [20, 60]]
        return [OCRResult(text="ZEBRAQUOTA", box=box, confidence=0.9)]

    engine = _mixed_engine(OCRConfig(enhance_embedded_images=False), _ocr_via_persistent=recognize)
    image_positions = extract_image_positions(source)
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            image_positions,
            set(),
            set(),
            ProcessingStats(),
            None,
            None,
        )
        pdf.save(output)

    [image] = read
    assert image[:100].mean() < image[100:].mean()
    word = by_token(extract_words(output))["ZEBRAQUOTA"]
    # The box the recognizer reported, 20-200 by 20-60 in the upright image.
    assert (word.x0, word.x1) == pytest.approx((20, 200), abs=10)
    assert word.center[1] == pytest.approx(40, abs=6)


def _run_mixed_pipeline(
    source: Path,
    output: Path,
    image_positions: dict,
    page_modifications: list[dict],
    **settings,
) -> ProcessingStats:
    """The mixed-content pipeline with its OCR pass left out."""
    worker = SimpleNamespace(
        threads=1, wait_ready=MagicMock(return_value=0), close=MagicMock(), gpu_fallback={}
    )
    engine = _mixed_engine(
        OCRConfig(page_modifications=page_modifications, **settings),
        _start_ocr_worker=MagicMock(return_value=worker),
        _run_mixed_ocr_pass=MagicMock(),
        _extract_native_text=MagicMock(return_value=""),
    )
    with (
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.extract_image_positions",
            return_value=image_positions,
        ),
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.parse_pdfimages_list",
            return_value=({}, set()),
        ),
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content._mixed_render_candidates",
            return_value=set(),
        ),
    ):
        return engine._process_mixed_content_pdf(source, output)


def _blank_pdf(path: Path, pages: int, inherited_rotation: int = 0) -> Path:
    with pikepdf.Pdf.new() as pdf:
        for _ in range(pages):
            pdf.add_blank_page()
        if inherited_rotation:
            pdf.Root.Pages.Rotate = inherited_rotation
        pdf.save(path)
    return path


def _image_on(page_num: int) -> dict:
    return {page_num: [ImagePosition("/Im0", page_num, 0, 0, 612, 792)]}


@pytest.mark.parametrize("image_positions", [_image_on(1), {}], ids=["image", "text-only"])
def test_editor_rotation_adds_to_inherited(tmp_path: Path, image_positions: dict) -> None:
    source = _blank_pdf(tmp_path / "source.pdf", 2, inherited_rotation=90)
    output = tmp_path / "output.pdf"

    _run_mixed_pipeline(source, output, image_positions, [{"page_number": 1, "rotation": 90}])

    rotations = [page.original_pdf_rotation for page in extract_page_rotations(output)]
    assert rotations == [180, 90]


@pytest.mark.parametrize("image_positions", [_image_on(1), {}], ids=["image", "text-only"])
def test_removed_page_leaves_output_count(tmp_path: Path, image_positions: dict) -> None:
    source = _blank_pdf(tmp_path / "source.pdf", 3)
    output = tmp_path / "output.pdf"

    stats = _run_mixed_pipeline(
        source, output, image_positions, [{"page_number": 1, "deleted": True}]
    )

    with pikepdf.open(output) as result:
        assert len(result.pages) == 2
    assert (stats.pages_total, stats.pages_processed) == (3, 2)


def test_text_pages_count_as_processed(tmp_path: Path) -> None:
    source = _blank_pdf(tmp_path / "source.pdf", 3)

    stats = _run_mixed_pipeline(source, tmp_path / "output.pdf", _image_on(1), [])

    assert stats.pages_processed == 3


@pytest.mark.parametrize("image_positions", [_image_on(1), {}], ids=["image", "text-only"])
def test_mixed_output_is_finalized(tmp_path: Path, image_positions: dict) -> None:
    """PDF/A, page layout and the size limit apply to a mixed-content output too."""
    source = tmp_path / "source.pdf"
    with pikepdf.Pdf.new() as pdf:
        for _page in range(3):
            page = pdf.add_blank_page()
            # 600 KB of noise each, so a 1 MB limit puts every page in its own part.
            noise = pdf.make_stream(
                np.random.default_rng(0).bytes(600 * 1024),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=1,
                Height=1,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
            )
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=noise))
            page.Contents = pdf.make_stream(b"q 10 0 0 10 0 0 cm /Im0 Do Q")
        pdf.save(source)
    output = tmp_path / "output.pdf"

    stats = _run_mixed_pipeline(
        source,
        output,
        image_positions,
        [],
        convert_to_pdfa=True,
        page_layout="two_page",
        max_file_size_mb=1,
    )

    assert len(stats.split_output_files) == 3
    assert not output.exists()
    for part in stats.split_output_files:
        with pikepdf.open(part) as result:
            assert len(result.pages) == 1
            assert result.open_metadata()["pdfaid:part"] == "2"
            assert result.Root.PageLayout == pikepdf.Name.TwoColumnLeft
    assert list(tmp_path.glob(".bigocr_processing_*")) == []


@pytest.mark.parametrize("replace", [False, True])
def test_page_with_ocr_layer_is_read_again_only_on_request(replace: bool):
    """Reading it again over its layer would double every word."""
    old_layer = b"q BT /F1 12 Tf 3 Tr 10 10 Td (old) Tj ET Q"
    engine = SimpleNamespace(config=OCRConfig(replace_existing_ocr=replace))
    stats = ProcessingStats()
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 100))
        page.Contents = pdf.make_stream(old_layer)

        read = MixedContentMixin._should_read_page(engine, page, 1, "1 image", stats)

        assert read is replace
        # The layer goes only once new text replaces it.
        assert page.Contents.read_bytes() == old_layer
    assert stats.skipped_pages == (set() if replace else {1})


def test_mixed_output_with_unembedded_font_is_not_pdfa(tmp_path: Path) -> None:
    """A page drawing visible text in a font left out of the file cannot be
    PDF/A-2b: the output stays a regular PDF and says so."""
    from reportlab.pdfgen import canvas

    source = tmp_path / "typed.pdf"
    document = canvas.Canvas(str(source), pagesize=(612, 792))
    # ReportLab's Helvetica is one of the standard fonts it never embeds.
    document.drawString(72, 720, "Typed in Helvetica")
    document.save()
    output = tmp_path / "output.pdf"

    stats = _run_mixed_pipeline(
        source, output, {}, [], convert_to_pdfa=True, page_layout="two_page"
    )

    with pikepdf.open(output) as result:
        assert "pdfaid:part" not in result.open_metadata()
        assert "/OutputIntents" not in result.Root
        assert result.Root.PageLayout == pikepdf.Name.TwoColumnLeft
    not_pdfa = OutputNote(
        "Saved as a regular PDF, not PDF/A: it uses fonts that are not embedded", missing=False
    )
    assert not_pdfa in stats.output_notes


def test_split_copy_drops_pdfa_claim(tmp_path: Path) -> None:
    """Parts split from a PDF/A input published unchanged are files the app
    made and did not check: none keeps the input's claim."""
    source = tmp_path / "source.pdf"
    with pikepdf.Pdf.new() as pdf:
        for _page in range(2):
            page = pdf.add_blank_page()
            # 600 KB of noise each, so a 1 MB limit puts every page in its own part.
            noise = pdf.make_stream(
                np.random.default_rng(0).bytes(600 * 1024),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=1,
                Height=1,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
            )
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=noise))
            page.Contents = pdf.make_stream(b"q 10 0 0 10 0 0 cm /Im0 Do Q")
        with pdf.open_metadata() as meta:
            meta["pdfaid:part"] = "2"
            meta["pdfaid:conformance"] = "A"
        pdf.save(source)
    output = tmp_path / "output.pdf"

    stats = _run_mixed_pipeline(source, output, {}, [], convert_to_pdfa=False, max_file_size_mb=1)

    assert len(stats.split_output_files) == 2
    for part in stats.split_output_files:
        with pikepdf.open(part) as result:
            assert len(result.pages) == 1
            assert "pdfaid:part" not in result.open_metadata()


@pytest.mark.parametrize("convert_to_pdfa", [False, True])
@pytest.mark.parametrize(
    ("image_positions", "page_modifications", "page_layout", "claim"),
    [
        ({}, [], "default", ["part", "conformance", "amd"]),
        ({}, [{"page_number": 1, "rotation": 90}], "default", []),
        (_image_on(1), [], "default", []),
        ({}, [], "two_page", []),
    ],
    ids=["copied", "edited", "read", "laid out"],
)
def test_unchanged_copy_keeps_pdfa_claim(
    tmp_path: Path,
    image_positions: dict,
    page_modifications: list[dict],
    page_layout: str,
    claim: list[str],
    convert_to_pdfa: bool,
) -> None:
    """A PDF/A input whose output is not declared PDF/A again, unasked or
    refused, keeps its claim only as the file it was: one the app changed,
    and did not check, loses it. A refusal is noted either way, and calls
    the output a regular PDF only when it is one."""
    from reportlab.pdfgen import canvas

    source = tmp_path / "typed.pdf"
    document = canvas.Canvas(str(source), pagesize=(612, 792))
    # ReportLab's Helvetica is not embedded, so PDF/A is refused when asked.
    document.drawString(72, 720, "Typed in Helvetica")
    document.save()
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        with pdf.open_metadata() as meta:
            meta["pdfaid:part"] = "1"
            meta["pdfaid:conformance"] = "B"
            meta["pdfaid:amd"] = "2005"
        pdf.save(source)
    output = tmp_path / "output.pdf"

    stats = _run_mixed_pipeline(
        source,
        output,
        image_positions,
        page_modifications,
        convert_to_pdfa=convert_to_pdfa,
        page_layout=page_layout,
    )

    with pikepdf.open(output) as result:
        metadata = result.open_metadata()
        assert [
            key for key in ("part", "conformance", "amd") if f"pdfaid:{key}" in metadata
        ] == claim
    assert (output.read_bytes() == source.read_bytes()) is bool(claim)
    reason = "it uses fonts that are not embedded"
    notes = [note.text for note in stats.output_notes]
    regular = f"Saved as a regular PDF, not PDF/A: {reason}"
    assert (regular in notes) is (convert_to_pdfa and not claim)
    assert any(reason in note for note in notes) is convert_to_pdfa


@requires_pdftotext
def test_mixed_text_keeps_page_order(tmp_path: Path) -> None:
    """The text a mixed-content PDF shows holds each page's own text and the
    text read from its images, page by page."""
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    source = tmp_path / "mixed.pdf"
    document = canvas.Canvas(str(source), pagesize=(612, 792))
    document.drawString(72, 740, "NATIVEALPHA")
    picture = Image.new("L", (400, 100), 255)
    document.drawImage(ImageReader(picture), 72, 400, width=400, height=100)
    document.showPage()
    document.drawString(72, 740, "NATIVEGAMMA")
    document.save()

    def recognize(_image, *_args):
        box = [[20, 20], [300, 20], [300, 70], [20, 70]]
        return [OCRResult(text="ZEBRAQUOTA", box=box, confidence=0.9)]

    worker = SimpleNamespace(
        threads=1, wait_ready=MagicMock(return_value=0), close=MagicMock(), gpu_fallback={}
    )
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, convert_to_pdfa=False),
        _start_ocr_worker=MagicMock(return_value=worker),
        _ocr_via_persistent=recognize,
    )
    with engine.image_decoder:
        stats = engine._process_mixed_content_pdf(source, tmp_path / "output.pdf")

    text = stats.full_text
    order = [text.find(word) for word in ("NATIVEALPHA", "ZEBRAQUOTA", "NATIVEGAMMA")]
    assert -1 not in order, text
    assert max(order[:2]) < order[2], text


def test_excluded_page_leaves_mixed_output(tmp_path: Path) -> None:
    """Guards: regression: a page the editor excludes from OCR is neither
    published nor in the document's text."""
    from reportlab.pdfgen import canvas

    source = tmp_path / "typed.pdf"
    document = canvas.Canvas(str(source), pagesize=(612, 792))
    for word in ("NATIVEALPHA", "NATIVEGAMMA"):
        document.drawString(72, 740, word)
        document.showPage()
    document.save()
    engine = _mixed_engine(
        OCRConfig(
            convert_to_pdfa=False,
            page_modifications=[{"page_number": 2, "included_for_ocr": False}],
        )
    )

    stats = engine._process_mixed_content_pdf(source, tmp_path / "output.pdf")

    with pikepdf.open(tmp_path / "output.pdf") as result:
        assert len(result.pages) == 1
    assert ("NATIVEALPHA" in stats.full_text, "NATIVEGAMMA" in stats.full_text) == (True, False)


def _read_dark_block(image, *_args) -> list[OCRResult]:
    """A recognizer reading the image's dark block as one word, where it lies."""
    gray = image if image.ndim == 2 else image.mean(axis=2)
    ys, xs = np.nonzero(gray < 128)
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    box = [[left, top], [right, top], [right, bottom], [left, bottom]]
    return [OCRResult(text="ZEBRAQUOTA", box=box, confidence=0.9)]


# The page as shown, 1 pixel per point: a word-sized dark block, from its top-left.
_SHOWN = (300, 200)
_SHOWN_BLOCK = (slice(30, 50), slice(40, 160))


def _scan_page(path: Path, rotation: int, origin: tuple[int, int]) -> None:
    """A typed line and a scan drawn across the MediaBox, stored so that
    /Rotate shows the block at _SHOWN_BLOCK."""
    import zlib

    from reportlab.pdfgen import canvas

    shown = np.full(_SHOWN[::-1], 255, np.uint8)
    shown[_SHOWN_BLOCK] = 0
    stored = np.ascontiguousarray(np.rot90(shown, rotation // 90))
    height, width = stored.shape
    x0, y0 = origin
    document = canvas.Canvas(str(path), pagesize=(width, height))
    document.drawString(5, 5, "Typed")
    document.save()
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        page.MediaBox = pikepdf.Array([x0, y0, x0 + width, y0 + height])
        page.Rotate = rotation
        page.Resources.XObject = pikepdf.Dictionary(
            Im0=pdf.make_stream(
                zlib.compress(stored.tobytes()),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=width,
                Height=height,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
                Filter=pikepdf.Name.FlateDecode,
            )
        )
        page.contents_add(
            pdf.make_stream(f"q {width} 0 0 {height} {x0} {y0} cm /Im0 Do Q".encode())
        )
        pdf.save(path)


@requires_pdftotext
@pytest.mark.parametrize("rendered", [False, True])
@pytest.mark.parametrize(("rotation", "origin"), [(90, (0, 0)), (270, (0, 0)), (0, (100, 50))])
def test_text_lands_on_its_ink_as_shown(
    tmp_path: Path, rendered: bool, rotation: int, origin: tuple[int, int]
) -> None:
    """Read from a render or from its image, a page turned by /Rotate or
    placed off the origin gets its text where it shows the word."""
    source = tmp_path / "scan.pdf"
    _scan_page(source, rotation, origin)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, fallback_render_dpi=72),
        _ocr_via_persistent=_read_dark_block,
    )
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            extract_image_positions(source),
            {1} if rendered else set(),
            set(),
            ProcessingStats(),
            None,
            None,
        )
        pdf.save(output)

    word = by_token(extract_words(output))["ZEBRAQUOTA"]
    rows, columns = _SHOWN_BLOCK
    assert (word.x0, word.x1) == pytest.approx((columns.start, columns.stop), abs=4)
    assert rows.start - 4 <= word.center[1] <= rows.stop + 4


@requires_pdftotext
def test_rendered_page_text_once(tmp_path: Path) -> None:
    """A rendered page's OCR reads its typed words too: the text layer leaves
    out what the page already states there, and the record keeps it."""
    source = tmp_path / "scan.pdf"
    _scan_page(source, 0, (0, 0))
    rows, columns = _SHOWN_BLOCK
    # "Typed" is drawn at (5, 5) in 12 pt Helvetica: 5-35 pt across, its
    # glyphs 186-197 pt down the 200 pt page.
    typed = OCRResult("Typed", [[5, 186], [35, 186], [35, 197], [5, 197]], 0.9)
    block = [
        [columns.start, rows.start],
        [columns.stop, rows.start],
        [columns.stop, rows.stop],
        [columns.start, rows.stop],
    ]
    image_word = OCRResult("ZEBRAQUOTA", block, 0.9)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, fallback_render_dpi=72),
        _ocr_via_persistent=lambda *_args: [typed, image_word],
    )
    stats = ProcessingStats()
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(source, pdf, str(tmp_path), {}, {1}, set(), stats, None, None)
        pdf.save(output)

    text = _page_text(output)
    assert (text.count("Typed"), text.count("ZEBRAQUOTA")) == (1, 1)
    [page] = stats.ocr_document.pages
    assert [result.text for result in page.text_results] == ["Typed", "ZEBRAQUOTA"]


def _page_with_ocr_layer(path: Path) -> None:
    """A typed page whose scanned figure carries an earlier OCR layer."""
    _scan_page(path, 0, (0, 0))
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        word = OCRResult("ALPHABRAVO", [[40, 30], [160, 30], [160, 50], [40, 50]], 0.9)
        commands = create_text_layer_commands([word], 0, 0, _SHOWN[1], 1, 1)
        append_text_to_page(pdf, pdf.pages[0], commands)
        pdf.save(path)


def _page_text(path: Path) -> str:
    import subprocess

    return subprocess.run(
        ["pdftotext", str(path), "-"], capture_output=True, text=True, check=True, timeout=10
    ).stdout


@requires_pdftotext
@pytest.mark.parametrize("rendered", [False, True])
def test_unread_page_keeps_its_ocr_layer(tmp_path: Path, rendered: bool) -> None:
    """Replacing an OCR layer waits for the new text: an image the decoder
    refuses, or a render that fails, leaves the page's layer and says why."""
    source = tmp_path / "scan.pdf"
    _page_with_ocr_layer(source)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, replace_existing_ocr=True),
        _ocr_via_persistent=_read_dark_block,
    )
    engine.image_decoder = SimpleNamespace(open=MagicMock(return_value=None))
    stats = ProcessingStats()
    output = tmp_path / "out.pdf"
    with (
        pikepdf.open(source) as pdf,
        patch(
            "bigocrpdf.services.ocr.pipeline_mixed_content.render_page_for_ocr",
            return_value=None,
        ),
    ):
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            extract_image_positions(source),
            {1} if rendered else set(),
            set(),
            stats,
            None,
            None,
        )
        pdf.save(output)

    assert "ALPHABRAVO" in _page_text(output)
    cause = "the page could not be rendered" if rendered else "Unsupported or corrupted image file."
    assert stats.failed_pages == {1: cause}


@requires_pdftotext
def test_page_read_without_text_keeps_its_ocr_layer(tmp_path: Path) -> None:
    """An image read again that gives no text leaves the page's earlier OCR
    layer, the only text the page has."""
    source = tmp_path / "scan.pdf"
    _page_with_ocr_layer(source)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, replace_existing_ocr=True),
        _ocr_via_persistent=lambda *_args: [],
    )
    stats = ProcessingStats()
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            extract_image_positions(source),
            set(),
            set(),
            stats,
            None,
            None,
        )
        pdf.save(output)

    assert "ALPHABRAVO" in _page_text(output)


def _read_layered_page(source: Path, tmp_path: Path, reading: str, rendered: bool) -> str:
    """The text of ``source`` once its dark block, read as ``reading`` from
    its image or its render, replaces its earlier OCR layer."""

    def read_again(image, *_args) -> list[OCRResult]:
        [block] = _read_dark_block(image)
        return [OCRResult(reading, block.box, block.confidence)]

    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, replace_existing_ocr=True, fallback_render_dpi=72),
        _ocr_via_persistent=read_again,
    )
    output = tmp_path / "out.pdf"
    with open_pdf(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            extract_image_positions(source),
            {1} if rendered else set(),
            set(),
            ProcessingStats(),
            None,
            None,
        )
        pdf.save(output)
    return _page_text(output)


@requires_pdftotext
@pytest.mark.parametrize("rendered", [False, True])
def test_replaced_layer_is_no_native_text(tmp_path: Path, rendered: bool) -> None:
    """Replacing OCR, the new reading is not swapped for the earlier
    layer's, which pdftotext reads as if it were the page's own text."""
    source = tmp_path / "scan.pdf"
    _page_with_ocr_layer(source)

    text = _read_layered_page(source, tmp_path, "ALPHABRAVQ", rendered)

    assert (text.count("ALPHABRAVQ"), text.count("ALPHABRAVO")) == (1, 0)


@requires_pdftotext
@pytest.mark.parametrize("rendered", [False, True])
def test_typed_text_corrects_layered_page(tmp_path: Path, rendered: bool) -> None:
    """Replacing OCR, a reading still gives way to the typed text under it,
    though the earlier layer lies there too."""
    source = tmp_path / "scan.pdf"
    _page_with_ocr_layer(source)
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        # White on the dark block, which keeps its bounds in a render.
        typed = b"q 1 g BT /F1 16 Tf 45 155 Td (ZEBRAQUOTA) Tj ET Q"
        pdf.pages[0].contents_add(pdf.make_stream(typed))
        pdf.save(source)

    text = _read_layered_page(source, tmp_path, "ZEBRAQU0TA", rendered)

    assert ("ZEBRAQUOTA" in text, "ZEBRAQU0TA" in text, "ALPHABRAVO" in text) == (
        True,
        False,
        False,
    )


@requires_pdftotext
@pytest.mark.parametrize("name", ["scan.pdf", "scan\udcff.pdf"])
@pytest.mark.parametrize("rendered", [False, True])
def test_typed_text_corrects_image_reading(tmp_path: Path, rendered: bool, name: str) -> None:
    """A reading gives way to the typed text under it whatever bytes the
    file's name holds."""
    built = tmp_path / "built.pdf"
    _scan_page(built, 0, (0, 0))
    with pikepdf.open(built, allow_overwriting_input=True) as pdf:
        typed = b"q 1 g BT /F1 16 Tf 45 155 Td (ZEBRAQUOTA) Tj ET Q"
        pdf.pages[0].contents_add(pdf.make_stream(typed))
        pdf.save(built)
    source = built.rename(tmp_path / name)

    text = _read_layered_page(source, tmp_path, "ZEBRAQU0TA", rendered)

    assert ("ZEBRAQUOTA" in text, "ZEBRAQU0TA" in text) == (True, False)


@requires_pdftotext
def test_visible_text_page_keeps_inherited_attributes(tmp_path: Path) -> None:
    """The page compared shows what its document shows, turned and sized by
    its page tree, with its visible text alone; the page itself is untouched."""
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(300, 200))
        helvetica = pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
        )
        # 300 KB of noise pdftotext has no use for.
        scan = pdf.make_stream(
            np.random.default_rng(0).bytes(300 * 1024),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=600,
            Height=512,
            BitsPerComponent=8,
            ColorSpace=pikepdf.Name.DeviceGray,
        )
        pdf.Root.Pages.Resources = pikepdf.Dictionary(
            Font=pikepdf.Dictionary(F1=pdf.make_indirect(helvetica)),
            XObject=pikepdf.Dictionary(Im0=scan),
        )
        pdf.Root.Pages.MediaBox = pikepdf.Array([0, 0, 300, 200])
        pdf.Root.Pages.Rotate = 90
        del page.obj["/MediaBox"]
        del page.obj["/Resources"]
        page.Contents = pdf.make_stream(
            b"q 300 0 0 200 0 0 cm /Im0 Do Q "
            b"BT /F1 9 Tf 3 Tr 10 10 Td (OLDLAYER) Tj ET BT /F1 9 Tf 0 Tr 10 50 Td (TYPEDWORD) Tj ET"
        )
        own_keys = sorted(page.obj.keys())
        visible = tmp_path / "visible.pdf"

        _save_visible_text_page(page, visible)

        assert sorted(page.obj.keys()) == own_keys
    with pikepdf.open(visible) as saved:
        shown = saved.pages[0]
        assert (int(shown.Rotate), list(shown.MediaBox)) == (90, [0, 0, 300, 200])
    assert _page_text(visible).split() == ["TYPEDWORD"]
    assert visible.stat().st_size < 50 * 1024


@requires_pdftotext
def test_native_page_image_text_replaces_its_layer(tmp_path: Path) -> None:
    """In a full OCR run the merge keeps a typed page whole; the text read
    from its figure takes the place of the figure's earlier layer."""
    source = tmp_path / "typed.pdf"
    _page_with_ocr_layer(source)
    # Read a little off the earlier box: poppler folds identical text drawn in one place.
    word = OCRResult("ALPHABRAVO", [[40, 60], [160, 60], [160, 80], [40, 80]], 0.9)
    commands = create_text_layer_commands([word], 0, 0, _SHOWN[1], 1, 1)

    class Engine(BackendEmbeddedImagePipelineMixin):
        def _ocr_page_embedded_images(self, *_args) -> list[str]:
            return commands

    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf:
        Engine()._ocr_native_text_page_image_overlays(
            pdf, {1: [object()]}, None, ProcessingStats(), None
        )
        pdf.save(output)

    assert _page_text(output).count("ALPHABRAVO") == 1


def _two_figure_page(path: Path, layer: str, figure_b_reads: bool) -> None:
    """A typed 400x300 page drawing figure A over (20, 160)-(180, 260) and
    figure B over (220, 160)-(380, 260), each with a dark block that reads,
    B as a corrupt Flate stream unless ``figure_b_reads``. An earlier OCR
    layer, unless ``layer`` is "none", holds OLDTEXTA from x 30, OLDTEXTB from
    x 230 and OLDCAPTION from x 60 below the figures; the foreign one draws
    all three in one text object."""
    import zlib

    from reportlab.pdfgen import canvas

    document = canvas.Canvas(str(path), pagesize=(400, 300))
    document.drawString(5, 5, "Typed")
    document.save()
    figure = np.full((100, 160), 255, np.uint8)
    figure[30:50, 40:120] = 0
    read = zlib.compress(figure.tobytes())
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        stored = {"A": read, "B": read if figure_b_reads else b"not a zlib stream"}
        page.Resources.XObject = pikepdf.Dictionary(
            {
                f"/Im{name}": pdf.make_stream(
                    data,
                    Type=pikepdf.Name.XObject,
                    Subtype=pikepdf.Name.Image,
                    Width=160,
                    Height=100,
                    BitsPerComponent=8,
                    ColorSpace=pikepdf.Name.DeviceGray,
                    Filter=pikepdf.Name.FlateDecode,
                )
                for name, data in stored.items()
            }
        )
        page.contents_add(
            pdf.make_stream(b"q 160 0 0 100 20 160 cm /ImA Do Q q 160 0 0 100 220 160 cm /ImB Do Q")
        )
        if layer == "foreign":
            page.contents_add(
                pdf.make_stream(
                    b"q BT /F1 10 Tf 3 Tr 30 230 Td (OLDTEXTA) Tj 200 -40 Td (OLDTEXTB) Tj"
                    b" -170 -170 Td (OLDCAPTION) Tj ET Q"
                )
            )
        elif layer == "own":
            words = [
                OCRResult("OLDTEXTA", [[30, 55], [110, 55], [110, 70], [30, 70]], 0.9),
                OCRResult("OLDTEXTB", [[230, 100], [310, 100], [310, 115], [230, 115]], 0.9),
                OCRResult("OLDCAPTION", [[60, 270], [160, 270], [160, 285], [60, 285]], 0.9),
            ]
            append_text_to_page(pdf, page, create_text_layer_commands(words, 0, 0, 300, 1, 1))
        pdf.save(path)


@requires_pdftotext
@pytest.mark.parametrize("figure_b_reads", [True, False])
@pytest.mark.parametrize("pipeline", ["full", "mixed"])
@pytest.mark.parametrize("layer", ["foreign", "own", "none"])
def test_layer_replaced_when_all_read(
    tmp_path: Path, layer: str, pipeline: str, figure_b_reads: bool
) -> None:
    """In a full OCR run, or a mixed one replacing OCR, a page whose figures
    were all read loses its whole earlier layer to their text; one figure the
    decoder refuses leaves the layer whole and gives the page no new text.
    A page without a layer gets the text of the figures read. Either way the
    refused figure is reported."""
    source = tmp_path / "typed.pdf"
    _two_figure_page(source, layer, figure_b_reads)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, replace_existing_ocr=True),
        _ocr_via_persistent=_read_dark_block,
    )
    stats = ProcessingStats()
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        if pipeline == "full":
            engine._ocr_native_text_page_image_overlays(
                pdf, extract_image_positions(source), None, stats, None
            )
        else:
            engine._run_mixed_ocr_pass(
                source,
                pdf,
                str(tmp_path),
                extract_image_positions(source),
                set(),
                set(),
                stats,
                None,
                None,
            )
        pdf.save(output)

    text = _page_text(output)
    old_words = ("OLDTEXTA", "OLDTEXTB", "OLDCAPTION")
    keeps_layer = layer != "none" and not figure_b_reads
    # Each figure read gives one region, ZEBRAQUOTA, on a page that takes it.
    regions = 0 if keeps_layer else (2 if figure_b_reads else 1)
    assert [text.count(word) for word in old_words] == [int(keeps_layer)] * 3
    assert text.count("ZEBRAQUOTA") == regions
    refused = {1: "image 2 of 2: Unsupported or corrupted image file."}
    assert stats.failed_pages == ({} if figure_b_reads else refused)
    # The records exports and the text viewer read hold what the PDF holds.
    recorded = [result.text for page in stats.ocr_document.pages for result in page.text_results]
    assert (recorded, stats.total_text_regions) == (["ZEBRAQUOTA"] * regions, regions)
    boxes = [box.text for box in stats.ocr_boxes]
    assert boxes == (["ZEBRAQUOTA"] * regions if pipeline == "mixed" else [])


def _two_image_page(path: Path) -> None:
    """A 400x300 pt page drawing a 160x100 px image one point a pixel from
    (20, 40) down, and a 320x200 px one half a point a pixel from (220, 160)
    down, each with a dark block."""
    import zlib

    small = np.full((100, 160), 255, np.uint8)
    small[30:50, 40:120] = 0
    large = np.full((200, 320), 255, np.uint8)
    large[60:100, 80:240] = 0
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(400, 300))
        page.Resources = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(
                {
                    name: pdf.make_stream(
                        zlib.compress(pixels.tobytes()),
                        Type=pikepdf.Name.XObject,
                        Subtype=pikepdf.Name.Image,
                        Width=pixels.shape[1],
                        Height=pixels.shape[0],
                        BitsPerComponent=8,
                        ColorSpace=pikepdf.Name.DeviceGray,
                        Filter=pikepdf.Name.FlateDecode,
                    )
                    for name, pixels in (("/ImA", small), ("/ImB", large))
                }
            )
        )
        page.Contents = pdf.make_stream(
            b"q 160 0 0 100 20 160 cm /ImA Do Q q 160 0 0 100 220 40 cm /ImB Do Q"
        )
        pdf.save(path)


@pytest.mark.parametrize("pipeline", ["full", "mixed"])
def test_page_images_recorded_as_one_page(tmp_path: Path, pipeline: str) -> None:
    """The text read from two images of one page is recorded as one page,
    each word where the page shows it, in pixels of the page at the OCR
    resolution."""
    source = tmp_path / "figures.pdf"
    _two_image_page(source)
    config = OCRConfig(enhance_embedded_images=False)
    engine = _mixed_engine(config, _ocr_via_persistent=_read_dark_block)
    stats = ProcessingStats()
    with pikepdf.open(source) as pdf, engine.image_decoder:
        if pipeline == "full":
            engine._ocr_native_text_page_image_overlays(
                pdf, extract_image_positions(source), None, stats, None
            )
        else:
            engine._run_mixed_ocr_pass(
                source,
                pdf,
                str(tmp_path),
                extract_image_positions(source),
                set(),
                set(),
                stats,
                None,
                None,
            )

    [page] = stats.ocr_document.pages
    px = config.dpi / 72
    # Block A spans x 60-140 and y 70-90 pt from the page's top-left, block B
    # x 260-340 and y 190-210 pt.
    blocks = [(60, 70, 140, 90), (260, 190, 340, 210)]
    expected = [
        [
            [left * px, top * px],
            [right * px, top * px],
            [right * px, bottom * px],
            [left * px, bottom * px],
        ]
        for left, top, right, bottom in blocks
    ]
    assert (page.page_index, page.width_px, page.height_px) == (1, round(400 * px), round(300 * px))
    assert [result.box for result in page.text_results] == [
        [pytest.approx(point) for point in box] for box in expected
    ]
    assert stats.total_text_regions == 2


@pytest.mark.parametrize("figure_b_reads", [True, False])
def test_kept_layer_keeps_its_pixels(tmp_path: Path, figure_b_reads: bool) -> None:
    """A figure read on a page that keeps its earlier layer stays as stored,
    under the layer read from it; read with the rest, it is written back
    enhanced."""
    source = tmp_path / "typed.pdf"
    _two_figure_page(source, "foreign", figure_b_reads)
    with pikepdf.open(source) as pdf:
        stored = pdf.pages[0].Resources.XObject.ImA.read_raw_bytes()
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=True, replace_existing_ocr=True),
        _ocr_via_persistent=_read_dark_block,
    )
    engine.preprocessor = SimpleNamespace(
        process=lambda img, cancel_check: img[2:-2, 2:-2],
        geometry_applied=False,
        crop_applied=True,
    )
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            extract_image_positions(source),
            set(),
            set(),
            ProcessingStats(),
            None,
            None,
        )
        pdf.save(output)

    with pikepdf.open(output) as result:
        figure = result.pages[0].Resources.XObject.ImA
        kept = (figure.read_raw_bytes(), int(figure.Width), figure.Filter)
    if figure_b_reads:
        assert kept[1:] == (156, pikepdf.Name.DCTDecode)
    else:
        assert kept == (stored, 160, pikepdf.Name.FlateDecode)


@pytest.mark.parametrize("keeper", [1, 2])
def test_shared_figure_kept_under_kept_layer(tmp_path: Path, keeper: int) -> None:
    """A figure two pages draw stays as stored on the page that keeps its
    earlier layer, before or after the page that reads it and draws it
    enhanced."""
    source = tmp_path / "shared.pdf"
    _two_figure_page(source, "foreign", figure_b_reads=False)
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        figure = pdf.pages[0].Resources.XObject.ImA
        stored = figure.read_raw_bytes()
        reader = pdf.add_blank_page(page_size=(400, 300))
        reader.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(ImA=figure))
        reader.Contents = pdf.make_stream(b"q 160 0 0 100 20 160 cm /ImA Do Q")
        if keeper == 2:
            pdf.pages.reverse()
        pdf.save(source)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=True, replace_existing_ocr=True),
        _ocr_via_persistent=_read_dark_block,
    )
    engine.preprocessor = SimpleNamespace(
        process=lambda img, cancel_check: img[2:-2, 2:-2],
        geometry_applied=False,
        crop_applied=True,
    )
    stats = ProcessingStats()
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            extract_image_positions(source),
            set(),
            set(),
            stats,
            None,
            None,
        )
        pdf.save(output)

    with pikepdf.open(output) as result:
        drawn = [
            (page.Resources.XObject.ImA.read_raw_bytes(), int(page.Resources.XObject.ImA.Width))
            for page in result.pages
        ]
    reader_figure = drawn[2 - keeper]
    assert drawn[keeper - 1] == (stored, 160)
    assert reader_figure[1] == 156
    assert set(stats.failed_pages) == {keeper}


def test_image_text_recorded_at_the_page_size_shown() -> None:
    """A 72-unit page whose /UserUnit is 2 is 2 inches: 600 pixels at 300 dpi,
    and a word across half its image spans 300 of them."""
    from bigocrpdf.services.ocr.backend_embedded_image_pipeline import _record_image_text

    frame = DisplayFrame(0, pikepdf.Matrix(), 72, 72, user_unit=2)
    word = OCRResult("ZEBRAQUOTA", [[0, 0], [50, 0], [50, 10], [0, 10]], 0.9)
    stats = ProcessingStats()

    _record_image_text(stats, 1, [word], pikepdf.Rectangle(0, 0, 72, 72), (100, 100), frame, 300)

    [page] = stats.ocr_document.pages
    assert (page.width_px, page.height_px) == (600, 600)
    assert page.text_results[0].box[1] == pytest.approx([300, 0])


def test_image_box_measured_from_page_top() -> None:
    """A word at the top of an image drawn 500-600 pt up a 792 pt page starts 192 pt down."""
    frame = DisplayFrame(0, pikepdf.Matrix(), 612, 792)
    word = OCRResult("ZEBRAQUOTA", [[0, 0], [100, 0], [100, 20], [0, 20]], 0.9)
    stats = ProcessingStats()

    BackendEmbeddedImagePipelineMixin._record_positioned_ocr_boxes(
        [word], pikepdf.Rectangle(100, 500, 300, 600), 1.0, 1.0, frame, 1, stats
    )

    [box] = stats.ocr_boxes
    assert box.y_percent == pytest.approx(100 * 192 / 792)
    assert box.x_percent == pytest.approx(100 * 100 / 612)


def _layered_text_pdf(path: Path) -> None:
    """A typed PDF over scans: page 1 paints its body text in a page-wide
    stencil over a blank scan, page 2 as the soft mask of a black scan; page
    3 holds its text in the scan, with a 60 pt logo drawn through a soft mask
    in a corner."""
    import zlib

    from PIL import Image, ImageDraw
    from reportlab.pdfgen import canvas

    def image(pdf, pixels, **extra):
        return pdf.make_stream(
            zlib.compress(pixels.tobytes()),
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Image,
            Width=pixels.width,
            Height=pixels.height,
            BitsPerComponent=1 if pixels.mode == "1" else 8,
            Filter=pikepdf.Name.FlateDecode,
            **extra,
        )

    document = canvas.Canvas(str(path), pagesize=(612, 792))
    for _page in range(3):
        document.drawString(5, 5, "Typed")
        document.showPage()
    document.save()
    text_block = (100, 200, 300, 230)
    stencil = Image.new("1", (612, 792), 1)
    ImageDraw.Draw(stencil).rectangle(text_block, fill=0)
    alpha = Image.new("L", (612, 792), 0)
    ImageDraw.Draw(alpha).rectangle(text_block, fill=255)
    scan = Image.new("L", (612, 792), 255)
    ImageDraw.Draw(scan).rectangle(text_block, fill=0)
    gray = pikepdf.Name.DeviceGray
    full_page = b"q 612 0 0 792 0 0 cm /Bg Do Q "
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        drawings = (
            (
                full_page + b"q 0 g 612 0 0 792 0 0 cm /Fg Do Q",
                {
                    "/Bg": image(pdf, Image.new("L", (612, 792), 255), ColorSpace=gray),
                    "/Fg": image(pdf, stencil, ImageMask=True),
                },
            ),
            (
                full_page,
                {
                    "/Bg": image(
                        pdf,
                        Image.new("L", (612, 792), 0),
                        ColorSpace=gray,
                        SMask=image(pdf, alpha, ColorSpace=gray),
                    )
                },
            ),
            (
                full_page + b"q 60 0 0 60 500 40 cm /Logo Do Q",
                {
                    "/Bg": image(pdf, scan, ColorSpace=gray),
                    "/Logo": image(
                        pdf,
                        Image.new("L", (60, 60), 200),
                        ColorSpace=gray,
                        SMask=image(pdf, Image.new("L", (60, 60), 255), ColorSpace=gray),
                    ),
                },
            ),
        )
        for page, (content, drawn) in zip(pdf.pages, drawings, strict=True):
            # The typed pages share one resource dictionary.
            page.Resources = pikepdf.Dictionary(
                {**dict(page.Resources.items()), "/XObject": pikepdf.Dictionary(drawn)}
            )
            page.contents_add(pdf.make_stream(content))
        pdf.save(path)


def _read_ink_block(image, *_args) -> list[OCRResult]:
    """A recognizer reading dark ink on a light image as one word, where it lies."""
    gray = image if image.ndim == 2 else image.mean(axis=2)
    dark = gray < 128
    if not 0 < dark.mean() < 0.5:
        return []
    ys, xs = np.nonzero(dark)
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    box = [[left, top], [right, top], [right, bottom], [left, bottom]]
    return [OCRResult(text="ZEBRAQUOTA", box=box, confidence=0.9)]


@requires_pdftotext
def test_page_wide_layer_text_read(tmp_path: Path) -> None:
    """Body text a page-wide stencil or soft mask paints is read from the
    page as drawn, not from the blank or black scan under it; a logo's soft
    mask leaves its page's scan to be read as it is stored."""
    source = tmp_path / "layered.pdf"
    _layered_text_pdf(source)
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, replace_existing_ocr=True),
        _ocr_via_persistent=_read_ink_block,
    )
    image_positions = extract_image_positions(source)
    pdfimages_map, render_only_pages = parse_pdfimages_list(source)
    output = tmp_path / "out.pdf"
    with pikepdf.open(source) as pdf, engine.image_decoder:
        render_candidates = _mixed_render_candidates(
            pdf, image_positions, pdfimages_map, render_only_pages, 128.0
        )
        engine._run_mixed_ocr_pass(
            source,
            pdf,
            str(tmp_path),
            image_positions,
            render_candidates,
            set(),
            ProcessingStats(),
            None,
            None,
        )
        pdf.save(output)

    pages = _page_text(output).split("\f")
    assert render_candidates == {1, 2}
    assert ["ZEBRAQUOTA" in text for text in pages[:3]] == [True, True, True]


def test_spot_color_image_pages_are_rendered(tmp_path: Path) -> None:
    """The image decoder reads no Separation or DeviceN image: Poppler
    renders their pages, as it does pages with masks."""
    import zlib

    source = tmp_path / "spot.pdf"
    with pikepdf.new() as pdf:
        black = pdf.make_stream(
            b"{0 exch 0 exch 0 exch}", FunctionType=4, Domain=[0, 1], Range=[0, 1, 0, 1, 0, 1]
        )
        separation = pikepdf.Array([pikepdf.Name.Separation, pikepdf.Name("/Spot")])
        separation.extend([pikepdf.Name.DeviceRGB, black])
        both = pdf.make_stream(
            b"{pop pop 0 0 0}", FunctionType=4, Domain=[0, 1, 0, 1], Range=[0, 1, 0, 1, 0, 1]
        )
        inks = pikepdf.Array([pikepdf.Name("/A"), pikepdf.Name("/B")])
        device_n = pikepdf.Array([pikepdf.Name.DeviceN, inks, pikepdf.Name.DeviceRGB, both])
        for space, inks_per_pixel in ((separation, 1), (device_n, 2), (pikepdf.Name.DeviceGray, 1)):
            image = pdf.make_stream(
                zlib.compress(bytes(200 * 100 * inks_per_pixel)),
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=200,
                Height=100,
                BitsPerComponent=8,
                ColorSpace=space,
                Filter=pikepdf.Name.FlateDecode,
            )
            page = pdf.add_blank_page(page_size=(612, 792))
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
            page.Contents = pdf.make_stream(b"q 400 0 0 200 72 400 cm /Im0 Do Q")
        pdf.save(source)

    image_positions = extract_image_positions(source)
    pdfimages_map, render_only_pages = parse_pdfimages_list(source)
    with pikepdf.open(source) as pdf:
        render_candidates = _mixed_render_candidates(
            pdf, image_positions, pdfimages_map, render_only_pages, OCRConfig().max_image_megapixels
        )

    assert set(image_positions) == {1, 2, 3}
    assert render_candidates == {1, 2}


@requires_pdftotext
def test_typed_page_survives_refused_image(tmp_path: Path) -> None:
    """A page that keeps its own text is no failed document: the refused
    image is reported, and the file goes out with the page's text."""
    from reportlab.pdfgen import canvas

    source = tmp_path / "typed.pdf"
    document = canvas.Canvas(str(source), pagesize=(612, 792))
    document.drawString(72, 740, "The quarterly report lists every branch office.")
    document.save()
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        page.Resources.XObject = pikepdf.Dictionary(
            Im0=pdf.make_stream(
                b"not a zlib stream",
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Image,
                Width=400,
                Height=300,
                BitsPerComponent=8,
                ColorSpace=pikepdf.Name.DeviceGray,
                Filter=pikepdf.Name.FlateDecode,
            )
        )
        page.contents_add(pdf.make_stream(b"q 400 0 0 300 72 300 cm /Im0 Do Q"))
        pdf.save(source)
    worker = SimpleNamespace(
        threads=1, wait_ready=MagicMock(return_value=0), close=MagicMock(), gpu_fallback={}
    )
    engine = _mixed_engine(
        OCRConfig(enhance_embedded_images=False, convert_to_pdfa=False),
        _start_ocr_worker=MagicMock(return_value=worker),
        _ocr_via_persistent=_read_dark_block,
    )
    output = tmp_path / "out.pdf"

    stats = engine.process(source, output)

    assert stats.failed_pages == {1: "Unsupported or corrupted image file."}
    assert "The quarterly report lists every branch office." in _page_text(output)


def test_stencil_scan_is_a_render_candidate(tmp_path: Path, monkeypatch) -> None:
    """A 1-bit scan drawn as a stencil inside a form is no image the page
    positions show: the page is rendered for OCR rather than copied unread."""
    source = tmp_path / "stencil.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pdf.save(source)
    stencil = ListedImage(1, 0, "stencil", 2550, 3300, "-", "ccitt", 300, 300, 7)
    monkeypatch.setattr(
        "bigocrpdf.services.ocr.pdf_image_analysis.list_pdf_images", lambda _path: [stencil]
    )

    mapping, _render_only = parse_pdfimages_list(source)

    assert mapping == {1: [stencil]}
    assert _mixed_render_candidates(None, {}, mapping, set(), 128.0) == {1}


@pytest.mark.parametrize("kind", ["mask", "smask"])
def test_layer_drawn_turned_covers_the_page(kind: str) -> None:
    """A landscape mask drawn a quarter turned across a portrait page covers it."""
    layer = ListedImage(1, 1, kind, 3300, 2550, "gray", "image", 300, 300, 8)

    assert layer.covers_page((612.0, 792.0))
