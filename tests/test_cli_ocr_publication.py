"""Crash-safe publication contracts for the OCR CLI."""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pikepdf
import pytest

from bigocrpdf.cli_ocr_commands import _run_full_ocr
from bigocrpdf.services.ocr.config import (
    OCRConfig,
    OcrDocument,
    OcrPage,
    OutputNote,
    ProcessingStats,
)
from bigocrpdf.services.ocr.ocr_document_io import (
    _read_split_family,
    load_ocr_document_json,
    ocr_document_json_path,
    publish_ocr_pdfs,
)
from bigocrpdf.services.ocr.ppocr_native import find_worker


def _write_pdf(path: Path, pages: int = 1) -> None:
    with pikepdf.Pdf.new() as pdf:
        for _index in range(pages):
            pdf.add_blank_page()
        pdf.save(path)


def _pdf_page_count(path: Path) -> int:
    with pikepdf.open(path) as pdf:
        return len(pdf.pages)


def _args(source: Path, output: Path, sidecar_json: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        input=source,
        output=output,
        save_preprocessed=None,
        sidecar_json=sidecar_json,
    )


def _logger() -> logging.Logger:
    logger = logging.Logger("test")  # noqa: LOG001  # isolated: reaches no root handler
    logger.addHandler(logging.NullHandler())
    return logger


def test_cli_ocr_stages_beside_destination_before_publication(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"
    _write_pdf(output)
    staged_paths: list[Path] = []

    def process(_source, staged, progress_callback):
        staged = Path(staged)
        staged_paths.append(staged)
        assert staged.parent.parent == tmp_path
        assert staged.parent.name.startswith(".bigocr_ocr_")
        _write_pdf(staged)
        return ProcessingStats(pages_total=1, pages_processed=1)

    engine = SimpleNamespace(process=process)
    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=engine,
    ):
        result = _run_full_ocr(
            _args(source, output),
            OCRConfig(),
            None,
            _logger(),
        )

    assert result == 0
    assert _pdf_page_count(output) == 1
    # An OCR run publishes one file. Nothing else may appear beside it.
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["output.pdf", "source.pdf"]
    assert staged_paths and not staged_paths[0].parent.exists()


def test_cli_ocr_logs_confidence_as_percentage(tmp_path: Path, caplog) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"

    def process(_source, staged, progress_callback):
        _write_pdf(Path(staged))
        return ProcessingStats(
            pages_total=1,
            pages_processed=1,
            average_confidence=0.9676,
        )

    logger = logging.getLogger("test-confidence")
    caplog.set_level(logging.INFO, logger=logger.name)
    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=SimpleNamespace(process=process),
    ):
        result = _run_full_ocr(_args(source, output), OCRConfig(), None, logger)

    assert result == 0
    assert "96.8% avg confidence" in caplog.text


def test_cli_ocr_failure_preserves_existing_destination(
    tmp_path: Path,
    capsys,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"
    output.write_bytes(b"existing PDF")

    def fail(_source, staged, progress_callback):
        Path(staged).write_bytes(b"partial PDF")
        raise RuntimeError("simulated OCR failure")

    engine = SimpleNamespace(process=fail)
    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=engine,
    ):
        result = _run_full_ocr(
            _args(source, output),
            OCRConfig(),
            None,
            _logger(),
        )

    assert result == 1
    assert output.read_bytes() == b"existing PDF"
    assert list(tmp_path.glob(".bigocr_ocr_*")) == []
    assert "Traceback" not in capsys.readouterr().err


def test_cli_split_records_each_part_family_inside_the_pdf(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"
    _write_pdf(output)

    def process(_source, staged, progress_callback):
        staged = Path(staged)
        first = staged.with_name("output-01.pdf")
        second = staged.with_name("output-02.pdf")
        _write_pdf(first)
        _write_pdf(second)
        return ProcessingStats(
            pages_total=2,
            pages_processed=2,
            split_output_files=[str(first), str(second)],
            ocr_document=OcrDocument(
                pages=[
                    OcrPage(1, 100, 100, 300, native_text="first"),
                    OcrPage(2, 100, 100, 300, native_text="second"),
                ]
            ),
        )

    engine = SimpleNamespace(process=process)
    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=engine,
    ):
        result = _run_full_ocr(
            _args(source, output),
            OCRConfig(),
            None,
            _logger(),
        )

    assert result == 0
    for index, part_name in enumerate(("output-01.pdf", "output-02.pdf"), start=1):
        part = tmp_path / part_name
        assert part.exists()
        family = _read_split_family(part)
        assert family is not None
        assert (family.family_root, family.part_index, family.part_count) == (
            "output.pdf",
            index,
            2,
        )
    assert not output.exists()
    assert list(tmp_path.glob("*.json")) == []


_FAMILY_NS = "http://bigocrpdf.biglinux.com.br/ns/ocr/1.0/"
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_PDFA_EXTENSION_NS = "http://www.aiim.org/pdfa/ns/extension/"
_PDFA_SCHEMA_NS = "http://www.aiim.org/pdfa/ns/schema#"
_PDFA_PROPERTY_NS = "http://www.aiim.org/pdfa/ns/property#"
# A PDF/A packet another tool wrote, its own extension schema already declared.
_EARLIER_EXTENSION_XMP = f"""<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{_RDF_NS}">
<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/"
 xmlns:earlier="http://example.org/ns/earlier/">
<pdfaid:part>2</pdfaid:part><pdfaid:conformance>B</pdfaid:conformance>
<earlier:note>kept</earlier:note></rdf:Description>
<rdf:Description rdf:about="" xmlns:pdfaExtension="{_PDFA_EXTENSION_NS}"
 xmlns:pdfaSchema="{_PDFA_SCHEMA_NS}" xmlns:pdfaProperty="{_PDFA_PROPERTY_NS}">
<pdfaExtension:schemas><rdf:Bag><rdf:li rdf:parseType="Resource">
<pdfaSchema:schema>Earlier tool</pdfaSchema:schema>
<pdfaSchema:namespaceURI>http://example.org/ns/earlier/</pdfaSchema:namespaceURI>
<pdfaSchema:prefix>earlier</pdfaSchema:prefix>
<pdfaSchema:property><rdf:Seq><rdf:li rdf:parseType="Resource">
<pdfaProperty:name>note</pdfaProperty:name>
<pdfaProperty:valueType>Text</pdfaProperty:valueType>
<pdfaProperty:category>internal</pdfaProperty:category>
<pdfaProperty:description>A note</pdfaProperty:description>
</rdf:li></rdf:Seq></pdfaSchema:property>
</rdf:li></rdf:Bag></pdfaExtension:schemas></rdf:Description>
</rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>""".encode()


def _declared_extension_properties(xmp: bytes) -> list[dict[str, set[str]]]:
    """Per pdfaExtension:schemas property, each declared namespace and its property names."""
    from xml.etree import ElementTree

    containers = []
    for schemas in ElementTree.fromstring(xmp).iter(f"{{{_PDFA_EXTENSION_NS}}}schemas"):
        declared: dict[str, set[str]] = {}
        for uri in schemas.iter(f"{{{_PDFA_SCHEMA_NS}}}namespaceURI"):
            entry = next(li for li in schemas.iter(f"{{{_RDF_NS}}}li") if uri in list(li))
            names = entry.iter(f"{{{_PDFA_PROPERTY_NS}}}name")
            declared[(uri.text or "").strip()] = {(name.text or "").strip() for name in names}
        containers.append(declared)
    return containers


@pytest.mark.parametrize("earlier_schemas", [False, True], ids=["fresh", "earlier-schemas"])
def test_pdfa_split_parts_declare_their_family_schema(
    tmp_path: Path, earlier_schemas: bool
) -> None:
    """ISO 19005-2, 6.6.2.3: a PDF/A file describes the schema of each private XMP property."""
    publications = []
    for index in (1, 2):
        staged = tmp_path / f"staged-{index}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pdf.add_blank_page()
            if earlier_schemas:
                pdf.Root.Metadata = pdf.make_stream(
                    _EARLIER_EXTENSION_XMP, Type=pikepdf.Name.Metadata, Subtype=pikepdf.Name.XML
                )
            else:
                with pdf.open_metadata() as meta:
                    meta["pdfaid:part"] = "2"
                    meta["pdfaid:conformance"] = "B"
            pdf.save(staged)
        publications.append((staged, tmp_path / f"out-{index:02d}.pdf"))

    parts = publish_ocr_pdfs(publications, overwrite=False, family_root=tmp_path / "out.pdf")

    expected = {_FAMILY_NS: {"splitFamilyRoot", "splitPartIndex", "splitPartCount"}}
    if earlier_schemas:
        expected["http://example.org/ns/earlier/"] = {"note"}
    for index, part in enumerate(parts, start=1):
        with pikepdf.open(part) as pdf:
            xmp = pdf.Root.Metadata.read_bytes()
        assert _declared_extension_properties(xmp) == [expected]
        family = _read_split_family(part)
        assert family is not None
        assert (family.part_index, family.part_count) == (index, 2)


def test_load_dewarp_image_closes_pillow_image(monkeypatch, tmp_path: Path) -> None:
    import numpy as np

    from bigocrpdf.cli_ocr_commands import _load_dewarp_image

    class FakeImage:
        size = (4, 3)
        mode = "RGB"
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True

        def __array__(self, dtype=None, copy=None):
            return np.zeros((3, 4, 3), dtype=dtype or np.uint8)

    image = FakeImage()
    monkeypatch.setattr("PIL.Image.open", lambda _path, **_kwargs: image)

    result = _load_dewarp_image(tmp_path / "page.png", 1, 0, _logger())

    assert result.shape == (3, 4, 3)
    assert image.closed is True


def test_save_dewarp_images_reports_failed_image_write(monkeypatch, tmp_path: Path) -> None:
    import numpy as np
    import pytest

    from bigocrpdf.cli_ocr_commands import _save_dewarp_images

    image = np.zeros((3, 4, 3), dtype=np.uint8)
    preprocessor = SimpleNamespace(process=lambda value: value)
    monkeypatch.setattr("cv2.imwrite", lambda *_args: False)

    with pytest.raises(OSError, match="Failed to save image"):
        _save_dewarp_images(image, 1, tmp_path, preprocessor, _logger())


def _ocr_stats_with_document() -> "ProcessingStats":
    return ProcessingStats(
        pages_total=1,
        pages_processed=1,
        ocr_document=OcrDocument(
            pages=[OcrPage(1, 100, 100, 300, native_text="page one")],
        ),
    )


def _run_ocr_writing_one_page(args: argparse.Namespace) -> int:
    def process(_source, staged, progress_callback):
        _write_pdf(Path(staged))
        return _ocr_stats_with_document()

    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=SimpleNamespace(process=process),
    ):
        return _run_full_ocr(args, OCRConfig(), None, _logger())


def test_sidecar_json_is_written_only_where_asked(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"
    requested = tmp_path / "elsewhere" / "structured.json"
    requested.parent.mkdir()

    assert _run_ocr_writing_one_page(_args(source, output, str(requested))) == 0

    assert requested.exists()
    assert load_ocr_document_json(requested, output) is not None
    assert not ocr_document_json_path(output).exists()


def test_sidecar_json_without_a_path_uses_the_default_name(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"

    assert _run_ocr_writing_one_page(_args(source, output, "")) == 0

    default_path = ocr_document_json_path(output)
    assert default_path.exists()
    assert load_ocr_document_json(default_path, output) is not None


def test_sidecar_json_is_compact(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"

    assert _run_ocr_writing_one_page(_args(source, output, "")) == 0

    # One line: indentation would be most of the bytes.
    assert ocr_document_json_path(output).read_text(encoding="utf-8").count("\n") == 1


def test_sidecar_json_reports_that_split_output_has_no_structured_form(
    tmp_path: Path,
    caplog,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"

    def process(_source, staged, progress_callback):
        staged = Path(staged)
        parts = [staged.with_name("output-01.pdf"), staged.with_name("output-02.pdf")]
        for part in parts:
            _write_pdf(part)
        return ProcessingStats(
            pages_total=2,
            pages_processed=2,
            split_output_files=[str(part) for part in parts],
        )

    logger = logging.getLogger("test-split-json")
    caplog.set_level(logging.WARNING, logger=logger.name)
    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=SimpleNamespace(process=process),
    ):
        result = _run_full_ocr(_args(source, output, ""), OCRConfig(), None, logger)

    assert result == 1
    assert "--sidecar-json needs one output PDF" in caplog.text
    assert list(tmp_path.glob("*.json")) == []


def test_sidecar_json_refuses_a_document_that_misses_pages(
    tmp_path: Path,
    caplog,
) -> None:
    """Partial structured OCR is not written at all, rather than written wrong."""
    source = tmp_path / "source.pdf"
    source.write_bytes(b"source")
    output = tmp_path / "output.pdf"

    def process(_source, staged, progress_callback):
        _write_pdf(Path(staged), pages=2)
        return ProcessingStats(
            pages_total=2,
            pages_processed=2,
            ocr_document=OcrDocument(
                pages=[OcrPage(1, 100, 100, 300, native_text="only the first page")],
            ),
        )

    logger = logging.getLogger("test-partial-json")
    caplog.set_level(logging.WARNING, logger=logger.name)
    with patch(
        "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
        return_value=SimpleNamespace(process=process),
    ):
        result = _run_full_ocr(_args(source, output, ""), OCRConfig(), None, logger)

    assert result == 1
    assert "does not cover every" in caplog.text
    assert not ocr_document_json_path(output).exists()


def test_sidecar_json_refusal_keeps_the_pdf(tmp_path: Path, caplog) -> None:
    """The writer refuses a document that does not cover the published PDF:
    the command fails, with the PDF it already published left in place."""
    from bigocrpdf.cli_ocr_commands import _write_requested_sidecar_json

    published = tmp_path / "output.pdf"
    _write_pdf(published, pages=2)
    one_page = OcrDocument(pages=[OcrPage(1, 100, 100, 300)])
    logger = logging.getLogger("test-sidecar-refusal")
    caplog.set_level(logging.WARNING, logger=logger.name)

    assert not _write_requested_sidecar_json("", [published], one_page, logger)

    assert "not written" in caplog.text
    assert not ocr_document_json_path(published).exists()
    assert _pdf_page_count(published) == 2


def test_cli_warns_only_of_missing_content(tmp_path: Path, caplog) -> None:
    """Unread pages are a warning; how the file was written is information."""
    source = tmp_path / "source.pdf"
    _write_pdf(source, pages=3)
    output = tmp_path / "output.pdf"
    not_pdfa = "Saved as a regular PDF, not PDF/A: it is encrypted"

    def process(_source, staged, progress_callback):
        _write_pdf(Path(staged), pages=3)
        return ProcessingStats(
            pages_total=3,
            pages_processed=3,
            failed_pages={2: "image stream is corrupt"},
            skipped_pages={3},
            output_notes=[OutputNote(not_pdfa, missing=False)],
        )

    logger = logging.getLogger("test_cli_notes")
    with (
        patch(
            "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
            return_value=SimpleNamespace(process=process),
        ),
        caplog.at_level(logging.INFO, logger=logger.name),
    ):
        result = _run_full_ocr(_args(source, output), OCRConfig(), None, logger)

    assert result == 0
    assert _pdf_page_count(output) == 3
    logged = [(record.levelno, record.getMessage()) for record in caplog.records]
    done = next(index for index, (_level, text) in enumerate(logged) if text.startswith("Done:"))
    assert logged[done + 1 :] == [
        (logging.WARNING, "Page 2 could not be read: image stream is corrupt"),
        (
            logging.INFO,
            (
                "Page 3 already has an OCR text layer and was left unchanged. "
                "Enable 'Replace Existing OCR' to read it again."
            ),
        ),
        (logging.INFO, not_pdfa),
    ]


def test_dewarp_only_fails_without_images(tmp_path: Path) -> None:
    from bigocrpdf.cli_ocr_commands import _run_dewarp_only
    from bigocrpdf.services.ocr.pdf_extractor import Extraction

    source = tmp_path / "source.pdf"
    _write_pdf(source, pages=1)
    args = argparse.Namespace(input=source, save_preprocessed=None)
    extraction = Extraction(images=[None], unreadable_pages={1: "the page could not be rendered"})

    logger = logging.Logger("test")  # noqa: LOG001  # isolated: reaches no root handler
    with (
        patch(
            "bigocrpdf.services.ocr.pdf_extractor.PDFImageExtractor.extract",
            return_value=extraction,
        ),
        patch("bigocrpdf.services.ocr.ppocr_native.Detector"),
        patch("bigocrpdf.services.ocr.preprocessor.ImagePreprocessor"),
        patch.object(logger, "warning") as warning,
        patch("tempfile.tempdir", str(tmp_path / "tmp")),
    ):
        (tmp_path / "tmp").mkdir()
        result = _run_dewarp_only(args, OCRConfig(), None, logger)

    assert result == 1
    assert list((tmp_path / "tmp").iterdir()) == []
    warning.assert_called_once_with("Page 1 could not be read: the page could not be rendered")


@pytest.mark.parametrize(("rendered", "saved_shape"), [(False, (4, 2, 3)), (True, (2, 4, 3))])
def test_dewarp_only_turns_by_rotate_only_pages_not_rendered_upright(
    tmp_path: Path, rendered: bool, saved_shape: tuple[int, int, int]
) -> None:
    import cv2
    import pikepdf
    from PIL import Image

    from bigocrpdf.cli_ocr_commands import _run_dewarp_only
    from bigocrpdf.services.ocr.pdf_extractor import Extraction

    source = tmp_path / "source.pdf"
    _write_pdf(source, pages=1)
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        pdf.pages[0].Rotate = 90
        pdf.save(source)
    page_image = tmp_path / "page_1.png"
    Image.new("RGB", (4, 2)).save(page_image)
    extraction = Extraction(images=[page_image], rendered_pages={1} if rendered else set())
    save_dir = tmp_path / "saved"
    args = argparse.Namespace(input=source, save_preprocessed=save_dir)

    with (
        patch(
            "bigocrpdf.services.ocr.pdf_extractor.PDFImageExtractor.extract",
            return_value=extraction,
        ),
        patch("bigocrpdf.services.ocr.ppocr_native.Detector"),
        patch(
            "bigocrpdf.services.ocr.preprocessor.ImagePreprocessor",
            return_value=SimpleNamespace(process=lambda image: image),
        ),
    ):
        result = _run_dewarp_only(args, OCRConfig(), None, _logger())

    assert result == 0
    assert cv2.imread(str(save_dir / "page_01_original.png")).shape == saved_shape


def test_dewarp_only_saves_only_named_pages(tmp_path: Path) -> None:
    from PIL import Image

    from bigocrpdf.cli_ocr_commands import _run_dewarp_only
    from bigocrpdf.services.ocr.pdf_extractor import Extraction

    source = tmp_path / "source.pdf"
    _write_pdf(source, pages=3)
    images = []
    for number in (1, 2, 3):
        images.append(tmp_path / f"page_{number}.png")
        Image.new("RGB", (4, 2)).save(images[-1])
    save_dir = tmp_path / "saved"
    args = argparse.Namespace(input=source, save_preprocessed=save_dir)

    with (
        patch(
            "bigocrpdf.services.ocr.pdf_extractor.PDFImageExtractor.extract",
            return_value=Extraction(images=images),
        ) as extract,
        patch("bigocrpdf.services.ocr.ppocr_native.Detector"),
        patch(
            "bigocrpdf.services.ocr.preprocessor.ImagePreprocessor",
            return_value=SimpleNamespace(process=lambda image: image),
        ),
    ):
        result = _run_dewarp_only(args, OCRConfig(), None, _logger(), page_set={1, 3})

    assert result == 0
    assert extract.call_args.kwargs["page_range"] == (1, 3)
    assert sorted(path.name for path in save_dir.glob("*_original.png")) == [
        "page_01_original.png",
        "page_03_original.png",
    ]


def _descendants(pid: int) -> dict[int, str]:
    """Each process below ``pid``, with its start time to tell a reused PID apart."""
    children: dict[int, list[int]] = {}
    started: dict[int, str] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat_path.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        child = int(stat_path.parent.name)
        children.setdefault(int(fields[1]), []).append(child)
        started[child] = fields[19]
    found, queue = {}, [pid]
    while queue:
        for child in children.get(queue.pop(), []):
            found[child] = started[child]
            queue.append(child)
    return found


def _alive(processes: dict[int, str]) -> list[int]:
    alive = []
    for pid, started in processes.items():
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if fields[19] == started and fields[0] != "Z":
            alive.append(pid)
    return alive


@pytest.mark.real_ocr
@pytest.mark.skipif(find_worker() is None, reason="ppocr-native and its plans are not installed")
def test_sigterm_leaves_no_files_or_workers(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw

    pages = []
    for number in range(48):
        page = Image.new("L", (1240, 1754), 255)
        draw = ImageDraw.Draw(page)
        for line in range(30):
            draw.text((100, 120 + line * 50), f"Page {number + 1} line {line + 1}", fill=0)
        pages.append(page)
    source = tmp_path / "scan.pdf"
    pages[0].save(source, save_all=True, append_images=pages[1:], resolution=150)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    env = {
        **os.environ,
        "TMPDIR": str(scratch),
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
    }

    cli = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "bigocrpdf.cli",
            "ocr",
            str(source),
            "-o",
            str(tmp_path / "out.pdf"),
            "--no-gpu",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while not any(
            Path(f"/proc/{pid}/exe").resolve().name == "ppocr-native"
            for pid in _descendants(cli.pid)
            if Path(f"/proc/{pid}").exists()
        ):
            assert cli.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.1)
        time.sleep(1)
        workers = _descendants(cli.pid)
        cli.send_signal(signal.SIGTERM)
        assert cli.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        if cli.poll() is None:
            cli.kill()
            cli.wait()

    deadline = time.monotonic() + 10
    while _alive(workers) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _alive(workers) == []
    assert [p.name for p in scratch.iterdir() if p.name.startswith("bigocrpdf_")] == []


def test_split_family_schema_declared_once() -> None:
    """A re-split of our own PDF/A part keeps one declaration of the schema."""
    from xml.dom import minidom

    from bigocrpdf.services.ocr.ocr_document_io import _with_split_family_schema

    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/">'
        b"<pdfaid:part>2</pdfaid:part></rdf:Description></rdf:RDF></x:xmpmeta>"
    )

    twice = _with_split_family_schema(_with_split_family_schema(xmp))

    declared = minidom.parseString(twice).getElementsByTagNameNS(
        "http://www.aiim.org/pdfa/ns/schema#", "namespaceURI"
    )
    uris = [uri.firstChild.nodeValue.strip() for uri in declared]
    assert uris == ["http://bigocrpdf.biglinux.com.br/ns/ocr/1.0/"]
