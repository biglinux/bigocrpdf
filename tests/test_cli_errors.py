"""End-to-end CLI error-boundary contracts."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from bigocrpdf.cli import main


def _invalid_command_line(arguments: list[str], capsys) -> str:
    """Run the CLI on an invalid command line: the error it prints."""
    with patch("bigocrpdf.cli.logging.basicConfig"), pytest.raises(SystemExit) as exit_info:
        main(arguments)

    captured = capsys.readouterr()
    assert exit_info.value.code == 2
    assert captured.out == ""
    assert "Traceback" not in captured.err
    return captured.err


@pytest.mark.parametrize(
    ("command", "named"),
    (
        (["split", "-o", "parts", "--ranges", "not-a-range"], "Invalid range specification"),
        (["split", "-o", "parts", "--pages", "0"], "--pages must be at least 1"),
        (["split", "-o", "parts", "--size", "0"], "--size must be a finite number greater than 0"),
        (["split", "-o", "parts", "--size", "nan"], "--size must be a finite number"),
        (["split", "-o", "parts", "--size", "inf"], "--size must be a finite number"),
        (["split", "-o", "parts", "--ranges", ","], "--ranges names no page"),
        (["ocr", "-o", "out.pdf", "--pages", ","], "--pages names no page"),
        (["rotate", "-o", "out.pdf", "--angle", "90", "--pages", ""], "--pages names no page"),
        (["insert", "-o", "out.pdf", "--from", "{source}", "--pages", ""], "--pages names no page"),
        (["delete", "-o", "out.pdf", "--pages", " , "], "--pages names no page"),
        (["reorder", "-o", "out.pdf", "--order", "1,,2"], "Invalid page order '1,,2'"),
        (["reorder", "-o", "out.pdf", "--order", "0,1"], "Invalid page order '0,1'"),
        (["reorder", "-o", "out.pdf", "--order", "1\x1b]0;x\x07"], r"'1\x1b]0;x\x07'"),
        (["extract", "-o", "out.pdf", "--pages", "2-x"], "Invalid page specification '2-x'"),
        (["rotate", "-o", "out.pdf", "--angle", "90", "--pages", "0"], "'0'"),
        (["insert", "-o", "out.pdf", "--from", "{source}", "--at", "-1"], "--at must be"),
        (["compress", "-o", "out.pdf", "--dpi", "0"], "--dpi must be at least 1"),
        (["compress", "-o", "out.pdf", "--quality", "0"], "--quality must be between 1 and 95"),
        (["compress", "-o", "out.pdf", "--quality", "500"], "--quality must be between"),
        (["ocr", "-o", "out.pdf", "--dpi", "-5"], "--dpi must be at least 1"),
        (["ocr", "-o", "out.pdf", "--workers", "-1"], "--workers must be at least 0"),
        (["ocr", "-o", "out.pdf", "--image-quality", "96"], "--image-quality must be between"),
        (["ocr", "-o", "out.pdf", "--pages", "1,x"], "Invalid page specification 'x'"),
        (["ocr", "-o", "out.pdf", "--save-preprocessed", "dir"], "only with --dewarp-only"),
        (
            ["ocr", "-o", "out.pdf", "--dewarp-only", "--sidecar-json", "out.json"],
            "--sidecar-json cannot be combined with --dewarp-only",
        ),
        (["split", "-o", "parts", "--pages", "1", "--prefix", "../out"], "--prefix"),
        (
            ["export-odf", "--preserve-text-layout", "--from-json", "{source}"],
            "cannot be combined with --from-json",
        ),
    ),
    ids=lambda value: " ".join(value) if isinstance(value, list) else "",
)
def test_invalid_values_are_an_invalid_command_line(
    tmp_path: Path, capsys, command: list[str], named: str
) -> None:
    source = tmp_path / "input.pdf"
    source.write_bytes(b"present")
    arguments = [argument.format(source=source) for argument in command]

    error = _invalid_command_line([arguments[0], str(source), *arguments[1:]], capsys)

    assert named in error
    assert not (tmp_path / "parts").exists()


def test_missing_from_json_file_is_refused(tmp_path: Path, capsys) -> None:
    source = tmp_path / "input.pdf"
    source.write_bytes(b"present")
    missing = tmp_path / "nonexist.json"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["export-txt", str(source), "--from-json", str(missing)])

    assert status == 1
    assert capsys.readouterr().err == f"Error: {missing} not found\n"
    assert not source.with_suffix(".txt").exists()


@pytest.mark.parametrize("extra", [[], ["--dewarp-only", "--save-preprocessed", "{saved}"]])
def test_ocr_page_outside_document_is_one_line(tmp_path: Path, capsys, extra: list[str]) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    output = tmp_path / "out.pdf"
    saved = tmp_path / "saved"
    options = [option.format(saved=saved) for option in extra]

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["ocr", str(source), "-o", str(output), "--pages", "2,5-7", *options])

    assert status == 1
    assert capsys.readouterr().err == "Error: Pages outside the document (3 pages): 5-7\n"
    assert not output.exists()
    assert not saved.exists()


def test_poppler_failure_names_the_tool_not_the_sandbox(tmp_path: Path, capsys) -> None:
    source = tmp_path / "input.pdf"
    source.write_bytes(b"not a PDF")

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["export-txt", str(source)])

    error = capsys.readouterr().err
    assert status == 1
    assert error.startswith("Error: pdftotext failed with exit status 1: ")
    assert "--unshare-all" not in error
    assert not source.with_suffix(".txt").exists()


def test_ocr_creates_the_output_folder(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from bigocrpdf.services.ocr.config import ProcessingStats

    source = _three_page_pdf(tmp_path / "input.pdf")
    output = tmp_path / "new" / "folder" / "out.pdf"

    def process(_source, staged, progress_callback):
        Path(staged).write_bytes(source.read_bytes())
        return ProcessingStats(pages_total=3, pages_processed=3)

    with (
        patch("bigocrpdf.cli.logging.basicConfig"),
        patch(
            "bigocrpdf.services.ocr.backend.ProfessionalPDFOCR",
            return_value=SimpleNamespace(process=process),
        ),
    ):
        status = main(["ocr", str(source), "-o", str(output)])

    assert status == 0
    assert output.exists()


def test_library_info_records_stay_out_of_the_output(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    import bigocrpdf

    source = _three_page_pdf(tmp_path / "input.pdf")
    source_root = Path(bigocrpdf.__file__).parents[1]

    result = subprocess.run(
        [sys.executable, "-m", "bigocrpdf.cli", "info", str(source)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(source_root), "LANGUAGE": "C", "LC_ALL": "C"},
    )

    assert result.stderr == ""
    assert "Pages:" in result.stdout


def test_info_escapes_control_characters_from_the_document(tmp_path: Path, capsys) -> None:
    from bigocrpdf.services.pdf_operations import PDFInfo

    source = _three_page_pdf(tmp_path / "input.pdf")
    info = PDFInfo(
        path=str(source),
        page_count=3,
        file_size_bytes=1,
        creator="Writer\x1b]52;c;cHduZWQ=\x07\tv2",
    )

    with (
        patch("bigocrpdf.cli.logging.basicConfig"),
        patch("bigocrpdf.services.pdf_operations.get_pdf_info", return_value=info),
    ):
        status = main(["info", str(source)])

    out = capsys.readouterr().out
    assert status == 0
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "Writer\\x1b]52;c;cHduZWQ=\\x07\tv2" in out


def test_split_counts_read_in_the_singular(tmp_path: Path, capsys) -> None:
    import pikepdf

    source = tmp_path / "one.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(source)

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["split", str(source), "-o", str(tmp_path / "parts"), "--pages", "1"])

    assert status == 0
    assert capsys.readouterr().out.splitlines()[0] == "Split into 1 part (1 page in total)"


def test_split_prefix_names_the_parts(tmp_path: Path) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    parts = tmp_path / "parts"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(
            ["split", str(source), "-o", str(parts), "--pages", "2", "--prefix", "..report"]
        )

    assert status == 0
    assert sorted(path.name for path in parts.iterdir()) == [
        "..report_part001.pdf",
        "..report_part002.pdf",
    ]


def _three_page_pdf(path: Path) -> Path:
    import pikepdf

    with pikepdf.Pdf.new() as pdf:
        for _page in range(3):
            pdf.add_blank_page()
        pdf.save(path)
    return path


@pytest.mark.parametrize(
    ("arguments", "named"),
    (
        (["extract", "--pages", "2,9"], "9"),
        (["delete", "--pages", "3,7"], "7"),
        (["rotate", "--angle", "90", "--pages", "2,8"], "8"),
        (["insert", "--from", "{source}", "--pages", "1,40"], "40"),
        (["insert", "--from", "{source}", "--at", "50"], "50"),
        (["delete", "--pages", "2,1-10000000"], "(3 pages): 1-10000000"),
        (["reorder", "--order", "3,1,7"], "7"),
        (["reorder", "--order", "3,1"], "missing 2"),
        (["reorder", "--order", "3,1,1,2"], "repeated 1"),
    ),
    ids=lambda value: value[0] if isinstance(value, list) else value,
)
def test_page_outside_document_refused(
    tmp_path: Path, capsys, arguments: list[str], named: str
) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    output = tmp_path / "out.pdf"
    command = [argument.format(source=source) for argument in arguments]

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main([command[0], str(source), "-o", str(output), *command[1:]])

    assert status == 1
    assert named in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("ranges", "named"),
    [("1-2,2-9,5", "(3 pages): 2-9, 5"), ("1-2,3,1-2", "more than once: 1-2")],
)
def test_bad_split_ranges_refused(tmp_path: Path, capsys, ranges: str, named: str) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    parts = tmp_path / "parts"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["split", str(source), "-o", str(parts), "--ranges", ranges])

    assert status == 1
    assert named in capsys.readouterr().err
    assert not parts.exists()


def test_reorder_permutation_keeps_every_page(tmp_path: Path) -> None:
    import pikepdf

    source = _three_page_pdf(tmp_path / "input.pdf")
    with pikepdf.open(source) as pdf:
        for index, page in enumerate(pdf.pages):
            page.Rotate = 90 * index
        pdf.save(tmp_path / "marked.pdf")
    output = tmp_path / "out.pdf"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(
            ["reorder", str(tmp_path / "marked.pdf"), "-o", str(output), "--order", "3,1,2"]
        )

    assert status == 0
    with pikepdf.open(output) as pdf:
        assert [int(page.Rotate) for page in pdf.pages] == [180, 0, 90]


def test_child_interpreters_ignore_modules_planted_in_cwd(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    marker = tmp_path / "planted-ran"
    (tmp_path / "json.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)

    assert main([]) == 0
    capsys.readouterr()
    subprocess.run([sys.executable, "-c", "import json"], cwd=tmp_path, check=True, timeout=30)

    assert not marker.exists()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_termination_signal_unwinds_the_command(tmp_path: Path, signum: int) -> None:
    """A job ended by its session or a kill runs its cleanup, as on Ctrl+C."""
    source = _three_page_pdf(tmp_path / "input.pdf")
    script = (
        "import sys, time\n"
        "from bigocrpdf import cli\n"
        "def running(_args, _logger):\n"
        "    try:\n"
        "        print('running', flush=True)\n"
        "        time.sleep(30)\n"
        "    finally:\n"
        "        print('cleaned up', flush=True)\n"
        "cli._cmd_info = running\n"
        "sys.exit(cli.main(['info', sys.argv[1]]))\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(source)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
    )
    with child:
        try:
            assert child.stdout.readline() == "running\n"
            child.send_signal(signum)
            output, _ = child.communicate(timeout=30)
        finally:
            child.kill()

    assert child.returncode == 128 + signum
    assert output == "cleaned up\n"


def test_missing_input_creates_no_output(tmp_path: Path, capsys) -> None:
    parts = tmp_path / "parts"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["split", str(tmp_path / "gone.pdf"), "-o", str(parts), "--pages", "1"])

    assert status == 1
    assert "not found" in capsys.readouterr().err
    assert not parts.exists()


@pytest.mark.parametrize(
    ("limit", "named"), [(["--pages", "0"], "--pages"), (["--size", "0"], "--size")]
)
def test_split_limit_below_one_part_names_its_option(
    tmp_path: Path, capsys, limit: list[str], named: str
) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    parts = tmp_path / "parts"

    with patch("bigocrpdf.cli.logging.basicConfig"), pytest.raises(SystemExit) as stopped:
        main(["split", str(source), "-o", str(parts), *limit])

    # A limit below one part is a usage error, refused by the parser.
    assert stopped.value.code == 2
    assert named in capsys.readouterr().err
    assert not parts.exists()


def test_merge_refuses_a_missing_input(tmp_path: Path, capsys) -> None:
    """Merging the inputs that exist would publish a document without one of them."""
    source = _three_page_pdf(tmp_path / "input.pdf")
    merged = tmp_path / "merged.pdf"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["merge", str(source), str(tmp_path / "gone.pdf"), "-o", str(merged)])

    assert status == 1
    assert "gone.pdf not found" in capsys.readouterr().err
    assert not merged.exists()


def test_insert_names_a_missing_source(tmp_path: Path, capsys) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    output = tmp_path / "out.pdf"

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(
            ["insert", str(source), "-o", str(output), "--from", str(tmp_path / "gone.pdf")]
        )

    assert status == 1
    assert "gone.pdf not found" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("command", [["merge", "{source}", "{folder}"], ["info", "{folder}"]])
def test_folder_input_is_refused(tmp_path: Path, capsys, command: list[str]) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    folder = tmp_path / "folder"
    folder.mkdir()
    merged = tmp_path / "merged.pdf"
    arguments = [argument.format(source=source, folder=folder) for argument in command]

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main([*arguments, "-o", str(merged)] if command[0] == "merge" else arguments)

    assert status == 1
    assert capsys.readouterr().err == f"Error: {folder} is not a file\n"
    assert not merged.exists()


_HOSTILE_NAME = "evil\x1b]0;PWNED\x07.pdf"


@pytest.mark.parametrize(
    "command",
    [
        ["info", "{hostile}"],
        ["split", "{hostile}", "-o", "{parts}", "--pages", "2"],
        ["extract", "{source}", "-o", "{hostile}", "--pages", "1"],
        ["compress", "{damaged}", "-o", "{parts}/out.pdf"],
        ["extract", "{damaged}", "-o", "{parts}/out.pdf", "--pages", "1"],
        ["info", "{folder}/{hostile_name}"],
    ],
    ids=["info", "split", "report", "failure", "error", "missing"],
)
def test_printed_names_cannot_drive_the_terminal(
    tmp_path: Path, capsys, command: list[str]
) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    hostile = _three_page_pdf(tmp_path / _HOSTILE_NAME)
    folder = tmp_path / _HOSTILE_NAME.removesuffix(".pdf")
    damaged = tmp_path / "damaged" / _HOSTILE_NAME
    damaged.parent.mkdir()
    damaged.write_bytes(b"%PDF-1.7 damaged")
    arguments = [
        argument.format(
            source=source,
            hostile=hostile,
            hostile_name=_HOSTILE_NAME,
            folder=folder,
            damaged=damaged,
            parts=tmp_path / "parts",
        )
        for argument in command
    ]

    with patch("bigocrpdf.cli.logging.basicConfig"):
        main(arguments)

    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert "evil\\x1b]0;PWNED\\x07" in printed
    assert "\x1b" not in printed
    assert "\x07" not in printed


def test_undecodable_name_printed_escaped(tmp_path: Path, capsys) -> None:
    # A byte that is not UTF-8 reaches Python as a lone surrogate.
    missing = tmp_path / os.fsdecode(b"scan\xff.pdf")

    with patch("bigocrpdf.cli.logging.basicConfig"):
        assert main(["info", str(missing)]) == 1

    printed = capsys.readouterr().err
    assert "scan\\udcff.pdf" in printed
    assert "\udcff" not in printed


def test_log_records_cannot_drive_the_terminal() -> None:
    import logging

    from bigocrpdf.cli_terminal import TerminalSafeFormatter

    record = logging.LogRecord(
        "bigocrpdf", logging.INFO, __file__, 1, "Saved %s", (_HOSTILE_NAME,), None
    )
    try:
        raise ValueError(_HOSTILE_NAME)
    except ValueError:
        record.exc_info = sys.exc_info()

    text = TerminalSafeFormatter("%(message)s").format(record)

    assert text.startswith("Saved evil\\x1b]0;PWNED\\x07.pdf\nTraceback")
    assert "\x1b" not in text


def test_traceback_frames_cannot_drive_the_terminal() -> None:
    import logging

    from bigocrpdf.cli_terminal import TerminalSafeFormatter

    record = logging.LogRecord("bigocrpdf", logging.ERROR, __file__, 1, "Failed", (), None)

    def fail() -> None:
        raise ValueError("failed")

    fail.__code__ = fail.__code__.replace(co_filename=_HOSTILE_NAME)
    try:
        fail()
    except ValueError:
        record.exc_info = sys.exc_info()

    text = TerminalSafeFormatter("%(message)s").format(record)

    assert 'File "evil\\x1b]0;PWNED\\x07.pdf", line ' in text
    assert "\x1b" not in text
    assert "\x07" not in text


def test_exception_message_cannot_forge_lines() -> None:
    import logging

    from bigocrpdf.cli_terminal import TerminalSafeFormatter

    record = logging.LogRecord("bigocrpdf", logging.ERROR, __file__, 1, "Failed", (), None)
    try:
        try:
            raise OSError("inner\nINFO - forged")
        except OSError as error:
            raise ValueError("outer\nINFO - forged") from error
    except ValueError:
        record.exc_info = sys.exc_info()

    text = TerminalSafeFormatter("%(levelname)s - %(message)s").format(record)

    assert "\nINFO - forged" not in text
    assert "OSError: inner\\nINFO - forged" in text
    assert text.endswith("ValueError: outer\\nINFO - forged")
    assert "direct cause" in text
    assert text.count("Traceback (most recent call last):") == 2


def test_log_message_cannot_forge_lines() -> None:
    import logging

    from bigocrpdf.cli_terminal import TerminalSafeFormatter

    forged = "a\n12:00:00 - bigocrpdf.cli - INFO - forged.pdf"
    record = logging.LogRecord("bigocrpdf", logging.INFO, __file__, 1, "Saved %s", (forged,), None)

    text = TerminalSafeFormatter("%(levelname)s - %(message)s").format(record)

    assert text == "INFO - Saved a\\n12:00:00 - bigocrpdf.cli - INFO - forged.pdf"


@pytest.mark.parametrize(
    "command",
    [
        ["export-txt", "{source}", "-o", "{source}"],
        ["export-md", "{source}", "-o", "{source}"],
        ["export-odf", "{source}", "-o", "{source}"],
        ["ocr", "{source}", "-o", "{output}", "--sidecar-json", "{output}"],
        ["ocr", "{source}", "-o", "{output}", "--sidecar-json", "{source}"],
    ],
)
def test_output_replacing_a_document_refused(tmp_path: Path, capsys, command: list[str]) -> None:
    source = _three_page_pdf(tmp_path / "input.pdf")
    original = source.read_bytes()
    output = tmp_path / "out.pdf"
    argv = [part.format(source=source, output=output) for part in command]

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(argv)

    assert status == 1
    assert "would replace" in capsys.readouterr().err
    assert source.read_bytes() == original
    assert not output.exists()


@pytest.mark.parametrize(
    ("name", "command"),
    [("scan.txt", "export-txt"), ("scan.md", "export-md"), ("scan.odt", "export-odf")],
)
def test_default_export_replacing_input_refused(
    tmp_path: Path, capsys, name: str, command: str
) -> None:
    source = _three_page_pdf(tmp_path / name)
    original = source.read_bytes()

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main([command, str(source)])

    assert status == 1
    assert "would replace" in capsys.readouterr().err
    assert source.read_bytes() == original


def test_edit_refuses_an_image(tmp_path: Path, capsys) -> None:
    from PIL import Image

    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (40, 30), "white").save(photo)
    original = photo.read_bytes()

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(["edit", str(photo)])

    assert status == 1
    assert "not a PDF" in capsys.readouterr().err
    assert photo.read_bytes() == original
