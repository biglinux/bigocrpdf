"""End-to-end CLI error-boundary contracts."""

from pathlib import Path
from unittest.mock import patch

import pytest

from bigocrpdf.cli import main


def test_invalid_split_range_returns_error_without_traceback(
    tmp_path: Path,
    capsys,
) -> None:
    source = tmp_path / "input.pdf"
    source.write_bytes(b"present")

    with patch("bigocrpdf.cli.logging.basicConfig"):
        status = main(
            [
                "split",
                str(source),
                "--output",
                str(tmp_path / "parts"),
                "--ranges",
                "not-a-range",
            ]
        )

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == ""
    assert "Error: Invalid range specification" in captured.err
    assert "Traceback" not in captured.err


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
    import subprocess
    import sys

    marker = tmp_path / "planted-ran"
    (tmp_path / "json.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)

    assert main([]) == 0
    capsys.readouterr()
    subprocess.run([sys.executable, "-c", "import json"], cwd=tmp_path, check=True, timeout=30)

    assert not marker.exists()
