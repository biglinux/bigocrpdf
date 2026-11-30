"""Tests for pdf_utils module."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pikepdf
import pytest
from PIL import Image

from bigocrpdf.utils import pdf_utils
from bigocrpdf.utils.pdf_utils import (
    confined,
    get_pdf_info,
    images_to_pdf,
    is_image_file,
    is_jpeg,
    is_regular_file,
    open_jpeg_within,
    rgb_image,
    run_confined,
    sandbox_state,
)

needs_sandbox = pytest.mark.skipif(sandbox_state()[0] is None, reason="no usable bwrap")


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=30)


def test_confined_output_decodes_damaged_utf8() -> None:
    # printf writes the raw bytes a damaged document could make a tool print.
    text = run_confined(["printf", r"a\377b"], timeout=10, check=True)
    raw = run_confined(["printf", r"a\377b"], timeout=10, check=True, text=False)

    assert text.stdout == "a\N{REPLACEMENT CHARACTER}b"
    assert raw.stdout == b"a\xffb"


def test_pdf_info_uses_one_snapshot_for_pages_and_metadata(tmp_path) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"pdf")
    result = SimpleNamespace(stdout="Pages: 3\nTitle: Report\nAuthor: Ada\n")

    with patch("bigocrpdf.utils.pdf_utils.subprocess.run", return_value=result) as run:
        info = get_pdf_info(str(pdf_path))

    run.assert_called_once()
    assert info["pages"] == 3
    assert info["title"] == "Report"
    assert info["author"] == "Ada"


def test_pdf_info_keeps_metadata_when_page_count_is_invalid(tmp_path) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"pdf")
    result = SimpleNamespace(stdout="Pages: unknown\nTitle: Report\nAuthor: Ada\n")

    with patch("bigocrpdf.utils.pdf_utils.subprocess.run", return_value=result):
        info = get_pdf_info(str(pdf_path))

    assert info["pages"] == 0
    assert info["title"] == "Report"
    assert info["author"] == "Ada"


def test_images_to_pdf_removes_owned_output_when_save_fails(tmp_path) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (10, 10), "white").save(image_path)
    generated_path = ""

    def create_temp(*, prefix: str, suffix: str) -> tuple[int, str]:
        nonlocal generated_path
        fd, generated_path = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=tmp_path)
        return fd, generated_path

    with (
        patch("bigocrpdf.utils.temp_manager.mkstemp", side_effect=create_temp),
        patch.object(pikepdf.Job, "run", side_effect=OSError("disk write failed")),
        pytest.raises(RuntimeError, match="Failed to create PDF"),
    ):
        images_to_pdf([str(image_path)])

    assert generated_path
    assert not os.path.exists(generated_path)


def test_images_to_pdf_accepts_longest_name(tmp_path) -> None:
    # 255 bytes is the longest file name ext4, btrfs and tmpfs accept.
    image_path = tmp_path / f"{'é' * 125}x.png"
    assert len(image_path.name.encode()) == 255
    Image.new("RGB", (10, 10), "white").save(image_path)

    output = images_to_pdf([str(image_path)])

    try:
        with pikepdf.open(output) as pdf:
            assert len(pdf.pages) == 1
    finally:
        os.remove(output)


def test_images_to_pdf_writes_page_per_image(tmp_path) -> None:
    portrait, landscape = tmp_path / "portrait.png", tmp_path / "landscape.jpg"
    Image.new("LA", (30, 40)).save(portrait)
    Image.new("RGB", (50, 20), "white").save(landscape)
    output = tmp_path / "merged.pdf"

    images_to_pdf([str(portrait), str(landscape)], str(output))

    with pikepdf.open(output) as pdf:
        # One pixel per point: Pillow writes PDF pages at 72 dpi.
        assert [tuple(page.mediabox[2:]) for page in pdf.pages] == [(30, 40), (50, 20)]


def _page_gray(pdf_path) -> list[list[int]]:
    """The gray samples of the only image on the first page, row by row."""
    with pikepdf.open(pdf_path) as pdf:
        [raw] = pdf.pages[0].get_images().values()
        with pikepdf.PdfImage(raw).as_pil_image() as page_image, page_image.convert("L") as gray:
            return [[gray.getpixel((x, y)) for x in range(gray.width)] for y in range(gray.height)]


def test_images_to_pdf_scales_16_bit_gray(tmp_path) -> None:
    import numpy as np

    scan = tmp_path / "scan16.png"
    ramp = np.repeat(np.linspace(0, 65535, 64).astype(np.uint16)[None, :], 16, axis=0)
    Image.fromarray(ramp).save(scan)
    output = tmp_path / "scan.pdf"

    images_to_pdf([str(scan)], str(output))

    expected = [round(value * 255 / 65535) for value in ramp[0].tolist()]
    # Pillow stores RGB pages as JPEG, which moves samples a little.
    first_row = _page_gray(output)[0]
    assert max(abs(a - b) for a, b in zip(first_row, expected, strict=True)) <= 8


def test_images_to_pdf_composites_transparency_on_white(tmp_path) -> None:
    overlay = tmp_path / "overlay.png"
    Image.new("RGBA", (16, 16), (255, 0, 0, 0)).save(overlay)
    output = tmp_path / "overlay.pdf"

    images_to_pdf([str(overlay)], str(output))

    assert min(min(row) for row in _page_gray(output)) >= 250


@pytest.mark.parametrize(
    ("mode", "samples", "expected"),
    [
        ("I;16", [0, 32896, 65535], [0, 128, 255]),
        ("I", [-5, 32896, 70000], [0, 128, 255]),
        ("F", [-0.5, 0.5, 2.0], [0, 128, 255]),
    ],
)
def test_rgb_image_scales_wide_gray(mode, samples, expected) -> None:
    import numpy as np

    dtype = {"I;16": np.uint16, "I": np.int32, "F": np.float32}[mode]
    with Image.fromarray(np.array([samples], dtype=dtype)) as wide:
        assert wide.mode == mode
        with rgb_image(wide) as rgb:
            assert rgb.mode == "RGB"
            assert [rgb.getpixel((x, 0)) for x in range(3)] == [(v, v, v) for v in expected]


def test_rgb_image_whitens_transparent_wide_gray() -> None:
    import numpy as np

    with Image.fromarray(np.array([[0, 1000, 65535]], dtype=np.uint16)) as wide:
        wide.info["transparency"] = 1000
        with rgb_image(wide) as rgb:
            # The transparent sample shows the white page beneath it.
            assert [rgb.getpixel((x, 0)) for x in range(3)] == [
                (0, 0, 0),
                (255, 255, 255),
                (255, 255, 255),
            ]


def test_timed_out_tool_named_without_sandbox() -> None:
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_confined(["sleep", "5"], timeout=0.2)

    assert raised.value.cmd == "sleep"
    assert "bwrap" not in str(raised.value)


def test_unreadable_image_fails_merge(tmp_path) -> None:
    valid, garbage = tmp_path / "valid.png", tmp_path / "garbage.png"
    Image.new("RGB", (10, 10), "white").save(valid)
    garbage.write_bytes(b"not an image")
    output = tmp_path / "merged.pdf"

    with pytest.raises(ValueError, match=r"garbage\.png"):
        images_to_pdf([str(valid), str(garbage)], str(output))

    assert not output.exists()


def test_images_to_pdf_writes_every_tiff_page(tmp_path) -> None:
    batch, photo = tmp_path / "batch.tiff", tmp_path / "photo.png"
    Image.new("L", (40, 60), 255).save(
        batch, save_all=True, append_images=[Image.new("1", (50, 30))]
    )
    Image.new("RGB", (20, 10), "white").save(photo)
    output = tmp_path / "merged.pdf"

    images_to_pdf([str(batch), str(photo)], str(output))

    with pikepdf.open(output) as pdf:
        assert [tuple(page.mediabox[2:]) for page in pdf.pages] == [(40, 60), (50, 30), (20, 10)]


def test_images_to_pdf_reduces_jpeg_over_limit(tmp_path, monkeypatch) -> None:
    # A model of a 200 MP phone photo against the 128 MP OCR limit, which is
    # also past Pillow's decompression-bomb refusal (twice MAX_IMAGE_PIXELS).
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1_000)
    monkeypatch.setattr("bigocrpdf.services.ocr.config.DEFAULT_MAX_IMAGE_MEGAPIXELS", 0.001)
    photo = tmp_path / "phone.jpg"
    Image.new("RGB", (100, 80), "white").save(photo)
    output = tmp_path / "merged.pdf"

    images_to_pdf([str(photo)], str(output))

    with pikepdf.open(output) as pdf:
        # libjpeg's 1/4 scale is the largest within 1000 pixels: 25x20.
        assert [tuple(page.mediabox[2:]) for page in pdf.pages] == [(25, 20)]


class TestIsImageFile:
    def test_png_is_image(self):
        assert is_image_file("photo.png") is True

    def test_jpg_is_image(self):
        assert is_image_file("photo.jpg") is True

    def test_jpeg_is_image(self):
        assert is_image_file("photo.jpeg") is True

    def test_tiff_is_image(self):
        assert is_image_file("scan.tiff") is True

    def test_bmp_is_image(self):
        assert is_image_file("image.bmp") is True

    def test_webp_is_image(self):
        assert is_image_file("image.webp") is True

    def test_pdf_is_not_image(self):
        assert is_image_file("document.pdf") is False

    def test_txt_is_not_image(self):
        assert is_image_file("notes.txt") is False

    def test_case_insensitive(self):
        assert is_image_file("PHOTO.PNG") is True
        assert is_image_file("photo.JPG") is True

    def test_empty_string(self):
        assert is_image_file("") is False

    def test_no_extension(self):
        assert is_image_file("myfile") is False

    def test_path_with_directories(self):
        assert is_image_file("/home/user/photo.png") is True


@needs_sandbox
def test_sandbox_sees_only_given_files(tmp_path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("kept out")

    assert _run(confined(["cat", str(secret)])).returncode != 0
    assert _run(confined(["cat", str(secret)], read=[secret])).stdout == "kept out"


@needs_sandbox
def test_sandbox_home_holds_only_fonts(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    (home / ".fonts").mkdir(parents=True)
    (home / ".fonts" / "user.ttf").write_bytes(b"font")
    (home / "Documents").mkdir()
    (home / "Documents" / "letter.pdf").write_bytes(b"%PDF")
    monkeypatch.setenv("HOME", str(home))
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pdf_utils, "_user_font_binds", pdf_utils._user_font_binds.__wrapped__)

    listed = _run(confined(["find", str(home), "-mindepth", "1"]))

    assert listed.returncode == 0
    assert sorted(listed.stdout.split()) == [str(home / ".fonts"), str(home / ".fonts/user.ttf")]


def test_font_link_into_home_skipped(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    (home / ".local/share").mkdir(parents=True)
    (home / ".config").mkdir()
    (home / "Documents").mkdir()
    shared = tmp_path / "shared-fonts"
    shared.mkdir()
    (home / ".local/share/fonts").symlink_to(home)
    (home / ".fonts").symlink_to(tmp_path)
    (home / ".config/fontconfig").symlink_to(home / "Documents")
    (home / ".cache/fontconfig").parent.mkdir()
    (home / ".cache/fontconfig").symlink_to(shared)
    monkeypatch.setenv("HOME", str(home))
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)

    binds = pdf_utils._user_font_binds.__wrapped__()

    bound = [binds[i + 2] for i, arg in enumerate(binds) if arg == "--ro-bind"]
    assert bound == [str(home / ".cache/fontconfig")]


@needs_sandbox
@pytest.mark.skipif(shutil.which("fc-match") is None, reason="no fontconfig tools")
def test_sandbox_sees_user_fonts(tmp_path, monkeypatch) -> None:
    """A font the PDF names but does not embed may be installed for the user only."""
    system_font = _run(["fc-match", "-f", "%{file}", "sans"]).stdout
    if not os.path.isfile(system_font):
        pytest.skip("no system font to copy")
    fonts = tmp_path / "data" / "fonts"
    fonts.mkdir(parents=True)
    shutil.copy(system_font, fonts / "user.ttf")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pdf_utils, "_user_font_binds", pdf_utils._user_font_binds.__wrapped__)

    listed = _run(confined(["fc-list", "-f", "%{file}\\n"])).stdout.splitlines()

    assert str(fonts / "user.ttf") in listed


@needs_sandbox
def test_sandbox_writes_only_its_directory(tmp_path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    source = tmp_path / "in.pdf"
    source.write_bytes(b"%PDF-1.7\n")

    assert _run(confined(["touch", str(out / "made")], write=[out])).returncode == 0
    assert (out / "made").exists()
    assert _run(confined(["touch", str(source)], read=[source], write=[out])).returncode != 0
    # Outside its directory a write lands in the sandbox's own tmpfs.
    _run(confined(["touch", str(tmp_path / "beside")], write=[out]))
    assert not (tmp_path / "beside").exists()
    # A file read from inside the writable directory stays read-only.
    inside = out / "in.pdf"
    inside.write_text("kept")
    overwrite = ["sh", "-c", f"echo changed > {inside}"]
    assert _run(confined(overwrite, read=[inside], write=[out])).returncode != 0
    assert inside.read_text() == "kept"


@needs_sandbox
def test_tool_outside_usr_runs_confined(tmp_path, monkeypatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tool = bin_dir / "pdfinfo"
    shutil.copy2(shutil.which("pdfinfo"), tool)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    command = confined(["pdfinfo", "-v"])

    assert str(tool) in command
    assert _run(command).returncode == 0


@needs_sandbox
def test_sandbox_has_no_network() -> None:
    interfaces = _run(confined(["cat", "/proc/self/net/dev"])).stdout.splitlines()[2:]

    assert [line.split(":")[0].strip() for line in interfaces] == ["lo"]


@needs_sandbox
def test_sandbox_environment_holds_only_its_own(monkeypatch) -> None:
    monkeypatch.setenv("BIGOCRPDF_CANARY", "leaked")

    listed = _run(confined(["env"])).stdout.splitlines()

    names = {line.partition("=")[0] for line in listed}
    assert names <= {"LANG", "HOME", "PWD", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"}
    assert "LANG=C.UTF-8" in listed


@needs_sandbox
def test_sandbox_dies_with_its_parent() -> None:
    """A confined tool never outlives the process that started it."""
    script = (
        "import subprocess, time\n"
        "from bigocrpdf.utils.pdf_utils import confined\n"
        "tool = subprocess.Popen(confined(['sh', '-c', 'echo running; exec sleep 60']))\n"
        "print(tool.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
    )
    with parent:
        try:
            # bwrap arms its parent-death signal during setup, before the tool runs.
            lines = {parent.stdout.readline().strip() for _ in range(2)}
            assert "running" in lines
            bwrap_pid = int((lines - {"running"}).pop())
            bwrap_exe = os.readlink(f"/proc/{bwrap_pid}/exe")
        finally:
            parent.kill()

    deadline = time.monotonic() + 5
    while os.path.exists(f"/proc/{bwrap_pid}") and time.monotonic() < deadline:
        time.sleep(0.05)
    survived = os.path.exists(f"/proc/{bwrap_pid}")
    if survived and os.readlink(f"/proc/{bwrap_pid}/exe") == bwrap_exe:
        os.kill(bwrap_pid, signal.SIGKILL)
    assert not survived


def test_flatpak_runs_tools_as_given(monkeypatch) -> None:
    monkeypatch.setenv("FLATPAK_ID", "org.biglinux.bigocrpdf")
    monkeypatch.setattr(pdf_utils, "_sandbox", None)

    assert sandbox_state() == (None, "none (flatpak)")
    assert confined(["pdfinfo", "/x.pdf"], read=["/x.pdf"]) == ["pdfinfo", "/x.pdf"]


def test_missing_bwrap_runs_tools_as_given(monkeypatch) -> None:
    real_which = pdf_utils.shutil.which
    monkeypatch.setattr(
        pdf_utils.shutil, "which", lambda name: None if name == "bwrap" else real_which(name)
    )
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    monkeypatch.setattr(pdf_utils, "_sandbox", None)

    assert sandbox_state() == (None, "none (bwrap not installed)")
    assert confined(["pdfinfo", "/x.pdf"], read=["/x.pdf"]) == ["pdfinfo", "/x.pdf"]


def _jpeg(path, size=(400, 300)) -> None:
    Image.new("RGB", size, (200, 100, 50)).save(path, quality=90)


@pytest.mark.parametrize(
    ("reduced_pixels", "decoded"),
    [(200 * 150, (200, 150)), (100 * 75, (100, 75)), (50 * 38, (50, 38))],
)
def test_large_jpeg_decodes_at_a_scale(tmp_path, reduced_pixels, decoded) -> None:
    path = tmp_path / "photo.jpg"
    _jpeg(path)

    image, scale = open_jpeg_within(path, 50_000, reduced_pixels)
    with image:
        image.load()
        assert image.size == decoded
    assert scale == 400 // decoded[0]


def test_jpeg_within_its_limit_decodes_whole(tmp_path) -> None:
    path = tmp_path / "photo.jpg"
    _jpeg(path)

    image, scale = open_jpeg_within(path, 400 * 300, 1)
    with image:
        assert (image.size, scale) == ((400, 300), 1)


def test_jpeg_over_eighth_scale_refused(tmp_path) -> None:
    path = tmp_path / "photo.jpg"
    _jpeg(path)

    with pytest.raises(ValueError, match="1/8"):
        open_jpeg_within(path, 1, 50 * 38 - 1)


def test_jpeg_opener_refuses_other_formats(tmp_path) -> None:
    path = tmp_path / "page.png"
    Image.new("RGB", (40, 30)).save(path)

    assert not is_jpeg(path)
    with pytest.raises(SyntaxError):
        open_jpeg_within(path, 1, 1)


def test_planted_link_is_rejected(tmp_path) -> None:
    private = tmp_path / "private.jpg"
    private.write_bytes(b"\xff\xd8\xff")
    planted = tmp_path / "obj-000.jpg"
    planted.symlink_to(private)

    assert is_regular_file(private)
    assert not is_regular_file(planted)
    assert not is_regular_file(tmp_path / "missing.jpg")
