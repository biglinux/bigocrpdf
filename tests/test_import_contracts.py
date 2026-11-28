"""Clean-process import contracts for entrypoint dependency order."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_config_import_has_no_utils_cycle() -> None:
    source_dir = Path(__file__).parents[1] / "src"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(source_dir), environment.get("PYTHONPATH", "")) if path
    )
    result = subprocess.run(
        [sys.executable, "-c", "import bigocrpdf.config"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env=environment,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", ["bigocrpdf.application", "bigocrpdf.image_application"])
def test_window_starts_without_opencv(module: str) -> None:
    """The window opens without OpenCV, the largest import of its start."""
    source_dir = Path(__file__).parents[1] / "src"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(source_dir), environment.get("PYTHONPATH", "")) if path
    )
    result = subprocess.run(
        [sys.executable, "-c", f"import sys, {module}; sys.exit('cv2' in sys.modules)"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env=environment,
    )

    assert result.returncode == 0, result.stderr or f"{module} imports cv2"


def test_opencv_refuses_image_over_pixel_limit(tmp_path: Path) -> None:
    """OpenCV, imported after the process environment is set, decodes no
    page or pasted image larger than the limit Pillow's checks use."""
    from PIL import Image

    from bigocrpdf.services.ocr.config import DEFAULT_MAX_IMAGE_MEGAPIXELS

    side = math.isqrt(int(DEFAULT_MAX_IMAGE_MEGAPIXELS * 1_000_000)) + 64
    Image.new("1", (side, side)).save(tmp_path / "bomb.png")
    Image.new("1", (64, 64)).save(tmp_path / "small.png")
    environment = dict(os.environ)
    environment.pop("OPENCV_IO_MAX_IMAGE_PIXELS", None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    script = (
        "import sys\n"
        "from bigocrpdf import set_process_environment\n"
        "set_process_environment()\n"
        "import cv2\n"
        "for name in sys.argv[1:]:\n"
        "    try:\n"
        "        decoded = cv2.imread(name, cv2.IMREAD_GRAYSCALE) is not None\n"
        "    except cv2.error:\n"
        "        decoded = False\n"
        "    print(decoded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "bomb.png"), str(tmp_path / "small.png")],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True"]


@pytest.mark.skipif(
    not any(Path(d, "libtcm.so.1").exists() for d in ("/usr/lib", "/usr/lib64")),
    reason="oneTBB's libtcm is not installed",
)
def test_libtcm_stays_mapped_through_exit() -> None:
    """A process that set its environment and ran OpenCV never has libtcm
    unloaded at exit, where a oneTBB worker unloading it under the main
    thread's exit handler crashes the process. glibc's loader trace names
    each library it unmaps."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    environment["LD_DEBUG"] = "files"
    script = (
        "from bigocrpdf import set_process_environment\n"
        "set_process_environment()\n"
        "import cv2, numpy\n"
        "image = numpy.zeros((2000, 2000), numpy.float32)\n"
        "for _ in range(3):\n"
        "    cv2.GaussianBlur(image, (31, 31), 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert "libtcm.so.1 [0];  dynamically loaded" in result.stderr
    assert "libtcm.so.1 [0];  destroying link map" not in result.stderr
