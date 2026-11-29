"""Pytest configuration for bigocrpdf tests.

Pins the process to untranslated messages, and keeps an installed OCR engine
out of the tests that do not ask for it.
"""

import os

# Tests assert on the untranslated msgids, so no catalog may be selected.
# Without this the suite passes or fails according to the developer's desktop
# language.
#
# Only LANGUAGE is set, and only to "C".  LANG and LC_ALL stay as they are:
# they also drive the text encoding, and forcing them to C breaks the
# tests that round-trip non-ASCII through pdftotext.  "C" rather than "en"
# because an English catalog is installed and would be selected.
#
# This must run before any bigocrpdf import: gettext caches its translation
# objects, so a module that resolves a string first would keep the catalog.
os.environ["LANGUAGE"] = "C"

import atexit
import functools
import sys
from pathlib import Path

import pytest

from bigocrpdf import keep_thread_composability_manager_mapped

# The suite loads OpenCV as the app does, and exits through the same race.
atexit.register(keep_thread_composability_manager_mapped)


@functools.cache
def _display_available() -> bool:
    import gi

    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, Gtk  # noqa: F401  # importing Gtk opens the display

    return Gdk.Display.get_default() is not None


def _builds_widgets(module) -> bool:
    """Whether the test module holds GTK or anything defined in a module that
    uses GTK, the controllers and windows under test among them."""
    for value in vars(module).values():
        name = getattr(value, "__module__", None) or getattr(value, "__name__", None)
        if not isinstance(name, str):
            continue
        if name in ("gi.repository.Gtk", "gi.repository.Adw"):
            return True
        owner = sys.modules.get(name)
        if owner is not None and {"Gtk", "Adw"} & vars(owner).keys():
            return True
    return False


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a test whose module builds GTK widgets when there is no display,
    where GTK would crash the whole run instead."""
    module = getattr(item, "module", None)
    if module is not None and _builds_widgets(module) and not _display_available():
        pytest.skip("needs a display (run the suite under gui-run)")


@pytest.fixture(autouse=True)
def _no_installed_ocr_engine(request, monkeypatch):
    """Keep a ppocr-native installed on the test host out of every test but
    the ``real_ocr`` ones.

    A test that needs the text detector, deskew and photo perspective among
    them, carries ``real_ocr``; other tests that exercise the engine patch
    ``find_worker`` themselves.
    """
    if request.node.get_closest_marker("real_ocr"):
        return
    from bigocrpdf.services.ocr import ppocr_native

    monkeypatch.setattr(ppocr_native, "find_worker", lambda: None)


@pytest.fixture(autouse=True, scope="session")
def _probe_pdf_sandbox():
    """Probe the PDF tools' sandbox before any test replaces ``subprocess``:
    the probe runs once per process, and a mocked ``Popen`` would answer it."""
    from bigocrpdf.utils.pdf_utils import sandbox_state

    sandbox_state()


@pytest.fixture
def finish_image_conversions():
    """Return a function that waits for the images-to-PDF workers and runs the
    main-loop callbacks they queued, as the GTK main loop would."""
    import threading

    from gi.repository import GLib

    def finish() -> None:
        for thread in threading.enumerate():
            if thread.name == "images-to-pdf":
                thread.join(timeout=60)
        context = GLib.MainContext.default()
        while context.iteration(False):
            pass

    return finish


@pytest.fixture(scope="session")
def _test_srgb_profile(tmp_path_factory) -> Path:
    from PIL import ImageCms

    path = tmp_path_factory.mktemp("icc") / "sRGB.icc"
    path.write_bytes(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    return path


@pytest.fixture(autouse=True)
def _srgb_profile(_test_srgb_profile, monkeypatch):
    """PDF/A embeds an sRGB profile the host may lack; every test gets one the suite owns."""
    from bigocrpdf.services.ocr import pdf_assembly

    monkeypatch.setattr(pdf_assembly, "SRGB_PROFILES", (_test_srgb_profile,))
