"""GUI entry points, with the GTK, libadwaita and OCR checks they run first."""

import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from bigocrpdf.utils.i18n import _, setup_i18n

if TYPE_CHECKING:
    from gi.repository import Gio

__version__ = "4.0.0"

# The supported floor is what Ubuntu 26.04 LTS ships, not the version we
# develop against; tests/test_api_floor.py holds the code to it.
_MIN_GTK_VERSION = (4, 22)
_MIN_ADW_VERSION = (1, 9)


def run_quitting_on_termination(app: "Gio.Application") -> int:
    """Run ``app``, quitting it on SIGTERM and SIGHUP. Its shutdown handler
    releases the windows as closing them does, which cancels a running OCR
    job; the quit action is not used, since it may wait for an answer.

    Once the main loop has returned nothing would handle a second signal while
    the interpreter waits for a job's thread to finish its cleanup, so either
    signal then removes the temporary files this process tracks, which exit
    handlers would have removed, and ends it with its default action.
    """
    import signal

    import gi

    gi.require_version("GLibUnix", "2.0")
    from gi.repository import GLib, GLibUnix

    def quit_app(*_args: object) -> bool:
        app.quit()
        return GLib.SOURCE_CONTINUE

    def end_now(signum: int, _frame: object) -> None:
        from bigocrpdf.utils.temp_manager import cleanup_all

        cleanup_all()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    terminations = (signal.SIGTERM, signal.SIGHUP)
    for signum in terminations:
        GLibUnix.signal_add(GLib.PRIORITY_DEFAULT, signum, quit_app)
    try:
        return app.run(sys.argv)
    finally:
        for signum in terminations:
            signal.signal(signum, end_now)


@dataclass(frozen=True)
class OcrDependencyState:
    """Resolved startup availability of the OCR engine."""

    is_available: bool
    error: str = ""


def set_process_environment() -> None:
    """Settings this process and its children must have before they import
    anything that reads them.

    Multiprocessing children put their cwd first on sys.path, and file
    managers start the app in the opened file's directory, so child
    interpreters do not import from it. OpenCV reads its decoders' pixel limit
    when it is imported: it gets the one Pillow's checks use.
    """
    import atexit

    from bigocrpdf.services.ocr.config import DEFAULT_MAX_IMAGE_MEGAPIXELS

    os.environ["PYTHONSAFEPATH"] = "1"
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(int(DEFAULT_MAX_IMAGE_MEGAPIXELS * 1_000_000))
    atexit.register(keep_thread_composability_manager_mapped)


def keep_thread_composability_manager_mapped() -> None:
    """Keep libtcm, which OpenCV's oneTBB loads, mapped through the process exit.

    At exit a oneTBB worker thread may unload it while the main thread still
    runs its exit handler, which then faults (oneTBB issue 2220, fixed after
    2023.2.0). Python's exit handlers run before the C library's, so marking
    it never-unloaded here closes that window; a process that never loaded it
    has nothing to keep.
    """
    import ctypes

    try:
        ctypes.CDLL("libtcm.so.1", mode=os.RTLD_NOLOAD | os.RTLD_NODELETE)
    except OSError:
        pass


def _check_ocr_dependencies() -> OcrDependencyState:
    """Whether the OCR engine is installed, and what to tell the user when it is not."""
    from bigocrpdf.services.ocr import ppocr_native
    from bigocrpdf.utils.logger import logger

    if ppocr_native.find_worker() is not None:
        return OcrDependencyState(is_available=True)
    error = _(
        "The OCR engine, {worker}, is not installed, or its model files are missing from {path}."
    ).format(worker=ppocr_native.WORKER, path=ppocr_native.plans_dir())
    logger.error(f"OCR Dependency Error: {error}")
    print(f"\n*** OCR Dependency Error ***\n{error}\n", file=sys.stderr)
    return OcrDependencyState(is_available=False, error=error)


def _check_gtk_dependencies() -> bool:
    """Check that GTK and libadwaita are supported and a display is open.

    Returns:
        True if dependencies are met, False otherwise
    """
    try:
        import gi

        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")

        from gi.repository import Adw, Gtk

        gtk_version = (
            Gtk.get_major_version(),
            Gtk.get_minor_version(),
            Gtk.get_micro_version(),
        )
        adw_version = (
            Adw.get_major_version(),
            Adw.get_minor_version(),
            Adw.get_micro_version(),
        )

        errors = []
        if gtk_version[:2] < _MIN_GTK_VERSION:
            errors.append(
                _("GTK {required} or newer is required (found {found})").format(
                    required=".".join(map(str, _MIN_GTK_VERSION)),
                    found=".".join(map(str, gtk_version)),
                )
            )
        if adw_version[:2] < _MIN_ADW_VERSION:
            errors.append(
                _("libadwaita {required} or newer is required (found {found})").format(
                    required=".".join(map(str, _MIN_ADW_VERSION)),
                    found=".".join(map(str, adw_version)),
                )
            )

        if errors:
            print(_("Error: Unsupported graphical runtime:"), file=sys.stderr)
            for error in errors:
                print(f"  {error}", file=sys.stderr)
            return False

        from gi.repository import Gdk

        # Once an attempt failed, as PyGObject's own one on import does without a
        # display, init_check answers True: the display decides.
        if not Gtk.init_check() or Gdk.Display.get_default() is None:
            print(_("Error: no graphical display is available"), file=sys.stderr)
            return False
        return True
    except (ImportError, ValueError) as e:
        print(_("Error: Missing dependencies: {error}").format(error=e), file=sys.stderr)
        print(
            _("Please install GTK {gtk} or newer and libadwaita {adw} or newer").format(
                gtk=".".join(map(str, _MIN_GTK_VERSION)),
                adw=".".join(map(str, _MIN_ADW_VERSION)),
            ),
            file=sys.stderr,
        )
        return False


def main() -> int:
    """Main entry point for the application.

    Returns:
        The application exit code.
    """
    set_process_environment()
    # Configure locale before building translated UI.
    setup_i18n()

    from bigocrpdf.config import setup_environment
    from bigocrpdf.utils.logger import logger, setup_logger

    # Parse arguments before configuring the requested log level.
    args = setup_environment()
    setup_logger()

    # Check for image mode flag
    if getattr(args, "image_mode", False):
        if "--image-mode" in sys.argv:
            sys.argv.remove("--image-mode")
        return main_image()

    # Check GTK first as we need it for UI
    if not _check_gtk_dependencies():
        return 1

    from bigocrpdf.application import BigOcrPdfApp

    # The GUI starts without the OCR engine and shows why it is missing.
    ocr_dependency = _check_ocr_dependencies()

    # Run application
    app = BigOcrPdfApp(ocr_dependency=ocr_dependency)

    if hasattr(args, "files") and args.files:
        logger.debug(f"Files provided in arguments: {args.files}")

    # Run the application
    return run_quitting_on_termination(app)


def main_image() -> int:
    """Entry point for the Image OCR application (standalone).

    This uses a separate application_id for proper Wayland taskbar grouping.

    Returns:
        The application exit code.
    """
    set_process_environment()
    setup_i18n()

    from bigocrpdf.utils.logger import setup_logger

    setup_logger()
    if not _check_gtk_dependencies():
        return 1

    from bigocrpdf.image_application import ImageOcrApp

    ocr_dependency = _check_ocr_dependencies()

    app = ImageOcrApp(ocr_dependency=ocr_dependency)
    return run_quitting_on_termination(app)


__all__ = [
    "OcrDependencyState",
    "__version__",
    "main",
    "main_image",
    "setup_i18n",
]
