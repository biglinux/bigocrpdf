"""Application identity, paths, window defaults and command-line options."""

import argparse
import logging
import os
import sys
from typing import Final

from bigocrpdf import __version__
from bigocrpdf.utils.i18n import N_, _

APP_NAME: Final[str] = "Big OCR PDF"
APP_ID: Final[str] = "br.com.biglinux.bigocrpdf"
IMAGE_APP_ID: Final[str] = "br.com.biglinux.bigocrimage"
# Named after its desktop file so Wayland docks show the editor launcher.
EDITOR_APP_ID: Final[str] = "br.com.biglinux.bigocrpdf-editor"
APP_VERSION: Final[str] = __version__
APP_DESCRIPTION_KEY: Final[str] = N_("Add OCR to your PDF documents to make them searchable")
APP_WEBSITE: Final[str] = "https://www.biglinux.com.br"
APP_ISSUES: Final[str] = "https://github.com/biglinux/bigocrpdf/issues"
APP_DEVELOPERS: Final[list[str]] = ["BigLinux https://github.com/biglinux/bigocrpdf"]
APP_ICON_NAME: Final[str] = "bigocrpdf"
IMAGE_APP_ICON_NAME: Final[str] = "bigocrimage"
EDITOR_APP_ICON_NAME: Final[str] = "bigocrpdf-editor"


def get_app_description() -> str:
    """Return translated app description (deferred to avoid early _() call)."""
    return _(APP_DESCRIPTION_KEY)


IS_DEVELOPMENT: Final[bool] = not getattr(sys, "frozen", False)


if IS_DEVELOPMENT:
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RESOURCES_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
else:
    # When running as installed application
    BASE_DIR = os.path.join(sys.prefix, "share", "bigocrpdf")
    RESOURCES_DIR = os.path.join(BASE_DIR, "resources")


CONFIG_DIR: Final[str] = os.path.expanduser("~/.config/bigocrpdf")


def init_config() -> None:
    """Create the configuration directory. When it cannot be created, the window
    still opens and each file kept there reports its own failure to save."""
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
    except OSError as error:
        logging.getLogger(LOGGER_NAME).error("Cannot create %s: %s", CONFIG_DIR, error)
    # Earlier versions saved the queue, a list of the person's documents, here.
    saved_queue = os.path.join(CONFIG_DIR, "selected-file")
    try:
        os.unlink(saved_queue)
    except FileNotFoundError:
        pass
    except OSError as error:
        logging.getLogger(LOGGER_NAME).warning(f"Could not remove {saved_queue}: {error}")


LOG_LEVEL: int = logging.WARNING
LOG_FORMAT: Final[str] = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOGGER_NAME: Final[str] = "BigOcrPdf"


WINDOW_STATE_KEY: Final[str] = "window"
IMAGE_WINDOW_STATE_KEY: Final[str] = "image_window"


SHORTCUTS: Final[dict[str, str]] = {
    "add-files": "<Control>o",
    "paste-clipboard": "<Control>v",
    "start-processing": "<Control>Return",
    "cancel-processing": "Escape",
    "remove-all-files": "<Control>r",
    "quit": "<Control>q",
    "help": "F1",
}


def parse_command_line() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description=APP_DESCRIPTION_KEY)
    parser.add_argument(
        "-v",
        "--version",
        action="store_true",
        help=_("Print version information and exit"),
    )
    parser.add_argument("-d", "--debug", action="store_true", help=_("Enable debug mode"))
    parser.add_argument("--verbose", action="store_true", help=_("Enable verbose output"))
    parser.add_argument(
        "--image-mode",
        action="store_true",
        help=_("Start in image conversion mode"),
    )
    parser.add_argument(
        "--edit",
        action="store_true",
        help=_("Open files directly in the PDF editor"),
    )
    parser.add_argument("files", nargs="*", help=_("PDF files to process"))

    return parser.parse_args()


def setup_environment() -> argparse.Namespace:
    """Configure environment variables and settings.

    Returns:
        Parsed command line arguments.
    """
    global LOG_LEVEL

    # Parse command line arguments
    args = parse_command_line()

    # Handle version flag
    if args.version:
        print(f"{APP_NAME} {APP_VERSION}")
        sys.exit(0)

    LOG_LEVEL = logging.DEBUG if args.debug or args.verbose else logging.WARNING
    logging.getLogger().setLevel(LOG_LEVEL)
    logging.getLogger(LOGGER_NAME).setLevel(LOG_LEVEL)

    return args
