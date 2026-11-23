"""Educational dialog for configuring image correction settings."""

from __future__ import annotations

from collections.abc import Mapping

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from bigocrpdf.ui.illustrated_settings_dialog import show_illustrated_settings_dialog
from bigocrpdf.utils.i18n import _

_CORRECTIONS = [
    {
        "key": "deskew",
        "svg": "deskew.svg",
        "title": _("Straighten Pages"),
        "description": _(
            "Fixes pages that were scanned at a slight angle. "
            "The text lines become perfectly horizontal."
        ),
    },
    {
        "key": "dewarp",
        "svg": "dewarp.svg",
        "title": _("Fix Curved Text"),
        "description": _(
            "Corrects wavy or curved text that appears when "
            "photographing a book or a bent document."
        ),
    },
    {
        "key": "perspective",
        "svg": "perspective.svg",
        "title": _("Fix Perspective"),
        "description": _(
            "Corrects pages that look like a trapezoid because "
            "the photo was taken at an angle instead of straight above."
        ),
    },
    {
        "key": "orientation",
        "svg": "autorotate.svg",
        "title": _("Fix Page Direction"),
        "description": _(
            "Detects and fixes pages that are upside-down or sideways, "
            "automatically rotating them to the correct orientation."
        ),
    },
    {
        "key": "scanner",
        "svg": "scanner.svg",
        "title": _("Enhance Readability"),
        "description": _(
            "Makes text darker and the background lighter, "
            "producing a cleaner result similar to a high-quality scan."
        ),
    },
    {
        "key": "enhance_embedded",
        "svg": "enhance_embedded.svg",
        "title": _("Enhance Embedded Images"),
        "description": _(
            "Apply image corrections (deskew, dewarp, perspective) to "
            "images inside pages that already contain text. Normally "
            "skipped because these images are already well-aligned. "
            "Enable only if embedded images appear crooked or distorted."
        ),
    },
]

# The processing summary names each correction with the title the dialog shows.
CORRECTION_TITLES = {correction["key"]: correction["title"] for correction in _CORRECTIONS}


def show_image_corrections_dialog(parent: Gtk.Widget, switches: Mapping[str, Gtk.Widget]) -> None:
    """Show the Image Corrections settings, each with its illustration."""
    show_illustrated_settings_dialog(
        parent,
        _("Image Corrections"),
        _(
            "These corrections automatically improve your scanned "
            "or photographed documents. Each one fixes a specific problem."
        ),
        _CORRECTIONS,
        switches,
    )
