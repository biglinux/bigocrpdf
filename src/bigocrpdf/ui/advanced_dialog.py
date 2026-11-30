"""Educational dialog for configuring advanced OCR settings."""

from __future__ import annotations

from collections.abc import Mapping

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from bigocrpdf.ui.illustrated_settings_dialog import show_illustrated_settings_dialog
from bigocrpdf.utils.i18n import _

_ADVANCED_SETTINGS = [
    {
        "key": "ocr_precision",
        "svg": "ocr_precision.svg",
        "title": _("OCR Precision"),
        "description": _(
            "How carefully the program reads text from your documents. "
            "Lower precision finds more text (good for blurry pages), "
            "while higher precision makes fewer mistakes but may miss faint text."
        ),
    },
    {
        "key": "replace_ocr",
        "svg": "replace_ocr.svg",
        "title": _("Replace Existing OCR"),
        "description": _(
            "When enabled, redoes the text recognition even if the PDF "
            "already has searchable text. Use this when the existing "
            "text layer is incorrect or of poor quality."
        ),
    },
    {
        "key": "full_resolution",
        "svg": "full_resolution.svg",
        "title": _("Full Resolution Detection"),
        "description": _(
            "Analyzes the image at full resolution for text detection. "
            "Finds more text in high-resolution scans but takes longer. "
            "The faster mode is good enough for most documents."
        ),
    },
    {
        "key": "use_gpu",
        "svg": "use_gpu.svg",
        "title": _("Use the Graphics Card"),
        "description": _(
            "Runs text recognition on the graphics card when the computer has one, which "
            "is faster and leaves the processor free. Turn it off if the graphics driver "
            "causes problems."
        ),
    },
]


def show_advanced_settings_dialog(parent: Gtk.Widget, widgets: Mapping[str, Gtk.Widget]) -> None:
    """Show the Advanced settings, each with its illustration."""
    show_illustrated_settings_dialog(
        parent,
        _("Advanced"),
        _(
            "Fine-tune how OCR text recognition works. "
            "The default settings work well for most documents."
        ),
        _ADVANCED_SETTINGS,
        widgets,
    )
