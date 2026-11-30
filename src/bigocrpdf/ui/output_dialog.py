"""Educational dialog for configuring output settings."""

from __future__ import annotations

from collections.abc import Mapping

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from bigocrpdf.ui.illustrated_settings_dialog import show_illustrated_settings_dialog
from bigocrpdf.utils.i18n import _

_OUTPUT_SETTINGS = [
    {
        "key": "image_quality",
        "svg": "quality_bw.svg",
        "title": _("Image Quality"),
        "description": _(
            "Controls the compression applied to images inside the PDF. "
            "Lower quality means smaller files but some detail is lost. "
            "'Keep Original' preserves images exactly as they are.\n\n"
            "The last option, 'Black & White', converts all pages to pure "
            "black and white, compressed with JBIG2 when jbig2enc is installed "
            "and with CCITT G4 otherwise. It gives the smallest files for "
            "text-only documents, but all color is lost."
        ),
    },
    {
        "key": "pdfa",
        "svg": "pdfa.svg",
        "title": _("Export as PDF/A"),
        "description": _(
            "Creates an archival PDF designed for long-term storage. "
            "The file will open correctly on any device, now and "
            "in the future. Recommended for important documents."
        ),
    },
    {
        "key": "page_layout",
        "svg": "full_resolution.svg",
        "title": _("Page Layout"),
        "description": _(
            "Sets how PDF viewers arrange the pages when the file is opened: "
            "one page at a time, a continuous vertical scroll, or two pages "
            "side by side. 'Default' lets each viewer choose. Use this if "
            "pages appear at inconsistent sizes on phones."
        ),
    },
    {
        "key": "max_size",
        "svg": "max_size.svg",
        "title": _("Maximum Output Size"),
        "description": _(
            "Sets a size limit for the final file. If the result is "
            "too large, it is automatically split into smaller numbered "
            "files (e.g. document-01.pdf). Useful for email or uploads."
        ),
    },
]


def show_output_settings_dialog(parent: Gtk.Widget, widgets: Mapping[str, Gtk.Widget]) -> None:
    """Show the Output Settings settings, each with its illustration."""
    show_illustrated_settings_dialog(
        parent,
        _("Output Settings"),
        _(
            "Configure how the final PDF is generated. "
            "These settings affect file size, quality, and compatibility."
        ),
        _OUTPUT_SETTINGS,
        widgets,
    )
