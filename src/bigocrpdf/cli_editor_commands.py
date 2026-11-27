"""Standalone editor command implementation for the BigOcrPdf CLI."""

import argparse
import logging
import sys

from bigocrpdf.cli_terminal import terminal_safe
from bigocrpdf.utils.i18n import _


def _cmd_edit(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'edit' command: open the file in the editor, saving in place."""
    from bigocrpdf import _check_gtk_dependencies, _check_ocr_dependencies

    if not _check_gtk_dependencies():
        return 1

    path = str(args.input.resolve())
    # Apply saves a PDF over the input, so an image would be replaced by one.
    with open(path, "rb") as source:
        if b"%PDF-" not in source.read(1024):
            print(
                _("Error: {path} is not a PDF; open images with 'bigocrpdf --edit'").format(
                    path=terminal_safe(args.input)
                ),
                file=sys.stderr,
            )
            return 1

    from gi.repository import Gdk, Gtk

    # Once an attempt failed, as PyGObject's own one on import does without a
    # display, init_check answers True: the display decides.
    if not Gtk.init_check() or Gdk.Display.get_default() is None:
        print(_("Error: the editor needs a graphical display"), file=sys.stderr)
        return 1

    from bigocrpdf.ui.pdf_editor.thumbnail_renderer import get_thumbnail_renderer

    # The editor tells of a file it cannot open only in its window, after
    # which the command would end successfully.
    if get_thumbnail_renderer().get_page_count(path) == 0:
        message = _("Could not open PDF file or file has no pages.")
        print(_("Error: {message}").format(message=message), file=sys.stderr)
        return 1

    from bigocrpdf.application import BigOcrPdfApp

    app = BigOcrPdfApp(ocr_dependency=_check_ocr_dependencies(), edit_in_place=path)
    return app.run([])
