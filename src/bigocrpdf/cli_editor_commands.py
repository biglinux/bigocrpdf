"""Standalone editor command implementation for the BigOcrPdf CLI."""

import argparse
import logging


def _cmd_edit(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'edit' command: open the file in the editor, saving in place."""
    from bigocrpdf import _check_gtk_dependencies, _check_ocr_dependencies

    if not _check_gtk_dependencies():
        return 1

    from bigocrpdf.application import BigOcrPdfApp

    app = BigOcrPdfApp(
        ocr_dependency=_check_ocr_dependencies(),
        edit_in_place=str(args.input.resolve()),
    )
    return app.run([])
