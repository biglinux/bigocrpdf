"""Export of OCR results to TXT and ODF files."""

import csv
import os
import subprocess
from pathlib import Path

from bigocrpdf.utils.durable_writes import numbered_path, write_text_atomically
from bigocrpdf.utils.i18n import _
from bigocrpdf.utils.logger import logger


def text_copy_path(output_file: str, separate_folder: str | None) -> Path:
    """The TXT copy of *output_file*: its name, beside it or in *separate_folder*."""
    folder = Path(separate_folder).resolve() if separate_folder else Path(output_file).parent
    return folder / f"{Path(output_file).stem}.txt"


def save_text_file(
    output_file: str,
    extracted_text: str,
    txt_path: Path | None = None,
    ocr_boxes: list | None = None,
    *,
    overwrite: bool = True,
) -> str:
    """Save extracted text to a .txt file.

    When the OCR'd PDF is available, uses structured formatting
    (proper paragraph separation, aligned tables, heading detection)
    via the TSV converter pipeline. Falls back to raw text otherwise.

    Args:
        output_file: Path to the related output PDF file
        extracted_text: The extracted text content (fallback)
        txt_path: Where to write; beside *output_file* when None. A missing
            folder is created.
        ocr_boxes: Optional OCR boxes for spread detection
        overwrite: Replace a file of that name; else the copy takes the first
            free ``-N`` name.

    Returns:
        Path to the saved txt file

    Raises:
        OSError: the text file could not be written, or the PDF's text could
            not be read and there is no ``extracted_text`` to write instead.
    """
    # Try structured export using pdftotext TSV pipeline
    text_to_save = extracted_text
    used_structured_text = False
    if os.path.isfile(output_file) and output_file.lower().endswith(".pdf"):
        try:
            from bigocrpdf.utils.tsv_odf_converter import convert_pdf_to_text

            structured = convert_pdf_to_text(output_file)
            if structured.strip():
                text_to_save = structured
                used_structured_text = True
        except (csv.Error, OSError, subprocess.SubprocessError, ValueError):
            if not extracted_text:
                # Nothing to fall back on: an empty copy would pass for a blank document.
                raise
            logger.warning("Structured text extraction failed, using raw text", exc_info=True)

    # Detect and split book spreads if OCR data is available
    if not used_structured_text and ocr_boxes:
        from bigocrpdf.utils.spread_detector import (
            detect_and_split_spreads,
            split_text_by_spreads,
        )

        _split_boxes, split_map = detect_and_split_spreads(ocr_boxes)
        if split_map:
            text_to_save = split_text_by_spreads(extracted_text, ocr_boxes, split_map)

    if txt_path is None:
        txt_path = text_copy_path(output_file, None)
    txt_path.parent.mkdir(parents=True, exist_ok=True)

    published = write_text_atomically(txt_path, text_to_save, overwrite=overwrite)

    logger.info(_("Saved extracted text to: {0}").format(published))
    return str(published)


def save_odf_file(output_file: str, include_images: bool = True, *, overwrite: bool = True) -> str:
    """Save an OCR'd PDF as a fixed-layout or reflowable structured ODF document.

    Uses pdftotext -tsv on the OCR'd PDF (output_file) to extract
    word-level positions, then assembles headings, paragraphs, tables
    and key-value pairs into a styled ODF file.

    Args:
        output_file: Path to the OCR'd PDF (has text layer). Also used to derive ODF name.
        include_images: Whether to position editable text using PDF coordinates.
        overwrite: Replace a file of that name; else the document takes the
            first free ``-N`` name.

    Returns:
        Path to the saved ODF file.

    Raises:
        OSError: the document could not be read or the ODF file written.
        subprocess.SubprocessError: pdftotext did not finish.
    """
    odf_dir = os.path.dirname(output_file)
    base_name = os.path.splitext(os.path.basename(output_file))[0]
    requested = Path(odf_dir, f"{base_name}.odt")
    counter = 0
    while not overwrite and os.path.lexists(numbered_path(requested, counter)):
        counter += 1
    odf_path = str(numbered_path(requested, counter))

    from bigocrpdf.utils.tsv_odf_converter import convert_pdf_to_odf

    convert_pdf_to_odf(output_file, odf_path, include_images=include_images)

    logger.info(f"Saved ODF file to: {odf_path}")
    return odf_path
