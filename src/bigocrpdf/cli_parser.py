"""Argument parser and page-range parsing for the BigOcrPdf CLI."""

import argparse
import math
from pathlib import Path

from bigocrpdf.config import APP_VERSION
from bigocrpdf.services.ocr.config import DEFAULT_DETECTION_FULL_RESOLUTION, DEFAULT_USE_GPU
from bigocrpdf.utils.i18n import _


def _absolute_path(text: str) -> Path:
    """A path argument made absolute, so the tools it is handed to never read
    a name that starts with "-" as an option."""
    return Path(text).absolute()


def _parse_intervals(text: str, invalid: str) -> list[tuple[int, int]]:
    """Parse a comma-separated list of numbers and ranges into 1-indexed
    inclusive tuples, in the order given; ``invalid`` is the message for a
    malformed part, formatted with ``part``."""
    ranges: list[tuple[int, int]] = []
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                start, end = int(start_s.strip()), int(end_s.strip())
            else:
                start = end = int(part)
            if start < 1 or end < start:
                raise ValueError
            ranges.append((start, end))
        except ValueError:
            raise ValueError(invalid.format(part=part)) from None
    return ranges


def _parse_page_ranges(text: str) -> list[tuple[int, int]]:
    """Parse a page specification into the ranges it names, unexpanded."""
    return _parse_intervals(
        text,
        _("Invalid page specification '{part}'. Use numbers and ranges like '1-5' or '1,3,7'."),
    )


def _parse_page_list(text: str) -> list[int]:
    """Parse a page specification string into sorted 1-indexed numbers."""
    return sorted(
        {page for start, end in _parse_page_ranges(text) for page in range(start, end + 1)}
    )


def _document_pages(spec: str, pdf_path: Path) -> list[int]:
    """The pages the page specification ``spec`` names in ``pdf_path``,
    refused before they are listed when a range ends past its last page."""
    from bigocrpdf.services.pdf_operations import pages_named

    return pages_named(pdf_path, _parse_page_ranges(spec))


def _parse_ranges(text: str) -> list[tuple[int, int]]:
    """Parse a range specification into 1-indexed inclusive tuples."""
    return _parse_intervals(
        text,
        _("Invalid range specification '{part}'. Use numbers and ranges like '1-5' or '1,3,7'."),
    )


def _parse_page_order(text: str) -> list[int]:
    """Parse a page order such as '3,1,2' into 1-indexed numbers, repeats kept."""
    order: list[int] = []
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part.isdecimal() or int(part) < 1:
            raise ValueError(
                _("Invalid page order '{order}'. List page numbers like '3,1,2'.").format(
                    order=text
                )
            )
        order.append(int(part))
    return order


def _check_at_least(option: str, value: int, minimum: int) -> None:
    if value < minimum:
        raise ValueError(
            _("{option} must be at least {minimum}").format(option=option, minimum=minimum)
        )


def _check_between(option: str, value: int, minimum: int, maximum: int) -> None:
    if not minimum <= value <= maximum:
        raise ValueError(
            _("{option} must be between {minimum} and {maximum}").format(
                option=option, minimum=minimum, maximum=maximum
            )
        )


def _check_names_pages(option: str, ranges: list[tuple[int, int]]) -> None:
    if not ranges:
        raise ValueError(_("{option} names no page").format(option=option))


def check_arguments(args: argparse.Namespace) -> None:
    """Refuse values the parser accepts but the command cannot use.

    The parser keeps the plain types of the frozen command-line contract, so
    page specifications, number ranges and option pairs are checked here.
    Raises ValueError with the message for an invalid command line.
    """
    command = args.command
    if command in {"ocr", "rotate", "delete", "extract", "insert"} and args.pages is not None:
        _check_names_pages("--pages", _parse_page_ranges(args.pages))
    if command == "ocr":
        _check_at_least("--dpi", args.dpi, 1)
        _check_at_least("--workers", args.workers, 0)
        _check_between("--image-quality", args.image_quality, 1, 95)
        if args.save_preprocessed is not None and not args.dewarp_only:
            raise ValueError(_("--save-preprocessed works only with --dewarp-only"))
        # --dewarp-only reads no text, so there would be nothing to write.
        if args.sidecar_json is not None and args.dewarp_only:
            raise ValueError(_("--sidecar-json cannot be combined with --dewarp-only"))
    elif command == "split":
        if args.pages is not None:
            _check_at_least("--pages", args.pages, 1)
        if args.size is not None and not 0 < args.size < math.inf:
            raise ValueError(_("--size must be a finite number greater than 0"))
        if args.ranges is not None:
            _check_names_pages("--ranges", _parse_ranges(args.ranges))
        # Parts are <prefix>_... names inside -o, so only a separator can leave it.
        if "/" in args.prefix:
            raise ValueError(_("--prefix is the start of a file name and cannot contain '/'"))
    elif command == "compress":
        _check_between("--quality", args.quality, 1, 95)
        _check_at_least("--dpi", args.dpi, 1)
    elif command == "insert":
        _check_at_least("--at", args.at, 0)
    elif command == "reorder" and args.order is not None:
        _parse_page_order(args.order)
    elif command == "export-odf" and args.preserve_text_layout and args.from_json is not None:
        raise ValueError(
            _(
                "--preserve-text-layout reads the PDF text layer, "
                "so it cannot be combined with --from-json"
            )
        )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="bigocrpdf-cli",
        description=_("BigOcrPdf - comprehensive PDF toolbox."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {APP_VERSION}",
        help=_("Print version information and exit"),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help=_("Verbose logging (DEBUG)"))
    subparsers = parser.add_subparsers(dest="command", help=_("Available commands"))
    _add_ocr_parser(subparsers)
    _add_pdf_operation_parsers(subparsers)
    _add_export_parsers(subparsers)
    _add_editor_parser(subparsers)
    return parser


def _add_ocr_parser(subparsers: argparse._SubParsersAction) -> None:
    ocr_parser = subparsers.add_parser("ocr", help=_("OCR processing for PDF files"))
    ocr_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    ocr_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    ocr_parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help=_(
            "Pages to process (e.g. '7', '3-10', '1,3,7'); only these pages are written "
            "to the output. Default: all."
        ),
    )
    ocr_parser.add_argument(
        "--workers", type=int, default=0, help=_("Parallel workers (0 = auto). Default: 0.")
    )
    ocr_parser.add_argument(
        "--dpi", type=int, default=300, help=_("DPI for extraction (default: 300)")
    )
    _add_ocr_behavior_options(ocr_parser)
    _add_ocr_geometry_options(ocr_parser)
    _add_ocr_image_options(ocr_parser)
    _add_ocr_output_options(ocr_parser)
    _add_ocr_debug_options(ocr_parser)


def _add_ocr_behavior_options(ocr_parser: argparse.ArgumentParser) -> None:
    behavior = ocr_parser.add_argument_group(_("OCR behavior"))
    behavior.add_argument(
        "--replace-existing-ocr",
        action="store_true",
        default=False,
        help=_("Re-OCR pages that already have text (default: skip them)."),
    )
    behavior.add_argument(
        "--force-full-ocr",
        action="store_true",
        default=False,
        help=_("Process all pages as image-only (for editor-merged files)."),
    )
    behavior.add_argument(
        "--pdf-mode",
        default="auto",
        choices=["ocr", "geometric", "auto", "auto_verified"],
        help=_(
            "How pages that already have text are handled: 'auto' keeps text it can "
            "trust and reads the rest; 'auto_verified' reads every page and takes the "
            "existing text for each line the reading confirms; 'ocr' reads every page "
            "as an image. 'geometric' is another name for 'auto'. Default: auto."
        ),
    )
    behavior.add_argument(
        "--full-resolution",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DETECTION_FULL_RESOLUTION,
        # The settings switch's description, so both read the same.
        help=_(
            "Analyzes the image at full resolution for text detection. Finds more text in "
            "high-resolution scans but takes longer. The faster mode is good enough for "
            "most documents."
        ),
    )
    behavior.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_USE_GPU,
        # The settings switch's description, so both read the same.
        help=_(
            "Runs text recognition on the graphics card when the computer has one, which "
            "is faster and leaves the processor free. Turn it off if the graphics driver "
            "causes problems."
        ),
    )


def _add_ocr_geometry_options(ocr_parser: argparse.ArgumentParser) -> None:
    geometry = ocr_parser.add_argument_group(_("Geometric corrections"))
    geometry.add_argument(
        "--no-dewarp", action="store_true", help=_("Disable curvature correction")
    )
    geometry.add_argument("--no-deskew", action="store_true", help=_("Disable skew correction"))
    geometry.add_argument(
        "--no-perspective", action="store_true", help=_("Disable perspective correction")
    )
    geometry.add_argument(
        "--no-orientation", action="store_true", help=_("Disable orientation detection")
    )


def _add_ocr_image_options(ocr_parser: argparse.ArgumentParser) -> None:
    image = ocr_parser.add_argument_group(_("Image enhancements"))
    image.add_argument(
        "--scanner",
        action="store_true",
        default=None,
        help=_("Enable scanner effect (whitens background)."),
    )
    image.add_argument("--no-scanner", action="store_true", help=_("Disable scanner effect."))
    image.add_argument("--auto-contrast", action="store_true", help=_("Enable CLAHE contrast"))
    image.add_argument("--auto-brightness", action="store_true", help=_("Enable auto brightness"))
    image.add_argument("--denoise", action="store_true", help=_("Enable denoising"))
    image.add_argument("--border-clean", action="store_true", help=_("Remove dark borders"))
    image.add_argument(
        "--vintage",
        action="store_true",
        help=_("Enable the vintage look: slightly softened, or black and white with --vintage-bw."),
    )
    image.add_argument("--vintage-bw", action="store_true", help=_("Vintage in black & white"))


def _add_ocr_output_options(ocr_parser: argparse.ArgumentParser) -> None:
    output = ocr_parser.add_argument_group(_("Output options"))
    pdfa = output.add_mutually_exclusive_group()
    pdfa.add_argument(
        "--pdfa",
        dest="pdfa",
        action="store_true",
        default=True,
        help=_("Convert output to PDF/A-2b (default)"),
    )
    pdfa.add_argument(
        "--no-pdfa",
        dest="pdfa",
        action="store_false",
        help=_("Create a regular PDF instead of PDF/A-2b"),
    )
    output.add_argument(
        "--page-layout",
        type=str,
        default="default",
        choices=["default", "single", "continuous", "two_page"],
        help=_("Viewer page layout (/PageLayout) in output PDF. Default: default."),
    )
    output.add_argument(
        "--image-format",
        type=str,
        default="original",
        choices=["original", "jpeg"],
        help=_("Image format in output PDF. Default: original."),
    )
    output.add_argument(
        "--image-quality",
        type=int,
        default=85,
        metavar="Q",
        help=_("Image quality for JPEG (1-95, default: 85)."),
    )
    output.add_argument(
        "--sidecar-json",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help=_(
            "Also write structured OCR data (text, word boxes, confidence, layout) "
            "as JSON. Nothing is written without this option. If FILE is omitted, "
            "the name is the output PDF with a .bigocr.json suffix."
        ),
    )


def _add_ocr_debug_options(ocr_parser: argparse.ArgumentParser) -> None:
    debug = ocr_parser.add_argument_group(_("Debugging"))
    debug.add_argument(
        "--save-preprocessed",
        type=_absolute_path,
        default=None,
        help=_("Save preprocessed images to this directory."),
    )
    debug.add_argument(
        "--dewarp-only",
        action="store_true",
        help=_("Only run preprocessing (dewarp/deskew), save images, skip OCR."),
    )


def _add_pdf_operation_parsers(subparsers: argparse._SubParsersAction) -> None:
    _add_split_parser(subparsers)
    _add_merge_parser(subparsers)
    _add_compress_parser(subparsers)
    _add_rotate_parser(subparsers)
    _add_delete_parser(subparsers)
    _add_extract_parser(subparsers)
    _add_insert_parser(subparsers)
    _add_reorder_parser(subparsers)
    info_parser = subparsers.add_parser("info", help=_("Show PDF metadata and page count"))
    info_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))


def _add_split_parser(subparsers: argparse._SubParsersAction) -> None:
    split_parser = subparsers.add_parser("split", help=_("Split PDF into smaller files"))
    split_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    split_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output directory")
    )
    split_mode = split_parser.add_mutually_exclusive_group(required=True)
    split_mode.add_argument("--pages", type=int, metavar="N", help=_("Split every N pages"))
    split_mode.add_argument(
        "--size", type=float, metavar="MB", help=_("Maximum file size per part in megabytes")
    )
    split_mode.add_argument(
        "--ranges", type=str, metavar="RANGES", help=_("Explicit ranges (e.g. '1-5,6-10,11-15')")
    )
    split_parser.add_argument(
        "--prefix", type=str, default="", help=_("Filename prefix for output parts")
    )


def _add_merge_parser(subparsers: argparse._SubParsersAction) -> None:
    merge_parser = subparsers.add_parser("merge", help=_("Merge multiple PDFs into one"))
    merge_parser.add_argument(
        "inputs", nargs="+", type=_absolute_path, help=_("Input PDF files (in order)")
    )
    merge_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )


def _add_compress_parser(subparsers: argparse._SubParsersAction) -> None:
    compress_parser = subparsers.add_parser("compress", help=_("Compress PDF to reduce file size"))
    compress_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    compress_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    compress_parser.add_argument(
        "--quality",
        type=int,
        default=60,
        metavar="Q",
        help=_("JPEG quality for images (1-95, default: 60)"),
    )
    compress_parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        metavar="DPI",
        help=_("Target DPI for images (default: 150)"),
    )


def _add_rotate_parser(subparsers: argparse._SubParsersAction) -> None:
    rotate_parser = subparsers.add_parser("rotate", help=_("Rotate pages in a PDF"))
    rotate_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    rotate_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    rotate_parser.add_argument(
        "--angle",
        type=int,
        required=True,
        choices=[90, 180, 270],
        help=_("Rotation angle in degrees (clockwise)"),
    )
    rotate_parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help=_("Pages to rotate (e.g. '1,3,5' or '1-5'). Default: all."),
    )


def _add_delete_parser(subparsers: argparse._SubParsersAction) -> None:
    delete_parser = subparsers.add_parser("delete", help=_("Remove pages from a PDF"))
    delete_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    delete_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    delete_parser.add_argument(
        "--pages", type=str, required=True, help=_("Pages to delete (e.g. '3,5,7' or '2-4')")
    )


def _add_extract_parser(subparsers: argparse._SubParsersAction) -> None:
    extract_parser = subparsers.add_parser("extract", help=_("Extract pages to a new PDF"))
    extract_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    extract_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    extract_parser.add_argument(
        "--pages", type=str, required=True, help=_("Pages to extract (e.g. '3-5' or '1,3,7')")
    )


def _add_insert_parser(subparsers: argparse._SubParsersAction) -> None:
    insert_parser = subparsers.add_parser("insert", help=_("Insert pages from another PDF"))
    insert_parser.add_argument("input", type=_absolute_path, help=_("Target PDF file"))
    insert_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    insert_parser.add_argument(
        "--from",
        dest="insert_from",
        type=_absolute_path,
        required=True,
        metavar="FILE",
        help=_("PDF file to insert pages from"),
    )
    insert_parser.add_argument(
        "--at",
        type=int,
        default=0,
        metavar="POS",
        help=_("Insert at this page position (1-indexed, 0 = append). Default: append."),
    )
    insert_parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help=_("Pages to insert from the source (e.g. '1-3'). Default: all."),
    )


def _add_reorder_parser(subparsers: argparse._SubParsersAction) -> None:
    reorder_parser = subparsers.add_parser("reorder", help=_("Reorder or reverse pages"))
    reorder_parser.add_argument("input", type=_absolute_path, help=_("Input PDF file"))
    reorder_parser.add_argument(
        "-o", "--output", type=_absolute_path, required=True, help=_("Output PDF file")
    )
    reorder_group = reorder_parser.add_mutually_exclusive_group(required=True)
    reorder_group.add_argument(
        "--order", type=str, metavar="ORDER", help=_("New page order (e.g. '3,1,2,5,4')")
    )
    reorder_group.add_argument("--reverse", action="store_true", help=_("Reverse the page order"))


def _add_export_parsers(subparsers: argparse._SubParsersAction) -> None:
    input_help = _("Input PDF file (must have text layer)")
    odf_parser = _add_export_output_parser(
        subparsers,
        command="export-odf",
        command_help=_("Export OCR'd PDF as ODF document"),
        input_help=input_help,
        output_help=_("Output ODF file (default: same name as input with .odt)"),
    )
    odf_parser.add_argument(
        "--preserve-text-layout",
        action="store_true",
        help=_("Preserve Text Layout"),
    )
    _add_export_output_parser(
        subparsers,
        command="export-txt",
        command_help=_("Export OCR'd PDF as formatted text"),
        input_help=input_help,
        output_help=_("Output text file (default: same name as input with .txt)"),
    )
    md_parser = _add_export_output_parser(
        subparsers,
        command="export-md",
        command_help=_("Export OCR'd PDF as Markdown"),
        input_help=input_help,
        output_help=_("Output Markdown file (default: same name as input with .md)"),
    )
    md_parser.add_argument(
        "--front-matter",
        action="store_true",
        help=_("Prepend YAML front-matter (title, source, page count, date)."),
    )


def _add_export_output_parser(
    subparsers: argparse._SubParsersAction,
    command: str,
    command_help: str,
    input_help: str,
    output_help: str,
) -> argparse.ArgumentParser:
    export_parser = subparsers.add_parser(command, help=command_help)
    export_parser.add_argument("input", type=_absolute_path, help=input_help)
    export_parser.add_argument(
        "-o", "--output", type=_absolute_path, default=None, help=output_help
    )
    export_parser.add_argument(
        "--from-json",
        type=_absolute_path,
        default=None,
        metavar="FILE",
        help=_(
            "Export from structured OCR JSON written earlier by "
            "'ocr --sidecar-json', instead of reading the PDF text layer."
        ),
    )
    return export_parser


def _add_editor_parser(subparsers: argparse._SubParsersAction) -> None:
    edit_parser = subparsers.add_parser("edit", help=_("Open interactive GUI editor"))
    edit_parser.add_argument("input", type=_absolute_path, help=_("PDF file to edit"))
