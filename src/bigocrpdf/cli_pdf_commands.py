"""PDF operation command implementations for the BigOcrPdf CLI."""

import argparse
import logging
import sys
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from bigocrpdf.cli_parser import _parse_page_list, _parse_page_order, _parse_ranges
from bigocrpdf.utils.i18n import _, ngettext

if TYPE_CHECKING:
    from bigocrpdf.services.pdf_operations import OperationResult


def _report(result: "OperationResult", output: Path) -> int:
    """Print what an operation did, or why it failed, and return the exit status."""
    if result.success:
        print(f"{result.message} → {output}")
        return 0
    print(_("Error: {message}").format(message=result.message), file=sys.stderr)
    return 1


def _cmd_split(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'split' command."""
    from bigocrpdf.services.pdf_operations import split_by_pages, split_by_ranges, split_by_size

    if args.pages is not None:
        result = split_by_pages(args.input, args.output, args.pages, prefix=args.prefix)
    elif args.size is not None:
        result = split_by_size(args.input, args.output, args.size, prefix=args.prefix)
    elif args.ranges:
        ranges = _parse_ranges(args.ranges)
        result = split_by_ranges(args.input, args.output, ranges, prefix=args.prefix)
    else:
        print(_("Error: specify --pages, --size, or --ranges"), file=sys.stderr)
        return 1

    pages = ngettext("{count} page", "{count} pages", result.total_pages).format(
        count=result.total_pages
    )
    print(
        ngettext(
            "Split into {count} part ({pages} in total)",
            "Split into {count} parts ({pages} in total)",
            result.parts,
        ).format(count=result.parts, pages=pages)
    )
    for f in result.output_files:
        print(f"  → {f}")
    return 0


def _cmd_merge(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'merge' command."""
    from bigocrpdf.services.pdf_operations import merge_pdfs

    return _report(merge_pdfs([str(p) for p in args.inputs], str(args.output)), args.output)


def _cmd_compress(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'compress' command."""
    from bigocrpdf.services.pdf_operations import compress_pdf

    result = compress_pdf(
        args.input,
        args.output,
        image_quality=args.quality,
        image_dpi=args.dpi,
    )
    return _report(result, args.output)


def _cmd_rotate(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'rotate' command."""
    from bigocrpdf.services.pdf_operations import get_pdf_info, rotate_pages

    if args.pages:
        pages = _parse_page_list(args.pages)
    else:
        info = get_pdf_info(args.input)
        pages = list(range(1, info.page_count + 1))

    return _report(rotate_pages(args.input, args.output, pages, args.angle), args.output)


def _cmd_delete(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'delete' command."""
    from bigocrpdf.services.pdf_operations import delete_pages

    pages = _parse_page_list(args.pages)
    return _report(delete_pages(args.input, args.output, pages), args.output)


def _cmd_extract(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'extract' command."""
    from bigocrpdf.services.pdf_operations import extract_pages

    pages = _parse_page_list(args.pages)
    return _report(extract_pages(args.input, args.output, pages), args.output)


def _cmd_insert(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'insert' command."""
    from bigocrpdf.services.pdf_operations import insert_pages

    source_pages = _parse_page_list(args.pages) if args.pages else None
    result = insert_pages(
        args.input,
        args.insert_from,
        args.output,
        at_page=args.at,
        source_pages=source_pages,
    )
    return _report(result, args.output)


def _cmd_reorder(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Handle the 'reorder' command."""
    from bigocrpdf.services.pdf_operations import reorder_pages, reverse_pages

    if args.reverse:
        result = reverse_pages(args.input, args.output)
    else:
        result = reorder_pages(args.input, args.output, _parse_page_order(args.order))
    return _report(result, args.output)


def _terminal_safe(text: str) -> str:
    """``text`` with control and format characters other than tab written as
    escapes, so a value read from a document cannot drive the terminal."""
    return "".join(
        char.encode("unicode_escape").decode("ascii")
        if char != "\t" and unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp"}
        else char
        for char in text
    )


def _cmd_info(args: argparse.Namespace, _logger: logging.Logger) -> int:
    """Handle the 'info' command."""
    from bigocrpdf.services.pdf_operations import get_pdf_info

    info = get_pdf_info(str(args.input))
    rows = [
        (_("File:"), str(info.path)),
        (_("Pages:"), str(info.page_count)),
        (
            _("Size:"),
            _("{megabytes:.2f} MB ({bytes:,} bytes)").format(
                megabytes=info.file_size_mb, bytes=info.file_size_bytes
            ),
        ),
        (_("Version:"), f"PDF {info.pdf_version}"),
        (_("Encrypted:"), _("Yes") if info.encrypted else _("No")),
    ]
    for label, value in (
        (_("Title:"), info.title),
        (_("Author:"), info.author),
        (_("Creator:"), info.creator),
    ):
        if value:
            rows.append((label, _terminal_safe(value)))
    width = max(len(label) for label, _value in rows)
    for label, value in rows:
        print(f"{label:<{width}} {value}")
    return 0
