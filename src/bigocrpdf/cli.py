"""BigOcrPdf CLI entry point."""

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from bigocrpdf import set_process_environment
from bigocrpdf.cli_editor_commands import _cmd_edit
from bigocrpdf.cli_export_commands import _cmd_export_md, _cmd_export_odf, _cmd_export_txt
from bigocrpdf.cli_ocr_commands import _cmd_ocr
from bigocrpdf.cli_parser import _parse_page_list, _parse_ranges, build_parser, check_arguments
from bigocrpdf.cli_pdf_commands import (
    _cmd_compress,
    _cmd_delete,
    _cmd_extract,
    _cmd_info,
    _cmd_insert,
    _cmd_merge,
    _cmd_reorder,
    _cmd_rotate,
    _cmd_split,
)
from bigocrpdf.cli_terminal import TerminalSafeFormatter, terminal_safe
from bigocrpdf.config import LOGGER_NAME
from bigocrpdf.utils.i18n import _

__all__ = ["_parse_page_list", "_parse_ranges", "build_parser", "main"]


def _exit_on_termination(signum: int, _frame) -> None:
    """End like Ctrl+C does, so a job stops its workers and removes its files."""
    raise SystemExit(128 + signum)


def _setup_environment() -> None:
    """Minimal setup without GTK dependencies."""
    from bigocrpdf.utils.i18n import setup_i18n

    setup_i18n()


def _input_files(args: argparse.Namespace) -> list[Path]:
    """The files the command reads, each of which must be a regular file."""
    named = [getattr(args, option, None) for option in ("input", "insert_from", "from_json")]
    return [*(path for path in named if path is not None), *getattr(args, "inputs", [])]


def _overwritten_document(args: argparse.Namespace) -> Path | None:
    """A file the command reads or publishes that a text or JSON output would replace.

    Commands writing a PDF over their own input stay valid: they publish
    atomically in the same format.
    """
    if args.command.startswith("export-"):
        written = args.output
        kept = _input_files(args)
    elif args.command == "ocr" and args.sidecar_json:
        written = Path(args.sidecar_json)
        kept = [*_input_files(args), args.output]
    else:
        return None
    if written is None:
        return None
    target = os.path.realpath(written)
    return next((path for path in kept if os.path.realpath(path) == target), None)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    set_process_environment()
    _setup_environment()
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _exit_on_termination)

    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    try:
        check_arguments(args)
    except ValueError as error:
        parser.error(str(error))

    # Other libraries log at WARNING unless --verbose; this program's own
    # progress shows at INFO.
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(
        TerminalSafeFormatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"
        )
    )
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        handlers=[log_handler],
        force=True,
    )
    for name in ("bigocrpdf", LOGGER_NAME):
        logging.getLogger(name).setLevel(logging.DEBUG if args.verbose else logging.INFO)
    logger = logging.getLogger("bigocrpdf.cli")

    for path in _input_files(args):
        if not path.exists():
            print(_("Error: {path} not found").format(path=terminal_safe(path)), file=sys.stderr)
            return 1
        if not path.is_file():
            print(
                _("Error: {path} is not a file").format(path=terminal_safe(path)), file=sys.stderr
            )
            return 1
    if (replaced := _overwritten_document(args)) is not None:
        print(
            _("Error: the output would replace {path}").format(path=terminal_safe(replaced)),
            file=sys.stderr,
        )
        return 1

    handlers = {
        "ocr": _cmd_ocr,
        "split": _cmd_split,
        "merge": _cmd_merge,
        "compress": _cmd_compress,
        "rotate": _cmd_rotate,
        "delete": _cmd_delete,
        "extract": _cmd_extract,
        "insert": _cmd_insert,
        "reorder": _cmd_reorder,
        "info": _cmd_info,
        "export-odf": _cmd_export_odf,
        "export-txt": _cmd_export_txt,
        "export-md": _cmd_export_md,
        "edit": _cmd_edit,
    }

    handler = handlers.get(args.command)
    if handler:
        try:
            return handler(args, logger)
        except KeyboardInterrupt:
            # Ctrl+C already unwound the job and removed its files; a traceback says nothing.
            return 128 + signal.SIGINT
        except Exception as e:
            logger.debug("Command failed", exc_info=True)
            print(_("Error: {message}").format(message=terminal_safe(e)), file=sys.stderr)
            return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
