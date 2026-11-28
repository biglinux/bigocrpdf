"""Text the BigOcrPdf CLI writes to the terminal.

File names and strings read from documents or tools can hold escape
sequences that retitle the terminal, rewrite lines or set the clipboard, so
everything the CLI prints or logs passes through ``terminal_safe``.
"""

import logging
import traceback
import unicodedata

# Control, format, line and paragraph separators, and the surrogates that
# stand for undecodable bytes in a file name, which a UTF-8 stream refuses.
_ESCAPED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})


def terminal_safe(text: object) -> str:
    """``text`` as one line with control and format characters other than tab
    written as escapes."""
    return "".join(
        char.encode("unicode_escape").decode("ascii")
        if char != "\t" and unicodedata.category(char) in _ESCAPED_CATEGORIES
        else char
        for char in str(text)
    )


def _terminal_safe_lines(text: str) -> str:
    return "\n".join(terminal_safe(line) for line in text.split("\n"))


def _traceback_lines(error: traceback.TracebackException) -> str:
    """The traceback with each exception's message on one escaped line, since a
    message can carry a file name or text read from a document."""
    text = ""
    if error.__cause__ is not None:
        text = _traceback_lines(error.__cause__) + (
            "\n\nThe above exception was the direct cause of the following exception:\n\n"
        )
    elif error.__context__ is not None and not error.__suppress_context__:
        text = _traceback_lines(error.__context__) + (
            "\n\nDuring handling of the above exception, another exception occurred:\n\n"
        )
    if error.stack:
        frames = "".join(error.stack.format()).rstrip("\n")
        text += "Traceback (most recent call last):\n" + _terminal_safe_lines(frames) + "\n"
    return text + terminal_safe("".join(error.format_exception_only()).rstrip("\n"))


class TerminalSafeFormatter(logging.Formatter):
    """Log records whose message stays on one line, while a traceback or stack
    keeps its lines, each passed through ``terminal_safe``."""

    def formatMessage(self, record: logging.LogRecord) -> str:
        return terminal_safe(super().formatMessage(record))

    def formatException(self, ei) -> str:
        error = ei[1]
        if error is None:  # logger.exception outside a handler
            return super().formatException(ei)
        return _traceback_lines(traceback.TracebackException.from_exception(error))

    def formatStack(self, stack_info: str) -> str:
        return _terminal_safe_lines(super().formatStack(stack_info))
