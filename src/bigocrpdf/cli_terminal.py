"""Text the BigOcrPdf CLI writes to the terminal.

File names and strings read from documents or tools can hold escape
sequences that retitle the terminal, rewrite lines or set the clipboard, so
everything the CLI prints or logs passes through ``terminal_safe``.
"""

import logging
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


class TerminalSafeFormatter(logging.Formatter):
    """Log records whose message stays on one line, while a traceback or stack
    keeps its lines, each passed through ``terminal_safe``."""

    def formatMessage(self, record: logging.LogRecord) -> str:
        return terminal_safe(super().formatMessage(record))

    def formatException(self, ei) -> str:
        return _terminal_safe_lines(super().formatException(ei))

    def formatStack(self, stack_info: str) -> str:
        return _terminal_safe_lines(super().formatStack(stack_info))
