"""PDF assembly and merging utilities."""

import copy
import logging
import math
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, NamedTuple

import pikepdf

from bigocrpdf.services.ocr.config import OCRResult
from bigocrpdf.services.ocr.pdf_extractor import (
    OCR_INVISIBLE_GRAPHICS_STATE,
    TEXT_SHOW_OPERATORS,
    extract_content_streams,
    form_to_read,
    is_invisible_render_mode,
    is_ocr_invisible_graphics_state,
    may_hold_invisible_text,
    merge_page_fonts,
)
from bigocrpdf.services.ocr.renderer import (
    TextBox,
    line_run,
    place_text_box,
    snap_baselines,
    text_lines,
)
from bigocrpdf.services.ocr.rotation import inherited_rotation
from bigocrpdf.utils import pdf_utils
from bigocrpdf.utils.i18n import _, describe_error

logger = logging.getLogger(__name__)


def escape_pdf_text(text: str) -> str:
    """Escape text for inclusion in a PDF literal string."""
    text = text.replace("\\", "\\\\")
    text = text.replace("(", "\\(")
    text = text.replace(")", "\\)")

    # Replace common Unicode characters that fall outside latin-1
    _UNICODE_REPLACEMENTS = {
        "\u2014": "-",  # em dash
        "\u2013": "-",  # en dash
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2026": "...",  # ellipsis
        "\u2022": "*",  # bullet
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2015": "-",  # horizontal bar
        "\u2032": "'",  # prime
        "\u2033": '"',  # double prime
        "\u2212": "-",  # minus sign
        "\ufb01": "fi",  # fi ligature
        "\ufb02": "fl",  # fl ligature
        "\u200b": "",  # zero-width space
        "\u200c": "",  # zero-width non-joiner
        "\u200d": "",  # zero-width joiner
        "\ufeff": "",  # BOM / zero-width no-break space
    }
    for char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(char, replacement)

    return text


def _pdf_actual_text_operand(text: str) -> str:
    """Return an exact Unicode PDF string for marked-content /ActualText."""
    utf16_hex = ("\ufeff" + text).encode("utf-16-be").hex().upper()
    return f"<{utf16_hex}>"


def _pdf_font_placeholder_operand(text: str) -> str:
    """Return invisible Type1-compatible glyph text for a searchable ActualText span."""
    chars: list[str] = []
    for char in text:
        if char.isspace():
            chars.append(" ")
            continue
        try:
            char.encode("latin-1")
        except UnicodeEncodeError:
            chars.append("x")
        else:
            chars.append(char)
    placeholder = "".join(chars).strip() or "x"
    return f"({escape_pdf_text(placeholder)})"


def _emit_line_commands(line_boxes: list[TextBox]) -> list[str]:
    """Build BT/ET PDF commands for one text line, left to right."""
    run = line_run(line_boxes, "Helvetica")
    # PDF/A-2 accepts the unembedded Helvetica only for text drawn in render mode 3.
    return [
        f"{OCR_INVISIBLE_GRAPHICS_STATE} gs",
        "BT",
        "3 Tr",
        f"1 0 0 1 {run.x:.2f} {run.y:.2f} Tm",
        f"/FOcr {run.font_size:.1f} Tf",
        f"{run.horizontal_scale:.1f} Tz",
        f"/Span << /ActualText {_pdf_actual_text_operand(run.text)} >> BDC",
        f"{_pdf_font_placeholder_operand(run.text)} Tj",
        "EMC",
        "ET",
    ]


def create_text_layer_commands(
    ocr_results: list[OCRResult],
    img_x: float,
    img_y: float,
    img_height: float,
    scale_x: float,
    scale_y: float,
) -> list[str]:
    """Create PDF text layer commands for OCR results."""
    top_y = img_y + img_height
    boxes = [
        box
        for result in ocr_results
        if (box := place_text_box(result, scale_x, scale_y, img_x, top_y)) is not None
    ]
    if not boxes:
        return []

    snap_baselines(boxes)
    commands: list[str] = ["q"]
    for line_boxes in text_lines(boxes):
        commands.extend(_emit_line_commands(line_boxes))
    commands.append("Q")
    return commands


def append_text_to_page(pdf: pikepdf.Pdf, page: pikepdf.Page, text_commands: list[str]) -> None:
    """Append text layer commands to a PDF page."""
    if not text_commands:
        return

    # Ensure page has font resources
    if "/Resources" not in page:
        page["/Resources"] = pikepdf.Dictionary()
    if "/Font" not in page.Resources:
        page.Resources["/Font"] = pikepdf.Dictionary()
    if "/ExtGState" not in page.Resources:
        page.Resources["/ExtGState"] = pikepdf.Dictionary()

    # Add OCR font with unique name to avoid conflicts
    if "/FOcr" not in page.Resources.Font:
        page.Resources.Font["/FOcr"] = pikepdf.Dictionary(
            {
                "/Type": pikepdf.Name("/Font"),
                "/Subtype": pikepdf.Name("/Type1"),
                "/BaseFont": pikepdf.Name("/Helvetica"),
                "/Encoding": pikepdf.Name("/WinAnsiEncoding"),
            }
        )
    if OCR_INVISIBLE_GRAPHICS_STATE not in page.Resources.ExtGState:
        page.Resources.ExtGState[OCR_INVISIBLE_GRAPHICS_STATE] = pikepdf.Dictionary(
            {
                "/Type": pikepdf.Name("/ExtGState"),
                "/CA": 0,
                "/ca": 0,
            }
        )

    text_content = "\n".join(text_commands)
    new_stream = pikepdf.Stream(pdf, text_content.encode("latin-1", errors="replace"))
    contents = page.get("/Contents")
    if contents is None or _content_stream_is_empty(contents):
        page["/Contents"] = new_stream
        return

    # The existing content runs inside q/Q, so the transform and state it
    # leaves never reach the text. A Q it has no q for would pop ours, and a
    # q it never closes would outlast ours: each gets a q before or a Q after.
    unmatched_restores, depth = _graphics_state_balance(page)
    saves = 1 + unmatched_restores
    page["/Contents"] = pikepdf.Array(
        [
            pikepdf.Stream(pdf, b"q\n" * saves),
            *(contents if isinstance(contents, pikepdf.Array) else [contents]),
            pikepdf.Stream(pdf, b"\nQ" * (saves + depth) + b"\n"),
            new_stream,
        ]
    )


def _graphics_state_balance(page: pikepdf.Page) -> tuple[int, int]:
    """The count of Q in the page's content with no q before it, and the
    content's q count less its Q count."""
    depth = lowest = 0
    try:
        operations = pikepdf.parse_content_stream(page, "q Q")
    except pikepdf.PdfError:
        # Content qpdf cannot tokenize gets the plain q/Q wrap.
        return 0, 0
    for _operands, operator in operations:
        depth += 1 if str(operator) == "q" else -1
        lowest = min(lowest, depth)
    return -lowest, depth


class DisplayFrame(NamedTuple):
    """A page as a viewer shows it, with its origin at the lower left."""

    rotation: int
    """The clockwise turn /Rotate gives the MediaBox, in degrees."""
    to_user: pikepdf.Matrix
    """Takes the frame's coordinates to the page's user space."""
    width: float
    height: float


def page_display_frame(page: pikepdf.Page) -> DisplayFrame:
    """The frame a page is shown in; a /Rotate that is not a quarter turn
    counts as the nearest one, as extract_page_rotations reads it."""
    x0, y0, x1, y1 = (float(value) for value in page.mediabox)
    width, height = x1 - x0, y1 - y0
    rotation = round(inherited_rotation(page) / 90) * 90 % 360
    if rotation == 90:
        return DisplayFrame(rotation, pikepdf.Matrix(0, 1, -1, 0, x1, y0), height, width)
    if rotation == 180:
        return DisplayFrame(rotation, pikepdf.Matrix(-1, 0, 0, -1, x1, y1), width, height)
    if rotation == 270:
        return DisplayFrame(rotation, pikepdf.Matrix(0, -1, 1, 0, x0, y1), height, width)
    return DisplayFrame(rotation, pikepdf.Matrix(1, 0, 0, 1, x0, y0), width, height)


def in_display_frame(frame: DisplayFrame, text_commands: list[str]) -> list[str]:
    """Text commands laid out in ``frame``, wrapped to draw in user space."""
    if not text_commands:
        return []
    return ["q", f"{frame.to_user.encode().decode()} cm", *text_commands, "Q"]


def _content_stream_is_empty(contents) -> bool:
    if isinstance(contents, pikepdf.Array):
        return all(_content_stream_is_empty(stream) for stream in contents)
    try:
        return not contents.read_bytes().strip()
    except (AttributeError, pikepdf.PdfError):
        return False


def _collect_q_group(ops: list[Any], start: int) -> tuple[list[Any], int]:
    """Collect a full q...Q graphics state group from the ops list."""
    group: list[Any] = [ops[start]]
    depth = 1
    j = start + 1
    while j < len(ops) and depth > 0:
        group.append(ops[j])
        g_op = str(ops[j][1])
        if g_op == "q":
            depth += 1
        elif g_op == "Q":
            depth -= 1
        j += 1
    return group, j


# Operators that put marks on the page other than text.
_PAINTING_OPERATORS = frozenset(
    {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "sh", "Do", "INLINE IMAGE"}
)
# Operators whose effect ends with the text object; whatever else a removed
# block sets (text state, graphics state, color) still holds after it.
_TEXT_OBJECT_OPERATORS = frozenset(
    {"BT", "ET", "Td", "TD", "Tm", "T*", "BMC", "BDC", "EMC", "MP", "DP"} | TEXT_SHOW_OPERATORS
)


def _is_invisible_text_group(group: list[Any], invisible_forms: frozenset[str]) -> bool:
    """Whether a q/Q group or BT/ET block draws invisible text and nothing else;
    drawing one of ``invisible_forms`` counts as invisible text."""
    has_invisible_text = False
    render_mode_is_invisible = False
    graphics_state_is_invisible = False
    saved_states: list[tuple[bool, bool]] = []

    for operands, operator in group:
        op = str(operator)
        if op == "q":
            saved_states.append((render_mode_is_invisible, graphics_state_is_invisible))
        elif op == "Q" and saved_states:
            render_mode_is_invisible, graphics_state_is_invisible = saved_states.pop()
        elif op == "gs":
            graphics_state_is_invisible = is_ocr_invisible_graphics_state(operands)
        elif op == "Tr" and operands:
            render_mode_is_invisible = is_invisible_render_mode(operands)
        elif op in TEXT_SHOW_OPERATORS:
            if not (render_mode_is_invisible or graphics_state_is_invisible):
                return False
            has_invisible_text = True
        elif op == "Do" and operands and str(operands[0]) in invisible_forms:
            has_invisible_text = True
        elif op in _PAINTING_OPERATORS:
            return False

    return has_invisible_text


def _collect_bt_block(ops: list[Any], start: int) -> tuple[list[Any], int]:
    """Collect a top-level BT...ET text block.

    Returns:
        (block_ops, end_index) where end_index is the position after the block.
    """
    group: list[Any] = [ops[start]]
    j = start + 1
    while j < len(ops) and str(ops[j][1]) != "ET":
        group.append(ops[j])
        j += 1
    if j < len(ops):
        group.append(ops[j])
        j += 1
    return group, j


def _state_left_by_text_block(block: list[Any]) -> list[Any]:
    """The operators of a removed text block whose settings outlive it."""
    kept: list[Any] = []
    for operands, operator in block:
        op = str(operator)
        if op == '"' and len(operands) == 3:
            # aw ac string " sets the word and character spacing it draws with.
            kept.append(([operands[0]], pikepdf.Operator("Tw")))
            kept.append(([operands[1]], pikepdf.Operator("Tc")))
        elif op not in _TEXT_OBJECT_OPERATORS:
            kept.append((operands, operator))
    return kept


def strip_invisible_text(
    page: pikepdf.Page, pdf: pikepdf.Pdf, regions: Sequence[pikepdf.Rectangle] | None = None
) -> int:
    """Remove the invisible text an earlier OCR pass left on the page, in its
    content and in the forms it draws, as deep as page_has_ocr_text reads them.

    Only q/Q groups and text objects that draw invisible text and nothing
    else go, so images and visible text stay. With ``regions``, rectangles in
    the page's user space, only those whose every shown string has its middle
    inside one of them go: the text over the images read again, not the text
    over the others. A form that loses text is copied for this page, so any
    other drawing of it keeps its text.

    Returns the number of groups and text objects removed.
    """
    strip = _InvisibleTextStrip(pdf, regions)
    try:
        content, resources, removed = strip.drawing(
            page, page.obj.get("/Resources"), pikepdf.Matrix(), 0
        )
    except pikepdf.PdfError:
        return 0
    if content is not None:
        page["/Contents"] = pikepdf.Stream(pdf, content)
    if resources is not None:
        page.obj["/Resources"] = resources
    return removed


def _may_draw_invisible_text(drawing: pikepdf.Page | pikepdf.Stream) -> bool:
    """Whether a page's or form's own content may draw invisible text."""
    if isinstance(drawing, pikepdf.Stream):
        streams = [drawing]
    else:
        contents = drawing.get("/Contents")
        if contents is None:
            return False
        streams = list(contents) if isinstance(contents, pikepdf.Array) else [contents]
    try:
        return any(may_hold_invisible_text(stream.read_bytes()) for stream in streams)
    except pikepdf.PdfError:
        return True


def _invisible_text_forms(xobjects: pikepdf.Dictionary | None) -> frozenset[str]:
    """The names of the forms that draw invisible text and nothing else, as
    another OCR tool grafts its text layer."""
    names: set[str] = set()
    for name, xobject in (xobjects or {}).items():
        if not _is_form(xobject):
            continue
        try:
            if may_hold_invisible_text(xobject.read_bytes()) and _is_invisible_text_group(
                list(pikepdf.parse_content_stream(xobject)), frozenset()
            ):
                names.add(name)
        except pikepdf.PdfError:
            # A form qpdf cannot read stays drawn.
            continue
    return frozenset(names)


def _is_form(xobject: object) -> bool:
    return isinstance(xobject, pikepdf.Stream) and xobject.get("/Subtype") == pikepdf.Name.Form


def _form_matrix(form: pikepdf.Object) -> pikepdf.Matrix:
    """The form's /Matrix, from form space to the space that draws it."""
    matrix = _numbers(form.get("/Matrix", []))
    return pikepdf.Matrix(*matrix) if len(matrix) == 6 else pikepdf.Matrix()


@dataclass
class _InvisibleTextStrip:
    """One page's removal of invisible text, through the forms it draws."""

    pdf: pikepdf.Pdf
    regions: Sequence[pikepdf.Rectangle] | None
    read_forms: set[tuple[int, int]] = field(default_factory=set)

    def drawing(
        self,
        drawing: pikepdf.Page | pikepdf.Stream,
        resources: object,
        ctm: pikepdf.Matrix,
        depth: int,
    ) -> tuple[bytes | None, pikepdf.Dictionary | None, int]:
        """A page's or form's content and resources without its invisible
        text, each None when unchanged, and the count of groups removed."""
        scope = _StripScope(self, resources, depth)
        if not (scope.draws_forms or _may_draw_invisible_text(drawing)):
            return None, None, 0
        ops = list(pikepdf.parse_content_stream(drawing))
        filtered, removed = _filter_invisible_text_ops(ops, scope, ctm)
        content = pikepdf.unparse_content_stream(filtered) if removed else None
        return content, scope.rewritten_resources(), removed + scope.removed_in_forms


class _StripScope:
    """What removing invisible text from one page or form goes by."""

    def __init__(self, strip: _InvisibleTextStrip | None, resources: object, depth: int) -> None:
        self.strip = strip
        self.regions = strip.regions if strip is not None else None
        self.resources = resources if isinstance(resources, pikepdf.Dictionary) else None
        self.depth = depth
        xobjects = self.resources.get("/XObject") if self.resources is not None else None
        self.xobjects = xobjects if isinstance(xobjects, pikepdf.Dictionary) else None
        self.invisible_forms = _invisible_text_forms(self.xobjects)
        self.draws_forms = any(_is_form(xobject) for xobject in (self.xobjects or {}).values())
        self.rewritten: dict[str, pikepdf.Stream] = {}
        self.removed_in_forms = 0

    def removes(self, group: list[Any], ctm: pikepdf.Matrix) -> bool:
        """Whether ``group``, drawn under ``ctm``, is invisible text to remove."""
        if not _is_invisible_text_group(group, self.invisible_forms):
            return False
        if self.regions is None:
            return True
        middles = list(self._shown_middles(group, ctm))
        return bool(middles) and all(
            any(r.llx <= x <= r.urx and r.lly <= y <= r.ury for r in self.regions)
            for x, y in middles
        )

    def strip_form(self, operands: list[Any], ctm: pikepdf.Matrix) -> None:
        """Strip the form a Do draws under ``ctm`` into a copy drawn in its place."""
        if self.strip is None:
            return
        drawn = form_to_read(self.resources, operands, self.strip.read_forms, self.depth)
        if drawn is None:
            return
        form, form_resources = drawn
        try:
            content, resources, removed = self.strip.drawing(
                form, form_resources, _form_matrix(form) @ ctm, self.depth + 1
            )
        except pikepdf.PdfError:
            # A form qpdf cannot read stays drawn as it is.
            return
        if content is None and resources is None:
            return
        copy = pikepdf.Stream(self.strip.pdf, form.read_bytes() if content is None else content)
        for key, value in form.items():
            if key not in ("/Length", "/Filter", "/DecodeParms"):
                copy[key] = value
        if resources is not None:
            copy.Resources = resources
        self.rewritten[str(operands[0])] = copy
        self.removed_in_forms += removed

    def rewritten_resources(self) -> pikepdf.Dictionary | None:
        """The resources drawing the rewritten forms in place of the originals."""
        if not self.rewritten or self.resources is None or self.xobjects is None:
            return None
        xobjects = pikepdf.Dictionary(dict(self.xobjects.items()))
        for name, form in self.rewritten.items():
            xobjects[name] = form
        resources = pikepdf.Dictionary(dict(self.resources.items()))
        resources.XObject = xobjects
        return resources

    def _shown_middles(self, ops: list[Any], ctm: pikepdf.Matrix) -> Iterator[tuple[float, float]]:
        """About where the middle of each string ``ops`` show lies, in user space."""
        saved: list[pikepdf.Matrix] = []
        line = pikepdf.Matrix()
        size, scale, leading, rise = 0.0, 1.0, 0.0, 0.0
        for operands, operator in ops:
            op = str(operator)
            numbers = _numbers(operands)
            if op == "q":
                saved.append(ctm)
            elif op == "Q" and saved:
                ctm = saved.pop()
            elif op == "cm" and len(numbers) == 6:
                ctm = pikepdf.Matrix(*numbers) @ ctm
            elif op == "BT":
                line = pikepdf.Matrix()
            elif op == "Tm" and len(numbers) == 6:
                line = pikepdf.Matrix(*numbers)
            elif op in ("Td", "TD") and len(numbers) == 2:
                if op == "TD":
                    leading = -numbers[1]
                line = line.translated(*numbers)
            elif op in ("T*", "'", '"'):
                line = line.translated(0, -leading)
            elif op == "Tf" and (font_size := _numbers(operands[1:2])):
                size = font_size[0]
            elif op == "Tz" and len(numbers) == 1:
                scale = numbers[0] / 100
            elif op == "TL" and len(numbers) == 1:
                leading = numbers[0]
            elif op == "Ts" and len(numbers) == 1:
                rise = numbers[0]
            elif op == "Do" and operands and str(operands[0]) in self.invisible_forms:
                # An invisible form is one of the drawing's XObjects.
                form = (self.xobjects or {})[str(operands[0])]
                form_ops = list(pikepdf.parse_content_stream(form))
                yield from self._shown_middles(form_ops, _form_matrix(form) @ ctm)
            if op in TEXT_SHOW_OPERATORS:
                middle = (_shown_em(operands, op) / 2 * size * scale, _INK_MIDDLE_EM * size + rise)
                yield (line @ ctm).transform(middle)


# A glyph is about half an em wide, and its ink's middle about a third of an em
# above the baseline: enough to tell which image a shown string lies over.
_GLYPH_EM = 0.5
_INK_MIDDLE_EM = 0.35


def _numbers(operands: Any) -> list[float]:
    """The operands as numbers, or none when one is not a number."""
    try:
        return [float(operand) for operand in operands]
    except (TypeError, ValueError):
        return []


def _shown_em(operands: list[Any], op: str) -> float:
    """About how far, in em, a text-showing operator advances."""
    shown = operands[-1] if operands else None
    pieces = list(shown) if op == "TJ" and isinstance(shown, pikepdf.Array) else [shown]
    em = 0.0
    for piece in pieces:
        if isinstance(piece, pikepdf.String):
            em += len(bytes(piece)) * _GLYPH_EM
        elif adjustment := _numbers([piece]):
            # A TJ number moves the next glyph back by thousandths of an em.
            em -= adjustment[0] / 1000
    return em


def _filter_invisible_text_ops(
    ops: list[Any],
    scope: _StripScope | None = None,
    ctm: pikepdf.Matrix | None = None,
    *,
    text_objects: bool = True,
) -> tuple[list[Any], int]:
    """``ops`` without their invisible text groups, as deep as q/Q nests them,
    and the count removed; the forms they draw are stripped into ``scope``.

    A text object goes only where ``text_objects`` says one is an OCR layer's:
    at the top of a drawing and inside a group of invisible text. Beside the
    marks of a group that also paints, it stays.
    """
    if scope is None:
        scope = _StripScope(None, None, 0)
    if ctm is None:
        ctm = pikepdf.Matrix()
    filtered: list[Any] = []
    removed = 0
    i = 0

    while i < len(ops):
        operands, operator = ops[i]
        op = str(operator)

        if op == "q":
            group, i = _collect_q_group(ops, i)
            if scope.removes(group, ctm):
                removed += 1
                continue
            closed = len(group) > 1 and str(group[-1][1]) == "Q"
            inner, inner_removed = _filter_invisible_text_ops(
                group[1:-1] if closed else group[1:],
                scope,
                ctm,
                text_objects=_is_invisible_text_group(group, scope.invisible_forms),
            )
            filtered.extend([group[0], *inner, *group[-1:]] if closed else [group[0], *inner])
            removed += inner_removed

        elif op == "BT":
            group, i = _collect_bt_block(ops, i)
            if text_objects and scope.removes(group, ctm):
                removed += 1
                filtered.extend(_state_left_by_text_block(group))
                continue
            filtered.extend(group)

        else:
            numbers = _numbers(operands) if op == "cm" else []
            if len(numbers) == 6:
                ctm = pikepdf.Matrix(*numbers) @ ctm
            elif op == "Do":
                scope.strip_form(operands, ctm)
            filtered.append(ops[i])
            i += 1

    return filtered, removed


# A font is selected by "/Name size Tf". Only that operator is rewritten: the
# same token elsewhere (a marked-content property, an inline image key)
# names something else entirely.
_FONT_SELECT_RE = re.compile(rb"(/[^\s/\[\]<>(){}]+)(\s+[\d.+-]+\s+Tf)")


def _rename_stream_fonts(
    stream: pikepdf.Stream, renames: dict[str, str], pdf: pikepdf.Pdf
) -> pikepdf.Stream:
    """Point a text-layer stream at the font names it was actually filed under."""
    encoded = {name.encode("ascii"): new.encode("ascii") for name, new in renames.items()}

    def substitute(match: re.Match[bytes]) -> bytes:
        return encoded.get(match.group(1), match.group(1)) + match.group(2)

    data = stream.read_bytes()
    renamed = _FONT_SELECT_RE.sub(substitute, data)
    return stream if renamed == data else pikepdf.Stream(pdf, renamed)


class PageAction(Enum):
    """What the merge does with one page of the original."""

    KEEP = auto()
    """The page stays as it is, any earlier OCR layer included."""
    OVERLAY = auto()
    """The new text goes under the page's content, replacing an earlier OCR layer."""
    REDRAW = auto()
    """The page draws the text layer's page: the processed image and its text."""


@dataclass(frozen=True)
class PagePlan:
    """The pipeline's decision for one page, which the merge carries out.

    OVERLAY is planned only for a page whose new text exists, so an earlier
    OCR layer is never removed for nothing.
    """

    action: PageAction
    annotation_map: pikepdf.Matrix | None = None
    """REDRAW: maps the original page's user space onto the redrawn page's,
    and its annotations with it; None drops them, since no affine map follows
    the correction that moved the pixels."""


KEEP_PAGE = PagePlan(PageAction.KEEP)


def merge_single_page(
    orig_page: pikepdf.Page,
    text_page: pikepdf.Page,
    original_pdf: pikepdf.Pdf,
    page_num: int,
) -> None:
    """Put the text layer page's text under an original page's content,
    removing the page's earlier invisible OCR text first.

    The original page keeps its own content streams and XObjects (images) intact.

    Args:
        orig_page: Original PDF page
        text_page: Text layer PDF page
        original_pdf: Original PDF for copying foreign objects
        page_num: Page number (0-indexed) for logging
    """
    stripped = strip_invisible_text(orig_page, original_pdf)
    if stripped:
        logger.debug(f"Page {page_num + 1}: stripped {stripped} old OCR text blocks")

    # Extract text layer content streams and copy as foreign objects
    text_streams = extract_content_streams(text_page["/Contents"], original_pdf, copy_foreign=True)

    # Get original content streams (don't copy, they're already in this PDF)
    orig_streams = extract_content_streams(
        orig_page.get("/Contents", []), original_pdf, copy_foreign=False
    )

    # Copy fonts from text layer to original page resources
    text_resources = text_page.get("/Resources")
    if isinstance(text_resources, pikepdf.Dictionary):
        renames = merge_page_fonts(orig_page, text_resources, original_pdf)
        if renames:
            text_streams = [_rename_stream_fonts(s, renames, original_pdf) for s in text_streams]

    # The text layer goes underneath the original content; q/Q keeps the state
    # it leaves (font, leading, matrix) from reaching that content. Its page
    # starts at (0, 0), the original's at its MediaBox's lower-left corner.
    x0, y0 = float(orig_page.mediabox[0]), float(orig_page.mediabox[1])
    origin = f"1 0 0 1 {x0:g} {y0:g} cm\n" if (x0, y0) != (0, 0) else ""
    orig_page["/Contents"] = pikepdf.Array(
        [
            pikepdf.Stream(original_pdf, f"q\n{origin}".encode()),
            *text_streams,
            pikepdf.Stream(original_pdf, b"\nQ\n"),
            *orig_streams,
        ]
    )

    logger.debug(
        f"Page {page_num + 1}: merged {len(text_streams)} text streams "
        f"with {len(orig_streams)} original streams"
    )


def _redraw_page(
    orig_page: pikepdf.Page,
    text_page: pikepdf.Page,
    original_pdf: pikepdf.Pdf,
    text_layer_pdf: pikepdf.Pdf,
    annotation_map: pikepdf.Matrix | None,
) -> None:
    """Make the original page draw the standalone text-layer page instead.

    The page object stays: outlines, links and the structure tree point at it,
    and a page swapped for a copy would leave them on the old object, which
    the writer then keeps whole, images included. The text page is sized in
    the original's units, so the page keeps its /UserUnit.
    """
    page = orig_page.obj
    annotations = page.get("/Annots") if annotation_map is not None else None
    user_unit = page.get("/UserUnit")
    drawing = pikepdf.Dictionary(
        {key: value for key, value in text_page.obj.items() if key != "/Parent"}
    )
    copied = original_pdf.copy_foreign(text_layer_pdf.make_indirect(drawing))
    for key in list(page.keys()):
        if key != "/Parent":
            del page[key]
    for key, value in copied.items():
        page[key] = value
    if user_unit is not None:
        page.UserUnit = user_unit
    if isinstance(annotations, pikepdf.Array) and annotation_map is not None:
        page.Annots = _mapped_annotations(annotations, annotation_map)


# Annotation entries holding page coordinates as x y pairs (ISO 32000-2, 12.5.6).
_ANNOTATION_POINT_KEYS = ("/QuadPoints", "/Vertices", "/L", "/CL")
# Annotation flag: the appearance keeps its orientation when the page turns.
_NO_ROTATE_FLAG = 16
_QUARTER_TURNS = {
    90: pikepdf.Matrix(0, 1, -1, 0, 0, 0),
    180: pikepdf.Matrix(-1, 0, 0, -1, 0, 0),
    270: pikepdf.Matrix(0, -1, 1, 0, 0, 0),
}


def _mapped_annotations(annotations: pikepdf.Array, matrix: pikepdf.Matrix) -> pikepdf.Array:
    """The annotations with their page coordinates moved through ``matrix``,
    a quarter turn of the page turning their appearance as well; one whose
    coordinates are not numbers is left out."""
    degrees = round(math.degrees(math.atan2(matrix.b, matrix.a))) % 360
    turn = _QUARTER_TURNS.get(degrees)
    mapped = pikepdf.Array()
    for annotation in annotations:
        if not isinstance(annotation, pikepdf.Dictionary):
            continue
        try:
            _map_annotation(annotation, matrix, turn)
        except (TypeError, ValueError):
            logger.warning("Dropping an annotation whose coordinates are not numbers")
            continue
        mapped.append(annotation)
    return mapped


def _map_annotation(
    annotation: pikepdf.Dictionary, matrix: pikepdf.Matrix, turn: pikepdf.Matrix | None
) -> None:
    rect = annotation.get("/Rect")
    if isinstance(rect, pikepdf.Array) and len(rect) == 4:
        annotation.Rect = matrix.transform(pikepdf.Rectangle(rect)).as_array()
    for key in _ANNOTATION_POINT_KEYS:
        if key in annotation:
            annotation[key] = _mapped_points(annotation[key], matrix)
    ink = annotation.get("/InkList")
    if isinstance(ink, pikepdf.Array):
        annotation.InkList = pikepdf.Array(_mapped_points(path, matrix) for path in ink)
    flags = annotation.get("/F", 0)
    if turn is not None and not (isinstance(flags, int) and flags & _NO_ROTATE_FLAG):
        _turn_appearances(annotation, turn)


def _mapped_points(points: object, matrix: pikepdf.Matrix) -> object:
    """An array of x y pairs moved through ``matrix``; anything else as it is."""
    if not isinstance(points, pikepdf.Array) or len(points) % 2:
        return points
    values = [float(value) for value in points]
    return pikepdf.Array(
        coordinate
        for x, y in zip(values[::2], values[1::2], strict=True)
        for coordinate in matrix.transform((x, y))
    )


def _turn_appearances(annotation: pikepdf.Dictionary, turn: pikepdf.Matrix) -> None:
    """Turn the annotation's appearance streams with its page, in copies:
    another annotation may draw the same ones."""
    appearances = annotation.get("/AP")
    if not isinstance(appearances, pikepdf.Dictionary):
        return
    turned = pikepdf.Dictionary()
    for key, entry in appearances.items():
        if isinstance(entry, pikepdf.Stream):
            turned[key] = _turned_appearance(entry, turn)
        elif isinstance(entry, pikepdf.Dictionary):
            # One appearance per state, as a check box has.
            turned[key] = pikepdf.Dictionary(
                {
                    state: _turned_appearance(stream, turn)
                    if isinstance(stream, pikepdf.Stream)
                    else stream
                    for state, stream in entry.items()
                }
            )
        else:
            turned[key] = entry
    annotation.AP = turned


def _turned_appearance(stream: pikepdf.Stream, turn: pikepdf.Matrix) -> pikepdf.Stream:
    turned = copy.copy(stream)
    matrix = stream.get("/Matrix")
    form_matrix = pikepdf.Matrix(matrix) if isinstance(matrix, pikepdf.Array) else pikepdf.Matrix()
    turned.Matrix = (form_matrix @ turn).as_array()
    return turned


def merge_text_layer(
    original_pdf_path: Path,
    text_layer_pdf_path: Path,
    output_pdf_path: Path,
    plans: list[PagePlan],
) -> dict[int, str]:
    """Write the original PDF with each page merged as its plan says.

    Args:
        original_pdf_path: Path to original PDF
        text_layer_pdf_path: Path to the text layer PDF, one page per original
            page; a page to redraw holds its processed image
        output_pdf_path: Path for merged output PDF
        plans: One plan per page

    Returns:
        The pages, numbered from 1, left without their text layer, and why.
    """
    unmerged: dict[int, str] = {}

    with (
        pikepdf.open(original_pdf_path) as original,
        pikepdf.open(text_layer_pdf_path) as text_layer,
    ):
        pages = zip(original.pages, text_layer.pages, plans, strict=True)
        for i, (orig_page, text_page, plan) in enumerate(pages):
            if plan.action is PageAction.REDRAW:
                _redraw_page(orig_page, text_page, original, text_layer, plan.annotation_map)
            elif plan.action is PageAction.OVERLAY:
                try:
                    merge_single_page(orig_page, text_page, original, i)
                except (pikepdf.PikepdfError, ValueError):
                    logger.warning(f"Failed to merge text layer for page {i + 1}", exc_info=True)
                    unmerged[i + 1] = _("the text layer could not be added")

        counts = Counter(plan.action.name.lower() for plan in plans)
        logger.info(f"Merged text layer, pages by action: {dict(counts)}")
        original.save(
            output_pdf_path,
            object_stream_mode=pikepdf.ObjectStreamMode.preserve,
            stream_decode_level=pikepdf.StreamDecodeLevel.none,
            compress_streams=True,
        )

    return unmerged


_EMBEDDED_FONT_PROGRAMS = ("/FontFile", "/FontFile2", "/FontFile3")
_PDFA_CONTENT_OPERATORS = "q Q Tr Tf Tj TJ ' \" k K cs CS"
# Text in this render mode is never drawn, so PDF/A-2 lets its font stay out of the file.
_INVISIBLE_TEXT_MODE = 3


def _dictionary(value: object) -> pikepdf.Dictionary:
    """``value`` when it is a dictionary; an entry of another type holds nothing."""
    return value if isinstance(value, pikepdf.Dictionary) else pikepdf.Dictionary()


def _font_is_embedded(font: object) -> bool:
    """Whether the font's program is in the file; a Type 3 font draws its glyphs itself."""
    font = _dictionary(font)
    subtype = font.get("/Subtype")
    if subtype == pikepdf.Name.Type3:
        return True
    if subtype == pikepdf.Name.Type0:
        descendants = font.get("/DescendantFonts")
        if not isinstance(descendants, pikepdf.Array) or len(descendants) == 0:
            return False
        font = _dictionary(descendants[0])
    descriptor = _dictionary(font.get("/FontDescriptor"))
    return any(key in descriptor for key in _EMBEDDED_FONT_PROGRAMS)


def _is_device_cmyk(color_space: object) -> bool:
    """Whether a color space paints in DeviceCMYK, directly or through its base."""
    # A valid space nests at most a pattern, an index and an alternate deep; a
    # deeper or cyclic one is malformed.
    for _depth in range(4):
        if not isinstance(color_space, pikepdf.Array) or len(color_space) < 2:
            break
        family = color_space[0]
        if family in (pikepdf.Name.Indexed, pikepdf.Name.Pattern):
            color_space = color_space[1]
        elif family in (pikepdf.Name.Separation, pikepdf.Name.DeviceN) and len(color_space) > 2:
            color_space = color_space[2]
        else:
            return False
    return isinstance(color_space, pikepdf.Name) and color_space == pikepdf.Name.DeviceCMYK


def _content_obstacle(
    drawing: pikepdf.Page | pikepdf.Stream, resources: pikepdf.Dictionary
) -> str | None:
    """Why one page or form's own content keeps the file from PDF/A-2b with an
    sRGB intent: DeviceCMYK color, or visible text in a font whose program is
    not in its resources."""
    not_cmyk = _("it uses CMYK colors without a CMYK color profile")
    if any(_is_device_cmyk(space) for space in _dictionary(resources.get("/ColorSpace")).values()):
        return not_cmyk
    fonts = _dictionary(resources.get("/Font"))
    embedded = {name for name, font in fonts.items() if _font_is_embedded(font)}
    mode, font, saved = 0, None, []
    for operands, operator in pikepdf.parse_content_stream(drawing, _PDFA_CONTENT_OPERATORS):
        name = str(operator)
        if name == "q":
            saved.append((mode, font))
        elif name == "Q":
            if saved:
                mode, font = saved.pop()
        elif name in ("k", "K"):
            return not_cmyk
        elif not operands:
            # Every other filtered operator takes an operand; a text show
            # without one draws nothing.
            continue
        elif name == "Tr":
            mode = operands[0]
        elif name == "Tf":
            font = str(operands[0])
        elif name in ("cs", "CS"):
            if operands[0] == pikepdf.Name.DeviceCMYK:
                return not_cmyk
        elif mode != _INVISIBLE_TEXT_MODE and font not in embedded:
            return _("it uses fonts that are not embedded")
    return None


def _drawing_obstacle(page: pikepdf.Page, checked: set[tuple[int, int]]) -> str | None:
    """Why a page keeps the file from PDF/A-2b with an sRGB intent, looking
    into the forms, tiling patterns and annotation appearances it draws, each
    checked once in the file."""
    pending: list[tuple[pikepdf.Page | pikepdf.Stream, object]] = [(page, page.resources)]
    annotations = page.obj.get("/Annots")
    for annotation in annotations if isinstance(annotations, pikepdf.Array) else []:
        appearance = _dictionary(_dictionary(annotation).get("/AP")).get("/N")
        # The normal appearance is one stream, or one stream per state.
        states = [appearance, *_dictionary(appearance).values()]
        pending += [(state, None) for state in states if isinstance(state, pikepdf.Stream)]
    while pending:
        drawing, resources = pending.pop()
        if isinstance(drawing, pikepdf.Stream):
            if drawing.objgen in checked:
                continue
            checked.add(drawing.objgen)
            if drawing.get("/Subtype") == pikepdf.Name.Image:
                if _is_device_cmyk(drawing.get("/ColorSpace")):
                    return _("it uses CMYK colors without a CMYK color profile")
                continue
            # A form without its own resources uses those of what draws it.
            resources = drawing.get("/Resources", resources)
        resources = _dictionary(resources)
        if obstacle := _content_obstacle(drawing, resources):
            return obstacle
        drawn = [
            *_dictionary(resources.get("/XObject")).values(),
            *_dictionary(resources.get("/Pattern")).values(),
        ]
        pending += [(item, resources) for item in drawn if isinstance(item, pikepdf.Stream)]
    return None


def _object_obstacle(pdf: pikepdf.Pdf) -> str | None:
    """JavaScript or an embedded file anywhere in the file, which PDF/A-2b forbids."""
    pending: list[pikepdf.Object] = list(pdf.objects)
    while pending:
        item = pending.pop()
        if isinstance(item, pikepdf.Array):
            children = list(item)
        elif isinstance(item, (pikepdf.Dictionary, pikepdf.Stream)):
            if "/JS" in item or item.get("/S") == pikepdf.Name.JavaScript:
                return _("it contains JavaScript")
            if "/EF" in item:
                return _("it contains embedded files")
            children = list(item.values())
        else:
            continue
        # An indirect child is one of pdf.objects itself.
        pending.extend(
            child
            for child in children
            if isinstance(child, (pikepdf.Array, pikepdf.Dictionary)) and not child.is_indirect
        )
    return None


def _pdfa_obstacle(pdf: pikepdf.Pdf) -> str | None:
    """Why ``pdf`` cannot be declared PDF/A-2b, or None.

    Checks the rules adding the claim and the sRGB intent cannot meet by
    itself; it is not a validator.
    """
    if pdf.is_encrypted:
        return _("it is encrypted")
    intents = pdf.Root.get("/OutputIntents")
    for intent in intents if isinstance(intents, pikepdf.Array) else []:
        profile = _dictionary(intent).get("/DestOutputProfile")
        if not isinstance(profile, pikepdf.Stream) or profile.get("/N") != 3:
            return _("its color output intent is not RGB")
    checked: set[tuple[int, int]] = set()
    for page in pdf.pages:
        if obstacle := _drawing_obstacle(page, checked):
            return obstacle
    return _object_obstacle(pdf)


# The XMP properties of a PDF/A conformance claim (ISO 19005-1 to 19005-4).
_PDFA_CLAIM_KEYS = ("pdfaid:part", "pdfaid:conformance", "pdfaid:amd", "pdfaid:rev")


def remove_pdfa_claim(pdf: pikepdf.Pdf) -> bool:
    """Remove the PDF/A conformance claim ``pdf`` carries; True when it had one.

    Output the app changed keeps no claim it did not check.
    """
    if not pdf.open_metadata().get("pdfaid:part"):
        return False
    with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
        for key in _PDFA_CLAIM_KEYS:
            if key in meta:
                del meta[key]
    return True


def _declare_pdfa(pdf: pikepdf.Pdf, icc_data: bytes) -> None:
    """Add the sRGB output intent and the XMP conformance claim PDF/A-2b needs."""
    # 1. Create and embed sRGB ICC stream
    icc_stream = pdf.make_stream(icc_data)
    icc_stream[pikepdf.Name.N] = 3  # Number of color components (RGB)

    # 2. Build OutputIntent dictionary
    output_intent = pikepdf.Dictionary(
        Type=pikepdf.Name.OutputIntent,
        S=pikepdf.Name("/GTS_PDFA1"),
        OutputConditionIdentifier=pikepdf.String("sRGB IEC61966-2.1"),
        RegistryName=pikepdf.String("http://www.color.org"),
        Info=pikepdf.String("sRGB IEC61966-2.1"),
        DestOutputProfile=icc_stream,
    )

    # 3. Add OutputIntents array to document catalog
    pdf.Root.OutputIntents = pikepdf.Array([output_intent])

    # 4. Set XMP metadata with PDF/A-2b conformance
    remove_pdfa_claim(pdf)
    with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
        meta["pdfaid:part"] = "2"
        meta["pdfaid:conformance"] = "B"
        # Preserve existing title/author or set sensible defaults
        if "/Title" in pdf.docinfo:
            meta["dc:title"] = str(pdf.docinfo["/Title"])
        if "/Author" in pdf.docinfo:
            meta["dc:creator"] = [str(pdf.docinfo["/Author"])]
        meta["xmp:CreatorTool"] = "BigOCRPDF"
        meta["pdf:Producer"] = "BigOCRPDF (pikepdf)"


def convert_to_pdfa(input_pdf: Path, output_pdf: Path, page_layout: str = "default") -> str | None:
    """Write ``input_pdf`` to ``output_pdf`` as PDF/A-2b, when it can be one.

    Instead of re-rendering the entire PDF through Ghostscript (which
    re-encodes all images causing quality loss and slow processing),
    this approach injects the required PDF/A metadata directly:
      - XMP metadata declaring PDF/A-2b conformance
      - OutputIntents with embedded sRGB ICC profile

    Images are preserved byte-for-byte, so there is zero quality loss
    and the operation is nearly instantaneous.

    Args:
        input_pdf: Path to source PDF
        output_pdf: Path for PDF/A output
        page_layout: Viewer page-layout setting written to the catalog
            ``/PageLayout`` ("default" leaves it unset).

    Returns:
        None when ``output_pdf`` was written as PDF/A; otherwise why the
        document cannot be one, and ``output_pdf`` is not written.
    """
    logger.info("Converting to PDF/A-2b using pikepdf metadata injection...")

    srgb_icc = Path("/usr/share/color/icc/colord/sRGB.icc")
    if not srgb_icc.exists():
        # Fallback to Ghostscript location
        srgb_icc = Path("/usr/share/ghostscript/iccprofiles/srgb.icc")

    if not srgb_icc.exists():
        logger.warning("sRGB ICC profile not found, skipping PDF/A conversion")
        return _("no sRGB color profile is installed")

    try:
        icc_data = srgb_icc.read_bytes()

        with pikepdf.open(input_pdf) as pdf:
            if obstacle := _pdfa_obstacle(pdf):
                logger.info("Not declaring PDF/A: %s", obstacle)
                return obstacle

            # Apply viewer page layout (no-op for "default")
            pdf_utils.set_root_page_layout(pdf, page_layout)

            _declare_pdfa(pdf, icc_data)

            # Save preserving all streams as-is (no image re-encoding)
            #    force_version="1.7" sets PDF header to 1.7 (PDF/A-2 requires ≥1.7)
            pdf.save(
                output_pdf,
                object_stream_mode=pikepdf.ObjectStreamMode.preserve,
                stream_decode_level=pikepdf.StreamDecodeLevel.none,
                compress_streams=True,
                force_version="1.7",
            )

    except (pikepdf.PikepdfError, OSError, ValueError) as error:
        logger.exception("PDF/A conversion failed; publishing the regular PDF")
        output_pdf.unlink(missing_ok=True)
        return describe_error(error)

    logger.info(f"PDF/A-2b conversion successful: {output_pdf}")
    return None
