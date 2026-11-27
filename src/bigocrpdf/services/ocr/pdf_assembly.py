"""PDF assembly and merging utilities."""

import logging
import re
from pathlib import Path
from typing import Any

import pikepdf

from bigocrpdf.services.ocr.config import OCRResult
from bigocrpdf.services.ocr.pdf_extractor import (
    OCR_INVISIBLE_GRAPHICS_STATE,
    extract_content_streams,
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

    # Wrap existing content in q/Q so any CTM changes (e.g. cm scaling)
    # from the original page don't affect our text overlay coordinates.
    contents = page.get("/Contents")
    q_stream = pikepdf.Stream(pdf, b"q\n")
    Q_stream = pikepdf.Stream(pdf, b"\nQ\n")
    new_stream = pikepdf.Stream(pdf, text_content.encode("latin-1", errors="replace"))
    if contents is None or _content_stream_is_empty(contents):
        page["/Contents"] = new_stream
    elif isinstance(contents, pikepdf.Array):
        # Wrap: q + existing_streams... + Q + text_overlay
        wrapped = pikepdf.Array([q_stream] + list(contents) + [Q_stream, new_stream])
        page["/Contents"] = wrapped
    else:
        page["/Contents"] = pikepdf.Array([q_stream, contents, Q_stream, new_stream])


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
_TEXT_SHOW_OPERATORS = frozenset({"Tj", "TJ", "'", '"'})
# Operators whose effect ends with the text object; whatever else a removed
# block sets (text state, graphics state, color) still holds after it.
_TEXT_OBJECT_OPERATORS = frozenset(
    {"BT", "ET", "Td", "TD", "Tm", "T*", "BMC", "BDC", "EMC", "MP", "DP"} | _TEXT_SHOW_OPERATORS
)


def _is_invisible_text_group(group: list[Any]) -> bool:
    """Whether a q/Q group or BT/ET block draws invisible text and nothing else."""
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
        elif op in _TEXT_SHOW_OPERATORS:
            if not (render_mode_is_invisible or graphics_state_is_invisible):
                return False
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


def strip_invisible_text(page: pikepdf.Page, pdf: pikepdf.Pdf) -> int:
    """Remove invisible text (render mode 3) from page content stream.

    Parses the content stream and removes q/Q groups or standalone
    BT/ET blocks whose only purpose is invisible text overlay (from
    a previous OCR pass).  Image display commands (cm + Do) and
    visible text are preserved.

    Args:
        page: PDF page to clean.
        pdf: Owner PDF (for creating new stream objects).

    Returns:
        Number of operator groups removed.
    """
    if not _page_may_have_invisible_text(page):
        return 0

    try:
        ops = list(pikepdf.parse_content_stream(page))
    except pikepdf.PdfError:
        return 0

    filtered, removed = _filter_invisible_text_ops(ops)
    if removed > 0:
        new_content = pikepdf.unparse_content_stream(filtered)
        page["/Contents"] = pikepdf.Stream(pdf, new_content)

    return removed


def _page_may_have_invisible_text(page: pikepdf.Page) -> bool:
    contents = page.get("/Contents")
    if contents is None:
        return False

    try:
        streams = list(contents) if isinstance(contents, pikepdf.Array) else [contents]
        return any(may_hold_invisible_text(stream.read_bytes()) for stream in streams)
    except pikepdf.PdfError:
        return True


def _filter_invisible_text_ops(ops: list[Any]) -> tuple[list[Any], int]:
    filtered: list[Any] = []
    removed = 0
    i = 0

    while i < len(ops):
        op = str(ops[i][1])

        if op == "q":
            group, j = _collect_q_group(ops, i)
            if _is_invisible_text_group(group):
                removed += 1
                i = j
                continue
            filtered.extend(group)
            i = j

        elif op == "BT":
            group, j = _collect_bt_block(ops, i)
            if _is_invisible_text_group(group):
                removed += 1
                filtered.extend(_state_left_by_text_block(group))
                i = j
                continue
            filtered.extend(group)
            i = j

        else:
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


def merge_single_page(
    orig_page: pikepdf.Page,
    text_page: pikepdf.Page,
    original_pdf: pikepdf.Pdf,
    page_num: int,
) -> bool:
    """Merge text layer content into a single original page.

    Directly prepends the text content stream to the original page's
    content streams, preserving all original XObjects (images) intact.
    Any existing invisible text (from a previous OCR pass) is stripped
    first to prevent duplicate overlapping text layers.

    Args:
        orig_page: Original PDF page
        text_page: Text layer PDF page
        original_pdf: Original PDF for copying foreign objects
        page_num: Page number (0-indexed) for logging

    Returns:
        True if merge succeeded, False otherwise
    """
    if not pikepdf.parse_content_stream(text_page, operators=" ".join(_TEXT_SHOW_OPERATORS)):
        # A page the text layer leaves blank keeps the text layer it already has.
        return True

    # Strip existing invisible OCR text from original page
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
    # it leaves (font, leading, matrix) from reaching that content.
    orig_page["/Contents"] = pikepdf.Array(
        [
            pikepdf.Stream(original_pdf, b"q\n"),
            *text_streams,
            pikepdf.Stream(original_pdf, b"\nQ\n"),
            *orig_streams,
        ]
    )

    logger.debug(
        f"Page {page_num + 1}: merged {len(text_streams)} text streams "
        f"with {len(orig_streams)} original streams"
    )
    return True


def overlay_text_on_original(
    original_pdf_path: Path,
    text_layer_pdf_path: Path,
    output_pdf_path: Path,
) -> dict[int, str]:
    """Overlay text layer PDF on original PDF, preserving everything from original.

    Uses pikepdf to merge the text layer as an underlay while keeping
    all original PDF content (images, metadata, rotation, etc.) intact.

    Args:
        original_pdf_path: Path to the original PDF
        text_layer_pdf_path: Path to the text layer PDF
        output_pdf_path: Path for the merged output PDF

    Returns:
        The pages, numbered from 1, left without their text layer, and why.
    """
    logger.info("Merging text layer with original PDF...")
    unmerged: dict[int, str] = {}

    with (
        pikepdf.open(original_pdf_path) as original,
        pikepdf.open(text_layer_pdf_path) as text_layer,
    ):
        if len(original.pages) != len(text_layer.pages):
            logger.warning(
                f"Page count mismatch: original={len(original.pages)}, "
                f"text_layer={len(text_layer.pages)}"
            )

        for page_num, (orig_page, text_page) in enumerate(
            zip(original.pages, text_layer.pages, strict=False)
        ):
            try:
                merge_single_page(orig_page, text_page, original, page_num)
            except (pikepdf.PikepdfError, ValueError):
                logger.warning(f"Failed to merge text layer for page {page_num + 1}", exc_info=True)
                unmerged[page_num + 1] = _("the text layer could not be added")

        original.save(
            output_pdf_path,
            object_stream_mode=pikepdf.ObjectStreamMode.preserve,
            stream_decode_level=pikepdf.StreamDecodeLevel.none,
            compress_streams=True,
        )

    logger.info(f"Merged PDF saved: {output_pdf_path}")
    return unmerged


def _redraw_page(
    orig_page: pikepdf.Page,
    text_page: pikepdf.Page,
    original_pdf: pikepdf.Pdf,
    text_layer_pdf: pikepdf.Pdf,
) -> None:
    """Make the original page draw the standalone text-layer page instead.

    The page object stays: outlines, links and the structure tree point at it,
    and a page swapped for a copy would leave them on the old object, which
    the writer then keeps whole, images included.
    """
    page = orig_page.obj
    annotations = page.get("/Annots") if _same_page_frame(orig_page, text_page) else None
    drawing = pikepdf.Dictionary(
        {key: value for key, value in text_page.obj.items() if key != "/Parent"}
    )
    copied = original_pdf.copy_foreign(text_layer_pdf.make_indirect(drawing))
    for key in list(page.keys()):
        if key != "/Parent":
            del page[key]
    for key, value in copied.items():
        page[key] = value
    if annotations is not None:
        page.Annots = annotations


def _same_page_frame(first: pikepdf.Page, second: pikepdf.Page) -> bool:
    """Whether annotations placed on one page land in the same spot on the other."""
    try:
        same_box = all(
            abs(float(a) - float(b)) < 0.5
            for a, b in zip(first.mediabox, second.mediabox, strict=True)
        )
    except (TypeError, ValueError):
        return False
    return same_box and first.obj.get("/Rotate", 0) == second.obj.get("/Rotate", 0)


def smart_merge_pdfs(
    original_pdf_path: Path,
    text_layer_pdf_path: Path,
    output_pdf_path: Path,
    page_standalone_flags: list[bool],
) -> dict[int, str]:
    """Merge text layer with original PDF using per-page strategy.

    For pages that need standalone mode (geometry changes, appearance effects,
    format changes), the text layer page is used as-is (it contains the
    processed image + text).  For all other pages, the text layer is overlaid
    onto the original page, preserving original image quality.

    Args:
        original_pdf_path: Path to original PDF
        text_layer_pdf_path: Path to text layer PDF (may contain images on some pages)
        output_pdf_path: Path for merged output PDF
        page_standalone_flags: Per-page booleans; True means use standalone

    Returns:
        The pages, numbered from 1, left without their text layer, and why.
    """
    logger.info("Smart merging text layer with per-page strategy...")
    unmerged: dict[int, str] = {}

    with (
        pikepdf.open(original_pdf_path) as original,
        pikepdf.open(text_layer_pdf_path) as text_layer,
    ):
        page_count = min(len(original.pages), len(text_layer.pages))
        standalone_count = 0
        overlay_count = 0

        for i in range(page_count):
            needs_standalone = page_standalone_flags[i] if i < len(page_standalone_flags) else False

            if needs_standalone:
                _redraw_page(original.pages[i], text_layer.pages[i], original, text_layer)
                standalone_count += 1
            else:
                try:
                    merge_single_page(original.pages[i], text_layer.pages[i], original, i)
                except (pikepdf.PikepdfError, ValueError):
                    logger.warning(f"Failed to merge text layer for page {i + 1}", exc_info=True)
                    unmerged[i + 1] = _("the text layer could not be added")
                overlay_count += 1

        logger.info(
            f"Smart merge: {overlay_count} overlay pages, {standalone_count} standalone pages"
        )

        original.save(
            output_pdf_path,
            object_stream_mode=pikepdf.ObjectStreamMode.preserve,
            stream_decode_level=pikepdf.StreamDecodeLevel.none,
            compress_streams=True,
        )

    logger.info(f"Smart merged PDF saved: {output_pdf_path}")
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
    if pdf.open_metadata().get("pdfaid:part"):
        return _("it already declares a PDF/A conformance level")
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
