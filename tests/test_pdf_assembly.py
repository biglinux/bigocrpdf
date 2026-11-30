"""Tests for PDF text escaping and assembly utilities."""

import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import pikepdf
import pytest
from reportlab.pdfgen import canvas as reportlab_canvas

from bigocrpdf.services.ocr import pdf_assembly
from bigocrpdf.services.ocr.config import OCRConfig, OCRResult
from bigocrpdf.services.ocr.pdf_assembly import (
    KEEP_PAGE,
    PageAction,
    PagePlan,
    _filter_invisible_text_ops,
    append_text_to_page,
    create_text_layer_commands,
    escape_pdf_text,
    merge_single_page,
    strip_invisible_text,
)
from bigocrpdf.services.ocr.pdf_extractor import (
    _scan_page_text,
    _scan_page_text_ops,
    get_pages_with_native_text,
    has_native_text,
    page_has_ocr_text,
)
from bigocrpdf.services.ocr.pdf_page_geometry import merge_page_fonts
from bigocrpdf.services.ocr.renderer import TextLayerRenderer
from bigocrpdf.utils.pdf_utils import set_root_page_layout


class TestEscapePdfText:
    """Tests for escape_pdf_text."""

    def test_plain_ascii(self):
        assert escape_pdf_text("Hello World") == "Hello World"

    def test_escapes_backslash(self):
        assert escape_pdf_text("a\\b") == "a\\\\b"

    def test_escapes_parentheses(self):
        assert escape_pdf_text("(test)") == "\\(test\\)"

    def test_em_dash_replaced(self):
        assert escape_pdf_text("word\u2014word") == "word-word"

    def test_en_dash_replaced(self):
        assert escape_pdf_text("1\u20135") == "1-5"

    def test_smart_quotes_replaced(self):
        text = "\u201cHello\u201d \u2018world\u2019"
        assert escape_pdf_text(text) == "\"Hello\" 'world'"

    def test_ellipsis_replaced(self):
        assert escape_pdf_text("wait\u2026") == "wait..."

    def test_bullet_replaced(self):
        assert escape_pdf_text("\u2022 item") == "* item"

    def test_fi_ligature(self):
        assert escape_pdf_text("\ufb01nd") == "find"

    def test_fl_ligature(self):
        assert escape_pdf_text("\ufb02ow") == "flow"

    def test_zero_width_chars_removed(self):
        assert escape_pdf_text("a\u200bb\u200cc\ufeffd") == "abcd"

    def test_non_latin1_is_preserved(self):
        assert escape_pdf_text("\u4e16") == "\u4e16"

    def test_combined_escaping(self):
        text = "(test\\) \u2014 \u201cquote\u201d"
        result = escape_pdf_text(text)
        assert "\\\\" in result
        assert "\\(" in result
        assert "\\)" in result
        assert "-" in result
        assert '"' in result

    def test_empty_string(self):
        assert escape_pdf_text("") == ""

    def test_only_latin1_passes(self):
        text = "\xe9\xe0\xfc"  # é à ü
        assert escape_pdf_text(text) == text


def test_text_scanner_tracks_render_mode_changes_within_one_block() -> None:
    operations = [
        ([], "BT"),
        ([3], "Tr"),
        (["hidden"], "Tj"),
        ([0], "Tr"),
        (["visible"], "Tj"),
        ([], "ET"),
    ]

    assert _scan_page_text_ops(operations) == (True, True)


@pytest.mark.parametrize(
    ("operations", "expected"),
    [
        # Set in one text object, render mode 3 still holds in the next.
        (
            [
                ([], "BT"),
                ([3], "Tr"),
                (["old"], "Tj"),
                ([], "ET"),
                ([], "BT"),
                (["also old"], "Tj"),
                ([], "ET"),
            ],
            (False, True),
        ),
        # Set outside any text object.
        ([([3], "Tr"), ([], "BT"), (["old"], "Tj"), ([], "ET")], (False, True)),
        # Q restores the render mode q saved.
        (
            [
                ([], "q"),
                ([], "BT"),
                ([3], "Tr"),
                (["old"], "Tj"),
                ([], "ET"),
                ([], "Q"),
                ([], "BT"),
                (["typed"], "Tj"),
                ([], "ET"),
            ],
            (True, True),
        ),
    ],
)
def test_text_scanner_follows_render_mode_across_objects(operations, expected) -> None:
    """Render mode is graphics state (ISO 32000-1, 9.3.1): it outlives the
    text object that sets it, and q/Q save and restore it."""
    assert _scan_page_text_ops(operations) == expected


def test_form_drawn_hidden_then_shown_is_visible_text() -> None:
    """A form without a render mode of its own draws in the one it inherits:
    drawn after 3 Tr and again after 0 Tr, its text shows the second time."""
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 100))
        form = pdf.make_stream(
            b"BT /F1 12 Tf 10 10 Td (typed) Tj ET",
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Form,
            BBox=pikepdf.Array([0, 0, 200, 100]),
        )
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Fm0=form))
        page.Contents = pdf.make_stream(b"BT 3 Tr ET /Fm0 Do BT 0 Tr ET /Fm0 Do")

        state = _scan_page_text(page)

    assert (state.has_visible_text, state.has_invisible_ocr_text) == (True, True)


def test_invisible_text_filter_preserves_mixed_render_mode_block() -> None:
    operations = [
        ([], "BT"),
        ([3], "Tr"),
        (["hidden"], "Tj"),
        ([0], "Tr"),
        (["visible"], "Tj"),
        ([], "ET"),
    ]

    filtered, removed = _filter_invisible_text_ops(operations)

    assert filtered == operations
    assert removed == 0


def test_invisible_text_filter_preserves_mixed_render_mode_q_group() -> None:
    operations = [
        ([], "q"),
        ([], "BT"),
        ([3], "Tr"),
        (["hidden"], "Tj"),
        ([0], "Tr"),
        (["visible"], "Tj"),
        ([], "ET"),
        ([], "Q"),
    ]

    filtered, removed = _filter_invisible_text_ops(operations)

    assert filtered == operations
    assert removed == 0


_HIDDEN_TEXT = [([], "BT"), ([3], "Tr"), (["old"], "Tj"), ([], "ET")]


@pytest.mark.parametrize(
    "marks",
    [
        [(["inline image"], "INLINE IMAGE")],
        [([1, 0, 0, 1, 0, 0], "cm"), (["/Im0"], "Do")],
        [([0, 0, 10, 10], "re"), ([], "f")],
        [(["/Sh0"], "sh")],
        [([], "BT"), ([0], "Tr"), (["shown"], "'"), ([], "ET")],
        [([], "BT"), ([0], "Tr"), ([0, 0, "shown"], '"'), ([], "ET")],
    ],
    ids=["inline-image", "image-xobject", "vector-fill", "shading", "quote", "double-quote"],
)
def test_strip_keeps_group_with_visible_marks(marks: list) -> None:
    operations = [([], "q"), *_HIDDEN_TEXT, *marks, ([], "Q")]

    filtered, removed = _filter_invisible_text_ops(operations)

    assert filtered == operations
    assert removed == 0


def test_strip_keeps_render_mode_for_later_text() -> None:
    # Text render mode outlives the text object that set it (ISO 32000-1, 9.3.1):
    # text that a kept group draws beside its marks stays invisible.
    operations = [
        *_HIDDEN_TEXT,
        ([], "q"),
        ([0, 0, 10, 10], "re"),
        ([], "f"),
        ([], "BT"),
        (["later"], "Tj"),
        ([], "ET"),
        ([], "Q"),
    ]

    filtered, removed = _filter_invisible_text_ops(operations)

    assert removed == 1
    render_mode = 0
    shown = []
    for operands, operator in filtered:
        if str(operator) == "Tr":
            render_mode = int(operands[0])
        elif str(operator) == "Tj":
            shown.append((operands[0], render_mode))
    assert shown == [("later", 3)]


def test_strip_removes_text_an_earlier_object_left_invisible() -> None:
    """An OCR layer may set render mode 3 once and draw its lines in later
    text objects; text drawn after it is set back to 0 is the page's own."""
    operations = [
        *_HIDDEN_TEXT,
        ([], "BT"),
        (["also old"], "Tj"),
        ([], "ET"),
        ([0], "Tr"),
        ([], "BT"),
        (["typed"], "Tj"),
        ([], "ET"),
    ]

    filtered, removed = _filter_invisible_text_ops(operations)

    assert removed == 2
    assert [operands[0] for operands, operator in filtered if str(operator) == "Tj"] == ["typed"]


def test_strip_keeps_marked_content_balanced() -> None:
    """A hidden group whose EMC closes marked content begun before it stays,
    or the image drawn after would fall inside that marked content."""
    operations = [
        ([pikepdf.Name.OC, pikepdf.Name("/Hidden")], "BDC"),
        ([3], "Tr"),
        ([], "q"),
        ([], "BT"),
        (["old"], "Tj"),
        ([], "ET"),
        ([], "EMC"),
        ([], "Q"),
        ([pikepdf.Name("/Im0")], "Do"),
    ]

    filtered, removed = _filter_invisible_text_ops(operations)

    assert (removed, filtered) == (0, operations)


def test_reportlab_text_layer_uses_render_mode_without_alpha_states(tmp_path: Path) -> None:
    pdf_path = tmp_path / "reportlab_text_layer.pdf"
    pdf_canvas = reportlab_canvas.Canvas(
        str(pdf_path),
        pagesize=(200, 100),
    )
    renderer = TextLayerRenderer(OCRConfig(font_path=None))
    renderer.render(
        pdf_canvas,
        [OCRResult("searchable", [[10, 10], [150, 10], [150, 30], [10, 30]], 1.0)],
        (200, 100),
        page_size_pts=(200, 100),
    )
    pdf_canvas.showPage()
    pdf_canvas.save()

    with pikepdf.open(pdf_path) as pdf:
        page = pdf.pages[0]
        contents = page.Contents.read_bytes()
        assert b"3 Tr" in contents
        assert b" gs" not in contents
        assert "/ExtGState" not in page.Resources


def test_raw_layer_draws_render_mode_3() -> None:
    # PDF/A-2 lets a font stay unembedded only when its text is drawn in render mode 3.
    lines = [
        OCRResult("first", [[10, 10], [150, 10], [150, 30], [10, 30]], 1.0),
        OCRResult("second", [[10, 60], [150, 60], [150, 80], [10, 80]], 1.0),
    ]
    commands = create_text_layer_commands(
        lines, img_x=0, img_y=0, img_height=100, scale_x=1, scale_y=1
    )
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page()
    page.Contents = pdf.make_stream("\n".join(commands).encode("latin-1"))

    render_mode = 0
    shown = 0
    for operands, operator in pikepdf.parse_content_stream(page):
        if str(operator) == "Tr":
            render_mode = int(operands[0])
        elif str(operator) in {"Tj", "TJ"}:
            assert render_mode == 3
            shown += 1
    assert shown == 2


def test_appended_text_layer_extracts_unicode_with_pdftotext(tmp_path: Path) -> None:
    sample = "ação João nº 中文 العربية Ελληνικά हिन्दी ภาษาไทย"
    pdf_path = tmp_path / "unicode_text_layer.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(500, 200))
    ocr_result = OCRResult(sample, [[20, 20], [480, 20], [480, 60], [20, 60]], 1.0)

    commands = create_text_layer_commands(
        [ocr_result],
        img_x=0,
        img_y=0,
        img_height=200,
        scale_x=1,
        scale_y=1,
    )
    append_text_to_page(pdf, page, commands)
    pdf.save(pdf_path)

    result = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0
    extracted = result.stdout
    assert "?" not in extracted
    assert "�" not in extracted
    assert "□" not in extracted
    for expected in ["ação", "João", "nº", "中文", "Ελληνικά", "हिन्दी", "ภาษาไทย"]:
        assert expected in extracted


def test_appended_text_layer_preserves_existing_page_content(tmp_path: Path) -> None:
    pdf_path = tmp_path / "existing_content.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(500, 200))
    page.Resources = pikepdf.Dictionary(
        Font=pikepdf.Dictionary(
            F1=pikepdf.Dictionary(
                Type=pikepdf.Name("/Font"),
                Subtype=pikepdf.Name("/Type1"),
                BaseFont=pikepdf.Name("/Helvetica"),
                Encoding=pikepdf.Name("/WinAnsiEncoding"),
            )
        )
    )
    page.Contents = pikepdf.Stream(pdf, b"BT /F1 10 Tf 1 0 0 1 20 20 Tm (visible) Tj ET")
    ocr_result = OCRResult("ação 中文", [[20, 20], [240, 20], [240, 60], [20, 60]], 1.0)

    commands = create_text_layer_commands(
        [ocr_result],
        img_x=0,
        img_y=0,
        img_height=200,
        scale_x=1,
        scale_y=1,
    )
    append_text_to_page(pdf, page, commands)
    pdf.save(pdf_path)

    result = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0
    assert "visible" in result.stdout
    assert "ação" in result.stdout
    assert "中文" in result.stdout


@pytest.mark.parametrize(
    "render_mode",
    # Other producers break "3 Tr" across a line or write 3 as another PDF number.
    [b"3\nTr", b"03 Tr", b"+3 Tr", b"3.0 Tr"],
)
def test_foreign_invisible_layer_is_stripped(render_mode: bytes) -> None:
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(200, 100))
    page.Resources = pikepdf.Dictionary(
        Font=pikepdf.Dictionary(
            F1=pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
            )
        )
    )
    page.Contents = pdf.make_stream(b"q BT /F1 12 Tf " + render_mode + b" 10 10 Td (old) Tj ET Q")

    assert page_has_ocr_text(page) is True
    assert strip_invisible_text(page, pdf) == 1
    assert page_has_ocr_text(page) is False


def test_layer_stripped_beside_null_content() -> None:
    """A /Contents array holding a dangling reference, read as null, keeps
    its other streams' layer strippable."""
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(200, 100))
    layer = pdf.make_stream(b"q BT /F1 12 Tf 3 Tr 10 10 Td (old) Tj ET Q")
    page.Contents = pikepdf.Array([None, layer])

    assert strip_invisible_text(page, pdf) == 1


def test_stripped_quote_keeps_its_spacing() -> None:
    """aw ac string " sets Tw and Tc for the text after it, as Tw and Tc would."""
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(200, 100))
    page.Resources = pikepdf.Dictionary(
        Font=pikepdf.Dictionary(
            F1=pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
            )
        )
    )
    page.Contents = pdf.make_stream(
        b'BT /F1 12 Tf 3 Tr 5 2 (old) " ET BT 0 Tr 10 50 Td (kept) Tj ET'
    )

    assert strip_invisible_text(page, pdf) == 1

    operators = [(list(operands), str(op)) for operands, op in pikepdf.parse_content_stream(page)]
    before_kept = operators[: operators.index(([], "BT"))]
    assert ([5], "Tw") in before_kept
    assert ([2], "Tc") in before_kept


def test_stripped_td_keeps_its_leading() -> None:
    """tx ty TD sets the leading to -ty, as -ty TL would, for a later T*."""
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(200, 100))
    page.Resources = pikepdf.Dictionary(
        Font=pikepdf.Dictionary(
            F1=pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
            )
        )
    )
    page.Contents = pdf.make_stream(
        b"BT /F1 12 Tf 3 Tr 0 -24 TD (old) ' ET BT 0 Tr 10 50 Td (kept) Tj T* (next) Tj ET"
    )

    assert strip_invisible_text(page, pdf) == 1

    operators = [(list(operands), str(op)) for operands, op in pikepdf.parse_content_stream(page)]
    before_kept = operators[: operators.index(([], "BT"))]
    assert ([24], "TL") in before_kept


def test_appended_actual_text_layer_is_detected_and_stripped(tmp_path: Path) -> None:
    pdf_path = tmp_path / "ocr_only.pdf"
    stripped_path = tmp_path / "stripped.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(500, 200))
    ocr_result = OCRResult("ação 中文", [[20, 20], [240, 20], [240, 60], [20, 60]], 1.0)
    commands = create_text_layer_commands(
        [ocr_result],
        img_x=0,
        img_y=0,
        img_height=200,
        scale_x=1,
        scale_y=1,
    )
    append_text_to_page(pdf, page, commands)
    pdf.save(pdf_path)

    assert has_native_text(pdf_path) is False
    with pikepdf.open(pdf_path) as loaded_pdf:
        loaded_page = loaded_pdf.pages[0]
        assert page_has_ocr_text(loaded_page) is True
        assert strip_invisible_text(loaded_page, loaded_pdf) == 1
        assert page_has_ocr_text(loaded_page) is False
        loaded_pdf.save(stripped_path)

    result = subprocess.run(
        ["pdftotext", str(stripped_path), "-"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert "ação" not in result.stdout
    assert "中文" not in result.stdout


class TestSetRootPageLayout:
    """Tests for the viewer /PageLayout catalog setting."""

    @staticmethod
    def _blank_pdf() -> pikepdf.Pdf:
        pdf = pikepdf.Pdf.new()
        pdf.add_blank_page(page_size=(200, 300))
        return pdf

    def test_default_omits_page_layout(self):
        pdf = self._blank_pdf()
        assert set_root_page_layout(pdf, "default") is False
        assert "/PageLayout" not in pdf.Root

    def test_unknown_value_omits_page_layout(self):
        pdf = self._blank_pdf()
        assert set_root_page_layout(pdf, "garbage") is False
        assert "/PageLayout" not in pdf.Root

    def test_single_maps_to_singlepage(self):
        pdf = self._blank_pdf()
        assert set_root_page_layout(pdf, "single") is True
        assert str(pdf.Root.PageLayout) == "/SinglePage"

    def test_continuous_maps_to_onecolumn(self):
        pdf = self._blank_pdf()
        assert set_root_page_layout(pdf, "continuous") is True
        assert str(pdf.Root.PageLayout) == "/OneColumn"

    def test_two_page_maps_to_twocolumnleft(self):
        pdf = self._blank_pdf()
        assert set_root_page_layout(pdf, "two_page") is True
        assert str(pdf.Root.PageLayout) == "/TwoColumnLeft"


class TestTextLayerFontNamesDoNotCollide:
    """A page that already names a font must not decide what our text says.

    ReportLab writes an embedded subset whose codes are assigned in order of
    first use, so code 1 means whatever character that document met first, and
    only its own ToUnicode says which. A merge that keeps the page's font of
    the same name reads our codes through a stranger's table, and every accent
    changes identity: ``Jürgen`` becomes ``Jçrgen``. ``/F1`` and ``/F2+0`` are
    generic enough that re-OCRing our own output collides every time.
    """

    # Distinct accents in a different order on each side, so the two documents
    # cannot agree on subset codes by accident.
    PAGE_TEXT = "çõãêé"
    LAYER_TEXT = "üÇÃáí"

    def _draw(self, path: Path, text: str) -> Path:
        results = [
            OCRResult(text=text, box=[[40, 40], [560, 40], [560, 70], [40, 70]], confidence=0.99)
        ]
        pdf = reportlab_canvas.Canvas(str(path), pagesize=(612, 792))
        TextLayerRenderer(OCRConfig()).render(pdf, results, (612, 792))
        pdf.save()
        return path

    @pytest.fixture
    def merged(self, tmp_path: Path) -> Path:
        page = pikepdf.open(self._draw(tmp_path / "page.pdf", self.PAGE_TEXT))
        layer = pikepdf.open(self._draw(tmp_path / "layer.pdf", self.LAYER_TEXT))

        merge_single_page(page.pages[0], layer.pages[0], page, 0)

        out = tmp_path / "merged.pdf"
        page.save(out)
        return out

    def test_the_two_sides_really_do_collide(self, tmp_path: Path):
        """Without a shared font name there is nothing for this to guard."""
        page = pikepdf.open(self._draw(tmp_path / "a.pdf", self.PAGE_TEXT))
        layer = pikepdf.open(self._draw(tmp_path / "b.pdf", self.LAYER_TEXT))

        shared = set(page.pages[0].resources["/Font"].keys()) & set(
            layer.pages[0].resources["/Font"].keys()
        )

        assert shared, "the fixture no longer reproduces the collision"

    def test_our_text_survives_the_merge(self, merged: Path):
        extracted = subprocess.run(
            ["pdftotext", str(merged), "-"], capture_output=True, text=True, check=True
        ).stdout

        assert self.LAYER_TEXT in extracted

    def test_no_accent_is_swapped_for_another(self, merged: Path):
        """The failure was silent: same length, every accent a different one."""
        extracted = subprocess.run(
            ["pdftotext", str(merged), "-"], capture_output=True, text=True, check=True
        ).stdout

        stale = set(self.PAGE_TEXT) - set(self.LAYER_TEXT)
        assert not (stale & set(extracted)), "text decoded through the page's own font"

    def test_the_page_keeps_its_own_font(self, merged: Path):
        """Renaming ours must not evict a font the page's own content uses."""
        with pikepdf.open(merged) as pdf:
            fonts = pdf.pages[0].resources["/Font"]

            assert "/F1" in fonts

    def test_a_font_that_fails_to_copy_records_no_rename(self, tmp_path: Path, monkeypatch):
        """A rename is a promise that the font is there under the new name.

        Recorded before the copy, a failed copy would send the stream to a
        resource the page does not have. That is worse than the wrong font,
        which at least renders something.
        """
        page = pikepdf.open(self._draw(tmp_path / "page.pdf", self.PAGE_TEXT))
        layer = pikepdf.open(self._draw(tmp_path / "layer.pdf", self.LAYER_TEXT))
        monkeypatch.setattr(
            type(page),
            "copy_foreign",
            lambda *_a, **_k: (_ for _ in ()).throw(pikepdf.ForeignObjectError("no")),
        )

        renames = merge_page_fonts(page.pages[0], layer.pages[0].resources, page)

        assert renames == {}


def test_unmerged_page_is_reported(tmp_path: Path) -> None:
    for name in ("original.pdf", "layer.pdf"):
        pdf = pikepdf.Pdf.new()
        pdf.add_blank_page()
        pdf.add_blank_page()
        pdf.save(tmp_path / name)
    real_merge = pdf_assembly.merge_single_page

    def merge(original_page, text_page, original, page_index):
        if page_index == 1:
            raise pikepdf.PdfError("damaged content stream")
        real_merge(original_page, text_page, original, page_index)

    with patch.object(pdf_assembly, "merge_single_page", merge):
        unmerged = pdf_assembly.merge_text_layer(
            tmp_path / "original.pdf",
            tmp_path / "layer.pdf",
            tmp_path / "out.pdf",
            [PagePlan(PageAction.OVERLAY)] * 2,
        )

    assert list(unmerged) == [2]
    with pikepdf.open(tmp_path / "out.pdf") as merged:
        assert len(merged.pages) == 2


def _text_layer_pdf(path: Path, text: str | None) -> Path:
    """One 612x792 page as the pipeline's text layer draws it; None leaves it blank."""
    pdf = reportlab_canvas.Canvas(str(path), pagesize=(612, 792))
    if text is not None:
        line = OCRResult(text=text, box=[[40, 40], [560, 40], [560, 70], [40, 70]], confidence=0.99)
        TextLayerRenderer(OCRConfig()).render(pdf, [line], (612, 792))
    pdf.showPage()
    pdf.save()
    return path


def _pdftotext(path: Path, *options: str) -> str:
    return subprocess.run(
        ["pdftotext", *options, str(path), "-"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout


def test_kept_page_keeps_earlier_ocr(tmp_path: Path) -> None:
    """A page planned to stay (failed, excluded, typed, nothing read) keeps its earlier OCR text."""
    original = _text_layer_pdf(tmp_path / "original.pdf", "EARLIEROCR")
    layer = _text_layer_pdf(tmp_path / "layer.pdf", None)
    out = tmp_path / "out.pdf"

    unmerged = pdf_assembly.merge_text_layer(original, layer, out, [KEEP_PAGE])

    assert unmerged == {}
    assert "EARLIEROCR" in _pdftotext(out)


def test_merged_output_drops_pdfa_claim(tmp_path: Path) -> None:
    """The merged file is the app's, unchecked: an input's PDF/A claim goes."""
    original = _text_layer_pdf(tmp_path / "original.pdf", None)
    with pikepdf.open(original, allow_overwriting_input=True) as pdf:
        with pdf.open_metadata() as meta:
            meta["pdfaid:part"] = "2"
            meta["pdfaid:conformance"] = "B"
        pdf.save(original)
    layer = _text_layer_pdf(tmp_path / "layer.pdf", "NEWOCR")
    out = tmp_path / "out.pdf"

    pdf_assembly.merge_text_layer(original, layer, out, [PagePlan(PageAction.OVERLAY)])

    with pikepdf.open(out) as merged:
        metadata = merged.open_metadata()
        assert [key for key in ("part", "conformance") if f"pdfaid:{key}" in metadata] == []


def test_text_layer_state_stays_out_of_page_content(tmp_path: Path) -> None:
    """The page's own T* keeps the default leading of zero under a merged text layer."""
    original = tmp_path / "original.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(612, 792))
        page.Resources = pikepdf.Dictionary(
            Font=pikepdf.Dictionary(
                F9=pikepdf.Dictionary(
                    Type=pikepdf.Name.Font,
                    Subtype=pikepdf.Name.Type1,
                    BaseFont=pikepdf.Name.Helvetica,
                )
            )
        )
        page.Contents = pdf.make_stream(
            b"BT /F9 12 Tf 100 500 Td (FIRSTWORD) Tj T* (SECONDWORD) Tj ET"
        )
        pdf.save(original)
    layer = _text_layer_pdf(tmp_path / "layer.pdf", "LAYERWORD")
    out = tmp_path / "out.pdf"

    assert pdf_assembly.merge_text_layer(original, layer, out, [PagePlan(PageAction.OVERLAY)]) == {}

    words = re.findall(r'yMin="([\d.]+)"[^>]*>(\w+)</word>', _pdftotext(out, "-bbox"))
    baseline = {word: float(y_min) for y_min, word in words}
    assert baseline["FIRSTWORD"] == baseline["SECONDWORD"]


def test_named_render_mode_counts_as_visible() -> None:
    operations = [
        ([], "q"),
        ([], "BT"),
        ([pikepdf.Name("/Foo")], "Tr"),
        (["shown"], "Tj"),
        ([], "ET"),
        ([], "Q"),
    ]

    assert _filter_invisible_text_ops(operations) == (operations, 0)
    assert _scan_page_text_ops(operations) == (True, False)


def _save_with_empty_xmp_keyword(path: Path, *, claims_pdfa: bool) -> None:
    """A PDF whose XMP holds an empty rdf:li in pdf:Keywords, which makes
    pikepdf raise TypeError when it syncs the document info to the XMP."""
    claim = b"<pdfaid:part>2</pdfaid:part><pdfaid:conformance>B</pdfaid:conformance>"
    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description rdf:about="" xmlns:pdf="http://ns.adobe.com/pdf/1.3/"'
        b' xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/">'
        + (claim if claims_pdfa else b"")
        + b"<pdf:Keywords><rdf:Seq><rdf:li/></rdf:Seq></pdf:Keywords>"
        b"</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    with pikepdf.new() as pdf:
        pdf.add_blank_page()
        pdf.Root.Metadata = pdf.make_stream(xmp)
        pdf.save(path)


def test_claim_removed_past_empty_xmp_keyword(tmp_path: Path) -> None:
    source = tmp_path / "claims.pdf"
    _save_with_empty_xmp_keyword(source, claims_pdfa=True)

    with pikepdf.open(source) as pdf:
        assert pdf_assembly.remove_pdfa_claim(pdf) is True
        assert "pdfaid:part" not in pdf.open_metadata()


def test_split_part_recorded_past_empty_xmp_keyword(tmp_path: Path) -> None:
    from bigocrpdf.services.ocr.ocr_document_io import (
        _read_split_family,
        _SplitFamily,
        _write_split_family,
    )

    part = tmp_path / "out-part-1.pdf"
    _save_with_empty_xmp_keyword(part, claims_pdfa=False)
    family = _SplitFamily(family_root="out.pdf", part_index=1, part_count=2)

    _write_split_family(part, family)

    assert _read_split_family(part) == family


@pytest.mark.parametrize("root_name", ["out.pdf", "100%25.pdf", "scan\udcff.pdf", "bell\x07.pdf"])
def test_split_part_known_by_any_file_name(tmp_path: Path, root_name: str) -> None:
    """XML cannot carry an undecodable byte or a control character, yet a
    later overwrite must still find the part under the family's name."""
    from bigocrpdf.services.ocr.ocr_document_io import (
        _is_split_family_part,
        _SplitFamily,
        _write_split_family,
    )

    root = tmp_path / root_name
    part = root.with_name(f"{root.stem}-02.pdf")
    _save_with_empty_xmp_keyword(part, claims_pdfa=False)

    _write_split_family(part, _SplitFamily(family_root=root.name, part_index=2, part_count=2))

    assert _is_split_family_part(part, root, 2)
    assert not _is_split_family_part(part, root.with_name("other.pdf"), 2)


class TestConvertToPdfa:
    """PDF/A is a promise to the person; a regular PDF says why it is one."""

    def test_readable_pdf_becomes_pdfa(self, tmp_path: Path):
        source = tmp_path / "in.pdf"
        target = tmp_path / "out.pdf"
        pdf = pikepdf.new()
        pdf.add_blank_page()
        pdf.save(source)

        assert pdf_assembly.convert_to_pdfa(source, target) is None

        with pikepdf.open(target) as result:
            assert result.open_metadata()["pdfaid:part"] == "2"
            assert "/OutputIntents" in result.Root

    @pytest.mark.filterwarnings("ignore:Merging elements")
    def test_empty_xmp_keyword_gives_a_reason(self, tmp_path: Path):
        source = tmp_path / "in.pdf"
        target = tmp_path / "out.pdf"
        _save_with_empty_xmp_keyword(source, claims_pdfa=False)

        reason = pdf_assembly.convert_to_pdfa(source, target)

        assert reason
        assert not target.exists()

    def test_unreadable_pdf_gives_a_reason(self, tmp_path: Path):
        source = tmp_path / "in.pdf"
        target = tmp_path / "out.pdf"
        source.write_bytes(b"not a PDF")

        reason = pdf_assembly.convert_to_pdfa(source, target)

        assert reason
        assert not target.exists()

    def test_missing_color_profile_is_the_reason(self, tmp_path: Path, monkeypatch):
        source = tmp_path / "in.pdf"
        target = tmp_path / "out.pdf"
        source.write_bytes(b"%PDF-1.7 placeholder")
        monkeypatch.setattr(pdf_assembly, "SRGB_PROFILES", (tmp_path / "missing.icc",))

        reason = pdf_assembly.convert_to_pdfa(source, target)

        assert reason == "no sRGB color profile is installed"
        assert not target.exists()

    @pytest.mark.parametrize(
        ("build", "reason"),
        [
            ("visible_unembedded_font", "it uses fonts that are not embedded"),
            ("unembedded_font_in_form", "it uses fonts that are not embedded"),
            ("cmyk_fill", "it uses CMYK colors without a CMYK color profile"),
            ("cmyk_image", "it uses CMYK colors without a CMYK color profile"),
            ("cmyk_inline_image", "it uses CMYK colors without a CMYK color profile"),
            ("cmyk_intent", "its color output intent is not RGB"),
            ("attachment", "it contains embedded files"),
            ("javascript", "it contains JavaScript"),
            ("link_javascript", "it contains JavaScript"),
            ("encrypted", "it is encrypted"),
        ],
    )
    def test_document_pdfa_cannot_describe_stays_regular(
        self, tmp_path: Path, build: str, reason: str
    ):
        """Each rule of PDF/A-2b (ISO 19005-2) the declaration alone cannot meet."""
        source = _pdfa_case(tmp_path, build)
        target = tmp_path / "out.pdf"

        assert pdf_assembly.convert_to_pdfa(source, target) == reason
        assert not target.exists()

    def test_malformed_entries_are_checked_not_trusted(self, tmp_path: Path):
        """Entries of the wrong type hold nothing; text in a font they leave
        undefined is not drawn from the file."""
        source = tmp_path / "in.pdf"
        pdf = pikepdf.new()
        page = pdf.add_blank_page(page_size=(200, 200))
        page.obj.Resources = pikepdf.Dictionary(Font=pikepdf.Array([1]), ColorSpace=7)
        page.obj.Annots = pikepdf.Array([None, 3, pikepdf.Dictionary(AP=pikepdf.Array())])
        page.obj.Contents = pdf.make_stream(b"BT /F1 12 Tf 10 10 Td (seen) Tj ET")
        pdf.Root.OutputIntents = pikepdf.Dictionary()
        pdf.save(source)

        reason = pdf_assembly.convert_to_pdfa(source, tmp_path / "out.pdf")

        assert reason == "it uses fonts that are not embedded"

    @pytest.mark.parametrize(
        "build",
        [
            "ocr_layer",
            "embedded_font",
            "invisible_unembedded_font",
            "rgb_intent",
            "gray_image",
            "gray_inline_image",
            "pdfa_claim",
        ],
    )
    def test_ordinary_output_becomes_pdfa(self, tmp_path: Path, build: str):
        """Text drawn in render mode 3 needs no font program (ISO 19005-2,
        6.2.11.4.1), so the OCR layer's Helvetica is no obstacle; an earlier
        claim, checked again, gives way to PDF/A-2b's."""
        source = _pdfa_case(tmp_path, build)
        target = tmp_path / "out.pdf"

        assert pdf_assembly.convert_to_pdfa(source, target) is None
        with pikepdf.open(target) as result:
            assert result.open_metadata()["pdfaid:part"] == "2"
            assert result.open_metadata()["pdfaid:conformance"] == "B"


def _font(pdf: pikepdf.Pdf, *, embedded: bool) -> pikepdf.Dictionary:
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.TrueType, BaseFont=pikepdf.Name.Arial
    )
    if embedded:
        font.FontDescriptor = pikepdf.Dictionary(
            Type=pikepdf.Name.FontDescriptor,
            FontName=pikepdf.Name.Arial,
            FontFile2=pdf.make_stream(b"font program"),
        )
    return font


def _image(pdf: pikepdf.Pdf, color_space: pikepdf.Name) -> pikepdf.Stream:
    channels = 4 if color_space == pikepdf.Name.DeviceCMYK else 1
    return pdf.make_stream(
        b"\x00" * channels,
        Type=pikepdf.Name.XObject,
        Subtype=pikepdf.Name.Image,
        Width=1,
        Height=1,
        BitsPerComponent=8,
        ColorSpace=color_space,
    )


def _pdfa_case(tmp_path: Path, build: str) -> Path:
    """A one-page PDF showing one trait that decides whether it can be PDF/A-2b."""
    path = tmp_path / f"{build}.pdf"
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(200, 200))
    resources = page.obj.Resources = pikepdf.Dictionary()
    content = b""
    if build == "visible_unembedded_font":
        resources.Font = pikepdf.Dictionary(F1=_font(pdf, embedded=False))
        content = b"BT /F1 12 Tf 10 10 Td (seen) Tj ET"
    elif build == "invisible_unembedded_font":
        resources.Font = pikepdf.Dictionary(F1=_font(pdf, embedded=False))
        content = b"q BT 3 Tr /F1 12 Tf 10 10 Td (unseen) Tj ET Q"
    elif build == "embedded_font":
        resources.Font = pikepdf.Dictionary(F1=_font(pdf, embedded=True))
        content = b"BT /F1 12 Tf 10 10 Td (seen) Tj ET"
    elif build == "unembedded_font_in_form":
        form = pdf.make_stream(
            b"BT /F1 12 Tf 10 10 Td (seen) Tj ET",
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Form,
            BBox=[0, 0, 200, 200],
            Resources=pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=_font(pdf, embedded=False))),
        )
        resources.XObject = pikepdf.Dictionary(Fm0=form)
        content = b"/Fm0 Do"
    elif build == "ocr_layer":
        word = OCRResult("Hello", [[10, 10], [90, 10], [90, 30], [10, 30]], 0.9)
        append_text_to_page(pdf, page, create_text_layer_commands([word], 0, 0, 200, 1, 1))
    elif build == "cmyk_fill":
        content = b"0 0 0 1 k 0 0 10 10 re f"
    elif build in ("cmyk_image", "gray_image"):
        space = pikepdf.Name.DeviceCMYK if build == "cmyk_image" else pikepdf.Name.DeviceGray
        resources.XObject = pikepdf.Dictionary(Im0=_image(pdf, space))
        content = b"q 10 0 0 10 0 0 cm /Im0 Do Q"
    elif build in ("cmyk_inline_image", "gray_inline_image"):
        space, samples = (
            (b"/CMYK", b"\0\0\0\xff") if build == "cmyk_inline_image" else (b"/G", b"\0")
        )
        content = (
            b"q 10 0 0 10 0 0 cm BI /W 1 /H 1 /BPC 8 /CS " + space + b" ID " + samples + b" EI Q"
        )
    elif build in ("cmyk_intent", "rgb_intent"):
        components = 4 if build == "cmyk_intent" else 3
        profile = pdf.make_stream(b"icc profile", N=components)
        pdf.Root.OutputIntents = pikepdf.Array(
            [
                pikepdf.Dictionary(
                    Type=pikepdf.Name.OutputIntent,
                    S=pikepdf.Name.GTS_PDFX,
                    OutputConditionIdentifier=pikepdf.String("Custom"),
                    DestOutputProfile=profile,
                )
            ]
        )
    elif build == "pdfa_claim":
        with pdf.open_metadata() as meta:
            meta["pdfaid:part"] = "3"
            meta["pdfaid:conformance"] = "B"
    elif build == "attachment":
        pdf.attachments["invoice.xml"] = pikepdf.AttachedFileSpec(pdf, b"<invoice/>")
    elif build == "javascript":
        pdf.Root.OpenAction = pikepdf.Dictionary(
            S=pikepdf.Name.JavaScript, JS=pikepdf.String("app.alert(1)")
        )
    elif build == "link_javascript":
        page.obj.Annots = pdf.make_indirect(
            pikepdf.Array(
                [
                    pikepdf.Dictionary(
                        Type=pikepdf.Name.Annot,
                        Subtype=pikepdf.Name.Link,
                        Rect=[0, 0, 10, 10],
                        A=pikepdf.Dictionary(S=pikepdf.Name.JavaScript, JS=pikepdf.String("x")),
                    )
                ]
            )
        )
    if content:
        page.obj.Contents = pdf.make_stream(content)
    encryption = pikepdf.Encryption(owner="owner", user="") if build == "encrypted" else None
    pdf.save(path, encryption=encryption or False)
    return path


@pytest.mark.parametrize(
    "content",
    [
        b"q 1 0 0 1 0 0 cm Q Q 0.5 0 0 0.5 0 0 cm",
        b"q 0.5 0 0 0.5 0 0 cm",
        b"q Q",
    ],
)
def test_appended_text_ignores_unbalanced_state(tmp_path: Path, content: bytes) -> None:
    """A Q the page has no q for, or a q it never closes, leaves the text in default user space."""
    pdf_path = tmp_path / "unbalanced.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(612, 792))
        page.Contents = pdf.make_stream(content)
        word = OCRResult("ZEBRAQUOTA", [[300, 100], [500, 100], [500, 140], [300, 140]], 1.0)
        append_text_to_page(pdf, page, create_text_layer_commands([word], 0, 0, 792, 1, 1))
        pdf.save(pdf_path)

    words = re.findall(r'xMin="([\d.]+)"[^>]*>(\w+)</word>', _pdftotext(pdf_path, "-bbox"))
    assert {word: float(x) for x, word in words}["ZEBRAQUOTA"] == pytest.approx(300, abs=2)


def _helvetica(pdf: pikepdf.Pdf) -> pikepdf.Dictionary:
    return pikepdf.Dictionary(
        Font=pikepdf.Dictionary(
            F1=pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
            )
        )
    )


def _page_with_text(path: Path, content: bytes, form: bytes | None = None) -> None:
    """One page drawing ``content``; ``form``, when given, is the form /Fm0 it may draw."""
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 100))
        page.Resources = _helvetica(pdf)
        if form is not None:
            page.Resources.XObject = pikepdf.Dictionary(
                Fm0=pdf.make_stream(
                    form,
                    Type=pikepdf.Name.XObject,
                    Subtype=pikepdf.Name.Form,
                    BBox=[0, 0, 200, 100],
                    Resources=_helvetica(pdf),
                )
            )
        page.Contents = pdf.make_stream(content)
        pdf.save(path)


@pytest.mark.parametrize(
    ("content", "form", "native"),
    [
        (b"BT /F1 12 Tf 10 50 Td 14 TL (typed) ' ET", None, True),
        (b'BT /F1 12 Tf 10 50 Td 14 TL 0 0 (typed) " ET', None, True),
        (b"q /Fm0 Do Q", b"BT /F1 12 Tf 10 50 Td (typed) Tj ET", True),
        (b"q /Fm0 Do Q", b"BT /F1 12 Tf 3 Tr 10 50 Td (scanned) Tj ET", False),
        (b"q /Fm0 Do Q", b"/Fm0 Do", False),
        (b"q 10 0 0 10 0 0 cm 0 0 1 1 re f Q", None, False),
    ],
)
def test_native_text_seen_however_shown(
    tmp_path: Path, content: bytes, form: bytes | None, native: bool
) -> None:
    """Text shown by ' or ", or inside a form, is the page's own text; a form
    drawing itself is read once."""
    path = tmp_path / "page.pdf"
    _page_with_text(path, content, form)

    assert has_native_text(path) is native
    assert get_pages_with_native_text(path, 1) == ({1} if native else set())


def test_grafted_ocr_form_is_stripped(tmp_path: Path) -> None:
    """Another tool's OCR layer drawn through a form is found and removed, the scan kept."""
    path = tmp_path / "page.pdf"
    _page_with_text(
        path,
        b"q 0 0 1 rg 0 0 50 50 re f Q q 1 0 0 1 0 0 cm /Fm0 Do Q",
        b"BT 3 Tr /F1 12 Tf 10 50 Td (OLDLAYER) Tj ET",
    )

    with pikepdf.open(path) as pdf:
        page = pdf.pages[0]
        assert page_has_ocr_text(page) is True
        assert strip_invisible_text(page, pdf) == 1
        assert page_has_ocr_text(page) is False
        operators = [str(op) for _operands, op in pikepdf.parse_content_stream(page)]
    assert "f" in operators
    assert "Do" not in operators


_OLD_LAYER = b"BT 3 Tr /F1 12 Tf 10 50 Td (OLDLAYER) Tj ET"
_BLUE_SQUARE = b"q 0 0 1 rg 0 0 50 50 re f Q"


@pytest.mark.parametrize(
    ("outer", "inner"),
    [
        (_BLUE_SQUARE + b" /Fm1 Do", _OLD_LAYER),
        (_BLUE_SQUARE + b" " + _OLD_LAYER, None),
    ],
    ids=["form-in-form", "wrapped-page"],
)
def test_nested_ocr_layer_is_stripped(tmp_path: Path, outer: bytes, inner: bytes | None) -> None:
    """An OCR layer as deep in forms as the page's OCR text is read goes with
    it; a second page drawing the same forms keeps its own."""
    path = tmp_path / "nested.pdf"
    stripped_path = tmp_path / "stripped.pdf"
    with pikepdf.Pdf.new() as pdf:
        form_resources = _helvetica(pdf)
        if inner is not None:
            form_resources.XObject = pikepdf.Dictionary(
                Fm1=pdf.make_stream(
                    inner,
                    Type=pikepdf.Name.XObject,
                    Subtype=pikepdf.Name.Form,
                    BBox=[0, 0, 200, 100],
                )
            )
        outer_form = pdf.make_stream(
            outer,
            Type=pikepdf.Name.XObject,
            Subtype=pikepdf.Name.Form,
            BBox=[0, 0, 200, 100],
            Resources=form_resources,
        )
        shared = pdf.make_indirect(pikepdf.Dictionary(XObject=pikepdf.Dictionary(Fm0=outer_form)))
        for _number in range(2):
            page = pdf.add_blank_page(page_size=(200, 100))
            page.obj.Resources = shared
            page.Contents = pdf.make_stream(b"q /Fm0 Do Q")
        pdf.save(path)

    with pikepdf.open(path) as pdf:
        first, second = pdf.pages
        assert page_has_ocr_text(first) is True
        assert strip_invisible_text(first, pdf) == 1
        assert page_has_ocr_text(first) is False
        assert page_has_ocr_text(second) is True
        pdf.save(stripped_path)

    first_text, second_text = _pdftotext(stripped_path).split("\f")[:2]
    assert "OLDLAYER" not in first_text
    assert "OLDLAYER" in second_text
    assert _blue_pixels(stripped_path, tmp_path) == [2500, 2500]


def _blue_pixels(path: Path, tmp_path: Path) -> list[int]:
    """The count of pure blue pixels on each page, rendered at 72 DPI."""
    from PIL import Image

    subprocess.run(
        ["pdftoppm", "-r", "72", "-png", str(path), str(tmp_path / "page")],
        check=True,
        timeout=30,
    )
    counts = []
    for rendered in sorted(tmp_path.glob("page*.png")):
        with Image.open(rendered) as image:
            colors = image.convert("RGB").getcolors(1 << 16) or []
            counts.append(sum(count for count, color in colors if color == (0, 0, 255)))
    return counts


@pytest.mark.parametrize(("stored", "turn", "shown"), [(0, 90, 90), (90, 270, 0), (270, 180, 90)])
def test_sideways_overlay_page_is_shown_upright(tmp_path: Path, stored, turn, shown) -> None:
    """A page found sideways keeps its content and text layer, turned upright by /Rotate."""
    original = _text_layer_pdf(tmp_path / "original.pdf", None)
    with pikepdf.open(original, allow_overwriting_input=True) as pdf:
        pdf.pages[0].obj.Rotate = stored
        pdf.save(original)
    layer = _text_layer_pdf(tmp_path / "layer.pdf", "NEWOCR")
    out = tmp_path / "out.pdf"

    pdf_assembly.merge_text_layer(original, layer, out, [PagePlan(PageAction.OVERLAY, turn=turn)])

    with pikepdf.open(out) as merged:
        assert int(merged.pages[0].obj.get("/Rotate", 0)) == shown
