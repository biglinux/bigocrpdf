"""Page-geometry hazards that could displace the text layer.

Each hazard below looks plausible from the code; the tests pin why it does not
happen, or that it does:

* **MediaBox origin**: the page image, rendered or scanned, starts at the
  MediaBox's top-left corner, and the text layer page at (0, 0); the merge
  moves the layer by the origin. ``TestMediaBoxOrigin`` checks it through the
  real ``merge_text_layer`` with positive and negative origins.

* **/UserUnit**: it scales the physical interpretation of user space; it does
  not change the numbers written into a content stream, so reading the raw
  MediaBox is correct. The hazard is mixing the two conventions, which
  ``TestUserUnit`` checks.

* **Overlay + /Rotate 90/270**: the OCR image is rotated (swapping width and
  height) while the MediaBox dimensions come back unswapped. Rotating the image
  is what makes its aspect match the page, so the mapping stays isotropic.
  Locked in by ``TestOverlayRotation``.

* **force_overlay over a geometrically corrected page**: reachable; the
  override yields to ``geometry_applied``. See ``TestForceOverlayWithGeometry``.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from bigocrpdf.services.ocr.backend_text_layer import BackendTextLayerMixin
from bigocrpdf.services.ocr.backend_text_layer_geometry import (
    _processed_page_dimensions,
)
from bigocrpdf.services.ocr.config import OCRConfig
from bigocrpdf.services.ocr.page_worker import page_is_standalone
from bigocrpdf.services.ocr.pdf_assembly import PageAction, PagePlan, merge_text_layer
from tests.positional_oracle import (
    by_token,
    extract_words,
    render_layer_pdf,
    requires_pdftotext,
    tokens,
    truth_to_metric_quads,
    write_truth_pdf,
)

PAGE = (612.0, 792.0)
IMAGE = (2550, 3300)


class _ModeBackend(BackendTextLayerMixin):
    def __init__(self) -> None:
        self.config = SimpleNamespace(image_export_format="original")


def _merged_displacement(tmp_path: Path, **page_attrs) -> tuple[float, float]:
    """Displacement between visible glyphs and the OCR layer after merging.

    The two sides use different tokens because poppler folds identical
    overlapping text into a single word, which would hide any offset.
    """
    base = tokens(4)
    visible = [replace(word, token="V" + word.token[1:]) for word in base]
    layer = [replace(word, token="L" + word.token[1:]) for word in base]

    original = write_truth_pdf(visible, PAGE, tmp_path / "orig.pdf", **page_attrs)
    # OCR reads the page's image, which shows the page from its MediaBox's corner.
    origin_x, origin_y = page_attrs.get("mediabox_origin", (0.0, 0.0))
    seen = [replace(word, x=word.x - origin_x, baseline=word.baseline - origin_y) for word in layer]
    text_layer = render_layer_pdf(
        truth_to_metric_quads(seen, PAGE, IMAGE), IMAGE, PAGE, tmp_path / "layer.pdf"
    )
    merged = tmp_path / "merged.pdf"
    merge_text_layer(original, text_layer, merged, [PagePlan(PageAction.OVERLAY)])

    words = by_token(extract_words(merged))
    assert "L00AAA" in words, "the OCR layer did not survive the merge"
    return (
        words["L00AAA"].x0 - words["V00AAA"].x0,
        words["L00AAA"].y_top - words["V00AAA"].y_top,
    )


@requires_pdftotext
class TestMediaBoxOrigin:
    """A non-zero MediaBox origin must not displace the text layer."""

    @pytest.mark.parametrize(
        "origin",
        [
            pytest.param((0.0, 0.0), id="zero"),
            pytest.param((20.0, 30.0), id="positive"),
            pytest.param((-15.0, 25.0), id="negative"),
        ],
    )
    def test_the_layer_stays_on_the_glyphs(self, tmp_path: Path, origin):
        delta_x, delta_y = _merged_displacement(tmp_path, mediabox_origin=origin)

        assert (delta_x, delta_y) == pytest.approx((0.0, 0.0), abs=0.5)

    def test_page_dimensions_ignore_the_origin(self):
        """Size is a difference, so the origin must not appear in it."""
        dimensions = _processed_page_dimensions(
            {}, {"mediabox": [20.0, 30.0, 615.0, 822.0]}, 2550, 3300
        )

        assert dimensions == pytest.approx((595.0, 792.0))


class TestUserUnit:
    """The hazard is mixing user-space units with physical ones, not /UserUnit."""

    def test_page_dimensions_stay_in_default_user_space(self):
        """Content-stream coordinates are unaffected by /UserUnit.

        ``resource_manager`` multiplies by it because it feeds the render-DPI
        budget, which is a physical question. The
        text-layer path must not, or the image and the text would be drawn at
        different scales.
        """
        page_info = {"mediabox": [0.0, 0.0, 612.0, 792.0], "user_unit": 3.0}

        dimensions = _processed_page_dimensions({}, page_info, 2550, 3300)

        assert dimensions == pytest.approx((612.0, 792.0))

    @requires_pdftotext
    def test_placement_is_unchanged_by_user_unit(self, tmp_path: Path):
        delta_x, delta_y = _merged_displacement(tmp_path, user_unit=3.0)

        assert (delta_x, delta_y) == pytest.approx((0.0, 0.0), abs=0.5)


class TestOverlayRotation:
    """Rotating the OCR image is what keeps the mapping isotropic."""

    @pytest.mark.parametrize("rotation", [90, 270])
    def test_rotated_pages_map_isotropically(self, rotation):
        """A landscape scan of a portrait page must not be squashed."""
        _, pdf_width, pdf_height, ocr_size = _ModeBackend()._setup_overlay_mode(
            {"image_prerotated": False},
            {"rotation": rotation, "mediabox": [0.0, 0.0, 612.0, 792.0]},
            (3300, 2550),
            1,
        )

        scale_x = pdf_width / ocr_size[0]
        scale_y = pdf_height / ocr_size[1]
        assert scale_x == pytest.approx(scale_y, rel=1e-6)

    def test_a_prerotated_image_is_not_rotated_again(self):
        """The worker already oriented it; rotating twice would transpose it."""
        _, _, _, ocr_size = _ModeBackend()._setup_overlay_mode(
            {"image_prerotated": True},
            {"rotation": 90, "mediabox": [0.0, 0.0, 612.0, 792.0]},
            (2550, 3300),
            1,
        )

        assert ocr_size == (2550, 3300)

    def test_a_prerotated_image_maps_to_the_displayed_page(self):
        """It shows the page turned by /Rotate, so its frame is the turned MediaBox."""
        _, pdf_width, pdf_height, ocr_size = _ModeBackend()._setup_overlay_mode(
            {"image_prerotated": True},
            {"rotation": 90, "mediabox": [0.0, 0.0, 842.0, 595.0]},
            (2480, 3508),
            1,
        )

        assert pdf_width / ocr_size[0] == pytest.approx(pdf_height / ocr_size[1], rel=1e-3)

    def test_a_page_without_a_mediabox_falls_back_to_pixels(self):
        """One pixel per point, so the mapping is at least self-consistent."""
        _, pdf_width, pdf_height, _ = _ModeBackend()._setup_overlay_mode(
            {"image_prerotated": False}, {"rotation": 0, "mediabox": None}, (300, 400), 1
        )

        assert (pdf_width, pdf_height) == (300.0, 400.0)


class TestStandaloneIsForcedByGeometry:
    """Without an inverse transform, corrected coordinates need the corrected image.

    There is no code anywhere that maps OCR boxes back through a perspective,
    dewarp or deskew transform. Correctness rests entirely on standalone mode
    replacing the image, so that guarantee is what gets tested.
    """

    @pytest.mark.parametrize("orientation_angle", [0, 90, 180, 270])
    @pytest.mark.parametrize("prerotated", [False, True])
    @pytest.mark.parametrize("pdf_rotation", [0, 90])
    def test_geometry_applied_always_selects_standalone(
        self, orientation_angle, prerotated, pdf_rotation
    ):
        result = _corrected_page() | {
            "orientation_angle": orientation_angle,
            "image_prerotated": prerotated,
            "original_pdf_rotation": pdf_rotation,
        }

        assert page_is_standalone(result, OCRConfig(), force_overlay=False) is True


class TestForceOverlayWithGeometry:
    """force_overlay keeps the original image of a masked or oversized page.

    Reachable in production: ``_build_chunk_work_items`` sets
    ``use_rendered_source`` for a masked (JBIG2 foreground/background) page
    whenever geometric correction is enabled, which is the default. The worker
    then renders the page, applies the corrections, and OCRs the corrected
    image; drawing that text over the original image would displace it.
    """

    def test_force_overlay_keeps_a_corrected_page_standalone(self):
        assert page_is_standalone(_corrected_page(), OCRConfig(), force_overlay=True) is True

    @pytest.mark.parametrize(
        ("vintage", "rendered_source", "standalone"),
        [(True, True, True), (True, False, False), (False, True, False)],
    )
    def test_vintage_redraws_only_a_page_render(self, vintage, rendered_source, standalone):
        """The vintage look exists to be shown: a render of the whole page is
        drawn anew with it, but never the page's own image, which lacks the rest."""
        result = _corrected_page() | {"geometry_applied": False, "rendered_source": rendered_source}

        assert (
            page_is_standalone(result, OCRConfig(enable_vintage_look=vintage), force_overlay=True)
            is standalone
        )

    @pytest.mark.parametrize("export_format", ["original", "jpeg"])
    def test_force_overlay_applies_to_an_uncorrected_page(self, export_format):
        """The original purpose survives: preserve the untouched composite."""
        result = _corrected_page() | {"geometry_applied": False, "orientation_angle": 90}

        assert (
            page_is_standalone(
                result, OCRConfig(image_export_format=export_format), force_overlay=True
            )
            is False
        )


def _corrected_page() -> dict:
    return {
        "page_num": 1,
        "orig_w": 2000,
        "orig_h": 3000,
        "proc_w": 2000,
        "proc_h": 3000,
        "orientation_angle": 0,
        "image_prerotated": False,
        "original_pdf_rotation": 0,
        "geometry_applied": True,
    }
