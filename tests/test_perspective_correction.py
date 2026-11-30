"""Tests for perspective correction orchestrator."""

from unittest.mock import patch

import cv2
import numpy as np

from bigocrpdf.services import perspective_correction
from bigocrpdf.services.perspective_correction import PerspectiveCorrector
from bigocrpdf.services.perspective_document import four_point_transform


class TestPerspectiveCorrector:
    """Tests for PerspectiveCorrector."""

    def test_init_default(self):
        pc = PerspectiveCorrector()
        assert pc.skew_threshold == 0.5
        assert pc.variance_threshold == 0.3
        assert pc.skip_skew is False

    def test_init_custom(self):
        pc = PerspectiveCorrector(skew_threshold=1.0, variance_threshold=0.5, skip_skew=True)
        assert pc.skew_threshold == 1.0
        assert pc.skip_skew is True

    def test_small_image_returns_input(self):
        pc = PerspectiveCorrector()
        # Very small image should pass through without errors
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        result = pc(img)
        assert result.shape[0] > 0

    def test_validate_correction_rejects_degraded(self):
        # Original with clear text-like horizontal structure
        original = np.full((100, 100, 3), 255, dtype=np.uint8)
        # Draw horizontal "text lines" (dark rows)
        for row in [20, 40, 60, 80]:
            original[row : row + 3, 10:90] = 0
        # Corrected: uniform gray (no text structure)
        corrected = np.full((100, 100, 3), 200, dtype=np.uint8)
        # Sharpness of original > corrected, so validation should reject
        assert PerspectiveCorrector._validate_correction(original, corrected, "test") is False

    def test_validate_correction_accepts_similar(self):
        original = np.full((100, 100, 3), 128, dtype=np.uint8)
        corrected = original.copy()
        assert PerspectiveCorrector._validate_correction(original, corrected, "test") is True

    def test_contour_correction_rejects_internal_document_frame(self):
        # Skewed, on a blank page: the inset alone tells this frame from the page edge.
        image = np.full((1000, 800, 3), 255, dtype=np.uint8)
        contour = np.array(
            [[40, 200], [760, 230], [740, 940], [60, 910]],
            dtype=np.float32,
        )

        with (
            patch(
                "bigocrpdf.services.perspective_correction.detect_document_contour",
                return_value=contour,
            ),
            patch(
                "bigocrpdf.services.perspective_correction.four_point_transform",
                wraps=four_point_transform,
            ) as transform,
        ):
            result = PerspectiveCorrector()._try_contour_correction(image)

        # None, not the image: an internal frame means this contour cannot
        # provide a correction, not that the page needs none, so the cascade
        # must continue to the gentle-margin step.
        assert result is None
        transform.assert_not_called()

    def test_contour_correction_uses_the_detected_contour_for_validation(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        contour = np.array([[5, 5], [95, 5], [90, 95], [10, 95]], dtype=np.float32)

        with (
            patch(
                "bigocrpdf.services.perspective_correction.detect_document_contour",
                return_value=contour,
            ) as detect,
            patch(
                "bigocrpdf.services.perspective_correction._contour_needs_perspective_correction",
                return_value=False,
            ) as needs_correction,
        ):
            result = PerspectiveCorrector()._try_contour_correction(image)

        assert result is None
        detect.assert_called_once_with(image)
        needs_correction.assert_called_once()
        np.testing.assert_array_equal(needs_correction.call_args.args[0], contour)

    def test_contour_correction_rejects_a_shrinking_crop(self):
        """Within the inset limit on every side, yet the crop keeps under half the page."""
        image = np.full((1000, 800, 3), 255, dtype=np.uint8)
        contour = np.array([[120, 150], [680, 160], [680, 850], [120, 840]], dtype=np.float32)

        with patch(
            "bigocrpdf.services.perspective_correction.detect_document_contour",
            return_value=contour,
        ):
            result = PerspectiveCorrector()._try_contour_correction(image)

        assert result is None

    def test_contour_correction_drops_a_warp_that_blurs_the_lines(self, monkeypatch):
        page = np.full((1000, 800, 3), 255, np.uint8)
        for top in range(150, 900, 60):
            page[top : top + 20, 80:720] = 0
        contour = np.array([[10, 12], [790, 8], [788, 990], [12, 992]], np.float32)
        monkeypatch.setattr(perspective_correction, "detect_document_contour", lambda _: contour)
        monkeypatch.setattr(
            perspective_correction, "_contour_needs_perspective_correction", lambda *_: True
        )
        monkeypatch.setattr(perspective_correction, "_ink_outside_contour", lambda *_: False)
        monkeypatch.setattr(
            perspective_correction,
            "four_point_transform",
            lambda image, _contour: np.full_like(image, 200),
        )

        assert PerspectiveCorrector()._try_contour_correction(page) is None

    def test_page_edge_and_its_shadow_are_not_ink_outside(self):
        """A white page on a darker table, its edge casting a shadow, is the page edge."""
        image = np.full((1000, 800, 3), 110, np.uint8)
        cv2.rectangle(image, (60, 50), (740, 950), (255, 255, 255), -1)
        image[50:955, 741:747] = 30
        image[951:957, 60:747] = 30
        contour = np.array([[60, 50], [740, 50], [740, 950], [60, 950]], np.float32)

        assert not perspective_correction._ink_outside_contour(image, contour)

    def test_cascade_drops_a_correction_that_blurs_the_lines(self, monkeypatch):
        page = np.full((400, 300, 3), 255, np.uint8)
        page[100:130, 40:260] = 0
        page[200:230, 40:260] = 0
        flattened = np.full_like(page, 200)
        monkeypatch.setattr(
            perspective_correction,
            "detect_photo_document_borders",
            lambda image: np.zeros((4, 2), np.float32),
        )
        monkeypatch.setattr(
            perspective_correction, "correct_photo_perspective", lambda image, corners: flattened
        )
        monkeypatch.setattr(perspective_correction, "detect_perspective_distortion", lambda _: None)
        monkeypatch.setattr(perspective_correction, "detect_document_contour", lambda _: None)
        monkeypatch.setattr(
            perspective_correction, "gentle_margin_perspective_correction", lambda _: None
        )
        corrector = PerspectiveCorrector(skip_skew=True)

        result = corrector(page)

        assert result is page
        assert "photo_borders:rejected_validation" in corrector.last_rejected


def test_validate_correction_rejects_validation_errors():
    original = np.zeros((20, 20, 3), dtype=np.uint8)
    invalid = np.empty((0, 0, 3), dtype=np.uint8)

    assert PerspectiveCorrector._validate_correction(original, invalid, "test") is False


def _skewed_form(
    *, text_outside_frame: bool, background: int = 255, frame: bool = True, page_number=False
):
    """A slightly rotated page: text in a printed frame, optionally a header and
    footer or a page number alone outside it."""
    height, width = 1754, 1240
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    x0, y0 = width // 12, height // 12
    if frame:
        cv2.rectangle(page, (x0, y0), (width - x0, height - y0), (0, 0, 0), 4)
    for row, y in enumerate(range(y0 + 80, height - y0 - 50, 45)):
        cv2.putText(page, f"Line {row} of the form", (x0 + 40, y), 0, 1, (0, 0, 0), 2)
    if text_outside_frame:
        cv2.putText(page, "HEADER OUTSIDE THE FRAME", (x0, y0 - 30), 0, 1.2, (0, 0, 0), 3)
        cv2.putText(page, "footer page 1", (x0, height - y0 + 60), 0, 1, (0, 0, 0), 2)
    if page_number:
        cv2.putText(page, "7", (width // 2, height - y0 + 50), 0, 1, (0, 0, 0), 2)
    if background != 255:
        canvas = np.full_like(page, background)
        small = cv2.resize(page, (width * 9 // 10, height * 9 // 10))
        top, left = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
        canvas[top : top + small.shape[0], left : left + small.shape[1]] = small
        page = canvas
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), 1.5, 1.0)
    return cv2.warpAffine(page, turn, (width, height), borderValue=(background,) * 3)


def test_contour_correction_keeps_text_outside_a_printed_frame():
    image = _skewed_form(text_outside_frame=True)
    corrector = PerspectiveCorrector(skip_skew=True)

    result = corrector(image)

    assert corrector.last_method != "contour_four_point"
    assert result.shape == image.shape


def test_contour_correction_keeps_a_page_number_outside_a_printed_frame():
    """One digit is far below any share of the outside area, and still text."""
    image = _skewed_form(text_outside_frame=False, page_number=True)
    corrector = PerspectiveCorrector(skip_skew=True)

    result = corrector(image)

    assert corrector.last_method != "contour_four_point"
    assert result.shape == image.shape


def test_contour_correction_still_crops_to_a_page_edge_on_a_plain_background():
    image = _skewed_form(text_outside_frame=False, background=190, frame=False)
    corrector = PerspectiveCorrector(skip_skew=True)

    result = corrector(image)

    assert corrector.last_method == "contour_four_point"
    assert result.shape[0] < image.shape[0] * 0.95
