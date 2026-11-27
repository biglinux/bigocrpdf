"""The quality gates that refuse a dewarp which blurs the text."""

import cv2
import numpy as np
import pytest

from bigocrpdf.services import contour_dewarp


def _text_page() -> np.ndarray:
    page = np.full((600, 480, 3), 255, np.uint8)
    for y in range(60, 560, 40):
        cv2.putText(page, "Lorem ipsum dolor sit", (30, y), 0, 0.9, (0, 0, 0), 2)
    return page


@pytest.mark.parametrize(("blur", "kept"), [(0, True), (9, False)])
def test_3d_dewarp_refuses_a_blurring_warp(monkeypatch, blur: int, kept: bool):
    """The warp is replaced by one that blurs, or one that keeps every pixel."""
    page = _text_page()
    warped = cv2.GaussianBlur(page, (blur, blur), 0) if blur else page.copy()
    monkeypatch.setattr(contour_dewarp, "_detect_page_boundary", lambda *_args: None)
    monkeypatch.setattr(contour_dewarp, "_apply_baseline_pass", lambda *_args: (warped, True, 6))

    result = contour_dewarp.dewarp_3d(page)

    assert (result is warped) is kept


@pytest.mark.parametrize(("blur", "too_blurry"), [(0, False), (9, True)])
def test_baseline_dewarp_refuses_a_blurring_warp(blur: int, too_blurry: bool):
    page = _text_page()
    warped = cv2.GaussianBlur(page, (blur, blur), 0) if blur else page.copy()
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)

    assert contour_dewarp._baseline_dewarp_is_too_blurry(gray, warped) is too_blurry
