"""Perspective read from how the text margins move down the page."""

import cv2
import numpy as np
import pytest

from bigocrpdf.services.perspective_margins import (
    detect_perspective_distortion,
    gentle_margin_perspective_correction,
)


def _text_block(narrowing: float = 0.0, shear: float = 0.0) -> np.ndarray:
    """Lines of word-like bars whose margins close in by ``narrowing`` pixels
    each side from top to bottom, and shift right by ``shear`` per row."""
    height, width = 1000, 800
    page = np.full((height, width, 3), 255, np.uint8)
    for y in range(80, 940, 30):
        left = int(100 + narrowing * y / height + shear * y)
        right = int(700 - narrowing * y / height + shear * y)
        for x in range(left, right, 14):
            cv2.rectangle(page, (x, y), (min(x + 10, right), y + 12), (0, 0, 0), -1)
    return page


def test_keystone_margins_are_perspective():
    assert detect_perspective_distortion(_text_block(narrowing=200)) is not None


def test_margins_shifting_together_are_skew_not_perspective():
    assert detect_perspective_distortion(_text_block(shear=0.15)) is None


@pytest.mark.parametrize(
    ("narrowing", "corrected"),
    [(20, False), (60, True), (120, False)],
    ids=["under-10%", "in-range", "over-30%"],
)
def test_gentle_correction_needs_moderate_convergence(narrowing: float, corrected: bool):
    """Under 10% is no perspective; over 30% is a layout, not a camera angle."""
    result = gentle_margin_perspective_correction(_text_block(narrowing=narrowing))

    assert (result is not None) is corrected
