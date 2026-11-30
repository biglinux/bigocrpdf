"""The probability-map dewarp's displacement field."""

import numpy as np

from bigocrpdf.services.ocr.dewarp_probmap import _build_curvature_remap


def test_extreme_curvature_moves_no_row_past_sixty_pixels():
    """A misread baseline bowing 300 pixels would tear the page apart."""
    height, width = 1000, 800
    bow = 300.0 / (width / 2) ** 2
    baselines = [
        (y, lambda x, y=y: y + bow * (x - width / 2) ** 2, 0.0, float(width - 1))
        for y in (300.0, 600.0)
    ]

    map_x, map_y, max_curvature = _build_curvature_remap(baselines, height, width)

    assert map_x is not None
    assert map_y is not None
    displacement = np.abs(map_y - np.arange(height, dtype=np.float32)[:, np.newaxis])
    assert max_curvature <= 60.0
    assert float(displacement.max()) <= 60.0
