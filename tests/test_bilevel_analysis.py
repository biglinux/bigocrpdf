"""Tests for bilevel image analysis and binarization."""

import numpy as np

from bigocrpdf.services.ocr.bilevel_analysis import (
    binarize,
)


class TestBinarize:
    """Tests for binarize()."""

    def test_output_is_binary(self):
        """Result should contain only 0 and 255."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(100, 100), dtype=np.uint8)
        result = binarize(img)
        unique = set(np.unique(result))
        assert unique <= {0, 255}

    def test_output_is_single_channel(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = binarize(img)
        assert len(result.shape) == 2

    def test_output_dtype(self):
        img = np.full((50, 50), 128, dtype=np.uint8)
        result = binarize(img)
        assert result.dtype == np.uint8

    def test_preserves_dimensions(self):
        img = np.zeros((123, 456), dtype=np.uint8)
        result = binarize(img)
        assert result.shape == (123, 456)

    def test_black_stays_black(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        result = binarize(img)
        assert np.all(result == 0)

    def test_white_stays_white(self):
        img = np.full((50, 50), 255, dtype=np.uint8)
        result = binarize(img)
        assert np.all(result == 255)

    def test_bimodal_separates_cleanly(self):
        """Image with two clear peaks should be separated correctly."""
        img = np.zeros((100, 100), dtype=np.uint8)
        img[:50, :] = 40  # dark region
        img[50:, :] = 220  # light region
        result = binarize(img)
        assert np.all(result[:50, :] == 0)
        assert np.all(result[50:, :] == 255)

    def test_bgr_input(self):
        """BGR color image should be handled."""
        img = np.full((50, 50, 3), 200, dtype=np.uint8)
        result = binarize(img)
        assert len(result.shape) == 2
        assert set(np.unique(result)) <= {0, 255}
