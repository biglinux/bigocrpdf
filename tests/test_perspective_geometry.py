"""Tests for perspective geometry functions."""

import numpy as np
import pytest

from bigocrpdf.services.perspective_document import (
    _is_convex_quad,
    _valid_refined_quad,
    correct_photo_perspective,
    detect_photo_document_borders,
    four_point_transform,
    order_points,
)


class TestOrderPoints:
    """Tests for order_points."""

    def test_already_ordered(self):
        pts = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype="float32")
        result = order_points(pts)
        np.testing.assert_array_almost_equal(result[0], [0, 0])  # top-left
        np.testing.assert_array_almost_equal(result[1], [100, 0])  # top-right
        np.testing.assert_array_almost_equal(result[2], [100, 100])  # bottom-right
        np.testing.assert_array_almost_equal(result[3], [0, 100])  # bottom-left

    def test_shuffled(self):
        pts = np.array([[100, 100], [0, 0], [0, 100], [100, 0]], dtype="float32")
        result = order_points(pts)
        np.testing.assert_array_almost_equal(result[0], [0, 0])
        np.testing.assert_array_almost_equal(result[1], [100, 0])
        np.testing.assert_array_almost_equal(result[2], [100, 100])
        np.testing.assert_array_almost_equal(result[3], [0, 100])

    def test_non_rectangular(self):
        pts = np.array([[10, 5], [90, 10], [85, 95], [5, 90]], dtype="float32")
        result = order_points(pts)
        # top-left: smallest sum = (5,90)→95 vs (10,5)→15 → (10,5)
        np.testing.assert_array_almost_equal(result[0], [10, 5])
        np.testing.assert_array_almost_equal(result[2], [85, 95])

    def test_output_shape(self):
        pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="float32")
        result = order_points(pts)
        assert result.shape == (4, 2)
        assert result.dtype == np.float32


class TestFourPointTransform:
    """Tests for four_point_transform."""

    def test_identity_transform(self):
        # Create a 100x100 test image with a known pattern
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[25:75, 25:75] = 255  # White square in center
        pts = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], dtype="float32")
        result = four_point_transform(img, pts)
        assert result.shape[0] > 0
        assert result.shape[1] > 0

    def test_crop_region(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        img[50:150, 50:150] = 128
        pts = np.array([[50, 50], [150, 50], [150, 150], [50, 150]], dtype="float32")
        result = four_point_transform(img, pts)
        # Result should be approximately 100x100
        assert abs(result.shape[0] - 100) <= 1
        assert abs(result.shape[1] - 100) <= 1


class TestIsConvexQuad:
    """Corner validation must answer, not raise.

    NumPy 2 raises on ``np.cross`` of two-element vectors instead of returning
    the scalar z-component. A raise here escapes the whole perspective
    cascade and is caught far above, turning the feature into a silent no-op
    that shows only as a log line.
    """

    SQUARE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype="float32")

    def test_a_square_is_convex(self):
        assert _is_convex_quad(self.SQUARE) is True

    def test_a_perspective_quad_is_convex(self):
        """The shape this function exists to accept: a photographed page."""
        quad = np.array([[10, 5], [190, 20], [180, 140], [20, 130]], dtype="float32")

        assert _is_convex_quad(quad) is True

    def test_a_bowtie_is_not_convex(self):
        """Two corners swapped is the defect it exists to reject."""
        bowtie = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype="float32")

        assert _is_convex_quad(bowtie) is False

    def test_a_reflex_corner_is_not_convex(self):
        arrowhead = np.array([[0, 0], [100, 0], [50, 40], [0, 100]], dtype="float32")

        assert _is_convex_quad(arrowhead) is False

    def test_integer_corners_are_accepted(self):
        """Contours arrive as int32, where a wrong dtype would silently overflow."""
        assert _is_convex_quad(self.SQUARE.astype(np.int32)) is True

    def test_a_large_reflex_quad_is_never_a_refined_page(self):
        """Large enough to pass the area check, so convexity alone refuses it."""
        dart = np.array([[0, 0], [800, 0], [800, 1000], [500, 300]], dtype="float32")

        assert _valid_refined_quad(dart, 800, 1000) is False


def _photo(dark: tuple[str, ...], frame: int = 120) -> np.ndarray:
    """A white page with a dark band of ``frame`` pixels along each named side."""
    image = np.full((1000, 800, 3), 255, np.uint8)
    bands = {
        "top": (slice(0, frame), slice(None)),
        "bottom": (slice(-frame, None), slice(None)),
        "left": (slice(None), slice(0, frame)),
        "right": (slice(None), slice(-frame, None)),
    }
    for side in dark:
        image[bands[side]] = 40
    return image


class TestPhotoBorders:
    def test_a_page_on_a_desk_is_found(self):
        assert detect_photo_document_borders(_photo(("top", "bottom", "left", "right"))) is not None

    def test_two_dark_sides_are_a_scan_not_a_photo(self):
        """A bound scan shows a binding shadow, not a desk around the page."""
        assert detect_photo_document_borders(_photo(("left", "right"), 40)) is None

    def test_a_thin_dark_frame_is_a_scan_not_a_photo(self):
        """Every side is dark, but the page fills over 92% of the image."""
        assert detect_photo_document_borders(_photo(("top", "bottom", "left", "right"), 12)) is None


# A 2400x3200 photograph from a camera whose focal length is 0.9 times its long
# side, the principal point at the center.
_FRAME = (3200, 2400)
_FOCAL = 0.9 * 3200


def _photographed_corners(width: float, height: float, pitch: float, yaw: float) -> np.ndarray:
    """Where a pinhole camera sees the corners of a width x height page turned
    by ``pitch`` about its horizontal axis, then ``yaw`` about its vertical one."""
    rx, ry = np.radians(pitch), np.radians(yaw)
    turn_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    turn_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    half_w, half_h = width / 2, height / 2
    page = np.array(
        [[-half_w, -half_h, 0], [half_w, -half_h, 0], [half_w, half_h, 0], [-half_w, half_h, 0]]
    )
    camera = page @ (turn_y @ turn_x).T + [0, 0, 1.6 * _FOCAL * height / _FRAME[0]]
    image_h, image_w = _FRAME
    x = _FOCAL * camera[:, 0] / camera[:, 2] + image_w / 2
    y = _FOCAL * camera[:, 1] / camera[:, 2] + image_h / 2
    return np.stack([x, y], axis=1).astype(np.float32)


def _corrected_aspect(corners: np.ndarray) -> float:
    corrected = correct_photo_perspective(np.zeros(_FRAME, np.uint8), corners)
    return corrected.shape[0] / corrected.shape[1]


class TestCorrectPhotoPerspective:
    """The page takes its true proportions, A4's or Letter's when close to them."""

    @pytest.mark.parametrize(
        ("width", "height", "expected"),
        [(210, 297, 297 / 210), (8.5, 11, 11 / 8.5), (200, 200, 1.0), (297, 210, 210 / 297)],
    )
    @pytest.mark.parametrize(("pitch", "yaw"), [(20, 10), (-25, -8), (10, 20), (30, 15)])
    def test_a_tilted_page_keeps_its_proportions(self, width, height, expected, pitch, yaw):
        scale = 1400 / max(width, height)
        corners = _photographed_corners(width * scale, height * scale, pitch, yaw)

        assert _corrected_aspect(corners) == pytest.approx(expected, rel=0.01)

    @pytest.mark.parametrize(
        ("width", "height", "expected"),
        [
            (850, 1100, (850, 1100)),
            (1000, 1400, (1000, 1414)),
            (1400, 1000, (1414, 1000)),
            (900, 900, (900, 900)),
        ],
    )
    def test_a_page_seen_head_on_keeps_its_proportions(self, width, height, expected):
        corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)

        corrected = correct_photo_perspective(
            np.zeros((height + 20, width + 20), np.uint8), corners
        )

        assert (corrected.shape[1], corrected.shape[0]) == expected

    @pytest.mark.parametrize(("pitch", "yaw"), [(20, 0), (0, 20), (-20, 0), (30, 0), (0, -30)])
    @pytest.mark.parametrize(("width", "height"), [(1000, 1200), (1200, 1000)])
    def test_a_page_tilted_about_one_axis_nears_its_proportions(self, width, height, pitch, yaw):
        """One vanishing point gives no focal length; a phone's, near the
        camera's 0.9, keeps the page within 2% at a 20 degree tilt, 5% at 30."""
        corners = _photographed_corners(width, height, pitch, yaw)
        tolerance = 0.02 if max(abs(pitch), abs(yaw)) <= 20 else 0.05

        assert _corrected_aspect(corners) == pytest.approx(height / width, rel=tolerance)
