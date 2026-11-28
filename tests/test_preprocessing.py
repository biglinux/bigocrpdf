"""Tests for image preprocessing functions."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bigocrpdf.cli_ocr_commands import _build_ocr_config
from bigocrpdf.cli_parser import build_parser
from bigocrpdf.services.ocr import preprocess_deskew
from bigocrpdf.services.ocr.config import OCRConfig
from bigocrpdf.services.ocr.ppocr_native import Detector
from bigocrpdf.services.ocr.preprocess_deskew import (
    _detect_skew_hough,
    measure_box_angles,
    probmap_angle_deskew,
    rotate_image,
)
from bigocrpdf.services.ocr.preprocess_enhance import (
    adjust_brightness,
    apply_clahe,
    clean_borders,
    denoise,
    sharpen_text,
)
from bigocrpdf.services.ocr.preprocessor import ImagePreprocessor
from bigocrpdf.services.perspective_margins import trim_white_borders


def _make_bgr(h=100, w=100, value=128):
    """Create a solid-color BGR image."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def _make_text_image(h=200, w=400):
    """Create a synthetic document image with dark text on white background."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)  # White bg
    cv2.putText(img, "Hello World", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    return img


def test_preprocessor_checks_cancellation_between_heavy_phases(monkeypatch):
    preprocessor = ImagePreprocessor(OCRConfig(enable_preprocessing=True), Detector())
    image = _make_bgr()
    phases = []

    monkeypatch.setattr(
        preprocessor,
        "_apply_geometric_corrections",
        lambda value, *, cancel_check=None: phases.append("geometry") or value,
    )
    monkeypatch.setattr(
        "bigocrpdf.services.ocr.preprocessor.apply_color_enhancements",
        lambda value, _config: phases.append("color") or value,
    )

    checks = 0

    def cancel_check():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        preprocessor.process(image, cancel_check=cancel_check)

    assert phases == ["geometry"]


@pytest.mark.parametrize(
    ("flag", "cleaned"), [("--border-clean", True), ("--vintage", False), ("--vintage-bw", False)]
)
def test_cli_enhancement_flag_alone_reaches_ocr_input(flag, cleaned):
    """--border-clean cleans what OCR reads; the vintage look is for the page only."""
    args = build_parser().parse_args(
        ["ocr", "in.pdf", "-o", "out.pdf", "--no-dewarp", "--no-deskew", "--no-perspective", flag]
    )
    page = _make_text_image()
    page[:30, :30] = 0  # a scanner's dark corner, touching two edges

    result = ImagePreprocessor(_build_ocr_config(args), Detector()).process(page)

    assert bool((result[:30, :30] == 255).all()) is cleaned
    assert np.array_equal(result[40:, 40:], page[40:, 40:])


class TestRotateImage:
    """Tests for rotate_image."""

    def test_zero_angle_preserves(self):
        img = _make_bgr()
        result = rotate_image(img, 0)
        np.testing.assert_array_equal(result, img)

    def test_preserves_dimensions(self):
        img = _make_bgr(h=200, w=300)
        result = rotate_image(img, 15)
        assert result.shape == img.shape

    def test_90_degree_rotation(self):
        img = _make_bgr(h=200, w=300)
        result = rotate_image(img, 90)
        assert result.shape == img.shape

    def test_negative_angle(self):
        img = _make_bgr(h=100, w=100)
        result = rotate_image(img, -5)
        assert result.shape == img.shape


class TestMeasureBoxAngles:
    """Tests for measure_box_angles."""

    def test_horizontal_box_returns_near_zero(self):
        box = np.array([[10, 50], [200, 50], [200, 70], [10, 70]], dtype=np.float32)
        angles, _ys, _widths = measure_box_angles([box], page_width=400)
        assert len(angles) == 1
        assert abs(angles[0]) < 1.0

    def test_too_narrow_box_filtered(self):
        box = np.array([[10, 50], [15, 50], [15, 60], [10, 60]], dtype=np.float32)
        angles, _, _ = measure_box_angles([box], page_width=400)
        assert len(angles) == 0

    def test_high_angle_box_filtered(self):
        # Create a nearly vertical box (angle > 15°)
        box = np.array([[100, 0], [110, 200], [120, 200], [110, 0]], dtype=np.float32)
        angles, _, _ = measure_box_angles([box], page_width=400)
        assert len(angles) == 0

    def test_multiple_boxes(self):
        box1 = np.array([[10, 50], [200, 52], [200, 72], [10, 70]])
        box2 = np.array([[10, 100], [200, 103], [200, 123], [10, 120]])
        angles, _ys, _widths = measure_box_angles([box1, box2], page_width=400)
        assert len(angles) == 2

    def test_empty_boxes(self):
        angles, _ys, _widths = measure_box_angles([], page_width=400)
        assert len(angles) == 0


def test_hough_skew_accepts_flat_opencv_line_vectors(monkeypatch):
    """OpenCV bindings may expose Vec4i rows as either N×4 or N×1×4."""
    lines = np.array(
        [
            [0, 10, 200, 20],
            [0, 20, 200, 30],
            [0, 30, 200, 40],
        ],
        dtype=np.int32,
    )
    monkeypatch.setattr(cv2, "HoughLinesP", lambda *_args, **_kwargs: lines)

    angles = _detect_skew_hough(np.zeros((100, 220), dtype=np.uint8), 220)

    assert len(angles) == 3


class TestAdjustBrightness:
    """Tests for adjust_brightness."""

    def test_factor_one_no_change(self):
        img = _make_bgr(value=128)
        result = adjust_brightness(img, 1.0)
        # HSV conversion may have minor rounding differences
        diff = np.abs(result.astype(int) - img.astype(int))
        assert diff.max() <= 2

    def test_brighten(self):
        img = _make_bgr(value=100)
        result = adjust_brightness(img, 1.5)
        assert result.mean() > img.mean()

    def test_darken(self):
        img = _make_bgr(value=200)
        result = adjust_brightness(img, 0.5)
        assert result.mean() < img.mean()

    def test_clamps_to_255(self):
        img = _make_bgr(value=200)
        result = adjust_brightness(img, 5.0)
        assert result.max() <= 255

    def test_output_shape_preserved(self):
        img = _make_bgr(h=50, w=80)
        result = adjust_brightness(img, 1.2)
        assert result.shape == img.shape


class TestApplyClahe:
    """Tests for apply_clahe."""

    def test_output_shape_preserved(self):
        img = _make_text_image()
        result = apply_clahe(img)
        assert result.shape == img.shape

    def test_returns_uint8(self):
        img = _make_text_image()
        result = apply_clahe(img)
        assert result.dtype == np.uint8

    def test_custom_clip_limit(self):
        img = _make_text_image()
        result = apply_clahe(img, clip_limit=4.0)
        assert result.shape == img.shape


class TestDenoise:
    """Tests for denoise."""

    def test_output_shape_preserved(self):
        img = _make_bgr(h=100, w=100)
        result = denoise(img)
        assert result.shape == img.shape

    def test_reduces_noise(self):
        # Create noisy image
        img = _make_bgr(h=100, w=100, value=128)
        rng = np.random.default_rng(42)
        noise = rng.integers(-30, 30, img.shape, dtype=np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        result = denoise(noisy)
        # Denoised should have lower variance than noisy input
        assert result.std() < noisy.std() + 5  # allow some tolerance

    @pytest.mark.parametrize(("noise_sigma", "filter_name"), [(0, "bilateral"), (20, "nl_means")])
    def test_only_a_noisy_page_takes_nl_means(self, monkeypatch, noise_sigma, filter_name):
        """Sharp text alone must not count as noise: NL-means costs 20 times more."""
        used = []
        monkeypatch.setattr(
            cv2, "bilateralFilter", lambda img, **_kwargs: used.append("bilateral") or img
        )
        monkeypatch.setattr(
            cv2, "fastNlMeansDenoisingColored", lambda img, *_args: used.append("nl_means") or img
        )
        page = np.full((400, 600, 3), 255, dtype=np.uint8)
        for y in range(30, 400, 30):
            cv2.putText(page, "Hello World text line", (10, y), 0, 0.8, (0, 0, 0), 2)
        noise = np.random.default_rng(7).normal(0, noise_sigma, page.shape[:2])
        noisy = np.clip(page * 0.8 + 20 + noise[..., None], 0, 255).astype(np.uint8)

        denoise(noisy)

        assert used == [filter_name]


class TestSharpenText:
    """Tests for sharpen_text."""

    def test_output_shape_preserved(self):
        img = _make_text_image()
        result = sharpen_text(img)
        assert result.shape == img.shape

    def test_returns_uint8(self):
        img = _make_text_image()
        result = sharpen_text(img)
        assert result.dtype == np.uint8


class TestCleanBorders:
    """Tests for clean_borders."""

    def test_output_shape_preserved(self):
        img = _make_text_image()
        result = clean_borders(img)
        assert result.shape == img.shape

    def test_removes_dark_border(self):
        # Create image with dark border
        img = np.full((200, 200, 3), 255, dtype=np.uint8)
        img[:, 0:3] = 0  # Left dark border
        img[:, -3:] = 0  # Right dark border
        img[0:3, :] = 0  # Top dark border
        img[-3:, :] = 0  # Bottom dark border
        result = clean_borders(img)
        # Borders should be mostly white now
        assert result[0, 0].mean() > 200

    def test_keeps_dark_content_covering_most_of_the_page(self):
        """A photograph bleeding off the edge is content, not a scanner border."""
        img = np.full((200, 200, 3), 255, dtype=np.uint8)
        img[:, :140] = 30

        result = clean_borders(img)

        np.testing.assert_array_equal(result, img)


class TestTrimWhiteBorders:
    """Tests for trim_white_borders."""

    def test_trims_white_border(self):
        # Create image with white border around dark content
        img = np.full((200, 200, 3), 255, dtype=np.uint8)  # All white
        img[50:150, 50:150] = 50  # Dark center content
        result = trim_white_borders(img)
        # Result should be smaller than original
        assert result.shape[0] < img.shape[0]
        assert result.shape[1] < img.shape[1]

    def test_all_white_returns_original(self):
        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        result = trim_white_borders(img)
        assert result.shape == img.shape

    def test_no_border_returns_similar(self):
        img = np.full((100, 100, 3), 50, dtype=np.uint8)
        result = trim_white_borders(img)
        # With margin padding, result should be very close to original size
        assert abs(result.shape[0] - img.shape[0]) <= 10
        assert abs(result.shape[1] - img.shape[1]) <= 10

    def test_preserves_channels(self):
        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        img[30:70, 30:70] = 0
        result = trim_white_borders(img)
        assert result.ndim == 3
        assert result.shape[2] == 3


def test_deskew_leaves_an_image_too_narrow_for_a_text_line():
    detector = SimpleNamespace(
        boxes=lambda *_args: [],
        probability_map=lambda image: np.zeros(image.shape[:2], np.float32),
    )
    narrow = _make_bgr(h=40, w=8, value=255)

    result = probmap_angle_deskew(detector, narrow)

    np.testing.assert_array_equal(result, narrow)


def test_deskew_of_a_single_line_turns_no_further_than_the_clamp(monkeypatch):
    turned = []
    monkeypatch.setattr(
        preprocess_deskew, "rotate_image", lambda image, angle: turned.append(angle) or image
    )
    # Five boxes on one line, so the fit has no vertical spread.
    fit = preprocess_deskew._weighted_angle_fit(
        np.full(5, 12.0), np.full(5, 100.0), np.ones(5), 1000
    )

    preprocess_deskew._apply_ocr_box_angle_fit(None, _make_bgr(), fit, 100, 1000)

    assert turned == [5.0]


def _page_tilted_by_rows(top_deg: float, bottom_deg: float, size=(1200, 1800)):
    """Text rows tilted by an angle linear in their height (a page shot at an
    angle), in the upper two thirds of the page; and each row's center and angle.

    A positive angle falls to the right, as the deskew measures it.
    """
    width, height = size
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    rows = np.linspace(height * 0.08, height * 0.62, 14)
    angles = top_deg + (bottom_deg - top_deg) * rows / height
    for row, (y, angle) in enumerate(zip(rows, angles, strict=True)):
        line = np.full_like(page, 255)
        cv2.putText(
            line,
            f"Row {row:02d} of a page shot at an angle",
            (110, int(y) + 12),
            0,
            1.2,
            (0,) * 3,
            3,
        )
        turn = cv2.getRotationMatrix2D((width / 2, y), -angle, 1.0)
        page = np.minimum(page, cv2.warpAffine(line, turn, (width, height), borderValue=(255,) * 3))
    return page, rows, angles


def _row_angles(image: np.ndarray) -> np.ndarray:
    """Each text row's angle, from a line fitted through its dilated ink."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    rows = cv2.dilate(ink, np.ones((3, image.shape[1] // 40), np.uint8))
    contours, _ = cv2.findContours(rows, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    angles = []
    for contour in contours:
        points = contour.reshape(-1, 2).astype(np.float64)
        if np.ptp(points[:, 0]) > image.shape[1] * 0.3:
            angles.append(np.degrees(np.arctan(np.polyfit(points[:, 0], points[:, 1], 1)[0])))
    return np.array(angles)


def test_angular_perspective_leaves_rows_level(monkeypatch):
    """The warp levels the fitted tilt, mean included; no rotation may add it back."""
    page, rows, angles = _page_tilted_by_rows(1.0, 5.0)
    monkeypatch.setattr(
        preprocess_deskew,
        "_probmap_measured_angles",
        lambda *_args: (list(angles), list(rows), [800.0] * len(rows)),
    )
    trace = {}

    result = probmap_angle_deskew(None, page, trace=trace)

    assert trace["path"] == "angular_perspective"
    leveled = _row_angles(result)
    assert len(leveled) == len(rows)
    assert np.abs(leveled).max() < 0.3


def test_ocr_box_perspective_without_second_detection_leaves_rows_level():
    page, rows, angles = _page_tilted_by_rows(1.0, 5.0)
    height, width = page.shape[:2]
    fit = preprocess_deskew._weighted_angle_fit(angles, rows, np.full(len(rows), 800.0), height)
    no_boxes = SimpleNamespace(boxes=lambda *_args: [])

    result = preprocess_deskew._refine_ocr_box_perspective(no_boxes, page, fit, width, height)

    assert np.abs(_row_angles(result)).max() < 0.3


def test_fallback_deskew_turns_once_within_the_clamp(monkeypatch):
    """A page tilted past the clamp turns by the clamp, in one resampling."""
    page, _, _ = _page_tilted_by_rows(7.0, 7.0)
    turns = []
    rotate = preprocess_deskew.rotate_image
    monkeypatch.setattr(
        preprocess_deskew,
        "rotate_image",
        lambda image, angle: turns.append(angle) or rotate(image, angle),
    )

    result = preprocess_deskew.fallback_deskew(page)

    assert np.median(_row_angles(result)) == pytest.approx(2.0, abs=0.3)
    assert turns == [5.0]


def _warp_sources(monkeypatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every resampling the deskew makes, as (source, result) pairs."""
    made = []
    for name in ("warpAffine", "warpPerspective"):
        warp = getattr(cv2, name)

        def recording(source, *args, warp=warp, **kwargs):
            result = warp(source, *args, **kwargs)
            made.append((source, result))
            return result

        monkeypatch.setattr(preprocess_deskew.cv2, name, recording)
    return made


def _resampled_from(result, source, made) -> bool:
    return any(out is result and src is source for src, out in made)


# Most rows half a degree above the fitted line, a few far below it: the
# warp leaves a residual turn of about half a degree.
_RESIDUALS = np.array([0.5, 0.5, -1.2, 0.5, 0.5, 0.5, -1.2, 0.5, 0.5, 0.5, -1.2, 0.5, 0.5, -0.6])


def test_angular_perspective_and_turn_resample_once(monkeypatch):
    page, rows, angles = _page_tilted_by_rows(1.0, 5.0)
    monkeypatch.setattr(
        preprocess_deskew,
        "_probmap_measured_angles",
        lambda *_args: (list(angles + _RESIDUALS), list(rows), [800.0] * len(rows)),
    )
    made = _warp_sources(monkeypatch)
    trace = {}

    result = probmap_angle_deskew(None, page, trace=trace)

    assert trace["path"] == "angular_perspective"
    assert abs(trace["residual_rotation"]) > 0.3
    assert _resampled_from(result, page, made)


def test_refined_perspective_resamples_once(monkeypatch):
    page, rows, angles = _page_tilted_by_rows(0.0, 8.0)
    # The page as measured, then after the first warp, then after the second.
    replies = iter(
        [
            (list(angles), list(rows), [800.0] * len(rows)),
            (list(np.linspace(0.0, 1.5, len(rows))), list(rows), [800.0] * len(rows)),
            ([0.6] * len(rows), list(rows), [800.0] * len(rows)),
        ]
    )
    monkeypatch.setattr(preprocess_deskew, "_probmap_measured_angles", lambda *_args: next(replies))
    made = _warp_sources(monkeypatch)
    trace = {}

    result = probmap_angle_deskew(None, page, trace=trace)

    assert trace["path"] == "refine_perspective"
    assert next(replies, None) is None
    assert _resampled_from(result, page, made)


def test_ocr_box_warps_resample_once(monkeypatch):
    page, rows, angles = _page_tilted_by_rows(1.0, 5.0)
    height, width = page.shape[:2]
    fit = preprocess_deskew._weighted_angle_fit(
        angles + _RESIDUALS, rows, np.full(len(rows), 800.0), height
    )
    made = _warp_sources(monkeypatch)

    result = preprocess_deskew._refine_ocr_box_perspective(
        SimpleNamespace(boxes=lambda *_args: []), page, fit, width, height
    )

    assert abs(preprocess_deskew._weighted_median(fit.residuals, fit)) > 0.3
    assert _resampled_from(result, page, made)
