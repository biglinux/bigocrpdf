"""
Deskew functions for image preprocessing.

Contains all deskew-related algorithms: probmap-based angle measurement,
OCR-box angle measurement, morphological fallback, angular perspective
correction, and rotation utilities.
"""

import logging
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np

from bigocrpdf.services.ocr.ppocr_native import Detector

if TYPE_CHECKING:
    from bigocrpdf.services.ocr.dewarp_probmap import Baselines

logger = logging.getLogger(__name__)

# Below full OCR resolution: deskew needs only approximate box angles, and
# detecting at this size still finds the lines it fits.
_DESKEW_DETECT_SIDE_LEN = 1536

_BOX_MIN_WIDTH_RATIO = 0.05  # min OCR box width as fraction of page
_BOX_MAX_ANGLE = 15.0  # degrees: reject box and baseline angles above this
_TEXT_LINE_MIN_AREA = 500  # pixels²: ignore small contours
_TEXT_LINE_WIDTH_DIVISOR = 6  # min contour width = page_w / 6
_TEXT_LINE_HEIGHT_DIVISOR = 10  # max contour height = page_h / 10
_TEXT_LINE_MAX_ANGLE = 10.0  # degrees: reject steep contour angles
_ANGLE_NEAR_ZERO = 0.01  # degrees: treat as zero
_MIN_NONZERO_ANGLES = 5  # min non-zero samples for gradient check
_MAX_DESKEW_CLAMP = 5.0  # degrees: clamp final angle to ±this

_PERSPECTIVE_ANGLE_SPAN = 3.0  # degrees: min span for perspective
_PERSPECTIVE_RESIDUAL_STD = 1.5  # degrees: max noise in fit
_PERSPECTIVE_R_SQUARED = 0.3  # min R² for linear relationship

_CANNY_LOW = 50
_CANNY_HIGH = 150
_CANNY_APERTURE = 3
_HOUGH_MIN_LINE_LEN_DIV = 8  # divisor: min_len = page_w / 8
_HOUGH_MIN_LINE_LEN_FLOOR = 100  # pixels: absolute min line length
_HOUGH_THRESHOLD = 100
_HOUGH_MAX_LINE_GAP = 10

_MORPH_KERN_WIDTH_DIV = 10  # kernel width = page_w / 10


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by given angle, keeping original dimensions.

    Uses BORDER_REPLICATE to avoid introducing artificial white borders
    or expanding image bounds that confuse downstream OCR detection.

    Args:
        img: Input image
        angle: Rotation angle in degrees

    Returns:
        Rotated image at original dimensions
    """
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _clamp_skew(angle: float) -> float:
    return float(np.clip(angle, -_MAX_DESKEW_CLAMP, _MAX_DESKEW_CLAMP))


def _rotate_skew(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate by a measured skew, never past the clamp.

    Every deskew turn is clamped, here and in ``_skew_turn_matrix``: the
    measurements admit up to 15°.
    """
    return rotate_image(img, _clamp_skew(angle))


def _angular_perspective_matrix(
    shape: tuple[int, ...],
    angle_top: float,
    angle_bot: float,
) -> np.ndarray:
    """The projective warp that removes an angular perspective gradient.

    When a page is photographed at an angle, text lines near the camera
    (e.g. top of page) appear more tilted than lines farther away
    (bottom).  This creates a linear gradient in text-line angles that
    cannot be corrected by a single rotation.

    The warp rotates the top edge by ``-angle_top`` and the bottom edge by
    ``-angle_bot``, removing the differential rotation while preserving the
    overall page geometry: it shifts the top corners vertically by
    ``±tan(angle_top) * w/2`` and the bottom corners by
    ``±tan(angle_bot) * w/2``, mapping to a rectangle where all corners have
    zero angular offset.

    Args:
        shape: Shape of the image the warp applies to.
        angle_top: Measured text-line angle at page top (degrees).
        angle_bot: Measured text-line angle at page bottom (degrees).
    """
    h, w = shape[:2]
    half_w = w / 2.0
    dy_top = np.tan(np.radians(angle_top)) * half_w
    dy_bot = np.tan(np.radians(angle_bot)) * half_w

    # Order: TL, TR, BR, BL
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst = np.array(
        [
            [0, 0 + dy_top],
            [w, 0 - dy_top],
            [w, h - dy_bot],
            [0, h + dy_bot],
        ],
        dtype=np.float32,
    )
    logger.info(
        f"Angular perspective correction: "
        f"top={angle_top:+.2f}° → bot={angle_bot:+.2f}° "
        f"(dy_top={dy_top:+.1f}px, dy_bot={dy_bot:+.1f}px)"
    )
    return cv2.getPerspectiveTransform(src, dst)


def _skew_turn_matrix(shape: tuple[int, ...], angle: float) -> np.ndarray:
    """``_rotate_skew``'s turn as a 3x3 matrix, to follow a warp in one resampling."""
    h, w = shape[:2]
    turn = cv2.getRotationMatrix2D((w // 2, h // 2), _clamp_skew(angle), 1.0)
    return np.vstack([turn, [0.0, 0.0, 1.0]])


def _warp_page(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``img`` resampled once through ``matrix``, at its own size."""
    h, w = img.shape[:2]
    return cv2.warpPerspective(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def detect_text_boxes(detector: Detector, image: np.ndarray) -> list[np.ndarray]:
    """Text boxes on a BGR image, each a 4x2 float array.

    Empty when the detector is missing or fails: every caller has a geometric
    fallback, so a page is never lost to detection.
    """
    try:
        boxes = detector.boxes(image, _DESKEW_DETECT_SIDE_LEN)
    except InterruptedError:
        raise
    except (RuntimeError, OSError):
        logger.warning("Text detection failed", exc_info=True)
        return []
    return [np.asarray(box, dtype=np.float64) for box in boxes]


def measure_box_angles(
    boxes: list[np.ndarray], page_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure text-line angles from detection boxes.

    Args:
        boxes: Detection boxes, each a 4×2 array.
        page_width: Page width in pixels for filtering.

    Returns:
        (angles, y_positions, widths): arrays of filtered measurements.
    """
    angles = []
    ys = []
    weights = []
    for box in boxes:
        dx = box[1][0] - box[0][0]
        dy = box[1][1] - box[0][1]
        width = float(np.hypot(dx, dy))
        if width < page_width * _BOX_MIN_WIDTH_RATIO:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) > _BOX_MAX_ANGLE:
            continue
        angles.append(angle)
        ys.append(float(np.mean(box[:, 1])))
        weights.append(width)
    return np.array(angles), np.array(ys), np.array(weights)


def _extract_text_line_angles(
    contours,
    h: int,
    w: int,
) -> tuple[list[float], list[float]]:
    """Extract skew angles from text-line-shaped contours.

    Returns (angles, y_positions) for contours matching text-line shape.
    """
    text_angles: list[float] = []
    text_y_positions: list[float] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        _x, y, bw, bh = cv2.boundingRect(cnt)
        if (
            bw > w // _TEXT_LINE_WIDTH_DIVISOR
            and bh < h // _TEXT_LINE_HEIGHT_DIVISOR
            and bw > bh * 2
            and area > _TEXT_LINE_MIN_AREA
        ):
            rect = cv2.minAreaRect(cnt)
            angle = rect[-1]
            if angle < -45:
                angle = 90 + angle
            elif angle > 45:
                angle = angle - 90
            if abs(angle) < _TEXT_LINE_MAX_ANGLE:
                text_angles.append(angle)
                text_y_positions.append(float(y + bh / 2))
    return text_angles, text_y_positions


def _has_perspective_gradient(
    text_angles: list[float],
    text_y_positions: list[float],
    h: int,
) -> bool:
    """Return True if angles show a linear perspective gradient (not uniform skew)."""
    arr_a = np.array(text_angles)
    arr_y = np.array(text_y_positions)
    nz_mask = np.abs(arr_a) > _ANGLE_NEAR_ZERO
    if int(nz_mask.sum()) < _MIN_NONZERO_ANGLES:
        return False
    nz_a, nz_y = arr_a[nz_mask], arr_y[nz_mask]
    y_mean, a_mean = nz_y.mean(), nz_a.mean()
    cov = np.sum((nz_y - y_mean) * (nz_a - a_mean))
    var_y = np.sum((nz_y - y_mean) ** 2)
    if var_y <= 0:
        return False
    slope = cov / var_y
    angle_span = abs(slope * h)
    predicted = a_mean + slope * (nz_y - y_mean)
    residual_std = float(np.std(nz_a - predicted))
    ss_res = float(np.sum((nz_a - predicted) ** 2))
    ss_tot = float(np.sum((nz_a - a_mean) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    if (
        angle_span > _PERSPECTIVE_ANGLE_SPAN
        and residual_std < _PERSPECTIVE_RESIDUAL_STD
        and r_squared > _PERSPECTIVE_R_SQUARED
    ):
        logger.debug(
            f"Perspective gradient: span={angle_span:.1f}° "
            f"over {h}px, residual_std={residual_std:.2f}°, "
            f"R²={r_squared:.3f} — skipping deskew"
        )
        return True
    return False


def _detect_skew_hough(gray: np.ndarray, w: int) -> list[float]:
    """Detect skew angles via Hough line transform on Canny edges."""
    edges = cv2.Canny(gray, _CANNY_LOW, _CANNY_HIGH, apertureSize=_CANNY_APERTURE)
    min_line_len = max(w // _HOUGH_MIN_LINE_LEN_DIV, _HOUGH_MIN_LINE_LEN_FLOOR)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=_HOUGH_THRESHOLD,
        minLineLength=min_line_len,
        maxLineGap=_HOUGH_MAX_LINE_GAP,
    )
    hough_angles: list[float] = []
    if lines is not None:
        line_vectors = np.asarray(lines)
        if line_vectors.size % 4:
            logger.debug(f"Ignoring malformed Hough line array with shape {line_vectors.shape}")
            return hough_angles
        for x1, y1, x2, y2 in line_vectors.reshape(-1, 4):
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx > dy * 3 and dx > 0:
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if abs(angle) < _TEXT_LINE_MAX_ANGLE:
                    hough_angles.append(angle)
    return hough_angles


def detect_skew(img: np.ndarray) -> float:
    """Detect skew angle using text-line morphological analysis.

    Primary: dilates binary text image horizontally to form text-line blobs,
    then computes the angle of each blob via minAreaRect.

    Fallback: Hough line transform, then contour span analysis.

    Result clamped to ±5°.
    """
    max_deskew = _MAX_DESKEW_CLAMP

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Too narrow for a text line, and for the line kernel, which would be empty.
    if w < _MORPH_KERN_WIDTH_DIV:
        return 0.0

    inverted = cv2.bitwise_not(gray)
    _, binary = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // _MORPH_KERN_WIDTH_DIV, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    text_angles, text_y_positions = _extract_text_line_angles(contours, h, w)

    if len(text_angles) >= 5:
        if _has_perspective_gradient(text_angles, text_y_positions, h):
            return 0.0
        median_angle = float(np.clip(np.median(text_angles), -max_deskew, max_deskew))
        logger.debug(f"Text-line skew: {median_angle:.2f}° ({len(text_angles)} lines)")
        return median_angle

    hough_angles = _detect_skew_hough(gray, w)
    if len(hough_angles) >= 3:
        median_angle = float(np.clip(np.median(hough_angles), -max_deskew, max_deskew))
        logger.debug(f"Hough skew: {median_angle:.2f}° ({len(hough_angles)} lines)")
        return median_angle

    try:
        from bigocrpdf.services.contour_dewarp import detect_skew_from_contours

        contour_angle = detect_skew_from_contours(img)
        if abs(contour_angle) > 0.5:
            clamped = float(np.clip(contour_angle, -max_deskew, max_deskew))
            logger.debug(
                f"Contour fallback skew: {clamped:.2f}° "
                f"(text lines: {len(text_angles)}, hough: {len(hough_angles)})"
            )
            return clamped
    except (cv2.error, ValueError):
        logger.debug("Contour skew fallback failed", exc_info=True)

    return 0.0


def fallback_deskew(img: np.ndarray) -> np.ndarray:
    """Fallback deskew using morphological analysis when OCR boxes unavailable.

    Uses the classical ``detect_skew`` method and applies rotation
    with optional refinement pass.
    """
    skew_angle = detect_skew(img)
    if abs(skew_angle) > 0.5:
        logger.debug(f"Fallback deskew: correcting {skew_angle:.2f}°")
        result = _rotate_skew(img, skew_angle)
        skew2 = detect_skew(result)
        if abs(skew2) > 1.0:
            # The refinement joins the first angle and the original turns once:
            # the clamp holds for the total, and the page is resampled once.
            total = _clamp_skew(skew_angle + skew2)
            if total != skew_angle:
                logger.debug(f"Fallback deskew: refinement {skew2:.2f}°, total {total:.2f}°")
                result = _rotate_skew(img, total)
        return result
    return img


class AngleFit(NamedTuple):
    angles: np.ndarray
    ys: np.ndarray
    weights: np.ndarray
    weight_sum: float
    y_mean: float
    angle_mean: float
    angle_top: float
    angle_bottom: float
    angle_span: float
    residuals: np.ndarray
    r_squared: float
    has_y_variance: bool


def _weighted_angle_fit(
    angles: np.ndarray,
    ys: np.ndarray,
    weights: np.ndarray,
    height: int,
) -> AngleFit:
    weight_sum = float(weights.sum())
    y_mean = float(np.sum(weights * ys) / weight_sum)
    angle_mean = float(np.sum(weights * angles) / weight_sum)
    cov = float(np.sum(weights * (ys - y_mean) * (angles - angle_mean)))
    var_y = float(np.sum(weights * (ys - y_mean) ** 2))

    if var_y < 1e-6:
        residuals = angles - angle_mean
        return AngleFit(
            angles,
            ys,
            weights,
            weight_sum,
            y_mean,
            angle_mean,
            angle_mean,
            angle_mean,
            0.0,
            residuals,
            0.0,
            False,
        )

    slope = cov / var_y
    angle_top = angle_mean + slope * (0 - y_mean)
    angle_bottom = angle_mean + slope * (height - y_mean)
    predicted = angle_mean + slope * (ys - y_mean)
    residuals = angles - predicted
    ss_res = float(np.sum(weights * residuals**2))
    ss_tot = float(np.sum(weights * (angles - angle_mean) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-6 else 0.0

    return AngleFit(
        angles,
        ys,
        weights,
        weight_sum,
        y_mean,
        angle_mean,
        angle_top,
        angle_bottom,
        abs(angle_bottom - angle_top),
        residuals,
        r_squared,
        True,
    )


def _weighted_median(values: np.ndarray, fit: AngleFit) -> float:
    """The median of ``values``, one per baseline of ``fit``, weighted by its width."""
    sorted_idx = np.argsort(values)
    cum_w = np.cumsum(fit.weights[sorted_idx])
    median_idx = int(np.searchsorted(cum_w, fit.weight_sum / 2.0))
    median_idx = min(median_idx, len(values) - 1)
    return float(values[sorted_idx[median_idx]])


def ocr_box_deskew(detector: Detector, img: np.ndarray) -> np.ndarray:
    """Deskew using OCR detection boxes for precise text-line angle measurement.

    Uses DBNet text detection boxes (quadrilaterals) instead of morphological
    blobs.  Detection boxes give precise text-line orientation because the
    neural network directly predicts tight-fitting quadrilaterals around
    each text region, whereas morphological dilation creates imprecise blobs
    whose angles are biased by character spacing and font metrics.

    Two correction modes:

    **Angular gradient** (span over 3°, R² over 0.4, at least 20 boxes):
        Text-line angles vary linearly from top to bottom, indicating
        residual perspective distortion.  A projective warp is applied
        that rotates the top and bottom of the page by different amounts,
        eliminating the gradient.  Any residual uniform skew joins the
        warp as a rotation, so the page is resampled once.

    **Uniform skew** (otherwise, when the mean angle passes 0.5°):
        A simple affine rotation by the weighted median angle is applied.

    Falls back to the classical morphological ``detect_skew`` method if
    OCR box detection fails or returns too few boxes.
    """
    h, w = img.shape[:2]
    boxes = detect_text_boxes(detector, img)
    if len(boxes) < 5:
        logger.debug(f"OCR box deskew: only {len(boxes)} boxes, falling back")
        return fallback_deskew(img)

    arr_a, arr_y, arr_w = measure_box_angles(boxes, w)
    if len(arr_a) < 5:
        logger.debug(f"OCR box deskew: only {len(arr_a)} valid boxes, falling back")
        return fallback_deskew(img)

    fit = _weighted_angle_fit(arr_a, arr_y, arr_w, h)
    return _apply_ocr_box_angle_fit(detector, img, fit, w, h)


def _apply_ocr_box_angle_fit(detector: Detector, img: np.ndarray, fit: AngleFit, w: int, h: int):
    if not fit.has_y_variance:
        if abs(fit.angle_mean) > 0.5:
            logger.debug(f"OCR box deskew: uniform {fit.angle_mean:.2f}°")
            return _rotate_skew(img, fit.angle_mean)
        return img

    logger.debug(
        f"OCR box deskew: {len(fit.angles)} boxes, mean={fit.angle_mean:.2f}°, "
        f"top={fit.angle_top:.2f}°→bot={fit.angle_bottom:.2f}°, "
        f"span={fit.angle_span:.2f}°, R²={fit.r_squared:.3f}"
    )

    if fit.angle_span > 3.0 and fit.r_squared > 0.4 and len(fit.angles) >= 20:
        return _refine_ocr_box_perspective(detector, img, fit, w, h)
    if abs(fit.angle_mean) > 0.5:
        w_median = _weighted_median(fit.angles, fit)
        skew_angle = _clamp_skew(w_median)
        logger.debug(f"OCR box deskew: uniform skew correction {skew_angle:.2f}°")
        return _rotate_skew(img, skew_angle)

    logger.debug("OCR box deskew: no correction needed")
    return img


def _refine_ocr_box_perspective(
    detector: Detector,
    img: np.ndarray,
    fit: AngleFit,
    w: int,
    h: int,
) -> np.ndarray:
    warp = _angular_perspective_matrix(img.shape, fit.angle_top, fit.angle_bottom)
    result = _warp_page(img, warp)
    boxes2 = detect_text_boxes(detector, result)
    a2, y2, _ = measure_box_angles(boxes2, w)
    if len(a2) < 5:
        # The warp leveled the whole fitted line, so only the residuals remain.
        residual = _weighted_median(fit.residuals, fit)
        if abs(residual) > 0.3:
            return _warp_page(img, _skew_turn_matrix(img.shape, residual) @ warp)
        return result

    coeffs2 = np.polyfit(y2, a2, 1)
    at2 = float(np.polyval(coeffs2, 0))
    ab2 = float(np.polyval(coeffs2, h))
    span2 = abs(ab2 - at2)
    mean2 = float(np.mean(a2))

    residual = mean2
    if span2 > 1.5:
        logger.debug(f"OCR box deskew: refinement pass span={span2:.2f}° mean={mean2:.2f}°")
        warp = _angular_perspective_matrix(img.shape, at2, ab2) @ warp
        result = _warp_page(img, warp)
        boxes3 = detect_text_boxes(detector, result)
        a3, _, _ = measure_box_angles(boxes3, w)
        if len(a3) < 3:
            return result
        residual = float(np.median(a3))
    if abs(residual) > 0.3:
        logger.debug(f"OCR box deskew: uniform residual {residual:.2f}°")
        return _warp_page(img, _skew_turn_matrix(img.shape, residual) @ warp)
    return result


def _measure_baseline_angles(
    baselines: list, min_width: float
) -> tuple[list[float], list[float], list[float]]:
    """Measure slope angles from spline-fitted baselines.

    Returns (angles, y_centers, widths) for baselines wider than *min_width*.
    """
    angles: list[float] = []
    ys: list[float] = []
    widths: list[float] = []
    for yc, spl, xs, xe in baselines:
        span = xe - xs
        if span < min_width:
            continue
        dy = float(spl(xe)) - float(spl(xs))
        angle = float(np.degrees(np.arctan2(dy, xe - xs)))
        if abs(angle) > _BOX_MAX_ANGLE:
            continue
        angles.append(angle)
        ys.append(yc)
        widths.append(span)
    return angles, ys, widths


def _refine_perspective(
    detector: Detector,
    img: np.ndarray,
    warp: np.ndarray,
    min_width: float,
    probmap_max_side: int,
) -> np.ndarray:
    """Re-measure baselines on ``img`` warped by ``warp`` and refine the warp.

    Each refinement joins ``warp``, so the page is resampled once.
    """
    h = img.shape[0]
    result = _warp_page(img, warp)
    measured = _probmap_measured_angles(detector, result, min_width, probmap_max_side)
    if measured is None or len(measured[0]) < 3:
        return result
    a2, y2, _ = measured

    coeffs2 = np.polyfit(np.array(y2), np.array(a2), 1)
    at2 = float(np.polyval(coeffs2, 0))
    ab2 = float(np.polyval(coeffs2, h))
    span2 = abs(ab2 - at2)
    mean2 = float(np.median(a2))

    residual = mean2
    if span2 > 1.5:
        logger.debug(f"Probmap deskew: refinement pass span={span2:.2f}° mean={mean2:.2f}°")
        warp = _angular_perspective_matrix(img.shape, at2, ab2) @ warp
        result = _warp_page(img, warp)
        # Final uniform residual check
        measured = _probmap_measured_angles(detector, result, min_width, probmap_max_side)
        if measured is None or len(measured[0]) < 3:
            return result
        residual = float(np.median(measured[0]))
    if abs(residual) > 0.3:
        logger.debug(f"Probmap deskew: uniform residual {residual:.2f}°")
        return _warp_page(img, _skew_turn_matrix(img.shape, residual) @ warp)
    return result


def probmap_angle_deskew(
    detector: Detector,
    img: np.ndarray,
    probmap_max_side: int = 0,
    *,
    trace: dict[str, float | str] | None = None,
    known: "Baselines | None" = None,
) -> np.ndarray:
    """Deskew using DBNet probability-map baselines for angle measurement.

    Falls back to ``ocr_box_deskew`` if probmap extraction fails.

    Args:
        known: Baselines an earlier step measured, reused when they belong
            to ``img``.
        trace: Optional out-parameter. When given, the measured angle
            statistics and the branch taken are written into it, which is the
            only way a caller can tell "the page was straight" apart from "the
            dispersion gate rejected the measurement".
    """
    h, w = img.shape[:2]
    min_width = w * 0.20
    measured = _probmap_measured_angles(detector, img, min_width, probmap_max_side, known)
    if measured is None:
        logger.debug("Probmap deskew: no baselines, falling back to OCR boxes")
        if trace is not None:
            trace["path"] = "no_probmap"
        return ocr_box_deskew(detector, img)

    angles, ys, widths = measured
    if len(angles) < 3:
        logger.debug(
            f"Probmap deskew: only {len(angles)} valid baselines, falling back to OCR boxes"
        )
        if trace is not None:
            trace["path"] = "too_few_baselines"
            trace["n_baselines"] = float(len(angles))
        return ocr_box_deskew(detector, img)

    fit = _weighted_angle_fit(np.array(angles), np.array(ys), np.array(widths), h)
    if trace is not None:
        trace["n_baselines"] = float(len(fit.angles))
        trace["angle_mean"] = float(fit.angle_mean)
        trace["angle_span"] = float(fit.angle_span)
        trace["r_squared"] = float(fit.r_squared)
    return _apply_probmap_angle_fit(detector, img, fit, min_width, probmap_max_side, trace)


def _probmap_measured_angles(
    detector: Detector,
    img: np.ndarray,
    min_width: float,
    probmap_max_side: int,
    known: "Baselines | None" = None,
) -> tuple[list[float], list[float], list[float]] | None:
    # Imported here so scipy, which dewarp_probmap needs, loads with the first
    # page rather than with every window.
    from bigocrpdf.services.ocr.dewarp_probmap import measure_baselines, scale_baselines

    try:
        measured = measure_baselines(detector, img, probmap_max_side, known)
    except InterruptedError:
        raise
    except (RuntimeError, OSError, ValueError, cv2.error):
        logger.debug("Probmap deskew measurement failed", exc_info=True)
        return None

    if len(measured.lines) < 3:
        logger.debug(f"Probmap deskew: only {len(measured.lines)} baselines")
        return None

    baselines = scale_baselines(measured.lines, measured.scale_x, measured.scale_y)
    if len(baselines) < 3:
        return None
    return _measure_baseline_angles(baselines, min_width)


def _apply_probmap_angle_fit(
    detector: Detector,
    img: np.ndarray,
    fit: AngleFit,
    min_width: float,
    probmap_max_side: int,
    trace: dict[str, float | str] | None = None,
) -> np.ndarray:
    if not fit.has_y_variance:
        if abs(fit.angle_mean) > 0.5:
            logger.debug(f"Probmap deskew: uniform {fit.angle_mean:.2f}° (all same Y)")
            if trace is not None:
                trace["path"] = "rotate_mean_no_y_variance"
            return _rotate_skew(img, fit.angle_mean)
        if trace is not None:
            trace["path"] = "below_threshold"
        return img

    logger.debug(
        f"Probmap deskew: {len(fit.angles)} baselines, mean={fit.angle_mean:.2f}°, "
        f"top={fit.angle_top:.2f}°→bot={fit.angle_bottom:.2f}°, "
        f"span={fit.angle_span:.2f}°, R²={fit.r_squared:.3f}"
    )

    if fit.angle_span > 3.0 and fit.r_squared > 0.4 and len(fit.angles) >= 10:
        warp = _angular_perspective_matrix(img.shape, fit.angle_top, fit.angle_bottom)
        if fit.angle_span >= 5.0:
            if trace is not None:
                trace["path"] = "refine_perspective"
            return _refine_perspective(detector, img, warp, min_width, probmap_max_side)
        # The warp leveled every row of the fitted line, its mean tilt
        # included: only the baselines' departure from the line is left.
        # The weighted median, as on the uniform path: it is dominated by
        # the long baselines, where the angle is measured reliably.
        residual = _clamp_skew(_weighted_median(fit.residuals, fit))
        if abs(residual) > 0.3:
            warp = _skew_turn_matrix(img.shape, residual) @ warp
            if trace is not None:
                trace["residual_rotation"] = residual
        if trace is not None:
            trace["path"] = "angular_perspective"
        return _warp_page(img, warp)

    if abs(fit.angle_mean) > 0.5:
        return _apply_probmap_uniform_rotation(img, fit, trace)

    logger.debug("Probmap deskew: no correction needed")
    if trace is not None:
        trace["path"] = "below_threshold"
    return img


def _apply_probmap_uniform_rotation(
    img: np.ndarray,
    fit: AngleFit,
    trace: dict[str, float | str] | None = None,
) -> np.ndarray:
    w_median = _weighted_median(fit.angles, fit)
    mad = float(np.median(np.abs(fit.angles - w_median)))
    if trace is not None:
        trace["mad"] = mad
    if mad > 3.0:
        logger.debug(
            f"Probmap deskew: high angle dispersion (MAD={mad:.2f}°, n={len(fit.angles)}), skipping"
        )
        if trace is not None:
            trace["path"] = "mad_skip"
        return img

    skew_angle = _clamp_skew(w_median)
    logger.debug(f"Probmap deskew: uniform skew correction {skew_angle:.2f}°")
    if trace is not None:
        trace["path"] = "rotate_mean"
        trace["applied_angle"] = skew_angle
    return _rotate_skew(img, skew_angle)
