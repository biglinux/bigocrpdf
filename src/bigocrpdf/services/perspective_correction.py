"""
OpenCV-based Document Perspective Correction and Skew Detection

Simple and reliable perspective/skew correction for documents using OpenCV.
Four modes:
1. Photo perspective: Detects document borders in photos and applies 4-point transform
2. Perspective correction from margins: Detects margin variation (keystone)
3. Perspective correction from boundaries: Detects document edges
4. Skew correction: Detects text line angles (regional or uniform) and corrects

Detection priority:
1. First checks if image is a photo (has dark borders around document)
2. Then checks for perspective distortion via margin analysis
3. Then checks for document contour (boundary-based perspective)
4. Then checks for varying regional skew (curved pages)
5. Finally checks for simple uniform skew
"""

import logging

import cv2
import numpy as np

from bigocrpdf.services.perspective_document import (
    _contour_needs_perspective_correction,
    correct_photo_perspective,
    detect_document_contour,
    detect_photo_document_borders,
    four_point_transform,
)
from bigocrpdf.services.perspective_margins import (
    correct_perspective_from_margins,
    detect_perspective_distortion,
    gentle_margin_perspective_correction,
)
from bigocrpdf.services.perspective_skew import (
    correct_skew,
    detect_regional_skew,
    detect_skew_angle,
    mesh_perspective_correction,
)

logger = logging.getLogger(__name__)

# Binarization threshold for projection profile analysis
_BINARIZATION_THRESHOLD = 128
# Area ratio bounds for contour correction sanity check
_MIN_AREA_RATIO = 0.5
_MAX_AREA_RATIO = 1.5
# A page boundary should remain close to every image edge.
_MAX_CONTOUR_INSET_RATIO = 0.15
# Share of the pixels outside a contour that may be ink before the contour is
# taken for a printed frame (a form, a certificate border) rather than the page
# edge: cropping to it would drop the header and footer around it.
_MAX_INK_OUTSIDE_CONTOUR = 0.001
# Ink is a pixel this much darker than the mean of its block, so a plain
# background of any shade holds none.
_INK_BLOCK_PX = 31
_INK_CONTRAST = 40
# One mark of text size outside the contour is printed matter too: a page
# number is a few hundredths of a percent of that area. Text size is a height
# from a 6 pt figure to a 36 pt heading on an A4 page, in shares of the image's
# short side, on a mark no longer than a word: a rule or an edge is longer.
_TEXT_MIN_HEIGHT = 0.007
_TEXT_MAX_HEIGHT = 0.05
_TEXT_MAX_ELONGATION = 10
# Number of horizontal regions for regional skew detection
_N_SKEW_REGIONS = 5


def _ink_outside_contour(image: np.ndarray, contour: np.ndarray) -> bool:
    """Whether ink outside ``contour`` shows it to be a printed frame.

    That is more than a trace of ink, or one mark of text size. The contour is
    grown by more than the ink block first, so the edge line and the step from
    page to background are not counted.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        _INK_BLOCK_PX,
        _INK_CONTRAST,
    )
    inside = np.zeros_like(gray)
    cv2.fillPoly(inside, [contour.astype(np.int32)], 255)
    margin = max(_INK_BLOCK_PX, min(gray.shape) // 100)
    inside = cv2.dilate(inside, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    outside_count = gray.size - cv2.countNonZero(inside)
    if outside_count == 0:
        return False
    ink[inside > 0] = 0
    ink_count = cv2.countNonZero(ink)
    if ink_count > outside_count * _MAX_INK_OUTSIDE_CONTOUR:
        logger.debug(f"Ink outside the contour: {ink_count / outside_count:.2%} of the area")
        return True

    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    short_side = min(gray.shape)
    text_sized = (
        (heights >= short_side * _TEXT_MIN_HEIGHT)
        & (heights <= short_side * _TEXT_MAX_HEIGHT)
        & (widths <= heights * _TEXT_MAX_ELONGATION)
    )
    if text_sized.any():
        logger.debug(f"{np.count_nonzero(text_sized)} mark(s) of text size outside the contour")
        return True
    return False


class PerspectiveCorrector:
    """
    OpenCV-based document perspective corrector.

    Performs perspective correction or skew correction to straighten documents.

    Four modes (in priority order):
    1. Photo perspective: Detects document on dark background (photographed)
    2. Perspective from margins: Detects keystone distortion from margin variation
    3. Perspective from boundaries: Detects document edges for 4-point transform
    4. Skew correction: Regional mesh or simple rotation for text alignment

    Only applies correction when significant distortion is detected.

    Example:
        corrector = PerspectiveCorrector()
        corrected = corrector(warped_image)
    """

    def __init__(
        self,
        skew_threshold: float = 0.5,
        variance_threshold: float = 0.3,
        skip_skew: bool = False,
    ):
        """
        Initialize perspective corrector.

        Args:
            skew_threshold: Minimum skew angle (degrees) to trigger correction.
                           Default 0.5 degrees. Set to 0 to always apply.
            variance_threshold: Minimum angle variance (degrees) between regions
                               to trigger mesh dewarping vs simple rotation.
                               Default 0.3 degrees (suitable for book scans with
                               subtle binding curvature).
            skip_skew: If True, skip the cascade's own skew correction steps
                      (regional_skew and skew_angle). Use when the caller
                      has its own deskew pass to avoid double correction.
        """
        self.skew_threshold = skew_threshold
        self.variance_threshold = variance_threshold
        self.skip_skew = skip_skew
        # Set by __call__; see its docstring.
        self.last_method: str = "none"
        self.last_rejected: list[str] = []

    def _validated(
        self,
        original: np.ndarray,
        corrected: np.ndarray | None,
        method: str,
    ) -> np.ndarray | None:
        """Accept a correction only if it did not blur the text lines.

        Photo perspective, margin normalisation and the gentle margin pass
        through here; the contour transform and the mesh path call
        ``_validate_correction`` directly. A detector that fires on the wrong
        edges produces a warp that is worse than doing nothing.

        Returning None lets the cascade try the next strategy instead of
        keeping a bad result.
        """
        if corrected is None:
            return None
        if self._validate_correction(original, corrected, method):
            self.last_method = method
            return corrected
        logger.debug(f"{method} rejected by validation; falling through")
        self.last_rejected.append(f"{method}:rejected_validation")
        return None

    @staticmethod
    def _validate_correction(original: np.ndarray, corrected: np.ndarray, method: str) -> bool:
        """Validate that a correction improved text line alignment.

        Compares horizontal projection profile sharpness: straighter text lines
        produce sharper (higher contrast) horizontal projection profiles.

        Args:
            original: Original image
            corrected: Corrected image
            method: Name of correction method (for logging)

        Returns:
            True if correction improved alignment
        """
        try:
            gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            gray_corr = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)

            # Horizontal projection: sum of pixel values per row
            proj_orig = np.sum(gray_orig < _BINARIZATION_THRESHOLD, axis=1).astype(float)
            proj_corr = np.sum(gray_corr < _BINARIZATION_THRESHOLD, axis=1).astype(float)

            # Profile "sharpness": standard deviation of the derivative
            # Higher values = sharper peaks = better text line alignment
            diff_orig = np.diff(proj_orig)
            diff_corr = np.diff(proj_corr)
            sharpness_orig = float(np.std(diff_orig))
            sharpness_corr = float(np.std(diff_corr))

            # Require at least 100% sharpness retention (no degradation allowed)
            is_valid = sharpness_corr >= sharpness_orig
            logger.debug(
                f"{method} validation: original_sharpness={sharpness_orig:.1f}, "
                f"corrected_sharpness={sharpness_corr:.1f}, valid={is_valid}"
            )
            return is_valid
        except (cv2.error, TypeError, ValueError) as e:
            logger.debug(f"{method} validation failed: {e}")
            return False

    def _try_contour_correction(self, image: np.ndarray) -> np.ndarray | None:
        """Try perspective correction from document contour.

        Returns corrected image, or None to fall through.
        """
        contour = detect_document_contour(image)
        if contour is None:
            return None

        image_height, image_width = image.shape[:2]
        x, y, width, height = cv2.boundingRect(contour.astype(np.float32))
        insets = (
            x / image_width,
            y / image_height,
            (image_width - x - width) / image_width,
            (image_height - y - height) / image_height,
        )
        # These two return None rather than the image, as the docstring says:
        # returning the image ends the whole cascade, and an internal frame
        # (a table border, a scanned photo inside the page) must not stop the
        # gentle-margin step. Both only say this contour cannot provide a
        # correction.
        if max(insets) > _MAX_CONTOUR_INSET_RATIO:
            logger.debug("Detected contour is an internal frame. Skipping perspective correction.")
            return None

        if self.skew_threshold > 0 and not _contour_needs_perspective_correction(
            contour, np.radians(self.skew_threshold)
        ):
            logger.debug("Document appears flat. Skipping perspective correction.")
            return None

        if _ink_outside_contour(image, contour):
            logger.debug("Ink outside the contour: a printed frame, not the page edge.")
            return None

        logger.info("Applying perspective correction from document boundary...")
        corrected = four_point_transform(image, contour)

        orig_area = image.shape[0] * image.shape[1]
        new_area = corrected.shape[0] * corrected.shape[1]
        if new_area < orig_area * _MIN_AREA_RATIO or new_area > orig_area * _MAX_AREA_RATIO:
            logger.warning("Perspective correction produced unexpected results.")
            return None

        logger.info("Perspective correction applied successfully.")
        return corrected if self._validate_correction(image, corrected, "contour") else None

    def _try_regional_skew(self, image: np.ndarray) -> np.ndarray | None:
        """Try mesh dewarping for varying regional skew. Returns corrected or None."""
        regional_skew = detect_regional_skew(image, n_regions=_N_SKEW_REGIONS)
        if regional_skew is None or len(regional_skew) < 3:
            return None

        angles = [a for _, a in regional_skew]
        angle_range = max(angles) - min(angles)
        logger.debug(f"Regional angles: {[f'{a:.1f}°' for _, a in regional_skew]}")

        if angle_range <= self.variance_threshold:
            return None
        if max(abs(a) for a in angles) <= self.skew_threshold:
            return None

        logger.info(
            f"Detected varying skew (range: {angle_range:.1f}°). Applying mesh dewarping..."
        )
        corrected = mesh_perspective_correction(image, regional_skew)
        if self._validate_correction(image, corrected, "mesh_perspective_correction"):
            logger.info("Mesh perspective correction applied successfully.")
            return corrected

        logger.info("Mesh perspective correction rejected (did not improve alignment).")
        return None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Correct perspective or skew distortion in a document image.

        A strict first-hit-wins cascade: the first strategy that produces a
        result owns the page and the rest never run.  ``last_method`` records
        which one that was and ``last_rejected`` the ones that declined, so the
        choice is observable from the outside. Without it, "no distortion
        found" and "every detector failed" look identical.
        """
        self.last_method = "none"
        self.last_rejected = []

        # Priority 0: Photo of document on dark background
        photo_corners = detect_photo_document_borders(image)
        if photo_corners is not None:
            logger.info("Detected photo of document, applying perspective correction...")
            validated = self._validated(
                image, correct_photo_perspective(image, photo_corners), "photo_borders"
            )
            if validated is not None:
                return validated
        else:
            self.last_rejected.append("photo_borders")

        # Priority 1: Keystone/trapezoid from margin analysis
        perspective_distortion = detect_perspective_distortion(image)
        if perspective_distortion is not None:
            logger.info("Applying perspective correction from margin analysis...")
            validated = self._validated(
                image,
                correct_perspective_from_margins(image, perspective_distortion),
                "margins",
            )
            if validated is not None:
                return validated
        else:
            self.last_rejected.append("margins")

        # Priority 2: Document contour
        contour_result = self._try_contour_correction(image)
        if contour_result is not None:
            # May be the untouched input: _try_contour_correction returns the
            # image itself for an internal frame, which ends the cascade.
            self.last_method = (
                "internal_frame_shortcircuit" if contour_result is image else "contour_four_point"
            )
            return contour_result
        self.last_rejected.append("contour")

        # Priority 3: Gentle margin-based
        validated = self._validated(
            image, gentle_margin_perspective_correction(image), "gentle_margin"
        )
        if validated is not None:
            return validated
        self.last_rejected.append("gentle_margin")

        if not self.skip_skew:
            # Priority 4: Regional skew (mesh dewarping)
            regional_result = self._try_regional_skew(image)
            if regional_result is not None:
                self.last_method = "regional_skew"
                return regional_result
            self.last_rejected.append("regional_skew")

            # Priority 5: Simple rotation for uniform skew
            skew_angle = detect_skew_angle(image)
            if skew_angle is None:
                logger.debug("Could not detect any distortion. Returning original image.")
                self.last_rejected.append("uniform_skew")
                return image
            if abs(skew_angle) < self.skew_threshold:
                logger.debug(f"Skew angle ({skew_angle:.2f}°) below threshold. Skipping.")
                self.last_rejected.append("uniform_skew")
                return image

            logger.info(f"Applying simple skew correction: {skew_angle:.2f}°")
            self.last_method = "uniform_skew"
            return correct_skew(image, skew_angle)

        logger.debug("No perspective distortion detected.")
        return image
