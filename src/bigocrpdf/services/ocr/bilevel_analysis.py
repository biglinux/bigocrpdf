"""Binarization of page images for JBIG2/CCITT Group 4 compression."""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def binarize(img: np.ndarray) -> np.ndarray:
    """Convert image to binary (0 or 255) using Otsu's method.

    Otsu's global thresholding works well for cleanly scanned documents.
    The result is a single-channel uint8 image with only 0 and 255 values,
    ready for JBIG2 or CCITT encoding.

    Args:
        img: OpenCV image (BGR or grayscale).

    Returns:
        Binary uint8 image (single channel, values 0 or 255).
    """
    gray = _to_grayscale(img)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale if needed, otherwise return as-is."""
    if len(img.shape) == 3 and img.shape[2] >= 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img
