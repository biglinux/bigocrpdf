"""The table and integer paths of preprocessing give the bytes of the direct formulas.

Each oracle below is the per-pixel float formula the fast path replaced, run
on synthetic scans: textured paper under uneven light, ruled text lines, a dark scanner
border and edge speckles, JPEG-compressed like the pages the pipeline reads.
"""

import cv2
import numpy as np
import pytest

from bigocrpdf.services.ocr import preprocess_enhance, preprocess_orientation


def _scan(height: int, width: int, seed: int, *, sideways: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    paper = rng.normal(222, 7, (height, width, 3))
    light = np.linspace(-28, 12, width)[None, :, None] + np.linspace(-10, 6, height)[:, None, None]
    page = np.clip(paper + light, 0, 255).astype(np.uint8)
    for row in range(60, height - 60, 38):
        cv2.putText(
            page,
            "Relatorio tecnico 1420",
            (40, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (40, 35, 30),
            2,
        )
        cv2.line(page, (30, row + 10), (width - 30, row + 10), (60, 60, 60), 2)
    page[:, :6] = 20
    # Specks 0 to 5 px from the other edges, across the edge test's threshold.
    for _ in range(30):
        gap = int(rng.integers(0, 6))
        x, y = int(rng.integers(20, width - 20)), int(rng.integers(20, height - 20))
        page[gap : gap + 3, x : x + 3] = 30
        page[height - gap - 3 : height - gap, x : x + 3] = 30
        page[y : y + 3, width - gap - 3 : width - gap] = 30
    if sideways:
        page = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
    _, jpeg = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


# Below and above the 1000 px background estimation size, with even and odd
# pixel counts so both median cases run.
_SCANS = {
    "small_even": _scan(640, 480, 1),
    "small_odd": _scan(641, 479, 2),
    "downscaled": _scan(1300, 920, 3),
    "sideways": _scan(700, 520, 4, sideways=True),
}


def _normalize_background_by_formula(channel: np.ndarray) -> np.ndarray:
    h, w = channel.shape
    scale = min(1.0, 1000 / max(h, w))
    small = (
        cv2.resize(channel, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else channel
    )
    kernel_size = max(30, min(small.shape) // 20)
    kernel_size += kernel_size % 2 == 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.GaussianBlur(
        cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel).astype(np.float32),
        (0, 0),
        kernel_size / 2,
    )
    if scale < 1.0:
        background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    background = np.maximum(background.astype(np.float32), 1.0)
    result = cv2.divide(channel.astype(np.float32), background, scale=255)
    return np.clip(result, 0, 255).astype(np.uint8)


def _scanner_effect_by_formula(img: np.ndarray, strength: float) -> np.ndarray:
    l_channel, a_channel, b_channel = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    normalized = _normalize_background_by_formula(l_channel).astype(np.float32)
    paper = float(np.median(normalized))
    noise = 1.4826 * float(np.median(np.abs(normalized - paper)))
    white = max(paper - 3.0 * strength * max(noise, 1.0), 1.0)
    enhanced_l = np.clip(normalized * (255.0 / white), 0, 255).astype(np.uint8)
    a_channel[enhanced_l == 255] = 128
    b_channel[enhanced_l == 255] = 128
    return cv2.cvtColor(cv2.merge([enhanced_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def _clean_borders_by_component(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    border_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        x, y, w_b, h_b, area = stats[i]
        touches_edge = x <= 2 or y <= 2 or x + w_b >= w - 2 or y + h_b >= h - 2
        if touches_edge and area <= h * w * 0.5:
            border_mask[labels == i] = 255
    border_mask = cv2.dilate(border_mask, np.ones((5, 5), dtype=np.uint8), iterations=2)
    result = img.copy()
    result[border_mask == 255] = [255, 255, 255]
    return result


def _edge_energy_vote_by_formula(gray: np.ndarray) -> int:
    vertical = np.sum(np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)))
    horizontal = np.sum(np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)))
    ratio = vertical / (horizontal + 1e-10)
    if ratio > 1.15:
        return 1
    if ratio < 0.85:
        return -1
    return 0


@pytest.mark.parametrize("name", _SCANS)
@pytest.mark.parametrize("strength", [0.5, 1.0, 1.5])
def test_scanner_effect_matches_formula(name: str, strength: float) -> None:
    scan = _SCANS[name]

    expected = _scanner_effect_by_formula(scan, strength)

    assert np.array_equal(preprocess_enhance.apply_scanner_effect(scan, strength), expected)


def test_scanner_effect_keeps_a_narrow_strip() -> None:
    strip = np.full((40000, 10, 3), 200, dtype=np.uint8)

    assert preprocess_enhance.apply_scanner_effect(strip, 1.0).shape == strip.shape


@pytest.mark.parametrize("name", _SCANS)
def test_border_cleaning_matches_component_loop(name: str) -> None:
    scan = _SCANS[name]

    assert np.array_equal(preprocess_enhance.clean_borders(scan), _clean_borders_by_component(scan))


@pytest.mark.parametrize("name", _SCANS)
def test_edge_energy_vote_matches_formula(name: str) -> None:
    gray = cv2.cvtColor(_SCANS[name], cv2.COLOR_BGR2GRAY)

    assert preprocess_orientation._edge_energy_vote(gray) == _edge_energy_vote_by_formula(gray)


def test_level_counts_exact_past_float32() -> None:
    """3 * (2**23 + 1) pixels of one level: a float32 count cannot hold it."""
    plane = np.full((3, 2**23 + 1), 7, dtype=np.uint8)

    counts = preprocess_enhance._level_counts(plane)

    assert counts[7] == plane.size
    assert counts.sum() == plane.size
