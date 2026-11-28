"""Degradations must be reproducible, bounded, and leave the text exact.

A corpus is only a measuring instrument if regenerating it produces the same
images. These tests cover the properties that make that true, and the one
property that makes the corpus meaningful at all: the text stays on the canvas,
so the ground truth remains exact.
"""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from benchmarks.degradations import (
    AXES,
    GEOMETRY_CASES,
    PHOTO_REALISTIC,
    _photographed_corners,
    apply_degradation,
    apply_recipe,
    derive_seed,
    photograph_page,
)
from bigocrpdf.services.perspective_document import _photographed_aspect

RANDOM_AXES = ("gaussian_noise", "salt_pepper", "broken_glyphs")
GEOMETRY_AXES = ("rotate", "skew", "perspective")


@pytest.fixture
def page() -> Image.Image:
    """Text with wide margins, so a warp has room to move it."""
    image = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(image)
    for row in range(4):
        draw.rectangle([120, 100 + row * 50, 480, 120 + row * 50], fill="black")
    return image


class TestDeterminism:
    @pytest.mark.parametrize("axis", AXES)
    def test_the_same_inputs_produce_the_same_bytes(self, page, axis):
        first, first_params = apply_degradation(page, axis, 2, "amostra")
        second, second_params = apply_degradation(page, axis, 2, "amostra")

        assert first.tobytes() == second.tobytes()
        assert first_params == second_params

    @pytest.mark.parametrize("axis", RANDOM_AXES)
    def test_a_different_sample_gets_different_noise(self, page, axis):
        """Otherwise every sample would carry the identical noise pattern."""
        first, _ = apply_degradation(page, axis, 2, "amostra_a")
        second, _ = apply_degradation(page, axis, 2, "amostra_b")

        assert first.tobytes() != second.tobytes()

    def test_seeds_are_derived_not_sequential(self):
        """So a partial or parallel regeneration matches a full serial one."""
        assert derive_seed("a", "blur", 1) == derive_seed("a", "blur", 1)
        assert derive_seed("a", "blur", 1) != derive_seed("a", "blur", 2)
        assert derive_seed("a", "blur", 1) != derive_seed("b", "blur", 1)

    @pytest.mark.parametrize("axis", RANDOM_AXES)
    def test_generation_order_does_not_matter(self, page, axis):
        """Generate one axis alone, and again after others; identical either way."""
        alone, _ = apply_degradation(page, axis, 3, "amostra")
        for other in ("blur", "jpeg"):
            apply_degradation(page, other, 2, "amostra")
        after, _ = apply_degradation(page, axis, 3, "amostra")

        assert alone.tobytes() == after.tobytes()


class TestLevels:
    @pytest.mark.parametrize("axis", AXES)
    def test_level_zero_is_the_identity(self, page, axis):
        """Every sweep gets a control row from the same code path."""
        result, params = apply_degradation(page, axis, 0, "amostra")

        assert result.tobytes() == page.tobytes()
        assert params == {"axis": axis, "level": 0}

    @pytest.mark.parametrize("axis", AXES)
    def test_every_level_actually_changes_the_image(self, page, axis):
        for level in (1, 2, 3):
            result, _ = apply_degradation(page, axis, level, "amostra")
            assert result.tobytes() != page.tobytes(), f"{axis} level {level} was a no-op"

    @pytest.mark.parametrize("axis", ("blur", "gaussian_noise", "faint_glyphs", "low_dpi"))
    def test_severity_increases_with_level(self, page, axis):
        """A graded curve is what makes a model change visible as a shift."""

        def distance(level: int) -> float:
            result, _ = apply_degradation(page, axis, level, "amostra")
            return float(
                np.mean(
                    np.abs(
                        np.asarray(result, dtype=np.float64) - np.asarray(page, dtype=np.float64)
                    )
                )
            )

        assert distance(1) < distance(2) < distance(3)

    def test_an_unknown_axis_is_rejected(self, page):
        with pytest.raises(ValueError, match="unknown degradation axis"):
            apply_degradation(page, "sepia", 1, "amostra")

    def test_an_out_of_range_level_is_rejected(self, page):
        with pytest.raises(ValueError, match="level must be one of"):
            apply_degradation(page, "blur", 7, "amostra")


class TestGroundTruthSurvives:
    """Geometry must not push ink off the canvas, or the text would be wrong."""

    @staticmethod
    def _ink_mask(image: Image.Image) -> np.ndarray:
        """Ink relative to the page's own range, not an absolute grey level.

        ``faint_glyphs`` at its strongest leaves the text around 165, which is
        legitimately faint but perfectly present. A fixed threshold of 128
        would call that an erased page.
        """
        array = np.asarray(image.convert("L")).astype(np.int16)
        darkest, lightest = int(array.min()), int(array.max())
        if lightest - darkest < 8:
            return np.zeros(array.shape, dtype=bool)
        return array < (darkest + lightest) / 2

    @classmethod
    def _ink_bounds(cls, image: Image.Image):
        mask = cls._ink_mask(image)
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if rows.size == 0 or cols.size == 0:
            return None
        return cols[0], rows[0], cols[-1], rows[-1]

    @pytest.mark.parametrize("axis", GEOMETRY_AXES)
    @pytest.mark.parametrize("level", (1, 2, 3))
    def test_ink_stays_inside_the_canvas(self, page, axis, level):
        result, _ = apply_degradation(page, axis, level, "amostra")

        bounds = self._ink_bounds(result)
        assert bounds is not None, "the degradation erased all the text"
        left, top, right, bottom = bounds
        assert left >= 0 and top >= 0
        assert right < result.size[0] and bottom < result.size[1]

    @pytest.mark.parametrize("axis", GEOMETRY_AXES)
    def test_most_of_the_ink_is_still_there(self, page, axis):
        """A warp may resample the strokes; it may not delete them."""
        original_ink = int(self._ink_mask(page).sum())
        result, _ = apply_degradation(page, axis, 3, "amostra")
        remaining_ink = int(self._ink_mask(result).sum())

        assert remaining_ink >= original_ink * 0.75

    @pytest.mark.parametrize("axis", AXES)
    def test_no_axis_erases_the_page(self, page, axis):
        result, _ = apply_degradation(page, axis, 3, "amostra")

        assert self._ink_bounds(result) is not None


class TestRecordedParameters:
    @pytest.mark.parametrize("axis", AXES)
    def test_parameters_round_trip_through_json(self, page, axis):
        """They go into the manifest, so they must serialise."""
        _, params = apply_degradation(page, axis, 2, "amostra")

        assert json.loads(json.dumps(params)) == params

    @pytest.mark.parametrize("axis", AXES)
    def test_the_axis_and_level_are_always_recorded(self, page, axis):
        _, params = apply_degradation(page, axis, 3, "amostra")

        assert params["axis"] == axis
        assert params["level"] == 3
        assert params["seed"] == derive_seed("amostra", axis, 3)


class TestPhotoRealisticRecipe:
    def test_the_recipe_records_every_step_in_order(self, page):
        result, records = apply_recipe(page, PHOTO_REALISTIC, "amostra")

        assert [record["axis"] for record in records] == [axis for axis, _ in PHOTO_REALISTIC]
        assert result.size == page.size or result.size[0] >= page.size[0]

    def test_the_recipe_is_reproducible(self, page):
        first, _ = apply_recipe(page, PHOTO_REALISTIC, "amostra")
        second, _ = apply_recipe(page, PHOTO_REALISTIC, "amostra")

        assert first.tobytes() == second.tobytes()

    def test_the_recipe_leaves_readable_ink(self, page):
        """It stacks five degradations; the page must still be a document."""
        result, _ = apply_recipe(page, PHOTO_REALISTIC, "amostra")

        ink_fraction = float((np.asarray(result.convert("L")) < 128).mean())
        assert 0.005 < ink_fraction < 0.5


class TestGeometryCases:
    """Each photograph is a true pinhole view of the page, its text on the canvas."""

    def test_frontal_pose_is_centered_rectangle(self):
        pose = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0, "focal": 0.8, "fill": 0.5}

        corners = _photographed_corners((1000, 2000), 1.5, pose)

        # Half the 2000 px height is 1000 px; a 1.5 aspect makes it 666.7 wide.
        expected = [(166.7, 500.0), (833.3, 500.0), (833.3, 1500.0), (166.7, 1500.0)]
        assert np.allclose(corners, expected, atol=0.1)

    def test_tilted_photo_aspect_recoverable(self):
        """The photographed-aspect estimate has a right answer: A4's."""
        spec = GEOMETRY_CASES["tilted_photo"]
        corners = np.array(_photographed_corners(spec["canvas"], 297 / 210, spec["pose"]))
        width, height = spec["canvas"]

        assert _photographed_aspect(corners, (height, width)) == pytest.approx(297 / 210, rel=0.01)

    @pytest.mark.parametrize("case", GEOMETRY_CASES)
    def test_text_stays_on_canvas(self, case):
        page = Image.new("RGB", (2480, 3508), "white")
        # The text block of the generated page, in a colour no background has.
        ImageDraw.Draw(page).rectangle([220, 230, 2300, 3260], fill=(255, 0, 0))

        photographed, record = photograph_page(page, case)

        assert photographed.size == tuple(GEOMETRY_CASES[case]["canvas"])
        assert json.loads(json.dumps(record)) == record
        pixels = np.asarray(photographed).astype(np.int16)
        text = (pixels[..., 0] > 200) & (pixels[..., 1] < 60)
        rows = np.flatnonzero(text.any(axis=1))
        cols = np.flatnonzero(text.any(axis=0))
        assert rows[0] > 0 and cols[0] > 0
        assert rows[-1] < photographed.size[1] - 1 and cols[-1] < photographed.size[0] - 1
