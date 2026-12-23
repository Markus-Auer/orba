import cv2
import numpy as np
import pytest

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.segmentation_ports import SamExemplarRefinementOutcome as Outcome
from orba.infrastructure.sam_exemplar_refinement import refine_sam_exemplar


def _prepared(gray, geometry=None):
    height, width = gray.shape
    geometry = geometry or SamImageGeometry(width, height, 0, 0, width, height, width, height)
    return PreparedSamInput(geometry, np.repeat(gray[:, :, None], 3, axis=2).tobytes(), "RGB", {})


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("polygon", [
    [(30, 30), (69, 30), (69, 69), (30, 69)],
    [(50, 30), (69, 69), (30, 69)],
    [(30, 30), (69, 30), (69, 39), (46, 60), (69, 60), (69, 69),
     (30, 69), (30, 60), (54, 39), (30, 39)],
])
def test_tightens_around_the_complete_body_at_both_resolutions(scale, polygon):
    rng = np.random.default_rng(42)
    gray = rng.integers(30, 38, size=(512 * scale, 512 * scale), dtype=np.uint8)
    points = np.array(polygon, dtype=np.int32) * scale
    body = cv2.fillPoly(np.zeros_like(gray), [points], 1).astype(bool)
    ys, xs = np.nonzero(body)
    gray[ys, xs] = 90 + (xs + ys) // (3 * scale)
    # A bright bound feature and detached speck should not set the body box.
    center = len(xs) // 2
    cv2.circle(gray, (int(xs[center]), int(ys[center])), 2 * scale, 250, -1)
    gray[16 * scale, 50 * scale] = 250
    selection = (11.4 * scale, 9.2 * scale, 89.7 * scale, 86.8 * scale)

    result = refine_sam_exemplar(_prepared(gray), selection)

    assert result.outcome is Outcome.REFINED
    assert result.original_box == selection
    x0, y0, x1, y1 = result.refined_box
    assert 27 * scale <= x0 <= xs.min()
    assert 27 * scale <= y0 <= ys.min()
    assert xs.max() + 1 <= x1 <= 73 * scale
    assert ys.max() + 1 <= y1 <= 73 * scale
    assert result.measurements["padding_px"] == 2 * scale


@pytest.mark.parametrize("case, outcome", [
    ("flat", Outcome.NO_FOREGROUND),
    ("background_noise", Outcome.LOW_CONTRAST),
    ("tiny", Outcome.NO_FOREGROUND),
    ("low_contrast", Outcome.LOW_CONTRAST),
    ("clipped", Outcome.POSSIBLY_CLIPPED),
    ("two_bodies", Outcome.AMBIGUOUS),
    ("clipped_competitor", Outcome.AMBIGUOUS),
    ("touching", Outcome.AMBIGUOUS),
    ("off_center", Outcome.AMBIGUOUS),
    ("excessive_reduction", Outcome.EXCESSIVE_REDUCTION),
    ("tight", Outcome.ALREADY_TIGHT),
])
def test_conservative_outcomes_keep_the_exact_drawn_box(case, outcome):
    gray = np.full((512, 512), 60, dtype=np.uint8)
    selection = (10.25, 10.5, 90.75, 90.25)
    if case == "background_noise":
        gray = np.random.default_rng(4).integers(50, 71, size=gray.shape, dtype=np.uint8)
    elif case == "tiny":
        gray[48:52, 48:52] = 220
    elif case == "low_contrast":
        gray[35:65, 35:65] = 65
    elif case == "clipped":
        gray[10:55, 34:66] = 170
    elif case in ("two_bodies", "clipped_competitor", "touching"):
        gray[35:62, 24:45] = 170
        gray[35:62, 56:77 if case != "clipped_competitor" else 91] = 170
        if case == "touching":
            gray[47:50, 44:57] = 170
    elif case == "off_center":
        gray[34:65, 14:31] = 170
    elif case == "excessive_reduction":
        gray[44:56, 44:56] = 170
    elif case == "tight":
        gray[30:70, 30:70] = 170
        selection = (28.0, 28.0, 72.0, 72.0)

    result = refine_sam_exemplar(_prepared(gray), selection)

    assert result.outcome is outcome
    assert result.original_box == selection
    assert result.refined_box is None


def test_maps_fractional_selection_through_offset_and_scaled_scan():
    geometry = SamImageGeometry(180, 260, 15, 23, 100, 200, 80, 80)
    gray = np.full((80, 80), 30, dtype=np.uint8)
    gray[18:51, 24:53] = 190
    selection = geometry.map_exemplar_to_original((5.5, 4.25, 70.5, 66.75))

    result = refine_sam_exemplar(_prepared(gray, geometry), selection)

    assert result.outcome is Outcome.REFINED
    assert geometry.map_exemplar_to_prepared(result.refined_box) == (22, 16, 55, 53)
    assert result.refined_box == (42.5, 63.0, 83.75, 155.5)
    outside = (10, 30, 75, 200)
    assert refine_sam_exemplar(_prepared(gray, geometry), outside).outcome is Outcome.OUTSIDE_SCAN
