"""Independent asymmetric image fixtures for the complete two-parity search."""
from math import cos, sin, radians

import cv2
import numpy as np
import pytest

from orba.application.alignment_ports import AlignmentSettings, CancellationToken
from orba.infrastructure.candidate_crops import SourcePixels, prepare_crop
from orba.infrastructure.rigid_alignment import register_pair, render_thumbnail, warp_crop


def asymmetric_pair(angle, reflected, settings):
    shape = (86, 112)  # Deliberately rectangular, with an off-center mask centroid.
    contour = np.array([(24, 20), (80, 20), (80, 34), (51, 34), (51, 63), (24, 63)])
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [contour], 1)
    texture = cv2.GaussianBlur(np.random.default_rng(72).normal(0, 6, shape).astype(np.float32), (0, 0), .7)
    values = np.where(mask, 40 + texture, 5).astype(np.float32)
    values[24:30, 31:40] += 10
    theta = radians(angle)
    linear = np.array([[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]) @ np.diag([-1 if reflected else 1, 1])
    center = np.array([55.5, 42.5])
    matrix = np.column_stack((linear, center - linear @ center))
    transformed = cv2.warpAffine(values, matrix, (shape[1], shape[0]), borderValue=5)
    points = np.rint(contour @ linear.T + matrix[:, 2]).astype(int)
    def crop(samples, identity, polygon):
        display = np.repeat(np.clip(samples, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        return prepare_crop(SourcePixels(samples[..., None], np.ones(shape, bool), display),
                            identity, tuple(map(tuple, polygon)), (), None, settings)
    return crop(values, "r", contour), crop(transformed, "m", points)


@pytest.mark.parametrize("preset", ["geometry", "texture", "combined"])
@pytest.mark.parametrize("angle,reflected", [(0, False), (37, False), (-73, False),
                                              (0, True), (37, True), (-73, True), (180, True)])
def test_recovers_known_asymmetric_reflection_and_rotation(preset, angle, reflected):
    settings = AlignmentSettings.preset(preset)
    reference, moving = asymmetric_pair(angle, reflected, settings)
    original = [array.copy() for array in (moving.mask, moving.texture, moving.display, moving.valid)]
    row = register_pair(reference, 0, moving, "job", settings, CancellationToken())
    expected_angle = angle if reflected else -angle
    assert row.automatic_reflected == reflected, row
    assert abs((row.automatic_angle - expected_angle + 180) % 360 - 180) <= 2.5, row
    assert row.overlap >= settings.minimum_overlap
    if reflected:
        assert row.reflection_margin > settings.ambiguity_margin
    for old, current in zip(original, (moving.mask, moving.texture, moving.display, moving.valid)):
        assert np.array_equal(old, current)
    assert render_thumbnail(moving, row, 128).rgba == render_thumbnail(moving, row, 128).rgba


def test_rectangular_pixel_warp_matches_independent_reflection_at_centroid():
    settings = AlignmentSettings()
    _, crop = asymmetric_pair(0, False, settings)
    marked = np.zeros_like(crop.mask, dtype=np.float32)
    marked[4, 7] = 1
    actual = warp_crop(crop, marked, 90, 160, 1, (3, -2), nearest=True, reflected=True)
    cx, cy = np.array(crop.center) - np.array(crop.origin)
    # R(90) F maps (x,y) to (-y,-x), about the saved mask centroid.
    expected_x = int(np.floor(79.5 - (4-cy) + 3 + .5))
    expected_y = int(np.floor(79.5 - (7-cx) - 2 + .5))
    assert actual[expected_y, expected_x] == 1
    assert actual.sum() == 1


def test_frozen_reflected_reference_is_used_by_both_search_branches():
    settings = AlignmentSettings()
    reference, moving = asymmetric_pair(37, True, settings)
    row = register_pair(reference, 23, moving, "job", settings, CancellationToken(), reference_reflected=True)
    # R(23) F (R(37) F)^-1 = R(23-37).
    assert not row.automatic_reflected
    assert abs((row.automatic_angle + 14 + 180) % 360 - 180) <= 2.5


def test_reflection_at_heuristic_margin_keeps_normal_pose_and_uncertainty():
    from dataclasses import replace
    settings = AlignmentSettings.preset('geometry')
    reference, moving = asymmetric_pair(37, True, settings)
    decisive = register_pair(reference, 0, moving, 'job', settings, CancellationToken())
    assert decisive.automatic_reflected and decisive.reflection_margin > .03
    boundary = replace(settings, ambiguity_margin=decisive.reflection_margin)
    uncertain = register_pair(reference, 0, moving, 'job', boundary, CancellationToken())
    assert not uncertain.automatic_reflected
    assert uncertain.quality == 'ambiguous'
    assert 'normal and reflected orientations have similar scores' in uncertain.reasons
    assert uncertain.margin <= 0
