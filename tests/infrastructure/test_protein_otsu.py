from math import sqrt

import numpy as np
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.infrastructure.candidate_crops import SourcePixels
from orba.infrastructure.protein_otsu import (
    circle_pixel_count, corrected, fit_plane, otsu_threshold, site_pixels,
)


@pytest.mark.parametrize("levels, expected", [([0, 0, 10, 10], 5), ([-3, 0, 3], -1.5),
                                               ([4, 4], None), ([1, 1+1e-15], None)])
def test_otsu_known_partitions(levels, expected):
    assert otsu_threshold(np.array(levels, float), 1e-14) == expected


@pytest.mark.parametrize("radius", [2., sqrt(2)*round(sqrt(2), 12), 5., 5.-1e-12])
@pytest.mark.parametrize("center", [(0., 0.), (.23, -.41)])
def test_full_disk_denominator(radius, center):
    yy, xx = np.mgrid[-10:11, -10:11]
    disk = (xx-center[0])**2+(yy-center[1])**2 <= radius**2+1e-9
    assert circle_pixel_count(*center, radius) == disk.sum()


def test_plane_removes_tilt_preserving_two_peaks_and_native_offset():
    yy, xx = np.indices((19, 27))
    bright = ((xx-7)**2+(yy-8)**2 <= 4) | ((xx-19)**2+(yy-11)**2 <= 4)
    data = 2**30 + .25*xx - .5*yy + 7*bright
    plane = fit_plane(xx.ravel(), yy.ravel(), data.ravel(), 1e-5, CancellationToken())
    residual = corrected(data, xx, yy, plane)
    np.testing.assert_allclose(residual, 7*bright, atol=1e-10)
    assert np.array_equal(residual > otsu_threshold(residual, 1e-5), bright)


def test_disk_counts_bright_valid_pixels_and_equality_is_dark():
    data = np.zeros((8, 10))
    data[2:5, 2:5] = 1
    source = SourcePixels(data[..., None], np.ones_like(data, bool), None)
    plane = dict(offset=0, origin_x=0, origin_y=0, slope_x=0, slope_y=0, intercept=0)
    _, valid, bright = site_pixels(source, 3, 3, 2, (), None, plane, 0)
    assert (valid.sum(), bright.sum()) == (13, 9)
    source.valid[3, 3] = False
    _, valid, bright = site_pixels(source, 3, 3, 2, (), (2, 0, 8, 8), plane, 0)
    assert (valid.sum(), bright.sum()) == (11, 8)
