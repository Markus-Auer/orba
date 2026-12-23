from dataclasses import replace
from hashlib import sha256

import numpy as np
from PIL import Image
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.domain.alignment import CandidateAlignment
from orba.domain.binding_sites import BindingSite, PointPosition
from orba.domain.images import RegisteredImage
from orba.domain.protein_analysis import ProteinAnalysisSettings
from orba.domain.segmentation import SegmentationCandidate
from orba.infrastructure.candidate_crops import SourcePixels, load_source
from orba.infrastructure.protein_detection import analyze_crop


def site(x, y, radius=2, number=1):
    return BindingSite(str(number), number, PointPosition(x, y), "free", {}, "", "", radius=radius)


@pytest.fixture
def scene():
    yy, xx = np.indices((38, 60))
    contour = ((5, 6), (53, 6), (53, 31), (5, 31))
    candidate = SegmentationCandidate.create(job_id="job", contour_points=contour, confidence=.9, source="sam")
    alignment = CandidateAlignment(candidate.candidate_id, "job", (0, 0))
    values = 37 + .25*xx + .5*yy
    values[11:14, 11:14] += 6  # Nine bright samples in the radius-two disk.
    values[(xx-5)**2+(yy-21)**2 <= 4] += 6  # This spot straddles the body boundary.
    source = SourcePixels(values[..., None], np.ones(xx.shape, bool), np.zeros((*xx.shape, 3), np.uint8))
    return source, candidate, alignment


def measure(scene, sites, *, neighbors=(), roi=None, representation="scalar"):
    source, candidate, row = scene
    return analyze_crop(source, candidate, neighbors, roi, row, sites,
                        ProteinAnalysisSettings(representation), CancellationToken())


def test_native_counts_independent_of_body_boundary_site_overlap_and_radius(scene):
    source = scene[0]
    original = source.values.copy()
    sites = [site(12, 12), site(5, 21, number=7), site(39, 24, number=9), site(13, 12, number=15)]
    results, diagnostics, reason = measure(scene, sites)
    assert reason is None
    assert [m.bright_pixels for m in results] == [9, 13, 0, 7]
    assert [m.score for m in results] == [9/13, 1, 0, 7/13]
    resized, other, _ = measure(scene, [replace(sites[0], radius=3), *sites[1:]])
    assert other == diagnostics and resized[1:] == results[1:]
    assert resized[0].score == 9/29
    assert np.array_equal(original, source.values) and source.valid.all()
    source.values[:5] += 1000
    assert measure(scene, sites)[1] == diagnostics


@pytest.mark.parametrize("angle, mirror, override", [(0, False, None), (90, True, None), (31, False, True), (-47, True, False)])
def test_inverse_mapping_preserves_source_membership_and_site_ids(scene, angle, mirror, override):
    source, candidate, row = scene
    row = replace(row, center=(15.5, 18), translation=(8, -1), automatic_angle=angle,
                  manual_correction=13, manual_override=True, automatic_reflected=mirror,
                  manual_reflection_override=override)
    sites = [site(*row.effective_transform.apply(p), number=n) for n, p in [(7, (12, 12)), (1, (5, 21))]]
    results, _, _ = measure((source, candidate, row), sites)
    assert [(m.site_id, m.radius, m.bright_pixels, m.valid_pixels) for m in results] == [
        ("7", 2, 9, 13), ("1", 2, 13, 13)]
    assert (results[0].source_x, results[0].source_y) == pytest.approx((12, 12))


def test_neighbor_roi_scan_and_invalid_samples_reduce_coverage(scene):
    site_list = [site(12, 12), site(0, 15, number=2), site(-30, 10, number=3)]
    source = scene[0]
    source.valid[12, 12] = False
    m = measure(scene, site_list)[0][0]
    assert m.score == 8/12 and m.coverage == 12/13
    neighbors = [((13, 11), (16, 11), (16, 15), (13, 15))]
    measurements, diagnostics, _ = measure(scene, site_list, neighbors=neighbors, roi=(0, 0, 58, 38))
    m, edge, outside = measurements
    assert (m.bright_pixels, m.valid_pixels, m.reason) == (5, 8, "insufficient_site_coverage")
    assert edge.score is None and 0 < edge.coverage < .9
    assert outside.score is None and outside.coverage == 0
    source.values[11:16, 13:17] = 1e6
    assert diagnostics == measure(scene, site_list, neighbors=neighbors)[1]
    assert measure(scene, site_list, roi=(14, 0, 40, 35))[0][0].score is None


def test_one_excessive_radius_does_not_suppress_other_sites(scene):
    results, diag, _ = measure(scene, [site(12, 12, radius=1e20), site(5, 21, number=7)])
    assert results[0].reason == "native_allocation_limit"
    assert results[1].score == 1 and diag["threshold"] is not None


@pytest.mark.parametrize("surface", ["constant", "tilt", "weak", "texture", "noise"])
def test_flat_and_particle_free_body(scene, surface):
    source = scene[0]
    yy, xx = np.indices(source.valid.shape)
    data = 2**30 + .25*xx + .5*yy
    if surface == "constant":
        data.fill(5)
    elif surface == "weak":
        data[11:14, 11:14] += .001
    elif surface == "texture":
        data += .01*((xx+yy)%2)
    elif surface == "noise":
        data += np.random.default_rng(68).normal(0, .003, xx.shape)
    source.values[..., 0] = data
    (m,), diag, _ = measure(scene, [site(12, 12)])
    if surface in {"constant", "tilt"}:
        assert diag["threshold"] is m.score is m.bright_pixels is None
        assert m.reason == "uniform_corrected_body" and m.coverage == 1
    elif surface == "weak":
        assert m.score == 9/13
    else:
        assert 0 < m.score < 1


def test_insufficient_two_dimensional_body_support(scene):
    source = scene[0]
    source.valid[:, :] = False
    source.valid[12, :] = True
    (m,), diagnostics, reason = measure(scene, [site(12, 12)])
    assert m.reason == reason == "insufficient_body_support"
    assert diagnostics["background"] is diagnostics["threshold"] is None
    assert m.valid_pixels == 5 and m.dark_pixels is None


@pytest.mark.parametrize("mode", ["F", "I;16", "L", "P", "RGB", "RGBA", "1"])
def test_file_representation_and_observation_support(tmp_path, scene, mode):
    _, candidate, alignment = scene
    yy, xx = np.indices((38, 60))
    gray = np.where((xx >= 11) & (xx <= 13) & (yy >= 11) & (yy <= 13), 110, 30).astype("uint8")
    if mode == "F":
        data = gray.astype(np.float32)
        data[12, 12] = np.nan
        image = Image.fromarray(data)
    elif mode == "I;16":
        image = Image.fromarray(gray.astype(np.uint16)+60000)
    elif mode == "L":
        gray[12, 12] = 99
        image = Image.fromarray(gray)
        image.info["transparency"] = 99
    else:
        image = Image.fromarray(gray).convert(mode)
        if mode == "RGBA":
            image.putpixel((12, 12), (255, 255, 255, 1))
    path = tmp_path/("scan.tif" if mode == "F" else "scan.png")
    image.save(path)
    registered = RegisteredImage.create(original_path=str(path), display_name=path.name,
        content_sha256=sha256(path.read_bytes()).hexdigest(), file_size_bytes=path.stat().st_size,
        width_px=60, height_px=38, image_format=path.suffix[1:])
    source = load_source(registered, CancellationToken())
    representation = "rendered_luminance" if mode in {"P", "RGBA", "RGB"} else "scalar"
    (m,), diagnostics, reason = measure((source, candidate, alignment), [site(12, 12)], representation=representation)
    assert diagnostics["representation"] == representation and diagnostics["source_mode"] == source.mode
    if mode == "1":
        assert m.score is None and reason == "binary_intensity_not_evaluable"
    else:
        assert m.score == (8/12 if mode in {"F", "L", "RGBA"} else 9/13)
