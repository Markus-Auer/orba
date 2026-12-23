"""Preview bounds follow selected geometry, independently of detector context."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.domain.alignment import RigidTransform
from orba.domain.protein_analysis import ProteinAnalysisSettings
from orba.infrastructure.candidate_crops import SourcePixels
from orba.infrastructure import protein_analysis_rendering as rendering


def preview(monkeypatch, *, radius=5., transform=None, edge=False, roi=None):
    transform = transform or RigidTransform()
    offset = 0 if edge else 60
    contour = [(offset, offset), (offset+20, offset), (offset+20, offset+20), (offset, offset+20)]
    center = (offset+10, offset+10)
    sx, sy = transform.apply(center)
    run = SimpleNamespace(settings=ProteinAnalysisSettings(), manifest={
        'candidates': [{'candidate_id': 'c', 'contour': contour, 'transform': asdict(transform)}],
        'sites': [{'x': sx, 'y': sy, 'radius': radius}], 'dependencies': {'roi': roi}})
    display = np.arange(220*240*3, dtype=np.uint8).reshape(220, 240, 3)
    source = SourcePixels(np.zeros((220, 240, 1)), np.ones((220, 240), bool), display)
    monkeypatch.setattr(rendering, 'source_image', lambda _: None)
    monkeypatch.setattr(rendering, 'load_source', lambda *_: source)
    buffer, origin = rendering.render_candidate(run, 'c', CancellationToken())
    return run, source, buffer, origin


def test_contour_context_ignores_unrelated_proposals_and_preserves_exterior_pixels(monkeypatch):
    _, source, buffer, origin = preview(monkeypatch)
    assert origin == (56, 56)
    assert (buffer.width, buffer.height) == (29, 29)
    rgba = np.frombuffer(buffer.rgba, np.uint8).reshape(buffer.height, buffer.width, 4)
    assert np.array_equal(rgba[..., :3], source.display[56:85, 56:85])
    assert np.all(rgba[..., 3] == 255)  # Includes unmasked substrate outside contour.


@pytest.mark.parametrize('reflected,angle', [(False, 0), (False, 37), (True, 0), (True, 37)])
def test_large_expected_envelope_and_saved_evidence_survive_inverse_mapping(monkeypatch, reflected, angle):
    transform = RigidTransform(angle, 7.25, -3.5, reflected)
    _, _, buffer, (left, top) = preview(monkeypatch, radius=30., transform=transform, )
    assert left == pytest.approx(36, abs=1) and top == pytest.approx(36, abs=1)
    assert left+buffer.width == pytest.approx(105, abs=1)
    assert top+buffer.height == pytest.approx(105, abs=1)



def test_edge_crop_clamps_to_scan_and_preserves_roi_validity(monkeypatch):
    _, source, buffer, origin = preview(monkeypatch, radius=30., edge=True, roi=(5, 5, 200, 200))
    assert origin == (0, 0)
    rgba = np.frombuffer(buffer.rgba, np.uint8).reshape(buffer.height, buffer.width, 4)
    assert not rgba[:5, :, 3].any() and not rgba[:, :5, 3].any()
    assert rgba[6, 6, 3] == 255
    assert np.array_equal(rgba[..., :3], source.display[:buffer.height, :buffer.width])


@pytest.mark.parametrize("reflected", [False, True])
def test_overlay_contains_exact_observed_native_centers_under_saved_pose(monkeypatch, reflected):
    from orba.domain.alignment import CandidateAlignment
    from orba.domain.binding_sites import BindingSite, PointPosition
    from orba.domain.segmentation import SegmentationCandidate
    from orba.infrastructure.protein_detection import analyze_crop

    yy, xx = np.indices((37, 53))
    center = 10, 14
    disk = (xx-10)**2 + (yy-14)**2 <= 5**2
    # Deliberately asymmetric signal crosses the left body boundary.
    planted = disk & (xx < 14) & (yy >= 12)
    values = 9 + .25*xx + .125*yy + 8*planted
    valid = np.ones_like(disk)
    valid[15, 8] = False
    source = SourcePixels(values[..., None], valid, np.zeros((*disk.shape, 3), np.uint8))
    contour = [(10, 4), (43, 4), (43, 30), (10, 30)]
    neighbor = [(6, 12), (7, 12), (7, 13), (6, 13)]
    candidate = SegmentationCandidate.create(job_id="job", contour_points=contour, confidence=.9, source="sam")
    row = CandidateAlignment(candidate.candidate_id, "job", (25, 17), manual_correction=37,
                             translation=(-3, 9), manual_reflection_override=reflected)
    sx, sy = row.effective_transform.apply(center)
    site = BindingSite("a", 7, PointPosition(sx, sy), "free", {}, "", "", radius=5.)
    roi = (6, 0, 46, 37)
    token = CancellationToken()
    ms, diagnostics, _ = analyze_crop(source, candidate, [neighbor], roi, row, [site], ProteinAnalysisSettings(), token)
    result = SimpleNamespace(candidate_id=candidate.candidate_id, measurements=ms, diagnostics=diagnostics)
    run = SimpleNamespace(candidates=(result,), manifest={
        "candidates": [{"candidate_id": candidate.candidate_id, "contour": contour, "transform": asdict(row.effective_transform)},
                       {"candidate_id": "neighbor", "contour": neighbor}],
        "sites": [{"x": sx, "y": sy, "radius": 5.}], "dependencies": {"roi": roi}})
    monkeypatch.setattr(rendering, "source_image", lambda _: None)
    monkeypatch.setattr(rendering, "load_source", lambda *_: source)
    _, _, (_, overlay, (x, y)) = rendering.render_candidate(run, candidate.candidate_id, token, "a")
    alpha = np.frombuffer(overlay.rgba, np.uint8).reshape(overlay.height, overlay.width, 4)[..., 3]
    actual = np.zeros_like(disk)
    actual[y:y+overlay.height, x:x+overlay.width] = alpha > 0
    expected = planted & valid & (xx >= 6)
    expected[12:14, 6:8] = False
    assert np.array_equal(actual, expected)
    assert expected.sum() == ms[0].bright_pixels and ms[0].score is not None
