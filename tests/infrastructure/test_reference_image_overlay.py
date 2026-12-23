"""Independent landmark oracles for the optional AFM visualization."""
from dataclasses import replace
from hashlib import sha256
from math import cos, radians, sin
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.application.shape_reference_queries import reference_overlay_unavailable
from orba.domain.alignment import CandidateAlignment, ReferenceSnapshot
from orba.infrastructure.mask_shape_averaging import MaskOccupancyShapeProcessor
from orba.infrastructure.reference_image_overlay import ReferenceOverlayPreparer


def synthetic_reference(shape_project, *, angle=0, reflected=False, center=(18., 22.), rgba=False):
    service, image, job, candidates = shape_project
    values = np.full((64, 96, 4 if rgba else 3), 70, np.uint8)
    if rgba:
        values[..., 3] = 255
        values[28:31, 12:15, 3] = 0
    # Two distinguishable landmarks inside an asymmetric, non-centered L mask.
    values[13:16, 12:15, :3] = (240, 20, 20)
    values[24:27, 17:20, :3] = (20, 220, 20)
    Image.fromarray(values).save(image.original_path)
    image = replace(image, width_px=96, height_px=64,
                    content_sha256=sha256(Path(image.original_path).read_bytes()).hexdigest())
    contour = ((8, 10), (35, 10), (35, 18), (22, 18), (22, 40), (8, 40))
    candidate = replace(candidates[0], contour_points=contour)
    row = CandidateAlignment(candidate.candidate_id, job.job_id, center, automatic_angle=angle,
                             automatic_reflected=reflected)
    base = service.store.snapshot(image.image_id, job.job_id)
    collection = replace(base.collection, source_sha256=image.content_sha256, alignments=(row,),
                         reference=ReferenceSnapshot(candidate.candidate_id, contour, center, angle, reflected=reflected))
    snapshot = replace(base, image=image, candidates=(candidate,), collection=collection)
    definition = service.load(base.image.image_id, job.job_id).definition
    computation = MaskOccupancyShapeProcessor().compute(snapshot, definition, CancellationToken())
    return snapshot, computation, definition


def pixels(result):
    assert result.image is not None, result.reason
    return np.frombuffer(result.image.rgba, np.uint8).reshape(result.image.height, result.image.width, 4)


@pytest.mark.parametrize("angle", [0, 90, 180, -90])
@pytest.mark.parametrize("reflected", [False, True])
def test_landmarks_follow_saved_center_rotation_and_reflection(shape_project, angle, reflected):
    snapshot, computation, _ = synthetic_reference(shape_project, angle=angle, reflected=reflected)
    original = Path(snapshot.image.original_path).read_bytes()
    data = pixels(ReferenceOverlayPreparer().prepare(snapshot, computation, CancellationToken()))
    theta = radians(angle)
    for point, color in [((13, 14), (240, 20, 20)), ((18, 25), (20, 220, 20))]:
        x, y = point[0]-18, point[1]-22
        if reflected:
            x = -x
        qx, qy = cos(theta)*x-sin(theta)*y, sin(theta)*x+cos(theta)*y
        ix, iy = round(qx-computation.raster.origin[0]), round(qy-computation.raster.origin[1])
        assert tuple(data[iy, ix]) == (*color, 255)
    assert not data[0, :, 3].any()
    assert not data[:, 0, 3].any()
    assert Path(snapshot.image.original_path).read_bytes() == original


@pytest.mark.parametrize("reflected", [False, True])
def test_fractional_center_arbitrary_angle_and_interpolated_edges(shape_project, reflected):
    center, angle = (18.25, 23.75), 31.7
    snapshot, computation, _ = synthetic_reference(shape_project, angle=angle, reflected=reflected, center=center)
    data = pixels(ReferenceOverlayPreparer().prepare(snapshot, computation, CancellationToken()))
    yy, xx = np.indices(data.shape[:2])
    weight = np.maximum(data[..., 0].astype(float)-data[..., 1], 0)*data[..., 3]/255
    actual = ((xx*weight).sum()/weight.sum()+computation.raster.origin[0],
              (yy*weight).sum()/weight.sum()+computation.raster.origin[1])
    x, y = 13-center[0], 14-center[1]
    if reflected:
        x = -x
    theta = radians(angle)
    expected = (cos(theta)*x-sin(theta)*y, sin(theta)*x+cos(theta)*y)
    assert actual == pytest.approx(expected, abs=.15)
    edges = (data[..., 3] > 0) & (data[..., 3] < 255)
    assert edges.any()
    # Uniform gray edges retain gray, rather than blending with black crop background.
    assert np.max(np.abs(data[edges, :3].astype(int)-70)) <= 1


def test_frozen_snapshot_survives_reference_removal_and_row_corrections(shape_project):
    snapshot, computation, _ = synthetic_reference(shape_project, angle=90, reflected=True)
    preparer = ReferenceOverlayPreparer()
    expected = preparer.prepare(snapshot, computation, CancellationToken())
    corrected = replace(snapshot.collection.alignments[0], manual_correction=37, manual_reflection_override=False,
                        translation=(7, -3), revision=9)
    current = replace(snapshot, collection=replace(snapshot.collection, generation=8, alignments=(corrected,)))
    assert reference_overlay_unavailable(current, computation) is None
    assert preparer.prepare(current, computation, CancellationToken()) == expected
    removed = replace(snapshot, candidates=(), collection=replace(snapshot.collection, alignments=()))
    assert reference_overlay_unavailable(removed, computation) is None
    assert preparer.prepare(removed, computation, CancellationToken()) == expected


@pytest.mark.parametrize("change", [{"angle": 90}, {"reflected": True}, {"center": (20, 21)},
                                    {"candidate_id": "different-reference"}])
def test_changed_frozen_frame_is_unavailable(shape_project, change):
    snapshot, computation, _ = synthetic_reference(shape_project)
    current = replace(snapshot, collection=replace(snapshot.collection,
                      reference=replace(snapshot.collection.reference, **change)))
    result = ReferenceOverlayPreparer().prepare(current, computation, CancellationToken())
    assert result.image is None
    assert "frame changed" in result.reason


def test_invalid_source_pixels_are_transparent(shape_project):
    snapshot, computation, _ = synthetic_reference(shape_project, rgba=True)
    data = pixels(ReferenceOverlayPreparer().prepare(snapshot, computation, CancellationToken()))
    x = 13-18-computation.raster.origin[0]
    y = 29-22-computation.raster.origin[1]
    assert data[y, x, 3] == 0


def test_native_crop_reused_for_new_pose_and_invalidated_on_source_change(shape_project, monkeypatch):
    from orba.infrastructure import reference_image_overlay as module
    snapshot, computation, definition = synthetic_reference(shape_project)
    original_load, calls = module.load_source, []
    def load(*args):
        calls.append(1)
        return original_load(*args)
    monkeypatch.setattr(module, "load_source", load)
    preparer = ReferenceOverlayPreparer()
    assert preparer.prepare(snapshot, computation, CancellationToken()).image
    ref = replace(snapshot.collection.reference, angle=90, reflected=True)
    row = replace(snapshot.collection.alignments[0], automatic_angle=90, automatic_reflected=True)
    current = replace(snapshot, collection=replace(snapshot.collection, reference=ref, alignments=(row,)))
    rotated = MaskOccupancyShapeProcessor().compute(current, definition, CancellationToken())
    assert preparer.prepare(current, rotated, CancellationToken()).image
    assert calls == [1]
    assert preparer._crop[2].nbytes <= 16*1024*1024
    original_stat = os.stat(snapshot.image.original_path)
    with open(snapshot.image.original_path, "r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\0")
    os.utime(snapshot.image.original_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    result = preparer.prepare(snapshot, computation, CancellationToken())
    assert result.image is None
    assert preparer._crop is None
    assert calls == [1, 1]


def test_display_validation_skips_hashing_only_for_verified_unchanged_files(shape_project, monkeypatch):
    from orba.infrastructure import project_shape_reference as module
    service, image, job, _ = shape_project
    actual_sha256, bytes_hashed = module.sha256, []
    class Digest:
        def __init__(self):
            self.digest = actual_sha256()
        def update(self, chunk):
            bytes_hashed.append(len(chunk))
            self.digest.update(chunk)
        def hexdigest(self):
            return self.digest.hexdigest()
    monkeypatch.setattr(module, "sha256", Digest)
    service.load_display(image.image_id, job.job_id)
    assert sum(bytes_hashed) == image.file_size_bytes
    bytes_hashed.clear()
    service.load_display(image.image_id, job.job_id)
    assert bytes_hashed == []
    # Scientific operations retain independent, complete verification.
    service.load(image.image_id, job.job_id)
    assert sum(bytes_hashed) == image.file_size_bytes
    bytes_hashed.clear()
    service.invalidate_source()
    service.load_display(image.image_id, job.job_id)
    assert sum(bytes_hashed) == image.file_size_bytes
