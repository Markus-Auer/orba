import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from orba.application.manage_segmentation_candidates import candidate_collection_fingerprint
from orba.application.predict_sam_points import predict_sam_points
from orba.application.run_configured_segmentation import RunConfiguredSegmentationCommand
from orba.application.sam_ports import (
    SamMaskCandidate, SamPointPrediction, SamPromptPoint, SamSegmentationResponse,
)
from orba.application.segmentation_ports import SamRoiMode, SegmentationRunConfiguration
from orba.domain.segmentation import SegmentationCandidate, SegmentationJobStatus
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure import project_database as db


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "project.sqlite3"
    source = tmp_path / "source.png"
    Image.new("L", (80, 60), 100).save(source)
    upgrade_project_database(path)
    image = db.register_image_in_existing_project(path, source)
    root = tmp_path / "artifacts"
    result = db.run_configured_segmentation_in_existing_project(
        path, RunConfiguredSegmentationCommand(image_id=image.image_id, configuration=SegmentationRunConfiguration()), root,
    )
    return path, source, image, root, result


def test_add_remove_restart_and_export_without_schema_change(project, tmp_path):
    path, source, image, root, result = project
    before = source.read_bytes()
    connection = db.open_existing_project_database(path)
    original = connection.get_segmentation_result(result.job_id)
    original_settings = original.settings.copy()
    candidate = SegmentationCandidate.create(
        job_id=result.job_id, source="sam_points", confidence=0.9,
        contour_points=[(5, 5), (15, 5), (15, 15), (5, 15)],
    )
    metadata = {"points": [{"x": 10, "y": 10, "label": 1}], "model_name": "test"}
    for _ in range(2):
        db.mutate_segmentation_candidates(path, image.image_id, result.job_id, root,
                                          candidate=candidate, prompt_metadata=metadata)
    updated = connection.get_segmentation_result(result.job_id)
    assert len(updated.candidates) == len(original.candidates) + 1
    assert updated.job.visualization_path is None
    assert updated.settings.pop("point_prompt_candidates") == {candidate.candidate_id: metadata}
    history = updated.settings.pop("candidate_corrections_v1")
    assert history[candidate.candidate_id]["operation"] == "add"
    assert history[candidate.candidate_id]["model_name"] == metadata["model_name"]
    assert updated.settings == original_settings
    # An obsolete file must never be used after its reference is invalidated.
    if original.job.visualization_path:
        Path(original.job.visualization_path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1, 1)).save(original.job.visualization_path)
    output = db.export_segmentation_overlay(path, image.image_id, result.job_id, root, tmp_path / "export.png")
    assert Image.open(output).size == (80, 60)
    assert Image.open(output).getpixel((10, 10)) != Image.open(source).convert("RGBA").getpixel((10, 10))
    for candidate_id in [c.candidate_id for c in updated.candidates]:
        db.mutate_segmentation_candidates(path, image.image_id, result.job_id, root,
                                          remove_candidate_id=candidate_id)
    db.mutate_segmentation_candidates(path, image.image_id, result.job_id, root,
                                      remove_candidate_id=candidate.candidate_id)
    connection.close()
    connection = db.open_existing_project_database(path)
    empty = connection.get_segmentation_result(result.job_id)
    assert empty.statistics.candidate_count == 0
    assert "point_prompt_candidates" not in empty.settings
    assert empty.settings["candidate_corrections_v1"] == history
    connection.close()
    db.export_segmentation_overlay(path, image.image_id, result.job_id, root, output)
    assert Image.open(output).tobytes() == Image.open(source).convert("RGBA").tobytes()
    assert source.read_bytes() == before
    with sqlite3.connect(path) as raw:
        assert raw.execute("select version_num from alembic_version").fetchone()[0] == "0009_automatic_occupancy"
        assert {row[1] for row in raw.execute("pragma table_info(segmentation_candidates)")} == {
            "candidate_id", "job_id", "contour_json", "confidence", "source", "area_px", "created_at",
        }


def test_manual_point_candidate_can_be_saved_below_automatic_minimum(
    tmp_path, monkeypatch,
):
    path = tmp_path / "project.sqlite3"
    root = tmp_path / "artifacts"
    source = tmp_path / "scan.png"
    Image.new("L", (512, 512), 100).save(source)
    upgrade_project_database(path)
    image = db.register_image_in_existing_project(path, source)
    mask = SamMaskCandidate(
        contour_points=((2, 2), (5, 2), (5, 5), (2, 5)),
        confidence=0.95,
        area_px=16.0,
    )

    class SmallMaskGateway:
        def segment(self, prepared, *, points_per_side):
            return SamSegmentationResponse(
                model_name="test-sam",
                masks=[mask],
                metadata={"points_per_side": points_per_side},
            )

        def segment_points(self, prepared, points, *, multimask_output):
            return SamPointPrediction("test-sam", (mask,), 0)

    gateway = SmallMaskGateway()
    monkeypatch.setattr(
        "orba.infrastructure.segmentation_strategy_factory.HttpSamGateway",
        lambda _url: gateway,
    )
    run = db.run_configured_segmentation_in_existing_project(
        path,
        RunConfiguredSegmentationCommand(
            image.image_id, SegmentationRunConfiguration(strategy="sam", write_visualization=False),
        ),
        root,
    )
    assert run.status is SegmentationJobStatus.COMPLETED
    assert run.candidate_count == 0

    prepared = db.prepare_point_input(path, image.image_id, run.job_id, SamRoiMode.AUTOMATIC)
    prediction = predict_sam_points(run.job_id, prepared, (SamPromptPoint(3, 3, 1),), gateway)
    candidate, = prediction.candidates
    db.mutate_segmentation_candidates(
        path, image.image_id, run.job_id, root,
        candidate=candidate, prompt_metadata=prediction.prompt_metadata,
    )

    with closing(db.open_existing_project_database(path)) as connection:
        saved = connection.get_segmentation_result(run.job_id)
    assert saved.settings["filtering_result"]["min_area_px"] == 105
    assert len(saved.candidates) == 1
    assert saved.candidates[0].source == "sam_points"
    assert saved.candidates[0].area_px == 16.0


def test_wrong_job_and_destination_leave_data_intact(project):
    path, source, image, root, result = project
    candidate = SegmentationCandidate.create(job_id="other", source="sam_points", confidence=0.9,
                                             contour_points=[(1, 1), (9, 1), (9, 9)])
    with pytest.raises(ValueError):
        db.mutate_segmentation_candidates(path, image.image_id, result.job_id, root, candidate=candidate)
    for destination in (path, source, root / "export.png"):
        with pytest.raises(ValueError):
            db.export_segmentation_overlay(path, image.image_id, result.job_id, root, destination)


def test_failed_write_rolls_back_cache_and_candidate(project, monkeypatch):
    path, _, image, root, result = project
    connection = db.open_existing_project_database(path)
    original = connection.get_segmentation_result(result.job_id)
    def fail(*args):
        raise RuntimeError("injected failure")
    monkeypatch.setattr(db.SqlAlchemySegmentationJobRepository, "update", fail)
    with pytest.raises(RuntimeError):
        db.mutate_segmentation_candidates(path, image.image_id, result.job_id, root,
                                          remove_candidate_id=original.candidates[0].candidate_id)
    assert connection.get_segmentation_result(result.job_id) == original
    connection.close()


def test_split_replacement_is_atomic_audited_and_survives_restart(project, monkeypatch):
    path, _, image, root, result = project
    connection = db.open_existing_project_database(path)
    original = connection.get_segmentation_result(result.job_id)
    parent_details = original.candidates[0]
    parent = SegmentationCandidate(**parent_details.__dict__)
    children = (
        SegmentationCandidate.create(job_id=result.job_id, source="sam_split", confidence=.91,
                                     contour_points=((5, 5), (12, 5), (12, 12), (5, 12))),
        SegmentationCandidate.create(job_id=result.job_id, source="sam_split", confidence=.89,
                                     contour_points=((15, 5), (22, 5), (22, 12), (15, 12))),
    )
    candidates = tuple(SegmentationCandidate(**candidate.__dict__) for candidate in original.candidates)
    fingerprint = candidate_collection_fingerprint(candidates)
    db.replace_segmentation_candidate_with_split(
        path, image.image_id, result.job_id, root, parent=parent, children=children,
        expected_collection_fingerprint=fingerprint,
        correction_metadata={"method": "guided", "validation": {"warnings": []}},
    )
    connection.close()
    connection = db.open_existing_project_database(path)
    updated = connection.get_segmentation_result(result.job_id)
    assert parent.candidate_id not in {candidate.candidate_id for candidate in updated.candidates}
    assert {child.candidate_id for child in children} <= {candidate.candidate_id for candidate in updated.candidates}
    correction = next(iter(updated.settings["candidate_corrections_v1"].values()))
    assert correction["parent"]["candidate_id"] == parent.candidate_id
    assert correction["child_candidate_ids"] == [child.candidate_id for child in children]
    connection.close()


def test_split_replacement_rolls_back_both_children_and_parent(project, monkeypatch):
    path, _, image, root, result = project
    connection = db.open_existing_project_database(path)
    original = connection.get_segmentation_result(result.job_id)
    parent = SegmentationCandidate(**original.candidates[0].__dict__)
    candidates = tuple(SegmentationCandidate(**candidate.__dict__) for candidate in original.candidates)
    children = tuple(SegmentationCandidate.create(
        job_id=result.job_id, source="sam_split", confidence=.9,
        contour_points=((offset, 5), (offset + 5, 5), (offset + 5, 10), (offset, 10)),
    ) for offset in (5, 15))
    monkeypatch.setattr(db.SqlAlchemySegmentationJobRepository, "update",
                        lambda *_: (_ for _ in ()).throw(RuntimeError("injected")))
    with pytest.raises(RuntimeError, match="injected"):
        db.replace_segmentation_candidate_with_split(
            path, image.image_id, result.job_id, root, parent=parent, children=children,
            expected_collection_fingerprint=candidate_collection_fingerprint(candidates),
            correction_metadata={},
        )
    assert connection.get_segmentation_result(result.job_id) == original
    connection.close()


def test_split_rejects_changed_collection_and_cannot_be_applied_twice(project):
    path, _, image, root, result = project
    connection = db.open_existing_project_database(path)
    original = connection.get_segmentation_result(result.job_id)
    candidates = tuple(SegmentationCandidate(**c.__dict__) for c in original.candidates)
    parent = candidates[0]
    children = tuple(SegmentationCandidate.create(job_id=result.job_id, source="sam_split", confidence=.9,
        contour_points=((x, 5), (x+5, 5), (x+5, 12), (x, 12))) for x in (5, 15))
    extra = SegmentationCandidate.create(job_id=result.job_id, source="sam_points", confidence=.9,
        contour_points=((40, 40), (45, 40), (45, 45), (40, 45)))
    db.mutate_segmentation_candidates(path, image.image_id, result.job_id, root, candidate=extra)
    changed = connection.get_segmentation_result(result.job_id)
    arguments = dict(parent=parent, children=children, correction_metadata={})
    with pytest.raises(ValueError, match="collection changed"):
        db.replace_segmentation_candidate_with_split(path, image.image_id, result.job_id, root,
            expected_collection_fingerprint=candidate_collection_fingerprint(candidates), **arguments)
    assert connection.get_segmentation_result(result.job_id) == changed
    fingerprint = candidate_collection_fingerprint(tuple(SegmentationCandidate(**c.__dict__) for c in changed.candidates))
    db.replace_segmentation_candidate_with_split(path, image.image_id, result.job_id, root,
        expected_collection_fingerprint=fingerprint, **arguments)
    saved = connection.get_segmentation_result(result.job_id)
    with pytest.raises(ValueError):
        db.replace_segmentation_candidate_with_split(path, image.image_id, result.job_id, root,
            expected_collection_fingerprint=fingerprint, **arguments)
    assert connection.get_segmentation_result(result.job_id) == saved
    connection.close()
