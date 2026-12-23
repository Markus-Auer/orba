from dataclasses import replace
from hashlib import sha256
import sqlite3

import numpy as np
import pytest
from PIL import Image

from orba.application.alignment_ports import AlignmentSettings, AlignmentCancelled, CancellationToken, StaleAlignmentError
from orba.application.manage_alignment import RunAlignment
from orba.domain.alignment import RigidTransform, wrap_angle
from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationCandidate, SegmentationJob
from orba.infrastructure.database import create_sqlite_engine, create_session_factory, session_scope
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.project_alignment import ProjectAlignmentStore
from orba.infrastructure.project_database import open_existing_project_database, OutdatedProjectDatabaseError
from orba.infrastructure.rigid_alignment import RigidAlignmentProcessor
from orba.infrastructure.sqlalchemy_repositories import SqlAlchemyImageRepository, SqlAlchemySegmentationJobRepository, SqlAlchemySegmentationCandidateRepository
from orba.application.manage_segmentation_candidates import candidate_collection_fingerprint


@pytest.fixture
def alignment_project(tmp_path):
    path = tmp_path / "project.sqlite3"
    source = tmp_path / "source.tif"
    rng = np.random.default_rng(17)
    values = (5 + rng.normal(0, 1, (100, 240))).astype(np.float32)
    for left in (20, 95, 170):
        values[35:60, left:left + 45] += 40
        values[38:47, left + 5:left + 15] += 10
    Image.fromarray(values).save(source)
    upgrade_project_database(path)
    image = RegisteredImage.create(original_path=str(source), display_name="test", content_sha256=sha256(source.read_bytes()).hexdigest(),
                                   file_size_bytes=source.stat().st_size, width_px=240, height_px=100, image_format="tif")
    job = SegmentationJob.create(image_id=image.image_id, strategy_name="sam", settings={}).mark_running().mark_completed()
    candidates = [SegmentationCandidate.create(job_id=job.job_id, contour_points=((x, 35), (x + 44, 35), (x + 44, 59), (x, 59)), confidence=.9, source="sam") for x in (20, 95, 170)]
    engine = create_sqlite_engine(path)
    with session_scope(create_session_factory(engine)) as session:
        SqlAlchemyImageRepository(session).add(image)
        session.flush()
        SqlAlchemySegmentationJobRepository(session).add(job)
        session.flush()
        SqlAlchemySegmentationCandidateRepository(session).add_many(candidates)
    engine.dispose()
    return path, image, job, candidates


def test_full_lifecycle_recalculation_reference_frame_restart_and_delete(alignment_project):
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    processor = RigidAlignmentProcessor()
    runner = RunAlignment(store, processor)
    original_bytes = open(image.original_path, "rb").read()
    collection = runner.handle(image.image_id, job.job_id)
    assert processor.decode_count == 1
    assert len(collection.alignments) == 3
    for index in (0, 1):
        row = next(a for a in collection.alignments if a.candidate_id == candidates[index].candidate_id)
        collection = store.set_correction(image.image_id, job.job_id, row.candidate_id, 90 + index * 17,
                                          revision=row.revision, generation=collection.generation)
    old = {a.candidate_id: a for a in collection.alignments}
    unchanged = runner.handle(image.image_id, job.job_id)
    assert processor.decode_count == 1  # Missing-only no-op never reads the image.
    assert unchanged == collection
    collection = runner.handle(image.image_id, job.job_id, mode="all")
    for row in collection.alignments:
        if row.manual_override:
            assert row.final_angle == pytest.approx(old[row.candidate_id].final_angle)
    bridge = collection.alignments[0]
    requested_angle = wrap_angle(bridge.final_angle + 33)
    collection = runner.handle(image.image_id, job.job_id, mode="reference", candidate_id=bridge.candidate_id,
                               desired_reference_angle=requested_angle)
    for row in collection.alignments:
        if row.manual_override:
            assert row.final_angle == pytest.approx(wrap_angle(old[row.candidate_id].final_angle + 33))
    rebased = store.rotate_frame(image.image_id, job.job_id, -90, generation=collection.generation)
    for row in rebased.alignments:
        prior = next(a for a in collection.alignments if a.candidate_id == row.candidate_id)
        assert row.effective_transform.apply((11, 17)) == pytest.approx(RigidTransform(-90).compose(prior.effective_transform).apply((11, 17)))
    assert ProjectAlignmentStore(path).snapshot(image.image_id, job.job_id).collection == rebased
    from orba.infrastructure.project_database import mutate_segmentation_candidates
    mutate_segmentation_candidates(path, image.image_id, job.job_id, path.parent / "artifacts", remove_candidate_id=bridge.candidate_id)
    surviving = store.snapshot(image.image_id, job.job_id).collection
    assert len(surviving.alignments) == 2
    assert surviving.reference.candidate_id == bridge.candidate_id
    assert runner.handle(image.image_id, job.job_id) == surviving
    engine = create_sqlite_engine(path)
    with session_scope(create_session_factory(engine)) as session:
        SqlAlchemyImageRepository(session).remove(image.image_id)
    engine.dispose()
    with sqlite3.connect(path) as db:
        assert db.execute("select count(*) from candidate_alignments").fetchone()[0] == 0
        assert db.execute("select count(*) from alignment_collections").fetchone()[0] == 0
    assert open(image.original_path, "rb").read() == original_bytes


def test_application_selected_recalculation_remains_available(alignment_project):
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    processor = RigidAlignmentProcessor()
    runner = RunAlignment(store, processor)
    collection = runner.handle(image.image_id, job.job_id)
    selected = collection.alignments[0]
    collection = store.set_correction(image.image_id, job.job_id, selected.candidate_id, 90,
                                      revision=selected.revision, generation=collection.generation)
    previous = {row.candidate_id: row for row in collection.alignments}
    processed = processor.processed_count
    recalculated = runner.handle(image.image_id, job.job_id, mode="selected", candidate_id=selected.candidate_id)
    assert processor.processed_count == processed + 1
    assert recalculated.reference == collection.reference
    for row in recalculated.alignments:
        if row.candidate_id == selected.candidate_id:
            assert row.final_angle == pytest.approx(previous[row.candidate_id].final_angle)
            assert row.manual_override
        else:
            assert row == previous[row.candidate_id]


def test_atomic_split_drops_only_parent_alignment_and_keeps_frozen_reference(alignment_project):
    from orba.infrastructure.project_database import replace_segmentation_candidate_with_split
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    collection = runner.handle(image.image_id, job.job_id)
    parent = next(candidate for candidate in candidates
                  if candidate.candidate_id == collection.reference.candidate_id)
    xs = [point[0] for point in parent.contour_points]
    ys = [point[1] for point in parent.contour_points]
    middle = (min(xs) + max(xs)) // 2
    children = (
        SegmentationCandidate.create(job_id=job.job_id, source="sam_split", confidence=.9,
                                     contour_points=((min(xs), min(ys)), (middle, min(ys)),
                                                     (middle, max(ys)), (min(xs), max(ys)))),
        SegmentationCandidate.create(job_id=job.job_id, source="sam_split", confidence=.88,
                                     contour_points=((middle + 1, min(ys)), (max(xs), min(ys)),
                                                     (max(xs), max(ys)), (middle + 1, max(ys)))),
    )
    replace_segmentation_candidate_with_split(
        path, image.image_id, job.job_id, path.parent / "artifacts",
        parent=parent, children=children,
        expected_collection_fingerprint=candidate_collection_fingerprint(tuple(candidates)),
        correction_metadata={"method": "guided"},
    )
    snapshot = store.snapshot(image.image_id, job.job_id)
    active_ids = {candidate.candidate_id for candidate in snapshot.candidates}
    alignment_ids = {row.candidate_id for row in snapshot.collection.alignments}
    assert parent.candidate_id not in active_ids
    assert {child.candidate_id for child in children} <= active_ids
    assert parent.candidate_id not in alignment_ids
    assert not ({child.candidate_id for child in children} & alignment_ids)
    assert snapshot.collection.reference == collection.reference
    refreshed = runner.handle(image.image_id, job.job_id)
    assert {child.candidate_id for child in children} <= {row.candidate_id for row in refreshed.alignments}
    assert refreshed.reference == collection.reference


def test_stale_input_cancellation_and_correction_races(alignment_project):
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    collection = runner.handle(image.image_id, job.job_id)
    row = collection.alignments[0]
    collection = store.set_correction(image.image_id, job.job_id, row.candidate_id, 90, revision=row.revision, generation=collection.generation)
    with pytest.raises(StaleAlignmentError):
        store.set_correction(image.image_id, job.job_id, row.candidate_id, 180, revision=row.revision, generation=collection.generation)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(AlignmentCancelled):
        runner.handle(image.image_id, job.job_id, mode="all", cancel=token)
    assert store.snapshot(image.image_id, job.job_id).collection == collection
    snapshot = store.snapshot(image.image_id, job.job_id)
    store.rotate_frame(image.image_id, job.job_id, 90, generation=collection.generation)
    with pytest.raises(StaleAlignmentError):
        store.publish(snapshot, collection, CancellationToken(), mode="all", frame=RigidTransform())


def test_explicit_migration_preserves_existing_rows(alignment_project, tmp_path):
    path, image, job, candidates = alignment_project
    # Exercise the actual historical schema path separately from current initialization.
    legacy = tmp_path / "legacy.sqlite3"
    upgrade_project_database(legacy, revision="0002_sam_segmentation_artifacts")
    with sqlite3.connect(legacy) as db:
        db.execute("attach database ? as populated", (str(path),))
        for table in ("registered_images", "segmentation_jobs", "segmentation_candidates"):
            db.execute(f"insert into {table} select * from populated.{table}")
        db.execute("create table researcher_marker (value text)")
        db.execute("insert into researcher_marker values ('preserved')")
    before = legacy.read_bytes()
    with pytest.raises(OutdatedProjectDatabaseError):
        open_existing_project_database(legacy)
    assert legacy.read_bytes() == before
    upgrade_project_database(legacy)
    connection = open_existing_project_database(legacy)
    connection.close()
    with sqlite3.connect(legacy) as db:
        assert db.execute("select value from researcher_marker").fetchone()[0] == "preserved"
        assert db.execute("select count(*) from registered_images").fetchone()[0] == 1
        assert db.execute("select count(*) from segmentation_candidates").fetchone()[0] == 3


def test_latest_manual_save_wins_over_background_estimate(alignment_project):
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    old = runner.handle(image.image_id, job.job_id)
    row = old.alignments[0]
    saved = []
    def edit_during_computation(done, total, message):
        if done == 0:
            changed = store.set_correction(image.image_id, job.job_id, row.candidate_id, 123,
                                           revision=row.revision, generation=old.generation)
            saved.append(next(a for a in changed.alignments if a.candidate_id == row.candidate_id).final_angle)
    collection = runner.handle(image.image_id, job.job_id, mode="all", progress=edit_during_computation)
    assert next(a for a in collection.alignments if a.candidate_id == row.candidate_id).final_angle == pytest.approx(saved[0])


def test_publication_rollback_and_cancelled_batch_leave_previous_collection(alignment_project, monkeypatch):
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    previous = runner.handle(image.image_id, job.job_id)
    token = CancellationToken()
    def cancel_after_first(done, total, message):
        if done == 1:
            token.cancel()
    with pytest.raises(AlignmentCancelled):
        runner.handle(image.image_id, job.job_id, mode="all", cancel=token, progress=cancel_after_first)
    assert store.snapshot(image.image_id, job.job_id).collection == previous
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    original = SqlAlchemyAlignmentRepository.save_alignment
    written = []
    def fail_second(self, row):
        written.append(row)
        if len(written) == 2:
            raise RuntimeError("injected publication failure")
        original(self, row)
    monkeypatch.setattr(SqlAlchemyAlignmentRepository, "save_alignment", fail_second)
    with pytest.raises(RuntimeError, match="publication"):
        runner.handle(image.image_id, job.job_id, mode="all")
    assert store.snapshot(image.image_id, job.job_id).collection == previous


def test_reference_bridge_edit_during_computation_rejects_transfer(alignment_project):
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    old = runner.handle(image.image_id, job.job_id)
    bridge = old.alignments[0]
    def edit(done, total, message):
        if done == 0:
            store.set_correction(image.image_id, job.job_id, bridge.candidate_id, 90,
                                 revision=bridge.revision, generation=old.generation)
    with pytest.raises(StaleAlignmentError, match="reference was edited"):
        runner.handle(image.image_id, job.job_id, mode="reference", candidate_id=bridge.candidate_id, progress=edit)
    current = store.snapshot(image.image_id, job.job_id).collection
    assert current.generation == old.generation
    assert current.reference == old.reference
    assert next(a for a in current.alignments if a.candidate_id == bridge.candidate_id).manual_override


@pytest.mark.parametrize('angle', [90, -90, 180])
def test_adopt_displayed_reference_transfers_manual_frame_once_and_survives_restart(alignment_project, angle):
    from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
    path, image, job, candidates = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    initial = runner.handle(image.image_id, job.job_id)
    reference_id = initial.reference.candidate_id
    manual_id, automatic_id = [a.candidate_id for a in initial.alignments if a.candidate_id != reference_id]
    service = ProjectShapeReferenceService(path, path.parent / 'artifacts')
    state = service.load(image.image_id, job.job_id)
    computation = service.generate(image.image_id, state.definition, CancellationToken(), lambda *_: None)
    service.save(image.image_id, replace(state.definition, shape_id=computation.shape.shape_id),
                 expected_revision=0, computation=computation)
    for identity, correction in ((manual_id, 23), (reference_id, angle)):
        current = store.snapshot(image.image_id, job.job_id).collection
        row = next(a for a in current.alignments if a.candidate_id == identity)
        store.set_correction(image.image_id, job.job_id, identity, correction,
                             revision=row.revision, generation=current.generation)
    before = store.snapshot(image.image_id, job.job_id).collection
    rows = {a.candidate_id: a for a in before.alignments}
    adopted = runner.handle(image.image_id, job.job_id, mode='reference', candidate_id=reference_id,
                            adopt_reference_orientation=True, expected_generation=before.generation,
                            expected_reference_revision=rows[reference_id].revision)
    after = {a.candidate_id: a for a in adopted.alignments}
    assert adopted.reference.angle == pytest.approx(rows[reference_id].final_angle)
    assert after[reference_id].final_angle == pytest.approx(rows[reference_id].final_angle)
    assert after[manual_id].final_angle == pytest.approx(wrap_angle(rows[manual_id].final_angle+angle))
    assert after[manual_id].manual_override
    assert abs(wrap_angle(after[automatic_id].final_angle-rows[automatic_id].final_angle-angle)) <= .5
    # Relative manually reviewed orientation follows the automatic collection,
    # rather than being pinned to the previous screen angle.
    old_relative = wrap_angle(rows[manual_id].final_angle-rows[automatic_id].final_angle)
    new_relative = wrap_angle(after[manual_id].final_angle-after[automatic_id].final_angle)
    assert abs(wrap_angle(old_relative-new_relative)) <= .5
    assert ProjectAlignmentStore(path).snapshot(image.image_id, job.job_id).collection == adopted
    assert service.load(image.image_id, job.job_id).outdated
    unchanged = runner.handle(image.image_id, job.job_id, mode='all')
    for identity in (manual_id, reference_id):
        assert next(a for a in unchanged.alignments if a.candidate_id == identity).final_angle == after[identity].final_angle


@pytest.mark.parametrize('stage', ['cancel', 'before_confirmation', 'during_processing'])
def test_reference_orientation_adoption_cancellation_and_stale_bridge(alignment_project, stage):
    path, image, job, _ = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    initial = runner.handle(image.image_id, job.job_id)
    reference = next(a for a in initial.alignments if a.candidate_id == initial.reference.candidate_id)
    current = store.set_correction(image.image_id, job.job_id, reference.candidate_id, 90,
                                   revision=reference.revision, generation=initial.generation)
    reference = next(a for a in current.alignments if a.candidate_id == reference.candidate_id)
    cancel = CancellationToken()
    changed = []
    def edit():
        changed.append(store.set_correction(image.image_id, job.job_id, reference.candidate_id, 180,
                                            revision=reference.revision, generation=current.generation))
    def progress(done, total, message):
        if stage == 'during_processing' and done and not changed:
            edit()
        if stage == 'cancel' and done:
            cancel.cancel()
    if stage == 'before_confirmation':
        edit()
    expected_error = AlignmentCancelled if stage == 'cancel' else StaleAlignmentError
    with pytest.raises(expected_error):
        runner.handle(image.image_id, job.job_id, mode='reference', candidate_id=reference.candidate_id,
                      adopt_reference_orientation=True, expected_generation=current.generation,
                      expected_reference_revision=reference.revision, cancel=cancel, progress=progress)
    assert store.snapshot(image.image_id, job.job_id).collection == (changed[-1] if changed else current)


def test_full_recalculation_without_input_changes_keeps_shape_current(alignment_project):
    from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
    path, image, job, _ = alignment_project
    runner = RunAlignment(ProjectAlignmentStore(path), RigidAlignmentProcessor())
    original = runner.handle(image.image_id, job.job_id)
    service = ProjectShapeReferenceService(path, path.parent / 'artifacts')
    state = service.load(image.image_id, job.job_id)
    comp = service.generate(image.image_id, state.definition, CancellationToken(), lambda *_: None)
    accepted = service.save(image.image_id, replace(state.definition, shape_id=comp.shape.shape_id),
                            expected_revision=0, computation=comp)
    recalculated = runner.handle(image.image_id, job.job_id, mode='all')
    assert {a.candidate_id: a.effective_transform for a in original.alignments} == {
        a.candidate_id: a.effective_transform for a in recalculated.alignments}
    loaded = service.load(image.image_id, job.job_id)
    assert not loaded.outdated
    assert loaded.definition == accepted.definition


@pytest.mark.parametrize("angle", [0, 37, -90])
def test_reflected_current_reference_adoption_transfers_complete_manual_pose(alignment_project, angle):
    from orba.application.manage_alignment import reference_orientation_delta
    path, image, job, _ = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    initial = runner.handle(image.image_id, job.job_id)
    reference_id = initial.reference.candidate_id
    manual = next(a for a in initial.alignments if a.candidate_id != reference_id)
    collection = store.set_correction(image.image_id, job.job_id, manual.candidate_id, 23,
        revision=manual.revision, generation=initial.generation, reflected=False)
    reference = next(a for a in collection.alignments if a.candidate_id == reference_id)
    edited = store.set_correction(image.image_id, job.job_id, reference_id, angle, reflected=True,
        revision=reference.revision, generation=collection.generation)
    assert reference_orientation_delta(edited) is not None
    old_manual = next(a for a in edited.alignments if a.candidate_id == manual.candidate_id)
    old_reference = next(a for a in edited.alignments if a.candidate_id == reference_id)
    # Keeping the frozen reference retains both manual choices.
    kept = runner.handle(image.image_id, job.job_id, mode="all")
    assert not kept.reference.reflected
    assert next(a for a in kept.alignments if a.candidate_id == reference_id).final_reflected
    adopted = runner.handle(image.image_id, job.job_id, mode="reference", candidate_id=reference_id,
                             adopt_reference_orientation=True)
    rows = {a.candidate_id: a for a in adopted.alignments}
    assert adopted.reference.reflected
    assert rows[reference_id].final_reflected
    assert rows[reference_id].final_angle == old_reference.final_angle
    expected = wrap_angle(old_reference.final_angle + initial.reference.angle - old_manual.final_angle)
    assert rows[manual.candidate_id].final_angle == pytest.approx(expected)
    assert rows[manual.candidate_id].final_reflected
    assert reference_orientation_delta(adopted) is None
    assert ProjectAlignmentStore(path).snapshot(image.image_id, job.job_id).collection == adopted
    rotated = store.rotate_frame(image.image_id, job.job_id, 90, generation=adopted.generation)
    for row in rotated.alignments:
        assert row.final_reflected == rows[row.candidate_id].final_reflected
        assert row.final_angle == pytest.approx(wrap_angle(rows[row.candidate_id].final_angle + 90))
        assert row.manual_correction == rows[row.candidate_id].manual_correction
    # A frozen reflected anchor remains usable after its source candidate is removed.
    from orba.infrastructure.project_database import mutate_segmentation_candidates
    mutate_segmentation_candidates(path, image.image_id, job.job_id, path.parent / "artifacts",
                                   remove_candidate_id=reference_id)
    recalculated = runner.handle(image.image_id, job.job_id, mode="all")
    assert recalculated.reference == rotated.reference
    assert all(a.candidate_id != reference_id for a in recalculated.alignments)


def test_latest_mirror_edit_wins_over_background_estimate_and_rejects_stale_write(alignment_project):
    path, image, job, _ = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    old = runner.handle(image.image_id, job.job_id)
    row = old.alignments[0]
    def edit(done, total, message):
        if done == 0:
            store.set_correction(image.image_id, job.job_id, row.candidate_id, 17,
                reflected=not row.final_reflected, revision=row.revision, generation=old.generation)
    updated = runner.handle(image.image_id, job.job_id, mode="all", progress=edit)
    current = next(a for a in updated.alignments if a.candidate_id == row.candidate_id)
    assert current.final_reflected != row.final_reflected
    assert current.final_angle == wrap_angle(row.automatic_angle + 17)
    with pytest.raises(StaleAlignmentError):
        store.set_correction(image.image_id, job.job_id, row.candidate_id, 0, reflected=row.final_reflected,
                             revision=row.revision, generation=updated.generation)
    reset = store.set_correction(image.image_id, job.job_id, current.candidate_id, 0, reset=True,
                                 revision=current.revision, generation=updated.generation)
    current = next(a for a in reset.alignments if a.candidate_id == row.candidate_id)
    assert not current.manual_override and current.manual_reflection_override is None
    assert current.final_reflected == current.automatic_reflected


def test_0005_migration_preserves_rotation_only_records_and_requires_explicit_rerun(alignment_project, tmp_path):
    import json
    from orba.application.alignment_ports import AlignmentRecipeError
    path, image, job, _ = alignment_project
    store = ProjectAlignmentStore(path)
    collection = RunAlignment(store, RigidAlignmentProcessor()).handle(image.image_id, job.job_id)
    row = collection.alignments[0]
    store.set_correction(image.image_id, job.job_id, row.candidate_id, 31,
                         revision=row.revision, generation=collection.generation)
    legacy = tmp_path / "legacy-0005.sqlite3"
    upgrade_project_database(legacy, revision="0005_protein_analysis")
    with sqlite3.connect(legacy) as db:
        db.execute("attach database ? as populated", (str(path),))
        for table in ("registered_images", "segmentation_jobs", "segmentation_candidates", "alignment_collections", "candidate_alignments"):
            columns = ','.join(c[1] for c in db.execute(f"pragma table_info({table})"))
            db.execute(f"insert into {table} ({columns}) select {columns} from populated.{table}")
        reference = json.loads(db.execute("select reference_json from alignment_collections").fetchone()[0])
        reference.pop("reflected")
        db.execute("update alignment_collections set reference_json=?, algorithm_version='rigid-masked-v1'", (json.dumps(reference),))
        for identity, diagnostic in db.execute("select candidate_id, diagnostics_json from candidate_alignments").fetchall():
            value = json.loads(diagnostic)
            value.pop("alternative_reflected")
            value.pop("reflection_margin")
            db.execute("update candidate_alignments set diagnostics_json=? where candidate_id=?", (json.dumps(value), identity))
        previous = db.execute("select candidate_id, automatic_angle, manual_correction, revision, diagnostics_json from candidate_alignments order by candidate_id").fetchall()
    before = legacy.read_bytes()
    with pytest.raises(OutdatedProjectDatabaseError):
        open_existing_project_database(legacy)
    assert legacy.read_bytes() == before
    upgrade_project_database(legacy)
    restored_store = ProjectAlignmentStore(legacy)
    restored = restored_store.snapshot(image.image_id, job.job_id).collection
    assert restored.algorithm_version == "rigid-masked-v1" and not restored.reference.reflected
    assert all(not a.final_reflected for a in restored.alignments)
    manual = next(a for a in restored.alignments if a.manual_override)
    assert manual.manual_reflection_override is False
    with sqlite3.connect(legacy) as db:
        assert db.execute("select candidate_id, automatic_angle, manual_correction, revision, diagnostics_json from candidate_alignments order by candidate_id").fetchall() == previous
    runner = RunAlignment(restored_store, RigidAlignmentProcessor())
    with pytest.raises(AlignmentRecipeError):
        runner.handle(image.image_id, job.job_id, mode="selected", candidate_id=manual.candidate_id)
    updated = runner.handle(image.image_id, job.job_id, mode="all")
    retained = next(a for a in updated.alignments if a.candidate_id == manual.candidate_id)
    assert retained.final_angle == manual.final_angle and not retained.final_reflected


def test_cancellation_inside_reflection_search_leaves_collection_unchanged(alignment_project, monkeypatch):
    from orba.infrastructure.rigid_alignment import _PairSearch
    path, image, job, _ = alignment_project
    store = ProjectAlignmentStore(path)
    runner = RunAlignment(store, RigidAlignmentProcessor())
    before = runner.handle(image.image_id, job.job_id)
    token = CancellationToken()
    original = _PairSearch.fit
    def cancel_reflection(self, angle, reflected=False):
        if reflected:
            token.cancel()
        return original(self, angle, reflected)
    monkeypatch.setattr(_PairSearch, 'fit', cancel_reflection)
    with pytest.raises(AlignmentCancelled):
        runner.handle(image.image_id, job.job_id, mode='all', cancel=token)
    assert store.snapshot(image.image_id, job.job_id).collection == before


def test_insufficient_crop_gets_unalignable_row_without_modifying_input(alignment_project):
    path, image, job, _ = alignment_project
    store = ProjectAlignmentStore(path)
    processor = RigidAlignmentProcessor()
    RunAlignment(store, processor).handle(image.image_id, job.job_id)
    original = store.snapshot(image.image_id, job.job_id)
    candidate = next(c for c in original.candidates if c.candidate_id != original.collection.reference.candidate_id)
    invalid = replace(candidate, contour_points=((20, 35), (21, 35), (20, 36)))
    snapshot = replace(original, candidates=tuple(invalid if c == candidate else c for c in original.candidates))
    _, _, rows = processor.compute(snapshot, (invalid.candidate_id,), AlignmentSettings(), original.collection.reference,
                                    CancellationToken(), lambda *_: None)
    assert rows[0].quality == 'unalignable'
    assert 'Insufficient valid candidate pixels' in rows[0].reasons[0]
    assert store.snapshot(image.image_id, job.job_id) == original
