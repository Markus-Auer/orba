from dataclasses import replace
import sqlite3

import pytest
from sqlalchemy import text

from orba.application.alignment_ports import CancellationToken, AlignmentCancelled
from orba.application.protein_analysis_ports import StaleProteinAnalysisError
from orba.domain.protein_analysis import ProteinAnalysisSettings, summarize
from orba.infrastructure.project_database import open_existing_project_database, remove_registered_image_from_existing_project, OutdatedProjectDatabaseError
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.protein_analysis_artifacts import artifact_path, read_reference
from orba.infrastructure.sqlalchemy_protein_analysis_repository import SqlAlchemyProteinAnalysisRepository


def run_project(project):
    service, _, image, job, _ = project
    return service.run(image.image_id, job.job_id, ProteinAnalysisSettings())


def test_split_retains_reference_sites_and_runs_but_invalidates_downstream_inputs(protein_project):
    from orba.application.manage_segmentation_candidates import candidate_collection_fingerprint
    from orba.domain.segmentation import SegmentationCandidate
    from orba.infrastructure.project_database import replace_segmentation_candidate_with_split
    service, shape, image, job, candidates = protein_project
    old_run = run_project(protein_project)
    snapshot = service.store.capture(image.image_id, job.job_id, ProteinAnalysisSettings())
    pending = service.processor.compute(snapshot, ProteinAnalysisSettings(), CancellationToken())
    before = shape.load(image.image_id, job.job_id)
    parent = candidates[0]
    xs, ys = zip(*parent.contour_points)
    middle = (min(xs)+max(xs))//2
    children = tuple(SegmentationCandidate.create(job_id=job.job_id, source="sam_split", confidence=.95,
        contour_points=((left, min(ys)), (right, min(ys)), (right, max(ys)), (left, max(ys))))
        for left, right in ((min(xs), middle), (middle+1, max(xs))))
    replace_segmentation_candidate_with_split(shape.store.path, image.image_id, job.job_id,
        shape.store.artifact_root, parent=parent, children=children,
        expected_collection_fingerprint=candidate_collection_fingerprint(candidates),
        correction_metadata={"method": "guided"})
    after = shape.load(image.image_id, job.job_id)
    assert after.definition == before.definition
    assert after.computation == before.computation
    assert after.outdated
    assert after.snapshot.collection.reference == before.snapshot.collection.reference
    assert not {c.candidate_id for c in children} & {a.candidate_id for a in after.snapshot.collection.alignments}
    assert service.store.get(old_run.analysis_id) == old_run
    assert service.load(image.image_id, job.job_id).currentness == "outdated"
    with pytest.raises(StaleProteinAnalysisError):
        service.store.publish(snapshot, pending, CancellationToken())


def test_run_roundtrip_snapshots_reviews_and_automatic_summary(protein_project):
    service, shape, image, job, candidates = protein_project
    run = run_project(protein_project)
    assert len(run.candidates) == 2
    first = run.candidates[0].measurements
    assert any(m.score > .6 for m in first)
    assert service.store.get(run.analysis_id) == run
    assert service.load(image.image_id, job.job_id).currentness == 'current'
    raw = [(m.site_id, m.score, m.bright_pixels, m.dark_pixels) for c in run.candidates for m in c.measurements]
    site = run.manifest['sites'][0]['site_id']
    reviewed = service.save_reviews(run.analysis_id, expected_revision=0,
        assessments=[dict(candidate_id=candidates[0].candidate_id, site_id=site, assessment='absent', note='disagree', unblinded=True)],
        orientations=[dict(candidate_id=candidates[1].candidate_id, acknowledged=True)])
    assert [(m.site_id, m.score, m.bright_pixels, m.dark_pixels) for c in reviewed.candidates for m in c.measurements] == raw
    assert reviewed.assessments[0]['assessment'] == 'absent'
    assert reviewed.orientation_reviews[0]['pose_fingerprint']
    assert summarize(reviewed) == summarize(run)
    assert summarize(run)['sites']['1'] == {'measured': 2, 'unavailable': 0}
    with pytest.raises(StaleProteinAnalysisError):
        service.save_reviews(run.analysis_id, expected_revision=0)
    with pytest.raises(ValueError):
        service.save_reviews(run.analysis_id, expected_revision=1,
            assessments=[dict(candidate_id='wrong', site_id=site, assessment='present')])


def test_radius_change_invalidates_and_rejects_inflight_results_without_shape_change(protein_project):
    from orba.application.manage_binding_sites import resize_site
    from orba.infrastructure.protein_analysis_export import export_payloads
    service, shape, image, job, _ = protein_project
    accepted = run_project(protein_project)
    captured = service.store.capture(image.image_id, job.job_id, ProteinAnalysisSettings())
    pending = service.processor.compute(captured, ProteinAnalysisSettings(), CancellationToken())
    state = shape.load(image.image_id, job.job_id)
    site = state.definition.sites[0]
    revised = resize_site(state.definition, state.computation.raster, site.site_id, 9)
    shape.save(image.image_id, revised, expected_revision=state.definition.revision)
    assert not shape.load(image.image_id, job.job_id).outdated
    assert service.load(image.image_id, job.job_id).currentness == 'outdated'
    with pytest.raises(StaleProteinAnalysisError):
        service.store.publish(captured, pending, CancellationToken())
    restored = service.store.get(accepted.analysis_id)
    assert restored == accepted
    assert next(s for s in restored.manifest['sites'] if s['site_id'] == site.site_id)['radius'] == 5
    metadata = export_payloads(restored, 'outdated')[2]
    import json
    assert json.loads(metadata)['schema'] == 'dnao-protein-analysis-v3'
    fresh = run_project(protein_project)
    assert [c.diagnostics['threshold'] for c in accepted.candidates] == [c.diagnostics['threshold'] for c in fresh.candidates]
    assert next(s for s in fresh.manifest['sites'] if s['site_id'] == site.site_id)['radius'] == 9


def test_0006_upgrade_backfills_radii_and_preserves_geometry(shape_project):
    from alembic import command
    from orba.infrastructure.database import create_sqlite_engine
    from orba.infrastructure.project_initialization import migration_config
    from orba.application.manage_binding_sites import position_site
    from orba.domain.binding_sites import PointPosition
    shape, image, job, _ = shape_project
    definition = shape.load(image.image_id, job.job_id).definition
    comp = shape.generate(image.image_id, definition, CancellationToken(), lambda *_: None)
    definition = replace(definition, shape_id=comp.shape.shape_id)
    definition = position_site(definition, comp.raster, PointPosition(1, 1), 'free')
    saved = shape.save(image.image_id, definition, expected_revision=0, computation=comp)
    engine = create_sqlite_engine(shape.store.path)
    config = migration_config()
    with engine.begin() as connection:
        config.attributes['connection'] = connection
        command.downgrade(config, '0006_alignment_reflection')
    engine.dispose()
    with pytest.raises(OutdatedProjectDatabaseError):
        open_existing_project_database(shape.store.path)
    upgrade_project_database(shape.store.path)
    restored = shape.load(image.image_id, job.job_id)
    assert restored.definition == saved.definition
    assert restored.computation == comp
    with sqlite3.connect(shape.store.path) as raw:
        assert raw.execute('pragma foreign_key_check').fetchall() == []
        with pytest.raises(sqlite3.IntegrityError):
            raw.execute('update binding_sites set radius=0')


def test_manual_correction_without_generation_change_invalidates_and_blocks_stale_publish(protein_project):
    service, shape, image, job, candidates = protein_project
    settings = ProteinAnalysisSettings()
    captured = service.store.capture(image.image_id, job.job_id, settings)
    result = service.processor.compute(captured, settings, CancellationToken())
    row = captured.alignment.collection.alignments[0]
    shape.store.set_correction(image.image_id, job.job_id, row.candidate_id, 90,
        revision=row.revision, generation=captured.alignment.collection.generation)
    with pytest.raises(StaleProteinAnalysisError):
        service.store.publish(captured, result, CancellationToken())
    assert not artifact_path(service.store.artifact_root, job.job_id, result.analysis_id).exists()
    assert service.load(image.image_id, job.job_id).run is None


def test_completed_runs_are_append_only_and_concurrent_latest_is_checked(protein_project):
    service, _, image, job, _ = protein_project
    snapshot = service.store.capture(image.image_id, job.job_id, ProteinAnalysisSettings())
    stale = service.processor.compute(snapshot, ProteinAnalysisSettings(), CancellationToken())
    first = run_project(protein_project)
    with pytest.raises(StaleProteinAnalysisError):
        service.store.publish(snapshot, stale, CancellationToken())
    second = run_project(protein_project)
    assert first.analysis_id != second.analysis_id
    assert service.store.get(first.analysis_id).input_fingerprint == first.input_fingerprint
    assert len(service.load(image.image_id, job.job_id).runs) == 2


def test_cancel_during_publication_rolls_back_without_erasing_accepted_run(protein_project, monkeypatch):
    service, _, image, job, _ = protein_project
    accepted = run_project(protein_project)
    snapshot = service.store.capture(image.image_id, job.job_id, ProteinAnalysisSettings())
    cancel = CancellationToken()
    result = service.processor.compute(snapshot, ProteinAnalysisSettings(), cancel)
    original = SqlAlchemyProteinAnalysisRepository.add
    def cancelled(repo, *args):
        original(repo, *args); cancel.cancel()
    monkeypatch.setattr(SqlAlchemyProteinAnalysisRepository, 'add', cancelled)
    with pytest.raises(AlignmentCancelled):
        service.store.publish(snapshot, result, cancel)
    assert not artifact_path(service.store.artifact_root, job.job_id, result.analysis_id).exists()
    assert service.load(image.image_id, job.job_id).run.analysis_id == accepted.analysis_id


def test_average_exclusions_do_not_remove_protein_candidates(protein_project):
    service, shape, image, job, candidates = protein_project
    state = shape.load(image.image_id, job.job_id)
    definition = replace(state.definition, excluded_ids=(candidates[0].candidate_id,))
    shape.save(image.image_id, definition, expected_revision=definition.revision)
    with pytest.raises(ValueError, match='acknowledgement'):
        run_project(protein_project)
    run = service.run(image.image_id, job.job_id, ProteinAnalysisSettings(), acknowledge_outdated=True)
    assert len(run.candidates) == 2
    assert run.manifest['outdated_reference_acknowledged']


def test_reference_snapshot_survives_shape_replacement_and_candidate_removal(protein_project):
    service, shape, image, job, candidates = protein_project
    run = run_project(protein_project)
    state = shape.load(image.image_id, job.job_id)
    computation = shape.generate(image.image_id, state.definition, CancellationToken(), lambda *_: None)
    definition = replace(state.definition, shape_id=computation.shape.shape_id, review={'reviewed': True})
    shape.save(image.image_id, definition, expected_revision=definition.revision, computation=computation)
    with service.store._session(write=True) as session:
        session.execute(text('DELETE FROM segmentation_candidates WHERE candidate_id=:id'), {'id': candidates[0].candidate_id})
    stored = service.store.get(run.analysis_id)
    assert len(stored.candidates) == 2
    with service.store._session() as session:
        from orba.infrastructure.orm_models import ProteinAnalysisRunRecord
        digest = session.get(ProteinAnalysisRunRecord, run.analysis_id).artifact_sha256
    assert read_reference(service.store.artifact_root, stored, digest).any()
    assert service.load(image.image_id, job.job_id).currentness == 'outdated'


def test_changed_source_retains_results_but_disallows_new_runs_and_orientation_ack(protein_project):
    service, _, image, job, candidates = protein_project
    run = run_project(protein_project)
    from pathlib import Path
    Path(image.original_path).write_bytes(b'changed')
    state = service.load(image.image_id, job.job_id)
    assert state.run.analysis_id == run.analysis_id
    assert state.currentness == 'source_unverifiable'
    with pytest.raises(ValueError):
        run_project(protein_project)
    with pytest.raises(ValueError):
        service.save_reviews(run.analysis_id, expected_revision=0,
            orientations=[dict(candidate_id=candidates[0].candidate_id, acknowledged=True)])


def test_frame_change_requires_reference_reconciliation(protein_project):
    service, shape, image, job, _ = protein_project
    shape.store.rotate_frame(image.image_id, job.job_id, 90, generation=1)
    with pytest.raises(ValueError, match='frame changed'):
        service.run(image.image_id, job.job_id, ProteinAnalysisSettings(), acknowledge_outdated=True)


def test_explicit_upgrade_from_0004_preserves_existing_data(protein_project):
    service, shape, image, job, candidates = protein_project
    path = service.store.path
    before = shape.load(image.image_id, job.job_id)
    from alembic import command
    from orba.infrastructure.database import create_sqlite_engine
    from orba.infrastructure.project_initialization import migration_config
    engine = create_sqlite_engine(path)
    config = migration_config()
    with engine.begin() as connection:
        config.attributes['connection'] = connection
        command.downgrade(config, '0004_shape_binding_reference')
    engine.dispose()
    with pytest.raises(OutdatedProjectDatabaseError):
        open_existing_project_database(path)
    upgrade_project_database(path)
    connection = open_existing_project_database(path); connection.close()
    with sqlite3.connect(path) as raw:
        assert raw.execute('select version_num from alembic_version').fetchone()[0] == '0009_automatic_occupancy'
        assert raw.execute('pragma foreign_key_check').fetchall() == []
    after = shape.load(image.image_id, job.job_id)
    assert before.definition == after.definition
    assert before.snapshot == after.snapshot
    assert before.computation == after.computation
    assert len(run_project(protein_project).candidates) == 2


def test_image_removal_cleans_owned_artifacts_and_preserves_original(protein_project):
    service, _, image, job, _ = protein_project
    run = run_project(protein_project)
    path = artifact_path(service.store.artifact_root, job.job_id, run.analysis_id)
    remove_registered_image_from_existing_project(service.store.path, image.image_id, service.store.artifact_root)
    assert not path.exists()
    from pathlib import Path
    assert Path(image.original_path).exists()


def test_corrupt_run_reference_is_reported_without_losing_saved_scores(protein_project):
    service, _, image, job, _ = protein_project
    run = run_project(protein_project)
    artifact_path(service.store.artifact_root, job.job_id, run.analysis_id).write_bytes(b'corrupt')
    state = service.load(image.image_id, job.job_id)
    assert state.reference_error
    assert state.run.candidates == run.candidates


def test_site_renumbering_invalidates_old_run_without_reassigning_old_columns(protein_project):
    service, shape, image, job, _ = protein_project
    run = run_project(protein_project)
    state = shape.load(image.image_id, job.job_id)
    definition = state.definition.renumber(state.definition.sites[0].site_id, 7, swap=True)
    shape.save(image.image_id, definition, expected_revision=definition.revision)
    loaded = service.load(image.image_id, job.job_id)
    assert loaded.currentness == 'outdated'
    assert loaded.run.manifest['sites'] == run.manifest['sites']
    new = run_project(protein_project)
    assert new.manifest['sites'][0]['site_id'] == definition.sites[1].site_id


def test_quality_change_requires_new_orientation_review_without_changing_pixels(protein_project):
    service, _, image, job, candidates = protein_project
    run = run_project(protein_project)
    with service.store._session(write=True) as session:
        session.execute(text("UPDATE candidate_alignments SET quality='needs_review' WHERE candidate_id=:id"),
                        {'id': candidates[0].candidate_id})
    assert service.load(image.image_id, job.job_id).currentness == 'outdated'
    new = run_project(protein_project)
    assert new.candidates[0].orientation_required
    assert [m.score for m in new.candidates[0].measurements] == [m.score for m in run.candidates[0].measurements]
    assert not new.orientation_reviews


def test_mirror_invalidates_shape_and_analysis_but_preserves_historical_run_and_export(protein_project):
    from orba.infrastructure.protein_analysis_export import export_payloads
    service, shape, image, job, _ = protein_project
    run = run_project(protein_project)
    matrix_before = export_payloads(run, 'current')[0]
    captured = service.store.capture(image.image_id, job.job_id, ProteinAnalysisSettings())
    pending = service.processor.compute(captured, ProteinAnalysisSettings(), CancellationToken())
    row = captured.alignment.collection.alignments[0]
    shape.store.set_correction(image.image_id, job.job_id, row.candidate_id, row.manual_correction,
        reflected=True, revision=row.revision, generation=captured.alignment.collection.generation)
    assert shape.load(image.image_id, job.job_id).outdated
    assert service.load(image.image_id, job.job_id).currentness == 'outdated'
    with pytest.raises(StaleProteinAnalysisError):
        service.store.publish(captured, pending, CancellationToken())
    historical = service.store.get(run.analysis_id)
    assert historical == run
    assert export_payloads(historical, 'outdated')[0] == matrix_before


def test_reflected_frozen_reference_blocks_new_particle_run_until_sites_reconciled(protein_project):
    service, shape, image, job, _ = protein_project
    state = shape.load(image.image_id, job.job_id)
    with shape.store._session(write=True) as session:
        from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
        repo = SqlAlchemyAlignmentRepository(session)
        repo.save_collection(replace(state.snapshot.collection,
                                     reference=replace(state.snapshot.collection.reference, reflected=True)))
    with pytest.raises(ValueError, match='frame changed'):
        run_project(protein_project)


@pytest.mark.parametrize('migrate', [False, True])
def test_legacy_snapshots_keep_currentness_reviews_and_fingerprints(protein_project, tmp_path, migrate):
    import json
    service, shape, image, job, _ = protein_project
    run = run_project(protein_project)
    run = service.save_reviews(run.analysis_id, expected_revision=0,
        orientations=[dict(candidate_id=run.candidates[1].candidate_id, acknowledged=True)])
    # Model actual old JSON: absent reflection fields, with original dependency hashes.
    added = {'automatic_reflected', 'manual_reflection_override', 'alternative_reflected', 'reflection_margin', 'reflected'}
    def legacy(value):
        if isinstance(value, dict):
            return {key: legacy(item) for key, item in value.items() if key not in added}
        if isinstance(value, list):
            return [legacy(item) for item in value]
        return value
    with sqlite3.connect(service.store.path) as db:
        for table, key, column in [('protein_analysis_runs', 'analysis_id', 'manifest_json'),
                                    ('average_shapes', 'shape_id', 'metadata_json')]:
            # The shape's complete domain metadata contains its source manifest.
            columns = {row[1] for row in db.execute(f'pragma table_info({table})')}
            assert column in columns
            for identity, payload in db.execute(f'select {key}, {column} from {table}').fetchall():
                db.execute(f'update {table} set {column}=? where {key}=?', (json.dumps(legacy(json.loads(payload))), identity))
    if migrate:
        from orba.infrastructure.project_initialization import upgrade_project_database
        from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisService
        from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
        legacy_path = tmp_path / 'complete-0005.sqlite3'
        upgrade_project_database(legacy_path, revision='0005_protein_analysis')
        with sqlite3.connect(legacy_path) as db:
            db.execute('attach database ? as populated', (str(service.store.path),))
            tables = [r[0] for r in db.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%' and name != 'alembic_version'")]
            for table in tables:
                columns = ','.join(row[1] for row in db.execute(f'pragma table_info({table})'))
                db.execute(f'insert into {table} ({columns}) select {columns} from populated.{table}')
            before = db.execute('select manifest_json, input_fingerprint from protein_analysis_runs').fetchall()
        upgrade_project_database(legacy_path)
        with sqlite3.connect(legacy_path) as db:
            assert db.execute('select manifest_json, input_fingerprint from protein_analysis_runs').fetchall() == before
            assert db.execute('pragma foreign_key_check').fetchall() == []
        service = ProjectProteinAnalysisService(legacy_path, service.store.artifact_root)
        shape = ProjectShapeReferenceService(legacy_path, shape.store.artifact_root)
    loaded = service.load(image.image_id, job.job_id)
    assert loaded.currentness == 'current'
    assert loaded.run.input_fingerprint == run.input_fingerprint
    assert loaded.run.orientation_reviews == run.orientation_reviews
    assert loaded.run.candidates == run.candidates
    assert not shape.load(image.image_id, job.job_id).outdated


def test_mirroring_excluded_shape_contributor_still_invalidates_particle_analysis(protein_project):
    from orba.application.alignment_ports import CancellationToken
    service, shape, image, job, candidates = protein_project
    state = shape.load(image.image_id, job.job_id)
    definition = replace(state.definition, excluded_ids=(candidates[1].candidate_id,))
    computation = shape.generate(image.image_id, definition, CancellationToken(), lambda *_: None)
    shape.save(image.image_id, replace(definition, shape_id=computation.shape.shape_id, review={'reviewed': True}),
               expected_revision=state.definition.revision, computation=computation)
    run = run_project(protein_project)
    assert not shape.load(image.image_id, job.job_id).outdated
    snapshot = shape.store.snapshot(image.image_id, job.job_id)
    row = next(a for a in snapshot.collection.alignments if a.candidate_id == candidates[1].candidate_id)
    shape.store.set_correction(image.image_id, job.job_id, row.candidate_id, row.manual_correction,
        reflected=True, revision=row.revision, generation=snapshot.collection.generation)
    assert not shape.load(image.image_id, job.job_id).outdated
    assert service.load(image.image_id, job.job_id).currentness == 'outdated'
    assert service.store.get(run.analysis_id) == run

@pytest.mark.parametrize("field", ["algorithm", "score_version"])
def test_old_recipes_are_retained_and_never_loaded_as_otsu(protein_project, field):
    import json
    service, _, image, job, _ = protein_project
    old = run_project(protein_project)
    with sqlite3.connect(service.store.path) as db:
        manifest = json.loads(db.execute("select manifest_json from protein_analysis_runs").fetchone()[0])
        manifest["dependencies"][field] = "obsolete"
        payload = json.dumps(manifest)
        db.execute("update protein_analysis_runs set manifest_json=?", (payload,))
    assert service.load(image.image_id, job.job_id).run is None
    with pytest.raises(ValueError, match="new Otsu analysis"):
        service.store.get(old.analysis_id)
    current = run_project(protein_project)
    state = service.load(image.image_id, job.job_id)
    assert state.run == current and len(state.runs) == 1
    with sqlite3.connect(service.store.path) as db:
        assert db.execute("select manifest_json from protein_analysis_runs where analysis_id=?",
                          (old.analysis_id,)).fetchone()[0] == payload


def test_one_threshold_per_candidate_and_single_decode(protein_project, monkeypatch):
    from orba.infrastructure import protein_detection
    service, _, _, _, _ = protein_project
    sizes = []
    original = protein_detection.otsu_threshold

    def count(samples, tolerance):
        sizes.append(samples.size)
        return original(samples, tolerance)

    monkeypatch.setattr(protein_detection, "otsu_threshold", count)
    run = run_project(protein_project)
    assert sizes == [c.diagnostics["valid_body_pixels"] for c in run.candidates]
    assert len(sizes) == 2 and service.processor.decode_count == 1


def test_sparse_manual_presence_migration_reopen_and_run_isolation(protein_project):
    from alembic import command
    from orba.infrastructure.database import create_sqlite_engine
    from orba.infrastructure.project_initialization import migration_config
    from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisService
    from orba.infrastructure.protein_analysis_export import manual_csv

    service, _, image, job, _ = protein_project
    run = run_project(protein_project)
    first, second = (c.candidate_id for c in run.candidates)
    site, other = (s["site_id"] for s in run.manifest["sites"])
    reviewed = service.save_reviews(run.analysis_id, expected_revision=0, assessments=[
        dict(candidate_id=first, site_id=site, assessment="present", note="historical")])
    path = service.store.path
    engine = create_sqlite_engine(path)
    with engine.begin() as connection:
        config = migration_config()
        config.attributes["connection"] = connection
        command.downgrade(config, "0007_binding_site_regions")
    engine.dispose()
    with pytest.raises(OutdatedProjectDatabaseError):
        open_existing_project_database(path)
    upgrade_project_database(path)
    matrix = service.store.read_manual_matrix(image.image_id, run.analysis_id)
    assert manual_csv(matrix).decode().splitlines() == [
        "candidate_id,candidate_number,site_1,site_7", f"{first},1,0,0", f"{second},2,0,0"]

    for value in (True, True, False, False, True):
        service.set_manual_presence(run, first, site, value)
        assert service.store.read_manual_matrix(image.image_id, run.analysis_id).value(first, site) == int(value)
    service.set_manual_presence(run, second, other, True)
    service = ProjectProteinAnalysisService(path, service.store.artifact_root)
    state = service.load(image.image_id, job.job_id, run.analysis_id)
    assert state.manual_matrix.present == {(first, site), (second, other)}
    assert state.run == reviewed
    assert service.store.read_manual_matrix(image.image_id, run_project(protein_project).analysis_id).present == set()
    with pytest.raises(ValueError):
        service.set_manual_presence(run, first, "unknown", False)
    with pytest.raises(ValueError):
        service.set_manual_presence(run, first, site, "absent")
    with pytest.raises(ValueError):
        service.store.read_manual_matrix("other-image", run.analysis_id)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("insert into protein_manual_particle_presence values(?,?,?)", (run.analysis_id, first, "unknown"))
        db.execute("delete from protein_analysis_runs where analysis_id=?", (run.analysis_id,))
        assert db.execute("select count(*) from protein_manual_particle_presence").fetchone() == (0,)
        assert db.execute("pragma foreign_key_check").fetchall() == []


def test_manual_write_rolls_back_if_source_changes_before_commit(protein_project, monkeypatch):
    from orba.infrastructure import project_protein_analysis
    service, _, image, _, _ = protein_project
    saved = run_project(protein_project)
    cid, sid = saved.candidates[0].candidate_id, saved.manifest["sites"][0]["site_id"]
    original = project_protein_analysis.verify_source
    checks = []
    def changed_after_flush(*args, **kwargs):
        if checks:
            raise ValueError("Source changed during verification")
        checks.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(project_protein_analysis, "verify_source", changed_after_flush)
    with pytest.raises(ValueError, match="Source changed"):
        service.set_manual_presence(saved, cid, sid, True)
    assert not service.store.read_manual_matrix(image.image_id, saved.analysis_id).present
    assert service.store.get(saved.analysis_id) == saved
