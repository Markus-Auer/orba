from dataclasses import asdict, replace
from hashlib import sha256
import sqlite3

import cv2
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import text

from orba.application.alignment_ports import AlignmentCancelled, CancellationToken
from orba.application.average_shape_ports import StaleShapeReferenceError
from orba.application.manage_average_shape import exact_quarter_turn, reference_suggestion, transform_sites
from orba.application.manage_binding_sites import position_site
from orba.application.shape_reference_queries import fingerprint, source_manifest
from orba.domain.alignment import RigidTransform
from orba.domain.binding_sites import GridSettings, PointPosition
from orba.infrastructure.mask_shape_averaging import MaskOccupancyShapeProcessor, raster_arrays, rotate_computation
from orba.infrastructure.project_alignment import ProjectAlignmentStore
from orba.infrastructure.project_database import open_existing_project_database, OutdatedProjectDatabaseError, remove_registered_image_from_existing_project
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.shape_reference_artifacts import artifact_path, read_artifact
from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository


def generate(service, image, job, definition=None):
    definition = definition or service.load(image.image_id, job.job_id).definition
    return definition, service.generate(image.image_id, definition, CancellationToken(), lambda *_: None)


def accept(service, image, definition, computation):
    definition = replace(definition, shape_id=computation.shape.shape_id, grid=GridSettings(2), review={'reviewed': True})
    return service.save(image.image_id, definition, expected_revision=definition.revision, computation=computation)


def test_identical_masks_exact_geometry_and_originals_unchanged(shape_project):
    service, image, job, candidates = shape_project
    original = open(image.original_path, 'rb').read()
    snapshot = service.store.snapshot(image.image_id, job.job_id)
    definition, result = generate(service, image, job)
    mask, fg, support = raster_arrays(result.raster)
    assert mask.sum() == 21*11
    x0, y0 = result.raster.origin
    expected = np.zeros_like(mask)
    expected[-5-y0:6-y0, -10-x0:11-x0] = 1
    assert np.array_equal(mask, expected)
    assert np.array_equal(fg, expected*3)
    assert support.min() == 3
    assert result.shape.diagnostics['contributing_count'] == 3
    assert result.shape.diagnostics['candidate_iou'] == {c.candidate_id: 1. for c in candidates}
    assert open(image.original_path, 'rb').read() == original
    assert service.store.snapshot(image.image_id, job.job_id) == snapshot


@pytest.mark.parametrize('angle,translation', [(90, (0, 0)), (-90, (2, -3)), (180, (-4, 7))])
def test_manual_rotations_and_translations_use_saved_effective_transform(shape_project, angle, translation):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    old = state.snapshot.collection
    rows = tuple(replace(a, manual_correction=angle, translation=translation) for a in old.alignments)
    snapshot = replace(state.snapshot, collection=replace(old, alignments=rows))
    result = service.processor.compute(snapshot, state.definition, CancellationToken())
    mask, _, _ = raster_arrays(result.raster)
    ys, xs = np.nonzero(mask)
    assert mask.sum() == 231
    assert (xs.max()-xs.min()+1, ys.max()-ys.min()+1) == ((11, 21) if abs(angle) == 90 else (21, 11))
    assert (int(xs.min())+result.raster.origin[0]+int(xs.max())+result.raster.origin[0])/2 == translation[0]
    assert (int(ys.min())+result.raster.origin[1]+int(ys.max())+result.raster.origin[1])/2 == translation[1]


def test_outlier_threshold_ties_and_mean_sdf_comparison(shape_project):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    candidates = list(state.snapshot.candidates)
    c = candidates[-1]
    candidates[-1] = replace(c, contour_points=((85, 20), (125, 20), (125, 30), (85, 30)))
    snapshot = replace(state.snapshot, candidates=tuple(candidates))
    result = service.processor.compute(snapshot, state.definition, CancellationToken())
    assert raster_arrays(result.raster)[0].sum() == 231
    two = replace(state.definition, excluded_ids=(candidates[0].candidate_id,))
    tied = service.processor.compute(snapshot, two, CancellationToken())
    assert raster_arrays(tied.raster)[0].sum() == 41*11
    # Independent simple masks illustrate the SDF alternative's different outlier response.
    masks = []
    for halfwidth in (10, 10, 30):
        m = np.zeros((101, 101), np.uint8)
        m[30:71, 50-halfwidth:51+halfwidth] = 1
        masks.append(m)
    fields = [cv2.distanceTransform(1-m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
              - cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for m in masks]
    majority = np.mean(masks, axis=0) >= .5
    sdf = np.mean(fields, axis=0) <= 0
    assert majority.sum() == 21*41
    assert sdf.sum() > majority.sum()
    assert 0 < (majority & sdf).sum() / (majority | sdf).sum() < 1


def test_source_support_is_unknown_not_background_and_intensity_independent(shape_project):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    first = state.snapshot.collection.alignments[0]
    # ROI clips the first particle's left side, but the other two observe the full object.
    snapshot = replace(state.snapshot, roi=(20, 0, 120, 80))
    result = service.processor.compute(snapshot, state.definition, CancellationToken())
    mask, foreground, support = raster_arrays(result.raster)
    assert mask.sum() == 231
    assert np.any((support == 2) & (foreground == 2))
    values = np.full((80, 140), 10000., np.float32)
    Image.fromarray(values).save(image.original_path)
    changed_image = replace(image, content_sha256=sha256(open(image.original_path, 'rb').read()).hexdigest())
    changed = service.processor.compute(replace(snapshot, image=changed_image), state.definition, CancellationToken())
    assert changed.raster == result.raster


@pytest.mark.parametrize('kind', ['invalid', 'missing', 'unalignable', 'excluded'])
def test_unusable_and_excluded_candidates_are_counted(shape_project, kind):
    service, image, job, candidates = shape_project
    state = service.load(image.image_id, job.job_id)
    snapshot, definition = state.snapshot, state.definition
    identity = candidates[0].candidate_id
    if kind == 'invalid':
        snapshot = replace(snapshot, candidates=(replace(candidates[0], contour_points=((1, 1), (2, 2), (3, 3))), *candidates[1:]))
    elif kind == 'missing':
        snapshot = replace(snapshot, collection=replace(snapshot.collection, alignments=tuple(
            row for row in snapshot.collection.alignments if row.candidate_id != identity)))
    elif kind == 'unalignable':
        snapshot = replace(snapshot, collection=replace(snapshot.collection, alignments=tuple(
            replace(row, quality='unalignable') if row.candidate_id == identity else row for row in snapshot.collection.alignments)))
    else:
        definition = replace(definition, excluded_ids=(identity,))
    result = service.processor.compute(snapshot, definition, CancellationToken())
    assert result.shape.diagnostics['contributing_count'] == 2
    assert identity not in result.shape.diagnostics['contributing_ids']


def test_single_none_and_cancelled_generation(shape_project):
    service, image, job, candidates = shape_project
    definition = service.load(image.image_id, job.job_id).definition
    one = replace(definition, excluded_ids=tuple(c.candidate_id for c in candidates[1:]))
    result = generate(service, image, job, one)[1]
    assert result.shape.diagnostics['warnings'][0].startswith('Single-candidate')
    with pytest.raises(ValueError, match='No usable'):
        generate(service, image, job, replace(definition, excluded_ids=tuple(c.candidate_id for c in candidates)))
    token = CancellationToken()
    token.cancel()
    with pytest.raises(AlignmentCancelled):
        service.generate(image.image_id, definition, token, lambda *_: None)


def test_geometry_and_provenance_classification(shape_project):
    service, image, job, candidates = shape_project
    state = service.load(image.image_id, job.job_id)
    old = source_manifest(state.snapshot, state.definition)
    rows = state.snapshot.collection.alignments
    diagnostics = replace(rows[0], quality='needs_review', score=.1, reasons=('changed diagnostics',), revision=99)
    newer = replace(state.snapshot, collection=replace(state.snapshot.collection, alignments=(diagnostics, *rows[1:]), generation=99))
    updated = source_manifest(newer, state.definition)
    assert old['geometry'] == updated['geometry']
    assert fingerprint(old['provenance']) != fingerprint(updated['provenance'])
    compensated = replace(rows[0], automatic_angle=10, manual_correction=-10)
    assert source_manifest(replace(state.snapshot, collection=replace(state.snapshot.collection,
        alignments=(compensated, *rows[1:]))), state.definition)['geometry'] == old['geometry']
    for row in (replace(rows[0], manual_correction=5), replace(rows[0], quality='unalignable')):
        changed = replace(state.snapshot, collection=replace(state.snapshot.collection, alignments=(row, *rows[1:])))
        assert source_manifest(changed, state.definition)['geometry'] != old['geometry']
    excluded = replace(state.definition, excluded_ids=(candidates[0].candidate_id,))
    before = source_manifest(state.snapshot, excluded)
    shifted = replace(state.snapshot, collection=replace(state.snapshot.collection, alignments=tuple(
        replace(row, manual_correction=42) if row.candidate_id == candidates[0].candidate_id else row for row in rows)))
    assert source_manifest(shifted, excluded)['geometry'] == before['geometry']


def test_asymmetric_reflected_masks_share_the_same_native_shape_and_support(shape_project):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    # Three copies of an asymmetric L: the middle source polygon is mirrored.
    local = ((-9, -5), (9, -5), (9, -1), (-2, -1), (-2, 5), (-9, 5))
    candidates, rows = [], []
    by_id = {a.candidate_id: a for a in state.snapshot.collection.alignments}
    for index, candidate in enumerate(state.snapshot.candidates):
        row = by_id[candidate.candidate_id]
        sign = -1 if index == 1 else 1
        contour = tuple((int(row.center[0] + sign*x), int(row.center[1] + y)) for x, y in local)
        candidates.append(replace(candidate, contour_points=contour))
        rows.append(replace(row, automatic_reflected=index == 1))
    snapshot = replace(state.snapshot, candidates=tuple(candidates),
                       collection=replace(state.snapshot.collection, alignments=tuple(rows)))
    result = service.processor.compute(snapshot, state.definition, CancellationToken())
    mask, foreground, support = raster_arrays(result.raster)
    expected = np.zeros_like(mask)
    origin = np.array(result.raster.origin)
    cv2.fillPoly(expected, [np.array(local, np.int32)-origin.astype(np.int32)], 1)
    assert np.array_equal(mask, expected)
    assert np.array_equal(foreground, expected*3)
    assert support.min() == 3
    assert set(result.shape.diagnostics['candidate_iou'].values()) == {1.}


def test_reflection_changes_geometry_only_for_included_candidates(shape_project):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    row, *others = state.snapshot.collection.alignments
    changed = replace(state.snapshot, collection=replace(state.snapshot.collection,
        alignments=(row.corrected(0, reflected=True), *others)))
    assert source_manifest(state.snapshot, state.definition)['geometry'] != source_manifest(changed, state.definition)['geometry']
    excluded = replace(state.definition, excluded_ids=(row.candidate_id,))
    assert source_manifest(state.snapshot, excluded)['geometry'] == source_manifest(changed, excluded)['geometry']


def test_reflection_only_frame_suggestion_preserves_site_identity_and_blocks_quarter_turn(shape_project):
    from orba.domain.binding_sites import BindingSite
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    old = source_manifest(state.snapshot, state.definition)
    reference = replace(state.snapshot.collection.reference, reflected=True)
    newer = replace(state.snapshot, collection=replace(state.snapshot.collection, reference=reference,
        alignments=tuple(replace(a, automatic_reflected=True) for a in state.snapshot.collection.alignments)))
    current = source_manifest(newer, state.definition)
    frame, identity = reference_suggestion(old, current)
    assert frame.reflected and frame.angle == 0
    assert frame.apply((4, 3)) == pytest.approx((-4, 3))
    assert exact_quarter_turn(old, current) is None
    site = BindingSite('stable-site', 7, PointPosition(4, 3), 'free', {}, '', '', radius=5.0)
    definition = replace(state.definition, shape_id='test-shape', sites=(site,))
    transferred = transform_sites(definition, frame, kind='reference-transform', bridge_id=identity)
    assert transferred.sites[0].site_id == site.site_id and transferred.sites[0].number == 7
    assert transferred.sites[0].position == PointPosition(-4, 3)


def test_save_reopen_sites_swaps_and_stale_map_revision(shape_project):
    service, image, job, _ = shape_project
    definition, result = generate(service, image, job)
    state = accept(service, image, definition, result)
    draft = position_site(state.definition, result.raster, PointPosition(1, 1), 'grid')
    draft = position_site(draft, result.raster, PointPosition(-2.125, 1.75), 'free')
    ids = tuple(s.site_id for s in draft.sites)
    saved = service.save(image.image_id, draft, expected_revision=draft.revision)
    swapped = saved.definition.renumber(ids[0], 2, swap=True)
    saved = service.save(image.image_id, swapped, expected_revision=swapped.revision)
    loaded = service.load(image.image_id, job.job_id)
    assert {s.site_id for s in loaded.definition.sites} == set(ids)
    assert loaded.computation.raster == result.raster
    assert loaded.definition == saved.definition
    with pytest.raises(StaleShapeReferenceError):
        service.save(image.image_id, draft, expected_revision=draft.revision)


def test_recalculation_preserves_saved_reference_and_rejects_changed_inputs(shape_project):
    service, image, job, _ = shape_project
    definition, first = generate(service, image, job)
    state = accept(service, image, definition, first)
    _, second = generate(service, image, job, state.definition)
    assert service.load(image.image_id, job.job_id).computation.shape.shape_id == first.shape.shape_id
    row = state.snapshot.collection.alignments[0]
    service.store.set_correction(image.image_id, job.job_id, row.candidate_id, 20,
        revision=row.revision, generation=state.snapshot.collection.generation)
    assert service.load(image.image_id, job.job_id).outdated
    with pytest.raises(StaleShapeReferenceError):
        accept(service, image, state.definition, second)
    assert service.load(image.image_id, job.job_id).definition.shape_id == first.shape.shape_id
    assert not artifact_path(service.store.artifact_root, job.job_id, second.shape.shape_id).exists()


def test_diagnostic_only_update_does_not_reject_generation_or_invalidate(shape_project):
    service, image, job, _ = shape_project
    definition, result = generate(service, image, job)
    with service.store._session(write=True) as session:
        repository = SqlAlchemyAlignmentRepository(session)
        row = repository.get(job.job_id).alignments[0]
        repository.save_alignment(replace(row, score=.123, quality='needs_review', revision=row.revision+1))
    state = accept(service, image, definition, result)
    assert not state.outdated
    assert state.manifest['provenance'] != result.shape.manifest['provenance']


def test_exact_collection_rotation_and_four_turn_recovery(shape_project):
    service, image, job, _ = shape_project
    definition, result = generate(service, image, job)
    state = accept(service, image, definition, result)
    draft = position_site(state.definition, result.raster, PointPosition(1, 1), 'grid')
    state = service.save(image.image_id, draft, expected_revision=draft.revision)
    original_site = state.definition.sites[0]
    for _ in range(4):
        collection = state.snapshot.collection
        service.store.rotate_frame(image.image_id, job.job_id, 90, generation=collection.generation)
        current = service.load(image.image_id, job.job_id)
        assert exact_quarter_turn(current.computation.shape.manifest, current.manifest) == 1
        rotated = rotate_computation(current.computation, 1, current.manifest)
        transformed = transform_sites(current.definition, RigidTransform(90), kind='exact-collection-rotation', quarter_turns=1)
        state = accept(service, image, replace(transformed, review={'reviewed': True}), rotated)
    assert state.computation.raster == result.raster
    site = state.definition.sites[0]
    assert site.site_id == original_site.site_id and site.number == original_site.number
    assert site.position.x == pytest.approx(original_site.position.x)
    assert site.position.y == pytest.approx(original_site.position.y)
    assert site.positioning == original_site.positioning


def test_reference_suggestion_is_explicit_and_bridge_based(shape_project):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    old = source_manifest(state.snapshot, state.definition)
    bridge = state.snapshot.collection.alignments[1]
    candidate = next(c for c in state.snapshot.candidates if c.candidate_id == bridge.candidate_id)
    ref = replace(state.snapshot.collection.reference, candidate_id=bridge.candidate_id,
                  contour=candidate.contour_points, center=bridge.center, angle=90)
    current = source_manifest(replace(state.snapshot, collection=replace(state.snapshot.collection, reference=ref)), state.definition)
    frame, identity = reference_suggestion(old, current)
    assert identity == bridge.candidate_id
    assert frame.apply((2, 3)) == pytest.approx((-3, 2))
    assert exact_quarter_turn(old, current) is None
    modified = dict(current['provenance']['collection']['reference'])
    modified['contour'] = [[0, 0], [1, 0], [1, 1]]
    current['provenance']['collection']['reference'] = modified
    assert reference_suggestion(old, current) is None


def test_corrupt_artifact_source_missing_and_scoped_removal(shape_project, tmp_path):
    service, image, job, _ = shape_project
    definition, result = generate(service, image, job)
    state = accept(service, image, definition, result)
    path = artifact_path(service.store.artifact_root, job.job_id, result.shape.shape_id)
    path.write_bytes(b'corrupt')
    assert 'corrupt' in service.load(image.image_id, job.job_id).artifact_error
    unrelated = path.parent / 'researcher.txt'
    unrelated.write_text('keep')
    source = __import__('pathlib').Path(image.original_path)
    source.unlink()
    assert service.load(image.image_id, job.job_id).source_error
    removal = remove_registered_image_from_existing_project(service.store.path, image.image_id, service.store.artifact_root)
    assert not path.exists() and unrelated.read_text() == 'keep'
    with sqlite3.connect(service.store.path) as db:
        for table in ('average_shapes', 'binding_site_maps', 'binding_sites'):
            assert db.execute(f'select count(*) from {table}').fetchone()[0] == 0


def test_revision_0003_requires_explicit_upgrade_and_preserves_alignment_rows(shape_project, tmp_path):
    service, image, job, _ = shape_project
    path = tmp_path / 'legacy.sqlite3'
    upgrade_project_database(path, revision='0003_candidate_alignment')
    with sqlite3.connect(path) as db:
        db.execute('attach database ? as populated', (str(service.store.path),))
        for table in ('registered_images', 'segmentation_jobs', 'segmentation_candidates', 'alignment_collections', 'candidate_alignments'):
            columns = ','.join(row[1] for row in db.execute(f'pragma table_info({table})'))
            db.execute(f'insert into {table} ({columns}) select {columns} from populated.{table}')
    before = path.read_bytes()
    with pytest.raises(OutdatedProjectDatabaseError):
        open_existing_project_database(path)
    assert path.read_bytes() == before
    upgrade_project_database(path)
    connection = open_existing_project_database(path)
    connection.close()
    assert ProjectAlignmentStore(path).snapshot(image.image_id, job.job_id).collection == service.store.snapshot(image.image_id, job.job_id).collection


def test_settings_only_map_persists_exclusions_without_touching_sources(shape_project):
    service, image, job, candidates = shape_project
    state = service.load(image.image_id, job.job_id)
    original = state.snapshot
    definition = replace(state.definition, excluded_ids=tuple(c.candidate_id for c in candidates), threshold=.65)
    saved = service.save(image.image_id, definition, expected_revision=0)
    assert saved.definition.shape_id is None and saved.definition.excluded_ids == definition.excluded_ids
    assert saved.definition.threshold == .65
    with pytest.raises(ValueError, match='No usable'):
        generate(service, image, job, saved.definition)
    assert service.store.snapshot(image.image_id, job.job_id) == original


def test_replacement_requires_review_and_cleans_unpublished_artifact(shape_project):
    service, image, job, _ = shape_project
    definition, first = generate(service, image, job)
    state = accept(service, image, definition, first)
    _, second = generate(service, image, job, state.definition)
    draft = replace(state.definition, shape_id=second.shape.shape_id, review={})
    with pytest.raises(ValueError, match='review'):
        service.store.save(image.image_id, draft, expected_revision=draft.revision, computation=second)
    assert service.load(image.image_id, job.job_id).definition == state.definition
    assert not artifact_path(service.store.artifact_root, job.job_id, second.shape.shape_id).exists()


def test_cancellation_after_database_writes_rolls_back_and_cleans_artifact(shape_project, monkeypatch):
    service, image, job, _ = shape_project
    definition, result = generate(service, image, job)
    draft = replace(definition, shape_id=result.shape.shape_id)
    token = CancellationToken()
    original = token.check
    calls = [0]
    def check():
        calls[0] += 1
        if calls[0] >= 3:
            token.cancel()
        original()
    monkeypatch.setattr(token, 'check', check)
    with pytest.raises(AlignmentCancelled):
        service.store.save(image.image_id, draft, expected_revision=0, computation=result, cancel=token)
    assert calls[0] >= 3
    assert service.load(image.image_id, job.job_id).definition.shape_id is None
    assert not artifact_path(service.store.artifact_root, job.job_id, result.shape.shape_id).exists()


def test_failed_aggregate_write_preserves_previous_reference(shape_project, monkeypatch):
    from orba.infrastructure.sqlalchemy_shape_reference_repository import SqlAlchemyShapeReferenceRepository
    service, image, job, _ = shape_project
    definition, first = generate(service, image, job)
    state = accept(service, image, definition, first)
    _, second = generate(service, image, job, state.definition)
    original = SqlAlchemyShapeReferenceRepository.save_map
    def fail(repository, definition):
        original(repository, definition)
        raise OSError('simulated failure after child insertion')
    monkeypatch.setattr(SqlAlchemyShapeReferenceRepository, 'save_map', fail)
    with pytest.raises(OSError):
        accept(service, image, state.definition, second)
    assert service.load(image.image_id, job.job_id).definition == state.definition
    assert artifact_path(service.store.artifact_root, job.job_id, first.shape.shape_id).exists()
    assert not artifact_path(service.store.artifact_root, job.job_id, second.shape.shape_id).exists()


def test_canvas_limits_and_empty_consensus_fail_without_publication(shape_project):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    rows = state.snapshot.collection.alignments
    giant = replace(state.snapshot, collection=replace(state.snapshot.collection,
        alignments=(replace(rows[0], translation=(1_000_000, 0)), *rows[1:])))
    with pytest.raises(ValueError, match='canvas'):
        service.processor.compute(giant, state.definition, CancellationToken())
    # All three observations cover the disjoint objects: missing support must not
    # accidentally turn a single foreground vote into a 50% two-vote tie.
    Image.fromarray(np.ones((500, 500), np.float32)).save(image.original_path)
    expanded_image = replace(image, width_px=500, height_px=500,
        content_sha256=sha256(open(image.original_path, 'rb').read()).hexdigest())
    shifted_candidates = tuple(replace(c, contour_points=tuple((x+200, y+200) for x, y in c.contour_points))
                               for c in state.snapshot.candidates)
    disjoint = replace(state.snapshot, image=expanded_image, candidates=shifted_candidates,
        collection=replace(state.snapshot.collection,
        alignments=tuple(replace(row, center=(row.center[0]+200, row.center[1]+200), translation=(shift, 0))
                         for row, shift in zip(rows, (-25, 0, 25)))))
    with pytest.raises(ValueError, match='empty'):
        service.processor.compute(disjoint, state.definition, CancellationToken())
    assert service.load(image.image_id, job.job_id).definition.shape_id is None


def test_membership_contour_inclusion_and_parameter_changes_invalidate(shape_project):
    service, image, job, candidates = shape_project
    state = service.load(image.image_id, job.job_id)
    old = source_manifest(state.snapshot, state.definition)['geometry']
    assert source_manifest(replace(state.snapshot, candidates=candidates[:-1]), state.definition)['geometry'] != old
    modified = replace(candidates[0], contour_points=((15, 20), (34, 20), (34, 30), (15, 30)))
    assert source_manifest(replace(state.snapshot, candidates=(modified, *candidates[1:])), state.definition)['geometry'] != old
    assert source_manifest(state.snapshot, replace(state.definition, excluded_ids=(candidates[0].candidate_id,)))['geometry'] != old
    assert source_manifest(state.snapshot, replace(state.definition, threshold=.6))['geometry'] != old


def test_consensus_retains_components_and_holes_without_cleanup():
    from orba.infrastructure.mask_shape_averaging import consensus_mask
    support = np.full((20, 20), 3, np.uint32)
    foreground = np.zeros_like(support)
    foreground[2:12, 2:12] = 3
    foreground[5:9, 5:9] = 0
    foreground[15:17, 15:17] = 3
    consensus = consensus_mask(foreground, support, 3, .5)
    assert not consensus[6, 6]
    assert consensus[15, 15]
    assert cv2.connectedComponents(consensus.astype(np.uint8))[0] - 1 == 2


def test_packaged_migration_resource_matches_validated_head():
    from alembic.script import ScriptDirectory
    from orba.infrastructure.project_initialization import migration_config
    from orba.infrastructure.project_database import EXPECTED_PROJECT_DATABASE_REVISION
    from importlib.resources import files
    resource = files('orba.infrastructure.migrations').joinpath('versions/0004_shape_binding_reference.py')
    assert resource.is_file()
    assert ScriptDirectory.from_config(migration_config()).get_current_head() == EXPECTED_PROJECT_DATABASE_REVISION


@pytest.mark.parametrize('mode', ['transparent', 'nonfinite'])
def test_invalid_source_samples_are_excluded_from_occupancy_denominator(shape_project, tmp_path, mode):
    service, image, job, _ = shape_project
    state = service.load(image.image_id, job.job_id)
    if mode == 'transparent':
        path = tmp_path / 'alpha.png'
        pixels = np.full((80, 140, 4), 255, np.uint8)
        pixels[20:31, 15:20, 3] = 0
        Image.fromarray(pixels).save(path)
        image_format = 'png'
    else:
        path = tmp_path / 'nonfinite.tif'
        pixels = np.ones((80, 140), np.float32)
        pixels[20:31, 15:20] = np.nan
        Image.fromarray(pixels).save(path)
        image_format = 'tif'
    source = replace(image, original_path=str(path), image_format=image_format,
                     content_sha256=sha256(path.read_bytes()).hexdigest())
    result = service.processor.compute(replace(state.snapshot, image=source), state.definition, CancellationToken())
    mask, foreground, support = raster_arrays(result.raster)
    assert mask.sum() == 231
    assert np.any((support == 2) & (foreground == 2))
    assert not np.any((foreground < support) & mask.astype(bool))


def test_save_acknowledgement_rejects_a_later_external_map(shape_project, monkeypatch):
    service, image, job, _ = shape_project
    definition, result = generate(service, image, job)
    state = accept(service, image, definition, result)
    original_load = service.load
    def externally_changed(image_id, job_id):
        current = original_load(image_id, job_id)
        service.store.save(image_id, replace(current.definition, threshold=.65), expected_revision=current.definition.revision)
        return original_load(image_id, job_id)
    monkeypatch.setattr(service, 'load', externally_changed)
    with pytest.raises(StaleShapeReferenceError, match='before acknowledgement'):
        service.save(image.image_id, replace(state.definition, threshold=.6), expected_revision=state.definition.revision)
    assert original_load(image.image_id, job.job_id).definition.threshold == .65
