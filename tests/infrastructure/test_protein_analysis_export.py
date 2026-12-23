import csv
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import pytest

from orba.application.export_protein_analysis import ExportProteinAnalysis
from orba.domain.protein_analysis import ProteinAnalysisSettings
from orba.infrastructure.protein_analysis_export import export_paths, export_payloads, publish_export


def run(project):
    service, _, image, job, _ = project
    return service.run(image.image_id, job.job_id, ProteinAnalysisSettings())


def test_matrix_is_automatic_preserves_site_numbers_and_details_have_independent_labels(protein_project):
    service, _, image, job, _ = protein_project
    result = run(protein_project)
    matrix, _, _ = export_payloads(result, 'current')
    candidate = result.candidates[0]
    site = result.manifest['sites'][0]
    reviewed = service.save_reviews(result.analysis_id, expected_revision=0, assessments=[dict(
        candidate_id=candidate.candidate_id, site_id=site['site_id'], assessment='absent', note='independent label', unblinded=True)])
    new_matrix, details, metadata = export_payloads(reviewed, 'current')
    assert matrix == new_matrix
    assert next(csv.reader(StringIO(matrix.decode()))) == ['candidate_id', 'candidate_number', 'site_1_score', 'site_7_score']
    rows = list(csv.DictReader(StringIO(details.decode())))
    assert any(r['manual_assessment'] == 'absent' and float(r['score']) > .6 for r in rows)
    document = json.loads(metadata)
    assert document['matrix_sha256'] == sha256(matrix).hexdigest()
    assert document['details_sha256'] == sha256(details).hexdigest()
    assert document['calibration_state'] == 'uncalibrated'
    assert document['schema'] == 'dnao-protein-analysis-v3'
    for row in rows:
        candidate = next(c for c in result.candidates if c.candidate_id == row['candidate_id'])
        assert float(row['otsu_threshold']) == candidate.diagnostics['threshold']
        assert float(row['expected_radius_px']) == 5
        assert float(row['score']) == int(row['bright_pixels']) / int(row['valid_pixels'])
        assert int(row['bright_pixels']) + int(row['dark_pixels']) == int(row['valid_pixels'])
    assert document['manifest']['recipe']['pixel_geometry_epsilon'] == 1e-9


def test_historical_export_does_not_require_source_or_detection(protein_project, tmp_path, monkeypatch):
    service, _, image, job, _ = protein_project
    result = run(protein_project)
    Path(image.original_path).unlink()
    monkeypatch.setattr(service.processor, 'compute', lambda *a: pytest.fail('Must not rerun detection'))
    def exporter(saved, currentness, warnings, destination, replace_existing):
        assert currentness == 'source_unverifiable' and warnings
        return publish_export(export_paths(destination, service.store.artifact_root, service.store.protected_export_paths()),
                              export_payloads(saved, currentness, warnings), replace_existing=replace_existing)
    command = ExportProteinAnalysis(service.store, exporter)
    with pytest.raises(ValueError, match='Acknowledge'):
        command.handle(image.image_id, job.job_id, result.analysis_id, tmp_path/'scores.csv')
    paths = command.handle(image.image_id, job.job_id, result.analysis_id, tmp_path/'scores.csv', acknowledge_outdated=True)
    assert all(p.exists() for p in paths)


def test_unevaluable_cells_export_blank_not_zero_and_number_swaps_keep_identity(protein_project):
    service, shape, image, job, _ = protein_project
    state = shape.load(image.image_id, job.job_id)
    swapped = state.definition.renumber(state.definition.sites[0].site_id, 7, swap=True)
    shape.save(image.image_id, swapped, expected_revision=state.definition.revision)
    result = run(protein_project)
    candidate = result.candidates[0]
    from orba.domain.protein_analysis import SiteMeasurement
    failed = replace(candidate, measurements=tuple(SiteMeasurement(m.site_id, m.radius, reason='outside') for m in candidate.measurements))
    matrix, _, metadata = export_payloads(replace(result, candidates=(failed,)), 'current')
    rows = list(csv.reader(StringIO(matrix.decode())))
    assert rows[1][2:] == ['', '']
    site_columns = json.loads(metadata)['manifest']['sites']
    assert [s['number'] for s in site_columns] == [1, 7]
    assert site_columns[0]['site_id'] == swapped.sites[1].site_id


def test_export_protects_database_sources_artifacts_and_symlinks(protein_project, tmp_path):
    service, _, image, _, _ = protein_project
    protected = service.store.protected_export_paths()
    for destination in (service.store.artifact_root/'bad.csv', Path(image.original_path)):
        with pytest.raises(ValueError):
            export_paths(destination, service.store.artifact_root, protected)
    target = tmp_path/'target.csv'
    target.symlink_to(service.store.path)
    with pytest.raises(ValueError):
        export_paths(target, service.store.artifact_root, protected)


def test_three_file_publication_failure_restores_previous_outputs(tmp_path, monkeypatch):
    paths = tuple(tmp_path/name for name in ('a.csv', 'a.details.csv', 'a.metadata.json'))
    for path in paths:
        path.write_bytes(b'previous')
    import orba.infrastructure.protein_analysis_export as module
    original = module.os.replace
    calls = [0]
    def fail_second(source, destination):
        calls[0] += 1
        if calls[0] == 2:
            raise OSError('injected failure')
        return original(source, destination)
    monkeypatch.setattr(module.os, 'replace', fail_second)
    with pytest.raises(OSError):
        publish_export(paths, (b'new',)*3, replace_existing=True)
    assert all(p.read_bytes() == b'previous' for p in paths)
