import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.infrastructure import automatic_proteins
from orba.infrastructure.project_automatic_occupancy import ProjectAutomaticOccupancyService
from orba.infrastructure.project_database import remove_registered_image_from_existing_project
from orba.infrastructure.protein_site_assignment import DISC, assigned, coverage


def test_assignment_rule_ties_and_strict_additional_threshold():
    values = np.array([[.25, .75, 0, .6], [.25, .5, 0, .7], [.1, .6, 0, .5]])
    assert assigned(values).tolist() == [[True, True, False, True], [True, False, False, True], [False, True, False, False]]
    assert len(DISC) == 2817
    # A two-point contour is a valid rasterized line in the original evaluation.
    assert coverage([(5, 5)], [3], [[(3, 5), (7, 5)]], 1.5)[0, 0] > 0
    with pytest.raises(ValueError, match="at least two"):
        coverage([(5, 5)], [3], [[(5, 5)]], 1.5)


def test_saved_detection_edits_geometry_export_and_manual_isolation(protein_project, tmp_path):
    baseline, shape, image, job, _ = protein_project
    root = baseline.store.artifact_root
    service = ProjectAutomaticOccupancyService(baseline.store.path, root)
    assert not service.refresh(image.image_id, job.job_id).current
    from orba.domain.protein_analysis import ProteinAnalysisSettings
    run = baseline.run(image.image_id, job.job_id, ProteinAnalysisSettings())
    cid, sid = run.candidates[0].candidate_id, run.manifest["sites"][0]["site_id"]
    baseline.set_manual_presence(run, cid, sid, 1)
    document = automatic_proteins.detect(baseline.store.path, root, image.image_id, job.job_id, 192, CancellationToken()).document
    state = service.refresh(image.image_id, job.job_id)
    assert state.current
    first = state.result.candidates[0]
    assert [s.occupied for s in first.sites] == [1, 0]
    assert [s.occupied for s in state.result.candidates[1].sites] == [0, 0]
    original = state.result.input_fingerprint
    path = automatic_proteins.result_path(root, job.job_id)
    removed = automatic_proteins.edited(document, first.candidate_id, [])
    automatic_proteins.write_document(path, removed)
    state = service.refresh(image.image_id, job.job_id)
    assert state.current and state.result.input_fingerprint != original
    assert state.result.candidates[0].sites[0].occupied == 0
    x, y = first.sites[1].source_x, first.sites[1].source_y
    added = automatic_proteins.manual_protein(x, y, document["nm_per_px"])
    edited = automatic_proteins.edited(removed, first.candidate_id, [added])
    automatic_proteins.write_document(path, edited)
    state = service.refresh(image.image_id, job.job_id)
    assert [s.occupied for s in state.result.candidates[0].sites] == [0, 1]
    assert state.result.manifest["detection"]["edited_at"]
    definition = shape.load(image.image_id, job.job_id).definition
    # Move the first site onto the protein and the second site away.
    sites = (replace(definition.sites[0], position=definition.sites[1].position),
             replace(definition.sites[1], position=definition.sites[0].position))
    shape.save(image.image_id, replace(definition, sites=sites), expected_revision=definition.revision)
    state = service.refresh(image.image_id, job.job_id)
    assert [s.occupied for s in state.result.candidates[0].sites] == [1, 0]
    reopened = ProjectAutomaticOccupancyService(baseline.store.path, root)
    saved = reopened.refresh(image.image_id, job.job_id).result
    assert saved == state.result
    destination = tmp_path / "occupancy.csv"
    reopened.export(image.image_id, job.job_id, saved.input_fingerprint, destination)
    rows = list(csv.DictReader(destination.open()))
    assert rows[0]["site_1_occupied"] == "1" and rows[0]["site_7_occupied"] == "0"
    assert json.loads((tmp_path / "occupancy.metadata.json").read_text())["manifest"]["detection"]["edited_at"]
    assert baseline.store.read_manual_matrix(image.image_id, run.analysis_id).value(cid, sid) == 1
    assert baseline.store.get(run.analysis_id) == run
    alignment = service.store.snapshot(image.image_id, job.job_id).collection
    row = next(row for row in alignment.alignments if row.candidate_id == cid)
    service.store.set_correction(image.image_id, job.job_id, cid, 90, reflected=True,
                                 generation=alignment.generation, revision=row.revision)
    corrected = service.refresh(image.image_id, job.job_id)
    assert corrected.current and corrected.result.manifest["reference_outdated"]
    assert corrected.result.input_fingerprint != saved.input_fingerprint
    assert [s.occupied for s in corrected.result.candidates[0].sites] == [0, 0]
    assert (corrected.result.candidates[0].sites[0].source_x, corrected.result.candidates[0].sites[0].source_y) == pytest.approx((48, 68))
    broken = automatic_proteins.edited(edited, first.candidate_id, [{**added, "contour": [[1, 1]]}])
    automatic_proteins.write_document(path, broken)
    state = service.refresh(image.image_id, job.job_id)
    assert all(site.occupied is None for site in state.result.candidates[0].sites)
    assert all(site.occupied == 0 for site in state.result.candidates[1].sites)
    unavailable = tmp_path / "unavailable.csv"
    service.export(image.image_id, job.job_id, state.result.input_fingerprint, unavailable)
    with unavailable.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["site_1_occupied"] == "" and rows[1]["site_1_occupied"] == "0"
    empty = {**document, "threshold": None, "dnaos": [{**don, "proteins": []} for don in document["dnaos"]]}
    automatic_proteins.write_document(path, empty)
    state = service.refresh(image.image_id, job.job_id)
    assert state.current and all(site.occupied == 0 for candidate in state.result.candidates for site in candidate.sites)
    automatic_proteins.write_document(path, {**document, "input_fingerprint": "stale"})
    state = service.refresh(image.image_id, job.job_id)
    assert not state.current and state.result is not None
    with pytest.raises(ValueError, match="detect again"):
        service.export(image.image_id, job.job_id, state.result.input_fingerprint, tmp_path / "stale.csv")
    remove_registered_image_from_existing_project(baseline.store.path, image.image_id, root)
    assert service.store.get_occupancy(job.job_id) is None
