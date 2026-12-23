import json

import numpy as np
import pytest

from orba.application.alignment_ports import CancellationToken
from orba.infrastructure import automatic_proteins
from orba.infrastructure.candidate_crops import SourcePixels
from orba.infrastructure.project_database import remove_registered_image_from_existing_project

DNAOS = (((10, 10), (69, 10), (69, 69), (10, 69)), ((90, 10), (149, 10), (149, 69), (90, 69)))


def scalar_scan(bumps):
    """Two DNAOs on a tilted, noisy background at 1 nm/px with proteins as 5 px discs."""
    yy, xx = np.indices((80, 160))
    values = 20+.02*xx+.01*yy+np.random.default_rng(0).normal(0, .2, xx.shape)
    for x, y in bumps:
        values += 10*((xx-x)**2+(yy-y)**2 <= 5**2)
    return SourcePixels(values[..., None], np.ones(values.shape, bool), np.zeros((*values.shape, 3), np.uint8), "F")


def test_upper_otsu3_separates_the_brightest_class():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(0, .1, 1000), rng.normal(5, .1, 500), rng.normal(10, .1, 100)])
    assert 5.3 < automatic_proteins.upper_otsu3(values) < 9.7
    assert automatic_proteins.upper_otsu3(np.ones(50)) == float("inf")


def test_proteins_are_found_split_and_outlined():
    bumps = [(25, 25), (40, 50), (49, 50), (120, 40)]  # the middle two overlap
    threshold, found = automatic_proteins.detect_proteins(scalar_scan(bumps), DNAOS, None, 1.0)
    assert np.isfinite(threshold)
    assert [len(proteins) for proteins in found] == [3, 1]
    for truth, proteins in zip((bumps[:3], bumps[3:]), found):
        centers = sorted(p["center"] for p in proteins)
        assert np.abs(np.array(centers)-sorted(truth)).max() < 1.5
    for dnao, proteins in zip(DNAOS, found):
        (left, top), (right, bottom) = dnao[0], dnao[2]
        for protein in proteins:
            contour = np.array(protein["contour"])
            assert protein["area_px"] >= 20 and len(contour) >= 4
            assert (contour >= (left, top)).all() and (contour <= (right, bottom)).all()


def test_detection_is_saved_reloaded_and_goes_out_of_date(protein_project):
    service, _, image, job, _ = protein_project
    database, root = service.store.path, service.store.artifact_root
    state = automatic_proteins.detect(database, root, image.image_id, job.job_id, 192., CancellationToken())
    document = state.document
    assert state.current and state.source is not None and [number for number, _, _ in state.dnaos] == [1, 2]
    assert document["nm_per_px"] == 1.0 and document["intensity"] == "scalar"
    assert [len(dnao["proteins"]) for dnao in document["dnaos"]] == [1, 0]
    assert document["dnaos"][0]["proteins"][0]["center"] == pytest.approx([48, 48], abs=1)
    saved = automatic_proteins.result_path(root, job.job_id)
    assert json.loads(saved.read_text()) == document
    loaded = automatic_proteins.load(database, root, image.image_id, job.job_id, CancellationToken())
    assert (loaded.document, loaded.current, loaded.source_error) == (document, True, None)
    buffer, origin = automatic_proteins.candidate_preview(loaded, state.dnaos[0][2])
    assert origin == (8, 8) and (buffer.width, buffer.height) == (80, 80)
    automatic_proteins.write_document(saved, {**document, "input_fingerprint": "older segmentation"})
    assert automatic_proteins.load(database, root, image.image_id, job.job_id, CancellationToken()).current is False


def test_image_removal_removes_its_detection(protein_project):
    service, _, image, job, _ = protein_project
    database, root = service.store.path, service.store.artifact_root
    automatic_proteins.detect(database, root, image.image_id, job.job_id, 192., CancellationToken())
    remove_registered_image_from_existing_project(database, image.image_id, root)
    assert not automatic_proteins.result_path(root, job.job_id).parent.exists()


def test_hand_edits_renumber_and_mark_the_document():
    added = automatic_proteins.manual_protein(30., 40., 1.)
    contour = np.array(added["contour"])
    assert added["manual"] and added["center"] == [30, 40] and added["area_px"] == pytest.approx(np.pi*5.5**2, rel=.15)
    assert np.abs(np.hypot(*(contour-(30, 40)).T)-5.5).max() < 1.5
    first, second = {"number": 1, "center": [1, 1]}, {"number": 2, "center": [2, 2]}
    document = {"dnaos": [{"candidate_id": "a", "proteins": [first, second]}, {"candidate_id": "b", "proteins": []}]}
    edited = automatic_proteins.edited(document, "a", [second, added])
    assert [(p["number"], p["center"]) for p in edited["dnaos"][0]["proteins"]] == [(1, [2, 2]), (2, [30, 40])]
    assert "edited_at" in edited and "edited_at" not in document and second["number"] == 2
    assert edited["dnaos"][1] == document["dnaos"][1]
