from dataclasses import replace
from pathlib import Path
import shutil
import json
import sqlite3

import pytest
from PIL import Image

from orba.application.image_relocation import RelocationCancelled, original_filename
from orba.infrastructure.project_database import register_image_in_existing_project, open_existing_project_database
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.project_image_relocation import (
    ImageRelocationFilesystem, find_missing_images, relocate_images,
)
from orba.infrastructure.sqlalchemy_repositories import SqlAlchemyImageRepository


@pytest.fixture
def project(tmp_path):
    database = tmp_path / 'project.sqlite3'
    upgrade_project_database(database)
    source = tmp_path / 'original'
    source.mkdir()
    return database, source


def register(database, source, name, color):
    path = source / name
    Image.new('L', (16, 16), color).save(path)
    return register_image_in_existing_project(database, path)


def paths(database):
    connection = open_existing_project_database(database)
    try:
        return {image.image_id: connection.get_registered_image(image.image_id).original_path
                for image in connection.list_registered_images()}
    finally:
        connection.close()


def test_availability_does_not_hash_available_images(project, monkeypatch):
    database, source = project
    assert find_missing_images(database).total == 0
    first = register(database, source, 'first.png', 10)
    second = register(database, source, 'second.png', 20)
    monkeypatch.setattr(ImageRelocationFilesystem, 'digest', lambda *_: pytest.fail('Availability must not hash'))
    assert find_missing_images(database).available == 2
    Path(first.original_path).unlink()
    result = find_missing_images(database)
    assert result.available == 1 and result.missing == (first,)
    Path(second.original_path).unlink()
    assert find_missing_images(database).available == 0


@pytest.mark.parametrize('old_path,name', [(r'C:\AFM\Original.PNG', 'Original.PNG'),
                                         (r'\\server\share\Original.PNG', 'Original.PNG'),
                                         ('/home/user/Original.PNG', 'Original.PNG')])
def test_foreign_paths_relocate_with_original_filename(project, tmp_path, old_path, name):
    database, source = project
    image = register(database, source, 'sample.png', 20)
    found = tmp_path / 'found'
    found.mkdir()
    destination = found / name
    Path(image.original_path).rename(destination)
    with sqlite3.connect(database) as db:
        db.execute('update registered_images set original_path=? where image_id=?', (old_path, image.image_id))
    assert original_filename(old_path) == name
    result = relocate_images(database, found)
    assert len(result.relocated) == 1
    assert paths(database) == {image.image_id: str(destination.resolve())}


def test_partial_recursive_renamed_and_deterministic_matches(project, tmp_path):
    database, source = project
    first = register(database, source, 'first.png', 10)
    second = register(database, source, 'second.png', 20)
    available = register(database, source, 'available.png', 30)
    found = tmp_path / 'found'
    nested = found / 'nested'
    nested.mkdir(parents=True)
    copy = found / 'aaa.png'
    shutil.copyfile(first.original_path, copy)
    preferred = found / 'first.png'
    Path(first.original_path).rename(preferred)
    renamed = nested / 'renamed.PNG'
    Path(second.original_path).rename(renamed)
    # Wrong same-name image, even with same byte size, cannot win.
    Image.new('L', (16, 16), 21).save(found / 'second.png')
    result = relocate_images(database, found, False)
    assert [entry.image_id for entry in result.relocated] == [first.image_id]
    assert result.availability.missing == (second,)
    result = relocate_images(database, found)
    assert [entry.image_id for entry in result.relocated] == [second.image_id]
    assert result.availability.available == 3
    assert paths(database) == {first.image_id: str(preferred.resolve()), second.image_id: str(renamed.resolve()),
                               available.image_id: available.original_path}


def test_duplicate_paths_and_unreadable_candidates_try_next_match(project, tmp_path, monkeypatch):
    database, source = project
    missing = register(database, source, 'missing.png', 40)
    other = register(database, source, 'other.png', 50)
    found = tmp_path / 'found'
    found.mkdir()
    owned = found / 'missing.png'
    denied = found / 'a.png'
    good = found / 'b.png'
    shutil.copyfile(missing.original_path, owned)
    shutil.copyfile(missing.original_path, denied)
    Path(missing.original_path).rename(good)
    # An accessible path owned by a different image is ineligible even if its contents changed.
    with sqlite3.connect(database) as db:
        db.execute('update registered_images set original_path=? where image_id=?', (str(owned), other.image_id))
    digest = ImageRelocationFilesystem.digest
    def read(self, file, check):
        if file.path == denied:
            raise PermissionError('unreadable')
        return digest(self, file, check)
    monkeypatch.setattr(ImageRelocationFilesystem, 'digest', read)
    result = relocate_images(database, found)
    assert result.relocated[0].new_path == str(good)
    assert any('unreadable' in error for error in result.errors)
    assert paths(database)[other.image_id] == str(owned)


def test_cancel_or_transaction_failure_keeps_previous_batch(project, tmp_path, monkeypatch):
    database, source = project
    first = register(database, source, 'first.png', 10)
    second = register(database, source, 'second.png', 20)
    third = register(database, source, 'third.png', 30)
    found = tmp_path / 'found'
    found.mkdir()
    Path(first.original_path).rename(found / 'first.png')
    assert len(relocate_images(database, found).relocated) == 1
    previous = paths(database)
    Path(second.original_path).rename(found / 'second.png')
    Path(third.original_path).rename(found / 'third.png')
    cancelled = False
    def progress(message):
        nonlocal cancelled
        cancelled = message.startswith('Saving')
    def check():
        if cancelled:
            raise RelocationCancelled()
    with pytest.raises(RelocationCancelled):
        relocate_images(database, found, check=check, progress=progress)
    assert paths(database) == previous
    update = SqlAlchemyImageRepository.update_original_path
    def fail(self, identity, path):
        update(self, identity, path)
        if identity == third.image_id:
            raise RuntimeError('write failure')
    monkeypatch.setattr(SqlAlchemyImageRepository, 'update_original_path', fail)
    with pytest.raises(RuntimeError, match='write failure'):
        relocate_images(database, found)
    assert paths(database) == previous


def test_renamed_digest_rejects_changed_file_before_commit(project, tmp_path, monkeypatch):
    database, source = project
    image = register(database, source, 'sample.png', 10)
    found = tmp_path / 'found'
    found.mkdir()
    destination = found / 'renamed.png'
    Path(image.original_path).rename(destination)
    def progress(message):
        if message.startswith('Saving'):
            destination.write_bytes(b'changed content')
    result = relocate_images(database, found, progress=progress)
    assert not result.relocated and result.availability.missing == (image,)
    assert paths(database)[image.image_id] == image.original_path


def test_scientific_history_and_artifacts_survive_relocation(protein_project, tmp_path, monkeypatch):
    from orba.application.alignment_ports import CancellationToken
    from orba.domain.protein_analysis import ProteinAnalysisSettings
    from orba.infrastructure import automatic_proteins
    from orba.infrastructure.protein_analysis_rendering import render_candidate
    from orba.infrastructure.protein_analysis_export import export_payloads

    service, shape, image, job, _ = protein_project
    database, root = service.store.path, service.store.artifact_root
    run = service.run(image.image_id, job.job_id, ProteinAnalysisSettings())
    candidate, site = run.candidates[0].candidate_id, run.manifest['sites'][0]['site_id']
    saved = service.save_reviews(run.analysis_id, expected_revision=0, assessments=[
        dict(candidate_id=candidate, site_id=site, assessment='present')])
    service.set_manual_presence(saved, candidate, site, True)
    automatic_proteins.detect(database, root, image.image_id, job.job_id, 192, CancellationToken())
    detection = automatic_proteins.load(database, root, image.image_id, job.job_id, CancellationToken())
    shape_before = shape.load(image.image_id, job.job_id)
    preview_before = render_candidate(saved, candidate, CancellationToken(), site)
    export_before = export_payloads(saved, 'current')
    artifacts_before = {path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()}

    def rows():
        with sqlite3.connect(database) as db:
            tables = db.execute("select name from sqlite_master where type='table'").fetchall()
            result = {}
            for (table,) in tables:
                cursor = db.execute(f'SELECT * FROM "{table}"')
                values = cursor.fetchall()
                if table == 'registered_images':
                    # Compare all columns except the relocatable path.
                    index = [column[0] for column in cursor.description].index('original_path')
                    values = [value[:index] + value[index+1:] for value in values]
                result[table] = values
            return result
    before = rows()
    found = tmp_path / 'found'
    found.mkdir()
    destination = found / Path(image.original_path).name
    Path(image.original_path).rename(destination)
    monkeypatch.setattr(service.processor, 'compute', lambda *_: pytest.fail('Must not recompute analysis'))
    result = relocate_images(database, found)
    assert len(result.relocated) == 1 and rows() == before
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()} == artifacts_before
    state = service.load(image.image_id, job.job_id, saved.analysis_id)
    assert state.run == saved and state.currentness == 'current' and not state.source_error
    assert state.manual_matrix.value(candidate, site) == 1
    assert state.source_path == str(destination)
    assert saved.manifest['image']['original_path'] == image.original_path
    resolved = service.store.resolve_source(saved)
    assert resolved == replace(image, original_path=str(destination))
    assert render_candidate(saved, candidate, CancellationToken(), site, resolved) == preview_before
    export_after = export_payloads(state.run, 'current')
    assert export_before[:2] == export_after[:2]
    before_metadata, after_metadata = (json.loads(value[2]) for value in (export_before, export_after))
    for key in ('export_id', 'exported_at'):
        before_metadata.pop(key)
        after_metadata.pop(key)
    assert before_metadata == after_metadata
    shape_after = shape.load(image.image_id, job.job_id)
    assert shape_after.definition == shape_before.definition and shape_after.computation == shape_before.computation
    assert shape_after.snapshot.collection == shape_before.snapshot.collection
    assert shape_after.snapshot.fingerprint == shape_before.snapshot.fingerprint
    assert not shape_after.source_error
    detected = automatic_proteins.load(database, root, image.image_id, job.job_id, CancellationToken())
    assert detected.current and detected.document == detection.document and not detected.source_error
    service.set_manual_presence(saved, candidate, site, False)
    assert service.store.read_manual_matrix(image.image_id, saved.analysis_id).value(candidate, site) == 0
    service.save_reviews(saved.analysis_id, expected_revision=1, assessments=[
        dict(candidate_id=candidate, site_id=site, assessment='absent')])
    destination.write_bytes(b'changed')
    assert service.load(image.image_id, job.job_id).currentness == 'source_unverifiable'
    with pytest.raises(ValueError):
        service.set_manual_presence(saved, candidate, site, True)


def test_concurrent_path_change_is_preserved(project, tmp_path):
    database, source = project
    image = register(database, source, 'sample.png', 10)
    found = tmp_path / 'found'
    found.mkdir()
    destination = found / 'sample.png'
    Path(image.original_path).rename(destination)
    other = tmp_path / 'other.png'
    shutil.copyfile(destination, other)
    def progress(message):
        if message.startswith('Saving'):
            with sqlite3.connect(database) as db:
                db.execute('update registered_images set original_path=? where image_id=?', (str(other), image.image_id))
    result = relocate_images(database, found, progress=progress)
    assert not result.relocated and result.availability.available == 1
    assert paths(database)[image.image_id] == str(other)


def test_inaccessible_subdirectory_does_not_prevent_relocation(project, tmp_path, monkeypatch):
    import os
    database, source = project
    image = register(database, source, 'sample.png', 10)
    found = tmp_path / 'found'
    nested = found / 'denied'
    nested.mkdir(parents=True)
    Path(image.original_path).rename(found / 'sample.png')
    scandir = os.scandir
    def fail(path):
        if Path(path) == nested:
            raise PermissionError('Could not inspect directory')
        return scandir(path)
    monkeypatch.setattr(os, 'scandir', fail)
    result = relocate_images(database, found)
    assert len(result.relocated) == 1
    assert any('Could not inspect directory' in error for error in result.errors)
