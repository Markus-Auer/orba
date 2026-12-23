from pathlib import Path
from threading import Event

import pytest

from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog

from orba.application.run_configured_segmentation import RunConfiguredSegmentationCommand
from orba.application.segmentation_ports import SegmentationRunConfiguration
from orba.infrastructure.project_database import (
    register_image_in_existing_project, run_configured_segmentation_in_existing_project, open_existing_project_database,
)
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.project_alignment import ProjectAlignmentService
from orba.infrastructure.project_image_relocation import ImageRelocationFilesystem
from orba.presentation.desktop.composition import compose_desktop
from orba.presentation.desktop.image_relocation_dialog import ImageRelocationDialog


def make_project(tmp_path):
    database = tmp_path / 'project.sqlite3'
    upgrade_project_database(database)
    original = tmp_path / 'original.png'
    Image.new('L', (128, 128), 80).save(original)
    image = register_image_in_existing_project(database, original)
    found = tmp_path / 'found'
    found.mkdir()
    return database, image, original, found


def interact(monkeypatch, action):
    original = ImageRelocationDialog.exec
    def execute(dialog):
        def operate():
            try:
                action(dialog)
            finally:
                dialog.reject()
        QTimer.singleShot(0, operate)
        return original(dialog)
    monkeypatch.setattr(ImageRelocationDialog, 'exec', execute)


def locate(dialog, found, qtbot):
    dialog.directory.setText(str(found))
    dialog.locate.click()
    qtbot.waitUntil(lambda: dialog.task is None, timeout=10000)
    assert len(dialog.relocated) == 1
    assert dialog.missing.text() == '0'
    assert dialog.skip.text() == 'Done'


def test_startup_relocates_before_project_publication(qapp, qtbot, tmp_path, monkeypatch):
    database, image, source, found = make_project(tmp_path)
    destination = found / source.name
    source.rename(destination)
    desk = compose_desktop(qapp, database_path=database)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    assert not desk.window.relocate_missing_images_button.isEnabled()
    assert desk.window.relocate_missing_images_button.isHidden()
    def action(dialog):
        assert desk.window.database_path_display.text() == 'Not connected'
        assert desk.window.image_list.count() == 0
        assert dialog.total.text() == '1' and dialog.available.text() == '0'
        assert dialog.recursive.isChecked()
        monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(found))
        dialog.browse.click()
        locate(dialog, found, qtbot)
    interact(monkeypatch, action)
    try:
        assert desk.attempt_default_project_connection()
        assert desk.window.relocate_missing_images_button.isEnabled()
        assert desk.window.relocate_missing_images_button.isHidden()
        desk.window.image_list.setCurrentRow(0)
        assert desk.window.image_view.has_source_image
        assert desk.window.image_name_display.toolTip() == str(destination)
        assert desk.presenter._selected_image_id == image.image_id
    finally:
        desk.shutdown(); desk.window.close()


def test_open_project_skip_then_manual_relocation(qapp, qtbot, tmp_path, monkeypatch):
    database, image, source, found = make_project(tmp_path)
    destination = found / source.name
    source.rename(destination)
    initial = tmp_path / 'initial.sqlite3'
    upgrade_project_database(initial)
    desk = compose_desktop(qapp, database_path=initial)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    try:
        assert desk.attempt_default_project_connection()
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(database), ''))
        original_exec = ImageRelocationDialog.exec
        def skip(dialog):
            assert desk.window.database_path_display.text() == str(initial)
            QTimer.singleShot(0, dialog.skip.click)
            return original_exec(dialog)
        monkeypatch.setattr(ImageRelocationDialog, 'exec', skip)
        desk.window.connect_button.click()
        assert desk.window.database_path_display.text() == str(database)
        desk.window.image_list.setCurrentRow(0)
        assert not desk.window.image_view.has_source_image
        assert desk.window.image_name_display.toolTip() == image.original_path
        monkeypatch.setattr(ImageRelocationDialog, 'exec', original_exec)
        interact(monkeypatch, lambda dialog: locate(dialog, found, qtbot))
        desk.window.relocate_missing_images_button.click()
        assert desk.window.image_view.has_source_image
        assert desk.window.image_name_display.toolTip() == str(destination)
        assert desk.presenter._selected_image_id == image.image_id
    finally:
        desk.shutdown(); desk.window.close()


def test_relocation_refresh_never_starts_automatic_alignment(qapp, qtbot, tmp_path, monkeypatch):
    database, image, source, found = make_project(tmp_path)
    root = tmp_path / 'artifacts'
    result = run_configured_segmentation_in_existing_project(database, RunConfiguredSegmentationCommand(
        image.image_id, SegmentationRunConfiguration()), root)
    desk = compose_desktop(qapp, database_path=database, artifact_root=root)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    try:
        assert desk.attempt_default_project_connection()
        desk.window.image_list.setCurrentRow(0)
        source.rename(found / source.name)
        calls = []
        def forbidden(*args, **kwargs):
            calls.append('analysis')
            raise AssertionError('Relocation must not perform scientific computation')
        monkeypatch.setattr(ProjectAlignmentService, 'run', forbidden)
        from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisService
        from orba.infrastructure.project_shape_reference import ProjectShapeReferenceService
        from orba.infrastructure import automatic_proteins
        monkeypatch.setattr(ProjectProteinAnalysisService, 'run', forbidden)
        monkeypatch.setattr(ProjectShapeReferenceService, 'generate', forbidden)
        monkeypatch.setattr(automatic_proteins, 'detect', forbidden)
        monkeypatch.setattr(desk.presenter._active_project, 'run_segmentation', forbidden)
        interact(monkeypatch, lambda dialog: locate(dialog, found, qtbot))
        desk.window.relocate_missing_images_button.click()
        # Alignment is initially hidden: its deferred load must also be read-only.
        desk.window.center_tabs.setCurrentIndex(1)
        qtbot.waitUntil(lambda: desk.alignment_presenter.snapshot is not None
                        and not desk.alignment_presenter.executor.is_active, timeout=10000)
        qtbot.wait(50)
        assert not calls
        assert desk.alignment_presenter.snapshot.collection is None
        assert desk.presenter._current_segmentation_job_id == result.job_id
        desk.window.center_tabs.setCurrentIndex(2)
        shape = desk.shape_reference_presenter
        qtbot.waitUntil(lambda: shape.state is not None and not shape.executor.is_active, timeout=10000)
        desk.window.center_tabs.setCurrentIndex(3)
        particles = desk.protein_analysis_presenter
        qtbot.waitUntil(lambda: particles.state is not None and not particles.executor.is_active
                        and not desk.automatic_proteins_presenter.executor.is_active, timeout=10000)
        assert not calls
    finally:
        desk.shutdown(); desk.window.close()


@pytest.mark.parametrize("close_dialog", [False, True])
def test_cancel_running_search_and_skip_keeps_original_reference(qapp, qtbot, tmp_path, monkeypatch, close_dialog):
    database, image, source, found = make_project(tmp_path)
    source.rename(found / source.name)
    desk = compose_desktop(qapp, database_path=database)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    entered, release = Event(), Event()
    digest = ImageRelocationFilesystem.digest
    def delayed(self, file, check):
        entered.set()
        release.wait(5)
        check()
        return digest(self, file, check)
    monkeypatch.setattr(ImageRelocationFilesystem, 'digest', delayed)
    def action(dialog):
        dialog.directory.setText(str(found))
        dialog.locate.click()
        qtbot.waitUntil(entered.is_set, timeout=5000)
        assert not dialog.skip.isEnabled() and dialog.cancel_button.isEnabled()
        if close_dialog:
            dialog.reject()
        else:
            dialog.cancel_button.click()
        release.set()
        qtbot.waitUntil(lambda: dialog.task is None, timeout=5000)
        assert not dialog.relocated
        assert 'cancelled' in dialog.status.text()
    interact(monkeypatch, action)
    try:
        assert desk.attempt_default_project_connection()
        connection = open_existing_project_database(database)
        try:
            assert connection.get_registered_image(image.image_id).original_path == image.original_path
        finally:
            connection.close()
    finally:
        release.set()
        desk.shutdown(); desk.window.close()


def test_saved_particle_analysis_refreshes_from_relocated_source(protein_project, qapp, qtbot, tmp_path, monkeypatch):
    from orba.domain.protein_analysis import ProteinAnalysisSettings
    from orba.infrastructure.project_protein_analysis import ProjectProteinAnalysisService
    service, _, image, job, _ = protein_project
    saved = service.run(image.image_id, job.job_id, ProteinAnalysisSettings())
    desk = compose_desktop(qapp, database_path=service.store.path, artifact_root=service.store.artifact_root)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    try:
        assert desk.attempt_default_project_connection()
        desk.window.image_list.setCurrentRow(0)
        desk.window.center_tabs.setCurrentIndex(3)
        particles = desk.protein_analysis_presenter
        def idle():
            return (not particles.busy and not particles.executor.is_active and not particles.preview_executor.is_active
                    and not desk.automatic_proteins_presenter.executor.is_active and not particles.pending_reload)
        qtbot.waitUntil(lambda: particles.saved_run is not None and particles.preview is not None and idle(), timeout=10000)
        found = tmp_path / 'found'
        found.mkdir()
        source = Path(image.original_path)
        destination = found / source.name
        source.rename(destination)
        qtbot.wait(80)
        qtbot.waitUntil(idle, timeout=10000)
        calls = []
        def forbidden(*args, **kwargs):
            calls.append('analysis')
            raise AssertionError('Relocation must not calculate Particle Analysis')
        monkeypatch.setattr(ProjectProteinAnalysisService, 'run', forbidden)
        interact(monkeypatch, lambda dialog: locate(dialog, found, qtbot))
        desk.window.relocate_missing_images_button.click()
        qtbot.waitUntil(lambda: particles.state is not None and particles.state.source_path == str(destination)
                        and particles.preview is not None and idle(), timeout=10000)
        assert not calls
        assert particles.saved_run == saved and particles.state.currentness == 'current'
        assert particles.source_watcher.files() == [str(destination)]
    finally:
        desk.shutdown(); desk.window.close()


def test_dialog_keeps_completed_batches_and_retries_other_directories(qapp, qtbot, tmp_path, monkeypatch):
    database, image, source, found = make_project(tmp_path)
    second_source = tmp_path / 'second.png'
    Image.new('L', (128, 128), 130).save(second_source)
    second = register_image_in_existing_project(database, second_source)
    source.rename(found / source.name)
    second_directory = tmp_path / 'second-directory'
    second_directory.mkdir()
    second_source.rename(second_directory / second_source.name)
    desk = compose_desktop(qapp, database_path=database)
    qtbot.addWidget(desk.window, before_close_func=lambda _: desk.shutdown())
    def action(dialog):
        dialog.directory.setText(str(found))
        dialog.locate.click()
        qtbot.waitUntil(lambda: dialog.task is None, timeout=10000)
        assert dialog.available.text() == '1' and dialog.missing.text() == '1'
        assert len(dialog.relocated) == 1 and dialog.details_button.isVisible()
        assert second.display_name in dialog.details.toPlainText()
        connection = open_existing_project_database(database)
        try:
            assert connection.get_registered_image(image.image_id).original_path == str(found / source.name)
            assert connection.get_registered_image(second.image_id).original_path == second.original_path
        finally:
            connection.close()
        dialog.directory.setText(str(second_directory))
        dialog.locate.click()
        qtbot.waitUntil(lambda: dialog.task is None, timeout=10000)
        assert dialog.available.text() == '2' and dialog.missing.text() == '0'
        assert len(dialog.relocated) == 2
    interact(monkeypatch, action)
    try:
        assert desk.attempt_default_project_connection()
        desk.window.relocate_missing_images_button.click()
        assert 'No registered image files are missing' in desk.window.statusBar().currentMessage()
    finally:
        desk.shutdown(); desk.window.close()
