"""Desktop alignment workflow and queued-worker integration."""
import threading

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QPushButton

from orba.application.run_configured_segmentation import RunConfiguredSegmentationCommand
from orba.application.segmentation_ports import SegmentationRunConfiguration
from orba.infrastructure.project_database import register_image_in_existing_project, run_configured_segmentation_in_existing_project, mutate_segmentation_candidates
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.project_alignment import ProjectAlignmentStore
from orba.presentation.desktop.composition import compose_desktop
from orba.presentation.desktop.qt_alignment_executor import QtAlignmentExecutor
from orba.application.alignment_ports import AlignmentCancelled


@pytest.fixture
def alignment_desktop(qapp, qtbot, tmp_path):
    path = tmp_path / "project.sqlite3"
    source = tmp_path / "afm.tif"
    values = np.random.default_rng(23).normal(40, 3, (100, 160)).astype(np.float32)
    values[20:46, 32:73] += 30
    values[50:79, 88:132] += 30
    values[22:30, 36:45] += 10
    Image.fromarray(values).save(source)
    upgrade_project_database(path)
    image = register_image_in_existing_project(path, source)
    root = tmp_path / "artifacts"
    result = run_configured_segmentation_in_existing_project(path, RunConfiguredSegmentationCommand(
        image.image_id, SegmentationRunConfiguration()), root)
    desk = compose_desktop(qapp, database_path=path, artifact_root=root)
    qtbot.addWidget(desk.window)
    desk.window.alignment_view.reference_orientation_choice = lambda: "saved"
    desk.window.alignment_view.confirm_reference_orientation = lambda: True
    assert desk.attempt_default_project_connection()
    desk.presenter.image_selected(image.image_id)
    desk.window.show()
    yield desk, image, result
    desk.shutdown()
    desk.window.close()


def idle(desk, qtbot):
    qtbot.waitUntil(lambda: not desk.alignment_presenter.executor.is_active
                   and not desk.alignment_presenter.pending_load
                   and not desk.alignment_presenter.pending_run
                   and not desk.alignment_presenter.pending_images
                   and not desk.window.alignment_view.saving, timeout=15000)


def test_end_to_end_auto_missing_manual_restart_reference_and_frame(alignment_desktop, qapp, qtbot):
    desk, image, result = alignment_desktop
    page = desk.window.alignment_view
    assert page.rerun_button.text() == "Recalculate All Alignments"
    toolbar = page.layout().itemAt(1).layout()
    assert [toolbar.itemAt(row).layout().itemAt(column).widget().text()
            for row, column in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2))] == [
        "Recalculate All Alignments", "Set as Reference", "Go to Reference", "Rotate All", "Cancel"]
    assert [action.text() for action in page.rotate_all_button.menu().actions()] == [
        "Clockwise 90°", "Counterclockwise 90°"]
    assert not page.set_reference_button.isEnabled()
    assert not page.rotate_all_button.isEnabled()
    assert not any(button.text() == "Re-run selected" for button in page.findChildren(QPushButton))
    recalculation_requests = []
    page.rerun_requested.connect(recalculation_requests.append)
    assert desk.alignment_presenter.snapshot is None  # No work before opening the tab.
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    assert page.model.rowCount() == 2
    assert page.grid.visualRect(page.model.index(0)).height() >= 240
    assert page.collection is not None
    assert page.source_ready
    assert not page.aligned_preview.pixmap().isNull()
    decode_count = desk.alignment_presenter.service.processor.decode_count
    processed_count = desk.alignment_presenter.service.processor.processed_count
    assert decode_count == 1
    candidate_id = desk.presenter._selected_candidate_id
    initial = page.model.alignments[candidate_id]
    page.cw_button.click()
    qtbot.waitUntil(lambda: not page.saving)
    idle(desk, qtbot)
    corrected = page.model.alignments[candidate_id]
    assert corrected.manual_override
    assert (corrected.final_angle - initial.final_angle) % 360 == pytest.approx(90)
    for _ in range(3):
        desk.window.center_tabs.setCurrentIndex(0)
        desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    assert desk.alignment_presenter.service.processor.decode_count == decode_count
    assert desk.alignment_presenter.service.processor.processed_count == processed_count
    page.rerun_button.click()
    assert recalculation_requests == ["all"]
    idle(desk, qtbot)
    assert page.model.alignments[candidate_id].final_angle == pytest.approx(corrected.final_angle)
    page.confirm_reference = lambda ambiguous=False: True
    page.confirm_frame_rotation = lambda angle: True
    page.set_reference_button.click()
    idle(desk, qtbot)
    assert page.collection.reference_mode == "manual"
    assert page.model.alignments[candidate_id].final_angle == pytest.approx(corrected.final_angle)
    before_rotation = {row.candidate_id: row.final_angle for row in page.collection.alignments}
    processed_before_rotation = desk.alignment_presenter.service.processor.processed_count
    page.frame_cw_action.trigger()
    idle(desk, qtbot)
    after_frame = page.model.alignments[candidate_id]
    assert (after_frame.final_angle - corrected.final_angle) % 360 == pytest.approx(90)
    for row in page.collection.alignments:
        assert (row.final_angle - before_rotation[row.candidate_id]) % 360 == pytest.approx(90)
    assert desk.alignment_presenter.service.processor.processed_count == processed_before_rotation
    page.frame_ccw_action.trigger()
    idle(desk, qtbot)
    for row in page.collection.alignments:
        assert row.final_angle == pytest.approx(before_rotation[row.candidate_id])
    assert desk.alignment_presenter.service.processor.processed_count == processed_before_rotation
    after_frame = page.model.alignments[candidate_id]
    reopened = compose_desktop(qapp, database_path=desk.project_paths.database_path, artifact_root=desk.project_paths.artifact_root)
    qtbot.addWidget(reopened.window)
    try:
        assert reopened.attempt_default_project_connection()
        reopened.presenter.image_selected(image.image_id)
        reopened.window.center_tabs.setCurrentIndex(1)
        idle(reopened, qtbot)
        assert reopened.window.alignment_view.model.alignments[candidate_id].final_angle == pytest.approx(after_frame.final_angle)
        assert reopened.alignment_presenter.service.processor.processed_count == 0
    finally:
        reopened.shutdown()
        reopened.window.close()
    page.reset_button.click()
    idle(desk, qtbot)
    assert not page.model.alignments[candidate_id].manual_override


def test_reference_and_rotate_all_controls_follow_selection_and_busy_state(alignment_desktop, qtbot):
    from dataclasses import replace
    desk, image, result = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    page = desk.window.alignment_view
    candidate_id = page.selected_id
    assert page.set_reference_button.isEnabled()
    page.select_candidate(None)
    assert not page.set_reference_button.isEnabled()
    assert page.rotate_all_button.isEnabled()  # Collection rotation needs no selection.
    page.select_candidate(candidate_id)
    original = page.model.alignments[candidate_id]
    page.model.alignments[candidate_id] = replace(original, quality="unalignable")
    page.update_controls()
    assert not page.set_reference_button.isEnabled()
    page.model.alignments[candidate_id] = original
    for flag in ("busy", "saving"):
        setattr(page, flag, True)
        page.update_controls()
        assert not page.set_reference_button.isEnabled()
        assert not page.rotate_all_button.isEnabled()
        assert not page.frame_cw_action.isEnabled()
        assert not page.frame_ccw_action.isEnabled()
        assert page.cancel_button.isEnabled() == page.busy
        setattr(page, flag, False)
    page.update_controls()
    assert page.set_reference_button.isEnabled()
    assert page.rotate_all_button.isEnabled()


def test_reference_and_collection_rotation_keep_confirmation_guards(alignment_desktop, qtbot):
    desk, image, result = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    page = desk.window.alignment_view
    before = page.collection
    reference_requests, rotation_requests = [], []
    page.confirm_reference = lambda ambiguous=False: reference_requests.append(ambiguous) or False
    page.confirm_frame_rotation = lambda angle: rotation_requests.append(angle) or False
    page.set_reference_button.click()
    page.frame_cw_action.trigger()
    page.frame_ccw_action.trigger()
    assert len(reference_requests) == 1
    assert rotation_requests == [90, -90]
    assert not desk.alignment_presenter.executor.is_active
    assert not page.saving
    assert ProjectAlignmentStore(desk.project_paths.database_path).snapshot(image.image_id, result.job_id).collection == before


def test_candidate_add_remove_and_selection_sync(alignment_desktop, qtbot):
    desk, image, result = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    controller, page = desk.alignment_presenter, desk.window.alignment_view
    old = page.collection
    from orba.domain.segmentation import SegmentationCandidate
    candidate = SegmentationCandidate.create(job_id=result.job_id, contour_points=((5, 5), (22, 5), (22, 18), (5, 18)), source="sam_points", confidence=.9)
    mutate_segmentation_candidates(desk.project_paths.database_path, image.image_id, result.job_id,
                                   desk.project_paths.artifact_root, candidate=candidate)
    desk.presenter.refresh_requested()
    idle(desk, qtbot)
    assert len(page.collection.alignments) == 3
    assert controller.service.processor.processed_count == 3
    for previous in old.alignments:
        current = page.model.alignments[previous.candidate_id]
        assert current == previous
    page.grid.setCurrentIndex(page.model.index(2))
    assert desk.presenter._selected_candidate_id == page.model.items[2].candidate_id
    assert page.selected_id == desk.presenter._selected_candidate_id
    removed = old.reference.candidate_id
    mutate_segmentation_candidates(desk.project_paths.database_path, image.image_id, result.job_id,
                                   desk.project_paths.artifact_root, remove_candidate_id=removed)
    desk.presenter.refresh_requested()
    idle(desk, qtbot)
    assert removed not in page.model.alignments
    assert page.reference_label.text() == "Reference candidate no longer available"
    assert not page.go_to_reference_button.isEnabled()


def test_executor_progress_cancellation_and_gui_responsiveness(qapp, qtbot):
    executor = QtAlignmentExecutor()
    entered, release = threading.Event(), threading.Event()
    events, complete, threads = [], [], []
    def operation(cancel, update):
        threads.append(threading.get_ident())
        update(("progress", 1, 2, "test"))
        entered.set()
        assert release.wait(5)
        cancel.check()
    assert executor.submit(1, operation, lambda x: events.append((x, threading.get_ident())),
                           lambda result, error: complete.append(error))
    qtbot.waitUntil(entered.is_set)
    heartbeat = []
    QTimer.singleShot(0, lambda: heartbeat.append(True))
    qtbot.waitUntil(lambda: bool(heartbeat and events))
    assert threads[0] != threading.get_ident()
    assert events[0][1] == threading.get_ident()
    assert not executor.submit(2, operation, lambda _: None, lambda *_: None)
    executor.cancel()
    release.set()
    qtbot.waitUntil(lambda: bool(complete))
    assert isinstance(complete[0], AlignmentCancelled)
    executor.shutdown()


@pytest.mark.parametrize("switch", ["image", "project"])
def test_context_switch_rejects_late_worker_results(alignment_desktop, qtbot, tmp_path, switch):
    desk, image, result = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    controller = desk.alignment_presenter
    original = controller.service.run
    before = controller.snapshot.collection
    entered, release = threading.Event(), threading.Event()
    def blocked(*args, cancel, **kwargs):
        entered.set()
        assert release.wait(5)
        cancel.check()
        return original(*args, cancel=cancel, **kwargs)
    controller.service.run = blocked
    controller.rerun("all")
    qtbot.waitUntil(entered.is_set)
    try:
        if switch == "image":
            desk.presenter.image_selected(None)
        else:
            other = tmp_path / "other.sqlite3"
            upgrade_project_database(other)
            assert desk.presenter.connect_to_path(other)
        assert controller.context is None
    finally:
        release.set()
    qtbot.waitUntil(lambda: not controller.executor.is_active)
    assert desk.window.alignment_view.model.rowCount() == 0
    assert ProjectAlignmentStore(desk.project_paths.database_path).snapshot(image.image_id, result.job_id).collection == before


def test_changed_source_disables_edits_without_overwriting_saved_data(alignment_desktop, qtbot):
    from pathlib import Path
    desk, image, result = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    controller, page = desk.alignment_presenter, desk.window.alignment_view
    old = controller.snapshot.collection
    source = Path(image.original_path)
    original = source.read_bytes()
    source.write_bytes(b"changed after registration")
    try:
        page.rerun_button.click()
        idle(desk, qtbot)
        assert not page.cw_button.isEnabled()
        assert "changed" in page.status.text()
        assert not page.model.images
        assert ProjectAlignmentStore(desk.project_paths.database_path).snapshot(image.image_id, result.job_id).collection == old
    finally:
        source.write_bytes(original)


def test_cancel_during_metadata_load_does_not_restart_automatic_work(alignment_desktop, qtbot):
    desk, image, result = alignment_desktop
    controller = desk.alignment_presenter
    original = controller.service.load
    entered, release = threading.Event(), threading.Event()
    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    controller.service.load = blocked
    desk.window.center_tabs.setCurrentIndex(1)
    qtbot.waitUntil(entered.is_set)
    controller.cancel()
    release.set()
    idle(desk, qtbot)
    assert controller.service.processor.processed_count == 0
    assert ProjectAlignmentStore(desk.project_paths.database_path).snapshot(image.image_id, result.job_id).collection is None
    assert "Recalculate All Alignments" in desk.window.alignment_view.status.text()
    desk.window.alignment_view.rerun_button.click()
    idle(desk, qtbot)
    assert len(controller.snapshot.collection.alignments) == 2


def test_large_gallery_wraps_and_limits_thumbnail_memory(qtbot):
    from dataclasses import replace
    from PySide6.QtGui import QPixmap
    from orba.presentation.desktop.alignment_view import AlignmentView
    from orba.presentation.desktop.view_models import SegmentationCandidateViewData
    from orba.domain.alignment import AlignmentCollection, CandidateAlignment, ReferenceSnapshot
    page = AlignmentView()
    qtbot.addWidget(page)
    base = SegmentationCandidateViewData("first", 1, "Candidate 1", ".9", "100", "SAM", ((0, 0), (10, 0), (0, 10)))
    items = tuple(replace(base, candidate_id=f"candidate-{i}", review_number=i + 1, display_text=f"Candidate {i + 1}") for i in range(500))
    rows = tuple(CandidateAlignment(item.candidate_id, "j", (0, 0)) for item in items)
    collection = AlignmentCollection("j", "0" * 64, 1, "test", {}, ReferenceSnapshot(items[0].candidate_id, base.contour_points, (0, 0), 0), "automatic", 100, rows)
    page.show_collection(items, collection)
    for item in items:
        rendered = QPixmap(192, 192)
        rendered.fill()
        page.model.set_image(item.candidate_id, rendered)
    assert page.model.image_bytes <= 64 * 1024 * 1024
    assert len(page.model.images) < 500
    page.resize(950, 800)
    page.show()
    page.grid.setFixedWidth(450)
    qtbot.waitUntil(lambda: page.grid.viewport().width() <= 450)
    page.grid.doItemsLayout()
    qtbot.waitUntil(lambda: page.grid.visualRect(page.model.index(2)).y() > page.grid.visualRect(page.model.index(0)).y())
    # A reference beyond the first batched-layout page remains reachable.
    collection = replace(collection, reference=replace(collection.reference, candidate_id=items[-1].candidate_id))
    page.show_collection(items, collection)
    page.select_candidate(items[-1].candidate_id)
    page.scroll_to_candidate(items[-1].candidate_id)
    qtbot.waitUntil(lambda: page.grid.viewport().rect().intersects(page.grid.visualRect(page.grid.currentIndex())))
    assert page.model.index(499).data(page.model.ReferenceRole)
    page.grid.setFixedWidth(700)
    qtbot.waitUntil(lambda: page.grid.viewport().width() >= 650)
    page.grid.doItemsLayout()
    qtbot.waitUntil(lambda: page.grid.visualRect(page.model.index(2)).y() == page.grid.visualRect(page.model.index(0)).y())


@pytest.mark.parametrize('angle', [90, -90, 180])
@pytest.mark.parametrize('choice', ['displayed', 'saved', 'cancel'])
def test_rotated_reference_recalculate_choices(alignment_desktop, qtbot, angle, choice):
    from orba.domain.alignment import wrap_angle
    desk, image, result = alignment_desktop
    page, presenter = desk.window.alignment_view, desk.alignment_presenter
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    reference_id = presenter.snapshot.collection.reference.candidate_id
    reference = page.model.alignments[reference_id]
    other_id = next(identity for identity in page.model.alignments if identity != reference_id)
    desk.presenter.select_candidate(other_id)
    idle(desk, qtbot)
    presenter.correct(17)
    idle(desk, qtbot)
    other_angle = page.model.alignments[other_id].final_angle
    desk.presenter.select_candidate(reference_id)
    idle(desk, qtbot)
    presenter.correct(reference.manual_correction+angle)
    idle(desk, qtbot)
    before = presenter.snapshot.collection
    shown = page.model.alignments[reference_id].final_angle
    assert page.reference_warning.isVisible()
    choices = []
    page.reference_orientation_choice = lambda: choices.append(True) or choice
    page.rerun_button.click()
    idle(desk, qtbot)
    after = presenter.snapshot.collection
    assert choices == [True]
    assert page.model.alignments[reference_id].final_angle == shown
    if choice == 'displayed':
        assert after.reference.angle == shown
        assert page.model.alignments[other_id].final_angle == pytest.approx(wrap_angle(other_angle+angle))
        assert not page.reference_warning.isVisible()
    else:
        assert after.reference == before.reference
        assert page.model.alignments[other_id].final_angle == pytest.approx(other_angle)
        assert page.reference_warning.isVisible()
    if choice == 'cancel':
        assert after == before
    assert ProjectAlignmentStore(desk.project_paths.database_path).snapshot(image.image_id, after.job_id).collection == after


@pytest.mark.parametrize('angle', [90, -90, 180])
def test_set_same_reference_uses_the_displayed_frame_policy(alignment_desktop, qtbot, angle):
    desk, _, _ = alignment_desktop
    page, presenter = desk.window.alignment_view, desk.alignment_presenter
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    reference_id = presenter.snapshot.collection.reference.candidate_id
    desk.presenter.select_candidate(reference_id)
    idle(desk, qtbot)
    presenter.correct(angle)
    idle(desk, qtbot)
    displayed = page.model.alignments[reference_id].final_angle
    confirmations = []
    page.confirm_reference_orientation = lambda: confirmations.append(True) or True
    page.set_reference_button.click()
    idle(desk, qtbot)
    assert confirmations == [True]
    assert presenter.snapshot.collection.reference.angle == displayed
    assert page.model.alignments[reference_id].final_angle == displayed
    assert not page.reference_warning.isVisible()


def test_reference_navigation_uses_shared_selection_and_updates_previews(alignment_desktop, qtbot):
    from PySide6.QtCore import Qt
    desk, _, _ = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    page = desk.window.alignment_view
    reference = page.collection.reference.candidate_id
    other = next(item.candidate_id for item in page.model.items if item.candidate_id != reference)
    desk.presenter.select_candidate(other)
    page.go_to_reference_button.click()
    idle(desk, qtbot)
    assert desk.presenter._selected_candidate_id == page.selected_id == reference
    assert page.grid.currentIndex().data(Qt.ItemDataRole.UserRole) == reference
    assert desk.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == reference
    assert page.original_preview.pixmap() and page.aligned_preview.pixmap()
    assert 'Reference' in page.details.text()
    assert page.grid.viewport().rect().intersects(page.grid.visualRect(page.grid.currentIndex()))


@pytest.mark.parametrize('quality,manual,label', [
    ('aligned', False, 'Aligned'), ('aligned', True, 'Adjusted'),
    ('ambiguous', False, 'Orientation uncertain'), ('needs_review', True, 'Adjusted — orientation uncertain'),
    ('unalignable', False, 'Not aligned'),
])
def test_gallery_status_and_reference_are_readable_without_internal_ids(qtbot, quality, manual, label):
    from PySide6.QtCore import Qt
    from orba.domain.alignment import AlignmentCollection, CandidateAlignment, ReferenceSnapshot
    from orba.presentation.desktop.alignment_view import AlignmentView
    from orba.presentation.desktop.view_models import SegmentationCandidateViewData
    page = AlignmentView()
    qtbot.addWidget(page)
    item = SegmentationCandidateViewData('fe1b1f68-hidden', 1, 'Candidate 1', '.9', '100', 'SAM', ((0, 0), (10, 0), (0, 10)))
    row = CandidateAlignment(item.candidate_id, 'job', (0, 0), quality=quality, manual_override=manual)
    collection = AlignmentCollection('job', '0'*64, 1, 'test', {},
        ReferenceSnapshot(item.candidate_id, item.contour_points, (0, 0), 0), 'automatic', 100, (row,))
    page.show_collection((item,), collection)
    page.select_candidate(item.candidate_id)
    index = page.model.index(0)
    for role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole):
        text = index.data(role)
        assert 'Candidate 1' in text and label in text and 'Reference' in text
        assert 'fe1b1f68' not in text
    assert index.data(page.model.ReferenceRole) is True
    assert index.data(Qt.ItemDataRole.UserRole) == item.candidate_id
    assert label in page.details.text() and 'fe1b1f68' not in page.details.text()
    assert page.reference_label.text() == 'Reference: Candidate 1'


@pytest.mark.parametrize("automatic_reflected", [False, True])
def test_mirror_rotation_reset_and_restart_preserve_selection_and_automatic_pose(alignment_desktop, qtbot, automatic_reflected):
    from dataclasses import replace
    from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
    desk, image, result = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1)
    idle(desk, qtbot)
    presenter, page = desk.alignment_presenter, desk.window.alignment_view
    identity = page.selected_id
    row = page.model.alignments[identity]
    automatic = replace(row, automatic_reflected=automatic_reflected, revision=row.revision+1)
    with presenter.service.store._session(write=True) as session:
        SqlAlchemyAlignmentRepository(session).save_alignment(automatic)
    job_id = page.collection.job_id
    presenter._loaded(presenter.service.load(image.image_id, job_id), automatic=False)
    idle(desk, qtbot)
    assert page.mirror_button.isEnabled()
    assert presenter._base and presenter._base[0] == identity
    original = page.aligned_preview.pixmap().toImage()
    for desired in (not automatic_reflected, automatic_reflected):
        before_image = page.aligned_preview.pixmap().toImage()
        previous_pose = page.model.alignments[identity]
        page.mirror_button.click()
        optimistic = page.model.alignments[identity]
        from orba.domain.alignment import wrap_angle
        assert optimistic.final_reflected == desired
        assert optimistic.final_angle == wrap_angle(-previous_pose.final_angle)
        assert optimistic.translation == previous_pose.translation
        assert page.fine.value() == pytest.approx(optimistic.manual_correction, abs=.05)
        assert page.selected_id == identity
        assert page.aligned_preview.pixmap().toImage() != before_image
        assert page.model.images[page.model.image_key(identity)].toImage() == page.aligned_preview.pixmap().toImage()
        assert not page.mirror_button.isEnabled()  # Saving blocks another correction.
        idle(desk, qtbot)
        assert page.model.alignments[identity].final_reflected == desired
    assert page.aligned_preview.pixmap().toImage() == original
    page.mirror_button.click(); idle(desk, qtbot)
    page.cw_button.click(); idle(desk, qtbot)
    page.fine.setValue(107); idle(desk, qtbot)
    adjusted = page.model.alignments[identity]
    assert adjusted.final_reflected != automatic_reflected and adjusted.manual_correction == 107
    assert 'Mirrored' in page.details.text() if adjusted.final_reflected else 'Adjusted' in page.details.text()
    assert 'Manual reflection' in page.details.toolTip()
    page.mirror_button.click(); idle(desk, qtbot)
    assert page.model.alignments[identity].final_angle == wrap_angle(-adjusted.final_angle)
    assert page.fine.value() == pytest.approx(page.model.alignments[identity].manual_correction, abs=.05)
    page.mirror_button.click(); idle(desk, qtbot)
    other = next(item.candidate_id for item in page.model.items if item.candidate_id != identity)
    desk.presenter.select_candidate(other); idle(desk, qtbot)
    desk.presenter.select_candidate(identity); idle(desk, qtbot)
    assert page.model.alignments[identity].effective_transform == adjusted.effective_transform
    assert page.model.images[page.model.image_key(identity)].toImage() == page.aligned_preview.pixmap().toImage()
    presenter.rerun('all'); idle(desk, qtbot)
    recalculated = page.model.alignments[identity]
    assert recalculated.final_angle == adjusted.final_angle
    assert recalculated.final_reflected == adjusted.final_reflected
    restored = ProjectAlignmentStore(presenter.service.store.path).snapshot(image.image_id, job_id)
    assert next(a for a in restored.collection.alignments if a.candidate_id == identity) == recalculated
    page.reset_button.click(); idle(desk, qtbot)
    reset = page.model.alignments[identity]
    assert not reset.manual_override and reset.manual_reflection_override is None
    assert reset.final_reflected == reset.automatic_reflected
    assert reset.final_angle == reset.automatic_angle
    assert page.selected_id == identity


def test_mirror_save_failure_restores_acknowledged_pose(alignment_desktop, qtbot, monkeypatch):
    desk, _, _ = alignment_desktop
    desk.window.center_tabs.setCurrentIndex(1); idle(desk, qtbot)
    page, presenter = desk.window.alignment_view, desk.alignment_presenter
    identity = page.selected_id
    before = page.model.alignments[identity]
    def fail(*args, **kwargs):
        raise ValueError('injected mirror save failure')
    monkeypatch.setattr(presenter.service, 'correction', fail)
    page.mirror_button.click(); idle(desk, qtbot)
    assert page.model.alignments[identity] == before
    assert page.selected_id == identity
    assert 'not saved' in page.status.text()
    assert page.mirror_button.isEnabled()


def test_mirror_disabled_without_a_usable_selected_preview(alignment_desktop, qtbot):
    from dataclasses import replace
    desk, _, _ = alignment_desktop
    page = desk.window.alignment_view
    assert not page.mirror_button.isEnabled()
    desk.window.center_tabs.setCurrentIndex(1); idle(desk, qtbot)
    identity = page.selected_id
    row = page.model.alignments[identity]
    for changes in ({'quality': 'unalignable'},):
        page.model.alignments[identity] = replace(row, **changes)
        page.update_controls()
        assert not page.mirror_button.isEnabled()
    page.model.alignments[identity] = row
    page.source_ready = False; page.update_controls()
    assert not page.mirror_button.isEnabled()
    page.source_ready = True
    page.select_candidate(None)
    assert not page.mirror_button.isEnabled()
