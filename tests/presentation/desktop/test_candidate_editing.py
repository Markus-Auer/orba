from dataclasses import replace
from pathlib import Path
import sqlite3
import threading

import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from orba.application.prepare_sam_input import PreparedSamInput, SamImageGeometry
from orba.application.sam_ports import (
    SamMaskCandidate, SamPointPrediction, SamSegmentationResponse, SamServerUnavailableError,
)
from orba.application.segmentation_ports import SamExemplarRefinementOutcome
from orba.domain.segmentation import SegmentationCandidate
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure import segmentation_strategy_factory
from orba.presentation.desktop import composition
from orba.presentation.desktop.view_models import SamConnectionViewData, SamConnectionState
from orba.presentation.desktop.main_window import MainWindow


RERUN_CONFIRMATION = MainWindow.confirm_segmentation_rerun


class PointGateway:
    calls = []
    gate = None
    entered = None
    fail = False

    def __init__(self, url):
        self.url = url

    def segment_points(self, prepared, points, *, multimask_output=True):
        self.calls.append((points, multimask_output, threading.get_ident()))
        if self.entered:
            self.entered.set()
        if self.gate:
            assert self.gate.wait(5)
        if self.fail:
            raise SamServerUnavailableError()
        return SamPointPrediction("point-test", (
            SamMaskCandidate(((40, 35), (48, 35), (48, 43), (40, 43)), 0.75, 81),
            SamMaskCandidate(((39, 34), (50, 34), (50, 45), (39, 45)), 0.95, 144),
        ), 1)


@pytest.fixture
def desktop(qapp, qtbot, tmp_path, monkeypatch):
    path = tmp_path / "project.sqlite3"
    source = tmp_path / "scan.png"
    Image.new("L", (128, 96), 120).save(source)
    upgrade_project_database(path)
    desk = composition.compose_desktop(qapp, database_path=path, artifact_root=tmp_path / "artifacts")
    qtbot.addWidget(desk.window)
    desk.window.show()
    assert desk.presenter.connect_to_path(path)
    desk.presenter.register_image_requested(str(source))
    desk.window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: desk.window.job_status_display.text() == "Analysis ready")
    PointGateway.calls = []
    PointGateway.fail = False
    PointGateway.gate = None
    PointGateway.entered = None
    monkeypatch.setattr(composition, "HttpSamGateway", PointGateway)
    state = SamConnectionViewData(SamConnectionState.CONNECTED, server_url="http://remote.test",
                                  model_name="point-test", point_prompts_version=1)
    desk.sam_connection_controller._connection = state
    desk.window.set_sam_connection(state)
    monkeypatch.setattr(desk.window, "confirm_candidate_overlap", lambda contour: True)
    monkeypatch.setattr(desk.window, "confirm_remove_candidate", lambda candidate: True)
    monkeypatch.setattr(desk.window, "confirm_discard_point_draft", lambda: True)
    try:
        yield desk
    finally:
        if PointGateway.gate:
            PointGateway.gate.set()
        qtbot.waitUntil(lambda: not desk.candidate_executor.is_active, timeout=6000)
        desk.presenter.cancel_points_requested()
        desk.shutdown()
        desk.window.close()


def start_points(desk, qtbot):
    desk.window.add_points_button.click()
    qtbot.waitUntil(lambda: desk.presenter._point_session is not None
                   and desk.presenter._point_session.prepared is not None)
    assert desk.window.image_view._point_mode


def click_point(desk, x=44, y=40, negative=False):
    view = desk.window.image_view
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ShiftModifier if negative else Qt.KeyboardModifier.NoModifier,
                     view.mapFromScene(QPointF(x, y)))


def test_sam3_exemplar_drawing_can_cancel_and_keep_candidate_selection(desktop, qtbot):
    desk = desktop
    window = desk.window
    view = window.image_view
    connection = SamConnectionViewData(
        SamConnectionState.CONNECTED, server_url="http://sam3.test", backend="sam3", exemplar_boxes_version=1,
    )
    window.set_sam_connection(connection)
    window.select_sam_strategy()
    assert not window.run_segmentation_button.isEnabled()
    assert not window.sam_point_grid_selector.isVisible()
    assert window.add_points_button.isEnabled()
    selected = view.selected_candidate_id
    window.draw_exemplar_button.click()
    origin = view.mapFromScene(QPointF(40, 35))
    view.wheelEvent(QWheelEvent(
        QPointF(origin), QPointF(view.viewport().mapToGlobal(origin)), QPoint(), QPoint(0, 360),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
    ))
    QTest.mousePress(view.viewport(), Qt.MouseButton.MiddleButton, pos=origin)
    QTest.mouseMove(view.viewport(), origin + QPoint(8, 6))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.MiddleButton, pos=origin + QPoint(8, 6))
    assert view.exemplar_box is None
    assert view.selected_candidate_id == selected

    start = view.mapFromScene(QPointF(56, 49))
    end = view.mapFromScene(QPointF(36, 31))
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.keyClick(view, Qt.Key.Key_Escape)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    assert not view.exemplar_drawing
    assert view.exemplar_box is None
    assert view.selected_candidate_id == selected

    window.draw_exemplar_button.click()
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    original = window.read_segmentation_run_configuration().sam_exemplar_box
    assert original == pytest.approx((36, 31, 56, 49), abs=1)
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    configuration = window.read_segmentation_run_configuration()
    assert configuration.sam_exemplar_box == original
    assert configuration.sam_exemplar_refinement.outcome is SamExemplarRefinementOutcome.NO_FOREGROUND
    assert window.statusBar().currentMessage() == "No clear DNAO found. Original box kept."
    assert window.run_segmentation_button.isEnabled()
    window.clear_exemplar_button.click()
    assert not window.run_segmentation_button.isEnabled()


def _draw_exemplar(window, start, end):
    window.draw_exemplar_button.click()
    _drag_box(window, start, end)


def _drag_box(window, start, end):
    view = window.image_view
    start = view.mapFromScene(QPointF(*start))
    end = view.mapFromScene(QPointF(*end))
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)


def _connect_sam3_corrections(desk):
    state = SamConnectionViewData(SamConnectionState.CONNECTED, server_url="http://sam3.test",
                                  backend="sam3", exemplar_boxes_version=1)
    desk.sam_connection_controller._connection = state
    desk.window.set_sam_connection(state)


def test_sam3_box_add_persists_only_matching_mask_and_keeps_exemplar(desktop, qtbot, monkeypatch):
    desk = desktop
    _connect_sam3_corrections(desk)
    calls = []

    class BoxGateway:
        def segment_exemplar(self, prepared, *, exemplar_box):
            calls.append((prepared, exemplar_box))
            return SamSegmentationResponse("sam3:sam3.1_multiplex", [
                SamMaskCandidate(((85, 40), (95, 40), (95, 50), (85, 50)), .99),
                SamMaskCandidate(((40, 35), (50, 35), (50, 45), (40, 45)), .8),
            ], {"model_provenance": {"backend": "sam3"}})

    monkeypatch.setattr(composition, "HttpSamGateway", lambda _url: BoxGateway())
    exemplar = (12, 12, 30, 30)
    class InitialSegmentationGateway:
        def segment_exemplar(self, prepared, *, exemplar_box):
            return SamSegmentationResponse("sam3:sam3.1_multiplex", [
                SamMaskCandidate(((14, 14), (26, 14), (26, 26), (14, 26)), .9, 169),
            ], {"model_provenance": {"backend": "sam3"}, "returned_mask_count": 1})

    monkeypatch.setattr(segmentation_strategy_factory, "HttpSamGateway", lambda _url: InitialSegmentationGateway())
    monkeypatch.setattr(desk.window, "confirm_segmentation_rerun", lambda _count: True)
    previous_job_id = desk.presenter._current_segmentation_result.job.job_id
    desk.window.select_sam_strategy()
    desk.window.show_sam_exemplar(exemplar)
    desk.window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: desk.presenter._current_segmentation_result.job.job_id != previous_job_id)
    original = desk.presenter._current_segmentation_result
    assert original.settings["sam_result"]["backend"] == "sam3"
    desk.window.add_points_button.click()
    qtbot.waitUntil(lambda: desk.window.image_view.correction_box_drawing)
    _drag_box(desk.window, (39, 34), (52, 47))
    qtbot.waitUntil(lambda: len(desk.presenter._current_candidate_ids) == len(original.candidates) + 1)
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert len(calls) == 1
    assert (calls[0][0].prepared_width_px, calls[0][0].prepared_height_px) == (128, 96)
    result = desk.presenter._active_project.get_segmentation_result(original.job.job_id)
    added, = [candidate for candidate in result.candidates if candidate.source == "sam_box"]
    assert added.contour_points[0] == (40, 35)
    correction = result.settings["candidate_corrections_v1"][added.candidate_id]
    assert correction["prompt_type"] == "exemplar_box"
    assert correction["model_provenance"]["backend"] == "sam3"
    assert result.settings["sam_result"] == original.settings["sam_result"]
    assert desk.window.image_view.exemplar_box == exemplar
    QTest.keyClick(desk.window.image_view, Qt.Key.Key_Escape)
    assert desk.presenter._point_session is None
    assert not desk.window.image_view.correction_box_drawing


@pytest.mark.parametrize("fail_second", [False, True])
def test_sam3_box_split_uses_existing_atomic_replacement(desktop, qtbot, monkeypatch, fail_second):
    desk = desktop
    _connect_sam3_corrections(desk)
    original = desk.presenter._current_segmentation_result
    parent = next(c for c in original.candidates if c.candidate_id == desk.presenter._selected_candidate_id)
    masks = SplitGateway(parent).contours
    calls = []

    class BoxGateway:
        def segment_exemplar(self, prepared, *, exemplar_box):
            calls.append(exemplar_box)
            found = [] if fail_second and len(calls) == 2 else [SamMaskCandidate(contour, .8) for contour in masks]
            return SamSegmentationResponse("sam3:sam3.1_multiplex", found, {"model_provenance": {"backend": "sam3"}})

    monkeypatch.setattr(composition, "HttpSamGateway", lambda _url: BoxGateway())
    desk.window.split_candidate_button.click()
    qtbot.waitUntil(lambda: desk.window.image_view.correction_box_drawing)
    for contour in masks:
        xs, ys = zip(*contour)
        _drag_box(desk.window, (min(xs), min(ys)), (max(xs)+1, max(ys)+1))
    wait_split_finished(desk, qtbot)
    assert len(calls) == 2
    assert not desk.window.image_view.correction_box_drawing
    result = desk.presenter._active_project.get_segmentation_result(original.job.job_id)
    if fail_second:
        assert result.candidates == original.candidates
        assert result.settings == original.settings
    else:
        assert parent.candidate_id not in {candidate.candidate_id for candidate in result.candidates}
        assert len(result.candidates) == len(original.candidates) + 1
        correction, = result.settings["candidate_corrections_v1"].values()
        assert correction["prompt_type"] == "exemplar_box"
        assert all(child["model_provenance"]["backend"] == "sam3" for child in correction["children"])


def test_sam3_refines_new_draws_and_preserves_original_after_reload(desktop, qtbot, tmp_path, monkeypatch):
    desk = desktop
    window = desk.window
    calls = []

    class ExemplarGateway:
        def __init__(self, _url):
            pass

        def segment_exemplar(self, prepared, *, exemplar_box):
            calls.append((prepared.geometry, prepared.rgb_bytes, exemplar_box))
            return SamSegmentationResponse(
                "sam3:test", [], {"model_provenance": {"backend": "sam3"}},
            )

    source = tmp_path / "offset-scan.png"
    image = Image.new("RGBA", (144, 112))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 135, 103), fill=(40, 40, 40, 255))
    draw.rectangle((50, 37, 79, 63), fill=(150, 150, 150, 255))
    image.save(source)
    desk.presenter.register_image_requested(str(source))
    assert desk.presenter._current_segmentation_result is None
    state = SamConnectionViewData(
        SamConnectionState.CONNECTED, server_url="http://sam3.test", backend="sam3", exemplar_boxes_version=1,
    )
    desk.sam_connection_controller._connection = state
    window.set_sam_connection(state)
    window.select_sam_strategy()
    monkeypatch.setattr(segmentation_strategy_factory, "HttpSamGateway", ExemplarGateway)
    monkeypatch.setattr(window, "confirm_segmentation_rerun", lambda _count: True)
    originals = []
    window.image_view.exemplar_drawn.connect(originals.append)

    _draw_exemplar(window, (35, 25), (97, 80))
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    first = window.image_view.exemplar_box
    assert first == (48, 35, 82, 66)
    assert window.restore_original_exemplar_button.isEnabled()
    assert desk.presenter._current_segmentation_result is None
    with sqlite3.connect(desk.default_database_path) as db:
        assert db.execute("SELECT COUNT(*) FROM segmentation_jobs").fetchone()[0] == 1
    assert not calls

    _draw_exemplar(window, (39, 21), (94, 78))
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert len(originals) == 2 and originals[1] != originals[0]
    assert window.image_view.exemplar_box == first
    assert not calls

    window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: desk.presenter._current_segmentation_result is not None)
    job = desk.presenter._current_segmentation_result
    metadata = job.settings["sam_exemplar"]
    geometry, rgb, prepared_box = calls[0]
    assert (geometry.roi_x_px, geometry.roi_y_px, geometry.prepared_width_px, geometry.prepared_height_px) == (
        8, 8, 128, 96,
    )
    assert len(rgb) == 128 * 96 * 3
    assert prepared_box == (40, 27, 74, 58)
    assert metadata["source_box_xyxy"] == list(first)
    assert metadata["prepared_box_xyxy"] == list(prepared_box)
    assert metadata["refinement"]["original_box_xyxy"] == list(originals[1])
    assert metadata["refinement"]["refined_box_xyxy"] == list(first)
    assert metadata["refinement"]["applied"] is True
    assert metadata["refinement"]["version"] == 1
    assert metadata["refinement"]["parameters"]["padding_px"] == 2

    roi = window.afm_scan_region_selector
    roi.setCurrentIndex(roi.findData("full_image"))
    assert window.image_view.exemplar_box is None
    roi.setCurrentIndex(roi.findData("automatic"))
    assert window.image_view.exemplar_box == first
    assert window.restore_original_exemplar_button.isEnabled()
    assert not desk.candidate_executor.is_active
    window.restore_original_exemplar_button.click()
    assert window.image_view.exemplar_box == originals[1]
    assert window.statusBar().currentMessage() == "Original exemplar restored."
    assert not desk.candidate_executor.is_active
    assert len(calls) == 1

    window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: desk.presenter._current_segmentation_result.job.job_id != job.job.job_id)
    metadata = desk.presenter._current_segmentation_result.settings["sam_exemplar"]
    assert metadata["refinement"]["applied"] is False
    assert metadata["source_box_xyxy"] == list(originals[1])
    assert len(calls) == 2
    assert calls[1][1] == rgb
    assert calls[1][2] == geometry.map_exemplar_to_prepared(originals[1])


def test_sam3_ignores_refinement_from_a_previous_scan_mode(desktop, qtbot, monkeypatch):
    desk = desktop
    window = desk.window
    window.set_sam_connection(SamConnectionViewData(
        SamConnectionState.CONNECTED, server_url="http://sam3.test", backend="sam3", exemplar_boxes_version=1,
    ))
    window.select_sam_strategy()
    project = desk.presenter._active_project
    refine = project.refine_sam_exemplar
    gate = threading.Event()

    def blocked_refinement(*args):
        assert gate.wait(5)
        return refine(*args)

    monkeypatch.setattr(project, "refine_sam_exemplar", blocked_refinement)
    _draw_exemplar(window, (25, 20), (75, 65))
    try:
        assert desk.candidate_executor.is_active
        assert not window.run_segmentation_button.isEnabled()
        roi = window.afm_scan_region_selector
        roi.setCurrentIndex(roi.findData("full_image"))
        roi.setCurrentIndex(roi.findData("automatic"))
        assert window.image_view.exemplar_box is None
    finally:
        gate.set()
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert window.image_view.exemplar_box is None
    assert "Original box kept" not in window.statusBar().currentMessage()
    assert not window.run_segmentation_button.isEnabled()


def test_sam3_job_restores_exemplar_and_keeps_sam2_correction_provenance(desktop, qtbot, monkeypatch, caplog):
    desk = desktop
    window = desk.window
    caplog.set_level("INFO")
    calls = []

    class ExemplarGateway:
        def __init__(self, _url):
            pass

        def segment_exemplar(self, prepared, *, exemplar_box):
            calls.append((prepared.prepared_width_px, prepared.prepared_height_px, exemplar_box))
            return SamSegmentationResponse(
                "sam3:sam3.1_multiplex",
                [
                    SamMaskCandidate(((6, 6), (19, 6), (19, 19), (6, 19)), 0.9, 196),
                    SamMaskCandidate(((1, 1), (2, 1), (2, 2), (1, 2)), 0.8, 1),
                ],
                {"model_provenance": {"backend": "sam3"}, "returned_mask_count": 3},
            )

    class Sam2Gateway(PointGateway):
        def segment_points(self, *args, **kwargs):
            response = super().segment_points(*args, **kwargs)
            return replace(response, model_name="sam2:hiera_l", model_provenance={"backend": "sam2"})

    def connect(state):
        desk.sam_connection_controller._connection = state
        window.set_sam_connection(state)
        window.select_sam_strategy()

    sam3_state = SamConnectionViewData(
        SamConnectionState.CONNECTED, server_url="http://sam3.test", backend="sam3", exemplar_boxes_version=1,
    )
    monkeypatch.setattr(segmentation_strategy_factory, "HttpSamGateway", ExemplarGateway)
    monkeypatch.setattr(window, "confirm_segmentation_rerun", lambda _count: True)
    connect(sam3_state)
    box = (34, 30, 55, 53)
    window.show_sam_exemplar(box)
    original_job = desk.presenter._current_segmentation_result.job.job_id
    window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: desk.presenter._current_segmentation_result.job.job_id != original_job)
    qtbot.waitUntil(lambda: not desk.segmentation_executor.is_active)
    result = desk.presenter._current_segmentation_result
    assert calls == [(128, 96, box)]
    assert result.settings["sam_exemplar"]["source_box_xyxy"] == list(box)
    assert result.settings["sam_result"]["backend"] == "sam3"
    assert "returned=3 converted=2 rejected_by_client_filter=1" in caplog.text
    assert len(result.candidates) == 1

    monkeypatch.setattr(composition, "HttpSamGateway", Sam2Gateway)
    connect(SamConnectionViewData(
        SamConnectionState.CONNECTED, server_url="http://sam2.test", backend="sam2", point_prompts_version=1,
    ))
    start_points(desk, qtbot)
    click_point(desk)
    qtbot.waitUntil(lambda: len(desk.presenter._current_segmentation_result.candidates) == 2)
    corrected = desk.presenter._current_segmentation_result
    assert corrected.job.job_id == result.job.job_id
    assert corrected.settings["sam_result"] == result.settings["sam_result"]
    correction, = corrected.settings["candidate_corrections_v1"].values()
    assert correction["model_provenance"]["backend"] == "sam2"

    desk.presenter.cancel_points_requested()
    window.strategy_selector.setCurrentIndex(window.strategy_selector.findData("mock"))
    window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: desk.presenter._current_segmentation_result.job.job_id != result.job.job_id)
    qtbot.waitUntil(lambda: not desk.segmentation_executor.is_active)
    connect(sam3_state)
    assert window.image_view.exemplar_box == box
    window.afm_scan_region_selector.setCurrentIndex(window.afm_scan_region_selector.findData("full_image"))
    assert window.image_view.exemplar_box is None
    window.afm_scan_region_selector.setCurrentIndex(window.afm_scan_region_selector.findData("automatic"))
    assert window.image_view.exemplar_box == box
    source = desk.presenter._selected_source_path
    Image.new("L", (128, 96), 90).save(source)
    window.show_source_image(source)
    assert window.image_view.exemplar_box is None


def test_add_dnao_toggle_click_exits_point_mode(desktop, qtbot):
    desk = desktop
    original_ids = desk.presenter._current_candidate_ids
    start_points(desk, qtbot)
    assert desk.window.add_points_button.isChecked()
    assert desk.window.add_points_button.isEnabled()

    desk.window.add_points_button.click()

    assert desk.presenter._point_session is None
    assert not desk.window.add_points_button.isChecked()
    assert not desk.window.image_view._point_mode
    assert desk.presenter._current_candidate_ids == original_ids
    assert not PointGateway.calls
    start_points(desk, qtbot)
    assert desk.window.add_points_button.isChecked()


def test_add_dnao_toggle_shortcut_and_escape(desktop, qtbot):
    desk = desktop
    desk.window.activateWindow()
    desk.window.image_view.setFocus()
    qtbot.waitUntil(desk.window.isActiveWindow)
    QTest.keyClick(desk.window.image_view, Qt.Key.Key_A)
    qtbot.waitUntil(lambda: desk.presenter._point_session is not None
                   and desk.presenter._point_session.prepared is not None)
    assert desk.window.add_points_button.isChecked()

    QTest.keyClick(desk.window.image_view, Qt.Key.Key_A)
    qtbot.waitUntil(lambda: desk.presenter._point_session is None)
    assert not desk.window.add_points_button.isChecked()
    assert not desk.window.image_view._point_mode

    start_points(desk, qtbot)
    QTest.keyClick(desk.window.image_view, Qt.Key.Key_Escape)
    assert desk.presenter._point_session is None
    assert not desk.window.add_points_button.isChecked()


def test_add_dnao_toggle_stays_active_for_successive_automatic_saves(desktop, qtbot):
    desk = desktop
    original_count = len(desk.presenter._current_candidate_ids)
    start_points(desk, qtbot)
    click_point(desk)
    qtbot.waitUntil(lambda: len(desk.presenter._current_candidate_ids) == original_count + 1)

    assert desk.presenter._point_session is not None
    assert desk.window.add_points_button.isChecked()
    assert desk.window.add_points_button.isEnabled()
    assert desk.window.image_view._point_mode

    click_point(desk)
    qtbot.waitUntil(lambda: len(desk.presenter._current_candidate_ids) == original_count + 2)
    assert desk.window.add_points_button.isChecked()
    assert desk.window.image_view._point_mode
    assert len(PointGateway.calls) == 2
    assert all(len(points) == 1 for points, _, _ in PointGateway.calls)

    desk.window.add_points_button.click()
    assert desk.presenter._point_session is None
    assert not desk.window.add_points_button.isChecked()
    assert not desk.window.image_view._point_mode


def test_add_dnao_toggle_waits_for_prediction_before_exiting(desktop, qtbot):
    desk = desktop
    start_points(desk, qtbot)
    PointGateway.gate = threading.Event()
    PointGateway.entered = threading.Event()
    PointGateway.fail = True
    click_point(desk)
    qtbot.waitUntil(PointGateway.entered.is_set)
    assert desk.window.add_points_button.isChecked()
    assert not desk.window.add_points_button.isEnabled()
    desk.window.add_points_button.click()
    assert desk.presenter._point_session is not None

    PointGateway.gate.set()
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert desk.window.add_points_button.isChecked()
    assert desk.window.add_points_button.isEnabled()
    desk.window.add_points_button.click()
    assert desk.presenter._point_session is None
    assert not desk.window.add_points_button.isChecked()


def test_add_dnao_toggle_stays_unchecked_when_start_is_rejected(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.add_points_button.setEnabled(True)
    with qtbot.waitSignal(window.add_points_requested):
        window.add_points_button.click()
    assert not window.add_points_button.isChecked()
    assert not window.image_view._point_mode


def test_desktop_automatic_add_remove_restart_and_export(desktop, qapp, qtbot, tmp_path, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    source = Path(desk.presenter._selected_source_path)
    original_bytes = source.read_bytes()
    start_points(desk, qtbot)
    click_point(desk)
    qtbot.waitUntil(lambda: len(desk.presenter._current_candidate_ids) == len(original.candidates) + 1
                   and not desk.candidate_executor.is_active)
    assert PointGateway.calls[0][2] != threading.get_ident()
    expected = next(c for c in desk.presenter._current_segmentation_result.candidates
                    if c.candidate_id not in {old.candidate_id for old in original.candidates})
    assert expected.confidence == .95
    assert desk.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == expected.candidate_id
    current = desk.presenter._current_segmentation_result
    persisted = next(c for c in current.candidates if c.candidate_id == expected.candidate_id)
    assert persisted.contour_points == expected.contour_points
    assert persisted.confidence == expected.confidence
    assert current.job.job_id == original.job.job_id
    assert current.job.visualization_path is None
    assert {key: current.settings[key] for key in original.settings} == original.settings
    meta = current.settings["point_prompt_candidates"][expected.candidate_id]
    assert meta["proposal_index"] == 1 and "prepared_points" not in meta
    assert persisted.source == "sam_points"
    desk.window.cancel_points_button.click()
    output = tmp_path / "overlay.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), "PNG images"))
    desk.window.save_overlay_image_button.click()
    qtbot.waitUntil(lambda: output.is_file() and not desk.candidate_executor.is_active)
    assert Image.open(output).size == Image.open(source).size
    assert source.read_bytes() == original_bytes
    # A fresh desktop also restores the addition before it is removed.
    added = composition.compose_desktop(qapp, database_path=desk.project_paths.database_path,
                                       artifact_root=desk.project_paths.artifact_root)
    qtbot.addWidget(added.window)
    try:
        assert added.attempt_default_project_connection()
        added.presenter.image_selected(original.job.image_id)
        assert expected.candidate_id in added.presenter._current_candidate_ids
        assert added.window.candidate_count_display.text() == str(len(original.candidates) + 1)
    finally:
        added.shutdown()
        added.window.close()
    # Offline edits retain the same job and actual candidate count.
    desk.window.set_sam_connection(SamConnectionViewData(SamConnectionState.DISCONNECTED))
    assert not desk.window.add_points_button.isEnabled()
    desk.window.remove_candidate_button.click()
    qtbot.waitUntil(lambda: desk.window.candidate_count_display.text() == str(len(original.candidates)))
    assert expected.candidate_id not in desk.presenter._current_candidate_ids
    with sqlite3.connect(desk.project_paths.database_path) as raw:
        assert raw.execute("select count(*) from segmentation_jobs").fetchone()[0] == 1
        assert raw.execute("select version_num from alembic_version").fetchone()[0] == "0009_automatic_occupancy"
    reopened = composition.compose_desktop(qapp, database_path=desk.project_paths.database_path,
                                           artifact_root=desk.project_paths.artifact_root)
    qtbot.addWidget(reopened.window)
    try:
        assert reopened.attempt_default_project_connection()
        reopened.presenter.image_selected(original.job.image_id)
        assert expected.candidate_id not in reopened.presenter._current_candidate_ids
        assert reopened.window.candidate_count_display.text() == str(len(original.candidates))
    finally:
        reopened.shutdown()
        reopened.window.close()


def test_refinement_coalesces_and_cancel_ignores_late_response(desktop, qtbot):
    desk = desktop
    start_points(desk, qtbot)
    initial_count = desk.window.candidate_count_display.text()
    PointGateway.gate = threading.Event()
    PointGateway.entered = threading.Event()
    click_point(desk)
    qtbot.waitUntil(PointGateway.entered.is_set)
    click_point(desk, 54, 42, negative=True)
    assert not desk.window.accept_points_button.isEnabled()
    PointGateway.gate.set()
    qtbot.waitUntil(lambda: int(desk.window.candidate_count_display.text()) == int(initial_count) + 1
                   and not desk.candidate_executor.is_active)
    assert len(PointGateway.calls) == 2
    assert [p.label for p in PointGateway.calls[-1][0]] == [1, 0]
    assert not PointGateway.calls[-1][1]
    PointGateway.gate.clear()
    PointGateway.entered.clear()
    click_point(desk, 43, 41)
    qtbot.waitUntil(PointGateway.entered.is_set)
    desk.window.cancel_points_button.click()
    assert desk.presenter._point_session is None
    PointGateway.gate.set()
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert not desk.window.point_group.isVisible()
    assert desk.window.candidate_count_display.text() == str(int(initial_count) + 1)


def test_failure_preserves_prompts_and_existing_candidates(desktop, qtbot):
    desk = desktop
    start_points(desk, qtbot)
    before = desk.presenter._current_candidate_ids
    PointGateway.fail = True
    click_point(desk)
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert len(desk.presenter._point_session.points) == 1
    assert desk.presenter._current_candidate_ids == before
    assert not desk.window.accept_points_button.isEnabled()
    PointGateway.fail = False
    desk.window.retry_points_button.click()
    qtbot.waitUntil(lambda: len(desk.presenter._current_candidate_ids) == len(before) + 1
                   and not desk.candidate_executor.is_active)
    assert len(PointGateway.calls) == 2
    desk.window.clear_prompts_button.click()
    assert not desk.presenter._point_session.points
    assert not desk.window.accept_points_button.isEnabled()


def test_general_rerun_confirmation_cancels_without_new_job(desktop, monkeypatch):
    desk = desktop
    warnings = []
    monkeypatch.setattr(desk.window, "confirm_segmentation_rerun", lambda count: warnings.append(count) or False)
    # The selected strategy remains explicit mock; confirmation applies to every rerun.
    before = desk.presenter._current_segmentation_result
    desk.window.run_segmentation_button.click()
    assert warnings == [0]
    assert not desk.segmentation_executor.is_active
    assert desk.presenter._current_segmentation_result == before


def test_new_job_warning_counts_persisted_point_candidates(desktop, qtbot, monkeypatch):
    desk = desktop
    start_points(desk, qtbot)
    click_point(desk)
    qtbot.waitUntil(lambda: bool(desk.presenter._current_segmentation_result.settings.get("point_prompt_candidates"))
                   and not desk.candidate_executor.is_active)
    desk.window.cancel_points_button.click()
    warnings = []
    assert desk.presenter._point_session is None
    assert desk.window.run_segmentation_button.isEnabled()
    monkeypatch.setattr(desk.window, "confirm_segmentation_rerun", lambda count: warnings.append(count) or True)
    old = desk.presenter._current_segmentation_result
    desk.window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: not desk.segmentation_executor.is_active)
    assert warnings == [1]
    new = desk.presenter._current_segmentation_result
    assert new.job.job_id != old.job.job_id
    assert all(c.source != "sam_points" for c in new.candidates)
    stored = desk.presenter._active_project.get_segmentation_result(old.job.job_id)
    assert any(c.source == "sam_points" for c in stored.candidates)


def test_empty_collection_accepts_points_and_keyboard_removal_is_scoped(desktop, qtbot):
    desk = desktop
    desk.window.activateWindow()
    while desk.presenter._current_candidate_ids:
        desk.window.candidate_list.setFocus()
        QTest.keyClick(desk.window.candidate_list, Qt.Key.Key_Delete)
        qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert desk.window.candidate_count_display.text() == "0"
    assert desk.window.add_points_button.isEnabled()
    start_points(desk, qtbot)
    PointGateway.gate = threading.Event()
    PointGateway.entered = threading.Event()
    click_point(desk)
    qtbot.waitUntil(PointGateway.entered.is_set)
    desk.window.image_view.setFocus()
    QTest.keyClick(desk.window.image_view, Qt.Key.Key_Delete)
    assert desk.window.candidate_count_display.text() == "0"
    PointGateway.gate.set()
    qtbot.waitUntil(lambda: desk.window.candidate_count_display.text() == "1")


def test_image_switch_can_preserve_or_discard_draft(desktop, qtbot, tmp_path, monkeypatch):
    desk = desktop
    original_image_id = desk.presenter._selected_image_id
    other = tmp_path / "other.png"
    Image.new("L", (128, 96), 90).save(other)
    desk.presenter.register_image_requested(str(other))
    other_id = desk.presenter._selected_image_id
    desk.window.select_registered_image(original_image_id)
    start_points(desk, qtbot)
    PointGateway.fail = True
    click_point(desk)
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    monkeypatch.setattr(desk.window, "confirm_discard_point_draft", lambda: False)
    desk.window.select_registered_image(other_id)
    assert desk.presenter._selected_image_id == original_image_id
    assert desk.presenter._point_session.points
    monkeypatch.setattr(desk.window, "confirm_discard_point_draft", lambda: True)
    desk.window.select_registered_image(other_id)
    assert desk.presenter._selected_image_id == other_id
    assert desk.presenter._point_session is None
    assert not desk.window.image_view._draft_items


def test_opaque_scan_can_explicitly_prepare_full_image(desktop, qtbot, tmp_path):
    desk = desktop
    opaque = tmp_path / "opaque.png"
    Image.new("RGB", (128, 96), (100, 70, 30)).save(opaque)
    desk.presenter.register_image_requested(str(opaque))
    desk.window.run_segmentation_button.click()
    qtbot.waitUntil(lambda: not desk.segmentation_executor.is_active)
    desk.window.add_points_button.click()
    qtbot.waitUntil(lambda: not desk.candidate_executor.is_active)
    assert desk.presenter._point_session.prepared is None
    desk.window.point_roi_selector.setCurrentIndex(1)
    qtbot.waitUntil(lambda: desk.presenter._point_session.prepared is not None)
    before = len(desk.presenter._current_candidate_ids)
    click_point(desk)
    qtbot.waitUntil(lambda: len(desk.presenter._current_candidate_ids) == before + 1
                   and not desk.candidate_executor.is_active)
    metadata = desk.presenter._current_segmentation_result.settings["point_prompt_candidates"]
    assert next(iter(metadata.values()))["preprocessing"]["roi_mode"] == "full_image"


def test_rerun_dialog_explains_removals_and_defaults_to_cancel(desktop, monkeypatch):
    arguments = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: arguments.append(args) or QMessageBox.StandardButton.Cancel)
    assert not RERUN_CONFIRMATION(desktop.window, 2)
    message = arguments[0][2]
    assert "Additions and removals" in message
    assert "newest completed result" in message
    assert "2 candidate(s)" in message
    assert arguments[0][-1] == QMessageBox.StandardButton.Cancel


def test_candidate_removal_saves_without_confirmation(desktop, qtbot, monkeypatch):
    before = desktop.presenter._current_segmentation_result
    monkeypatch.setattr(desktop.window, "confirm_remove_candidate",
                        lambda _: pytest.fail("Removal no longer asks for confirmation"))
    desktop.window.remove_candidate_button.click()
    qtbot.waitUntil(lambda: not desktop.candidate_executor.is_active)
    assert len(desktop.presenter._current_candidate_ids) == len(before.candidates) - 1


def test_point_failure_notice_and_cancel_preserve_candidates(desktop, qtbot, monkeypatch):
    from orba.application.sam_ports import SamServerTimeoutError
    desk = desktop
    original = desk.presenter._current_segmentation_result
    start_points(desk, qtbot)
    def fail(*_a, **_k):
        raise SamServerTimeoutError()
    monkeypatch.setattr(desk.presenter._active_project, 'predict_points', fail)
    click_point(desk)
    qtbot.waitUntil(lambda: desk.window.segmentation_notice.notice is not None)
    notice = desk.window.segmentation_notice.notice
    assert notice.severity == 'error' and notice.title == 'SAM point preview failed'
    assert 'still be running' in notice.message
    assert notice.action == 'connect'
    desk.window.cancel_points_button.click()
    assert desk.window.segmentation_notice.notice is None
    assert desk.presenter._current_segmentation_result == original
    assert 'cancelled' in desk.window.statusBar().currentMessage()


def test_point_controls_fit_compact_window_without_overriding_splitter(desktop, qtbot):
    from PySide6.QtWidgets import QApplication
    desk = desktop
    desk.window.resize(1000, 650)
    QApplication.processEvents()
    chosen = desk.window.main_splitter.sizes()
    start_points(desk, qtbot)
    QApplication.processEvents()
    assert desk.window.size().toTuple() == (1000, 650)
    assert desk.window.main_splitter.sizes() == pytest.approx(chosen, abs=2)
    assert desk.window.main_splitter.widget(2).horizontalScrollBar().maximum() == 0
    assert desk.window.image_view.viewport().height() > 150


class SplitGateway:
    """Real application split orchestration with deterministic multimask responses."""
    def __init__(self, parent):
        self.calls = []
        self.gate = None
        self.entered = threading.Event()
        self.fail = False
        self.duplicates = False
        self.fragment = False
        xs, ys = zip(*parent.contour_points)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        middle = (left+right)//2
        self.contours = (((left, top), (middle, top), (middle, bottom), (left, bottom)),
                         ((middle+1, top), (right, top), (right, bottom), (middle+1, bottom)))
        self.parent_contour = parent.contour_points
        self.anchors = ((left+(right-left)*.25, (top+bottom)/2),
                        (left+(right-left)*.75, (top+bottom)/2))

    def segment_points(self, prepared, points, *, multimask_output=True):
        index = len(self.calls) % 2
        self.calls.append((points, multimask_output, threading.get_ident()))
        self.entered.set()
        if self.gate:
            assert self.gate.wait(5)
        if self.fail:
            raise SamServerUnavailableError()
        contour = self.parent_contour if self.duplicates else self.contours[index]
        geometry = prepared.geometry
        def to_prepared(source_contour):
            return tuple(tuple(round(v) for v in geometry.map_point_to_prepared(point))
                         for point in source_contour)
        contour = to_prepared(contour)
        if self.fragment and index == 1:
            x, y = int(points[0].x), int(points[0].y)
            contour = ((x, y), (x+1, y), (x+1, y+1), (x, y+1))
        return SamPointPrediction("unlisted-model", (
            SamMaskCandidate(to_prepared(self.parent_contour), .99), SamMaskCandidate(contour, .2)), 0,
            ("Only the largest exterior contour is represented; holes or disconnected regions are omitted.",))


def configure_split(desk, monkeypatch):
    selected = next(c for c in desk.presenter._current_segmentation_result.candidates
                    if c.candidate_id == desk.presenter._selected_candidate_id)
    gateway = SplitGateway(selected)
    monkeypatch.setattr(composition, "HttpSamGateway", lambda url: gateway)
    return gateway


def start_split(desk, qtbot):
    desk.window.split_candidate_button.click()
    qtbot.waitUntil(lambda: desk.window.image_view._point_mode)


def place_split_points(desk, qtbot, gateway):
    start_split(desk, qtbot)
    for anchor in gateway.anchors:
        click_point(desk, *anchor)


def split_markers(view):
    return [label for item in view._draft_items for label in item.childItems()]


def wait_split_finished(desk, qtbot):
    qtbot.waitUntil(lambda: desk.presenter._split_session is None and not desk.candidate_executor.is_active)
    assert not desk.window.split_progress.isVisible()
    assert not desk.window.cancel_split_button.isVisible()
    assert not desk.window.image_view._point_mode
    assert not desk.window.image_view._draft_items
    assert not desk.presenter._busy


def test_split_two_clicks_save_without_confirmation_and_refresh_selection(desktop, qtbot, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    parent_id = desk.presenter._selected_candidate_id
    source = Path(desk.presenter._selected_source_path)
    before_source = source.read_bytes()
    gateway = configure_split(desk, monkeypatch)
    for name in ("question", "warning"):
        monkeypatch.setattr(QMessageBox, name, lambda *_: pytest.fail("No split confirmation"))
    start_split(desk, qtbot)
    assert "first DNAO" in desk.window.statusBar().currentMessage()
    assert not gateway.calls
    first, second = gateway.anchors
    click_point(desk, *first, negative=True)
    assert [label.text() for label in split_markers(desk.window.image_view)] == ["1"]
    assert "second DNAO" in desk.window.statusBar().currentMessage()
    assert not gateway.calls
    click_point(desk, *second)
    wait_split_finished(desk, qtbot)
    assert len(desk.presenter._current_candidate_ids) == len(original.candidates)+1
    assert parent_id not in desk.presenter._current_candidate_ids
    correction = next(iter(desk.presenter._current_segmentation_result.settings["candidate_corrections_v1"].values()))
    assert correction["acceptance_mode"] == "automatic"
    assert correction["method"] == "manual"
    assert correction["policy_version"] == "manual-v1"
    assert correction["validation"]["metrics"]["minimum_child_area_px"] == 5
    first, second = correction["anchors"]
    assert [[(p.x, p.y, p.label) for p in points] for points, _, _ in gateway.calls] == [
        [(*first, 1), (*second, 0)], [(*second, 1), (*first, 0)],
    ]
    assert desk.presenter._selected_candidate_id == correction["child_candidate_ids"][0]
    assert desk.window.image_view.selected_candidate_id == desk.presenter._selected_candidate_id
    assert set(desk.window.image_view._candidate_items) == set(desk.presenter._current_candidate_ids)
    assert desk.window.statusBar().currentMessage() == "DNAO split into 2 candidates"
    assert source.read_bytes() == before_source
    assert len(gateway.calls) == 2
    assert all(c[1] and c[2] != threading.get_ident() for c in gateway.calls)
    for name in ("accept_split_button", "refine_split_button", "change_split_seeds_button", "split_toolbar"):
        assert not hasattr(desk.window, name)


def test_split_preparation_failure_preserves_parent_without_contacting_sam(desktop, qtbot, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    gateway = configure_split(desk, monkeypatch)
    def fail_preparation(*args):
        raise ValueError("No scan region")
    monkeypatch.setattr(desk.presenter._active_project, "prepare_point_input", fail_preparation)
    desk.window.split_candidate_button.click()
    wait_split_finished(desk, qtbot)
    assert gateway.calls == []
    assert desk.presenter._current_segmentation_result == original
    assert "unchanged" in desk.window.statusBar().currentMessage()


@pytest.mark.parametrize("failure", ["duplicates", "fragment", "service"])
def test_failed_split_preserves_parent_and_collection(desktop, qtbot, monkeypatch, failure):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    selected = desk.presenter._selected_candidate_id
    gateway = configure_split(desk, monkeypatch)
    gateway.duplicates = failure == "duplicates"
    gateway.fragment = failure == "fragment"
    gateway.fail = failure == "service"
    place_split_points(desk, qtbot, gateway)
    wait_split_finished(desk, qtbot)
    assert desk.presenter._current_segmentation_result == original
    assert desk.presenter._selected_candidate_id == selected
    assert "unchanged" in desk.window.statusBar().currentMessage()
    assert not desk.window.segmentation_notice.isVisible()


@pytest.mark.parametrize("failure", [False, True])
def test_split_cancel_ignores_late_success_and_failure(desktop, qtbot, monkeypatch, failure):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    gateway = configure_split(desk, monkeypatch)
    gateway.gate = threading.Event()
    gateway.fail = failure
    place_split_points(desk, qtbot, gateway)
    qtbot.waitUntil(gateway.entered.is_set)
    assert desk.window.cancel_split_button.isVisible()
    assert not desk.window.image_view._point_mode
    desk.window.cancel_split_button.click()
    desk.presenter.split_candidate_requested()  # The cancelled worker must drain first.
    gateway.gate.set()
    wait_split_finished(desk, qtbot)
    assert len(gateway.calls) == 1
    assert desk.presenter._current_segmentation_result == original
    assert "cancelled" in desk.window.statusBar().currentMessage()


def test_split_preparation_can_be_cancelled_without_confirmation(desktop, qtbot, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    gateway = configure_split(desk, monkeypatch)
    prepare = desk.presenter._active_project.prepare_point_input
    gate, entered = threading.Event(), threading.Event()
    def slow_prepare(*args):
        entered.set()
        assert gate.wait(5)
        return prepare(*args)
    monkeypatch.setattr(desk.presenter._active_project, "prepare_point_input", slow_prepare)
    monkeypatch.setattr(desk.window, "confirm_discard_point_draft", lambda: pytest.fail("No split draft"))
    desk.window.split_candidate_button.click()
    qtbot.waitUntil(entered.is_set)
    assert desk.presenter._leave_point_session()
    gate.set()
    wait_split_finished(desk, qtbot)
    assert gateway.calls == []
    assert desk.presenter._current_segmentation_result == original


@pytest.mark.parametrize("place_first", [False, True])
def test_split_shortcut_and_escape_before_inference(desktop, qtbot, monkeypatch, place_first):
    desk = desktop
    gateway = configure_split(desk, monkeypatch)
    original = desk.presenter._current_segmentation_result
    view = desk.window.image_view
    desk.window.activateWindow()
    view.setFocus()
    qtbot.waitUntil(desk.window.isActiveWindow)
    QTest.keyClick(view, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: view._point_mode)
    if place_first:
        click_point(desk, *gateway.anchors[0])

    QTest.keyClick(view, Qt.Key.Key_Escape)

    wait_split_finished(desk, qtbot)
    assert not gateway.calls
    assert desk.presenter._active_project.get_segmentation_result(original.job.job_id) == original
    assert "cancelled" in desk.window.statusBar().currentMessage()


@pytest.mark.parametrize("destination", ["image", "alignment"])
def test_leaving_split_selection_discards_points(desktop, qtbot, tmp_path, monkeypatch, destination):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    if destination == "image":
        other = tmp_path / "other.png"
        Image.new("L", (128, 96), 90).save(other)
        desk.presenter.register_image_requested(str(other))
        other_id = desk.presenter._selected_image_id
        desk.window.select_registered_image(original.job.image_id)
    gateway = configure_split(desk, monkeypatch)
    start_split(desk, qtbot)
    click_point(desk, *gateway.anchors[0])

    if destination == "image":
        desk.window.select_registered_image(other_id)
        assert desk.presenter._selected_image_id == other_id
    else:
        desk.window.center_tabs.setCurrentIndex(1)
        assert desk.window.center_tabs.currentIndex() == 1
        assert not desk.window.split_candidate_button.isEnabled()

    wait_split_finished(desk, qtbot)
    assert not gateway.calls
    assert desk.presenter._active_project.get_segmentation_result(original.job.job_id) == original


def test_split_save_failure_exits_operation_without_changing_parent(desktop, qtbot, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    gateway = configure_split(desk, monkeypatch)
    monkeypatch.setattr(composition, "replace_segmentation_candidate_with_split",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected write failure")))
    place_split_points(desk, qtbot, gateway)
    wait_split_finished(desk, qtbot)
    assert desk.presenter._current_segmentation_result == original
    assert "could not be saved" in desk.window.statusBar().currentMessage()
    persisted = desk.presenter._active_project.get_segmentation_result(original.job.job_id)
    assert persisted == original


def test_split_disables_cancel_during_atomic_save(desktop, qtbot, monkeypatch):
    desk = desktop
    gateway = configure_split(desk, monkeypatch)
    commit = desk.presenter._active_project.accept_split
    entered, gate = threading.Event(), threading.Event()
    def slow_commit(*args):
        entered.set()
        assert gate.wait(5)
        return commit(*args)
    monkeypatch.setattr(desk.presenter._active_project, "accept_split", slow_commit)
    place_split_points(desk, qtbot, gateway)
    qtbot.waitUntil(entered.is_set)
    assert not desk.window.cancel_split_button.isEnabled()
    desk.presenter.cancel_split_requested()
    assert desk.presenter._split_session.saving
    gate.set()
    wait_split_finished(desk, qtbot)
    assert desk.window.statusBar().currentMessage() == "DNAO split into 2 candidates"


def test_split_cropped_selection_maps_zoomed_points_and_shows_progress(desktop, qtbot, monkeypatch):
    desk = desktop
    desk.window.resize(1000, 650)
    gateway = configure_split(desk, monkeypatch)
    gateway.gate = threading.Event()
    geometry = SamImageGeometry(128, 96, 12, 8, 104, 80, 52, 40)
    prepared = PreparedSamInput(geometry, bytes(52*40*3), "RGB", {"roi_mode": "automatic"})
    monkeypatch.setattr(desk.presenter._active_project, "prepare_point_input", lambda *_: prepared)
    view = desk.window.image_view
    start_split(desk, qtbot)
    click_point(desk, 5, 5)
    assert "marked scan region" in desk.window.statusBar().currentMessage()
    assert not split_markers(view)

    first, second = gateway.anchors
    origin = view.mapFromScene(QPointF((first[0] + second[0]) / 2, first[1]))
    view.wheelEvent(QWheelEvent(
        QPointF(origin), QPointF(view.viewport().mapToGlobal(origin)), QPoint(), QPoint(0, 600),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
    ))
    QTest.mousePress(view.viewport(), Qt.MouseButton.MiddleButton, pos=origin)
    QTest.mouseMove(view.viewport(), origin + QPoint(10, 5))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.MiddleButton, pos=origin + QPoint(10, 5))
    assert not split_markers(view)
    click_point(desk, *first)
    click_point(desk, *first)
    assert "different point" in desk.window.statusBar().currentMessage()
    assert len(split_markers(view)) == 1
    assert not gateway.calls

    try:
        click_point(desk, *second)
        qtbot.waitUntil(gateway.entered.is_set)
        assert desk.window.size().toTuple() == (1000, 650)
        assert view.viewport().height() > 150
        assert desk.window.split_progress.isVisible()
        assert desk.window.cancel_split_button.isVisible()
        assert [label.text() for label in split_markers(view)] == ["1", "2"]
        for marker, prompt, source in zip(split_markers(view), gateway.calls[0][0], (first, second)):
            assert marker.parentItem().pos().toTuple() == pytest.approx(source, abs=1)
            assert (prompt.x, prompt.y) == pytest.approx(geometry.map_point_to_prepared(source), abs=0.5)
        desk.window.cancel_split_button.click()
    finally:
        gateway.gate.set()
    wait_split_finished(desk, qtbot)


def test_split_saved_but_refresh_failed_does_not_claim_parent_unchanged(desktop, qtbot, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    gateway = configure_split(desk, monkeypatch)
    project = desk.presenter._active_project
    query = project.get_segmentation_result
    monkeypatch.setattr(project, "get_segmentation_result",
        lambda *_: (_ for _ in ()).throw(RuntimeError("injected refresh failure")))
    place_split_points(desk, qtbot, gateway)
    wait_split_finished(desk, qtbot)
    assert "Split saved; refresh required" in desk.window.statusBar().currentMessage()
    persisted = query(original.job.job_id)
    assert len(persisted.candidates) == len(original.candidates)+1


def test_split_collection_race_rejects_save_and_preserves_parent(desktop, qtbot, monkeypatch):
    desk = desktop
    original = desk.presenter._current_segmentation_result
    parent_id = desk.presenter._selected_candidate_id
    gateway = configure_split(desk, monkeypatch)
    gateway.gate = threading.Event()
    place_split_points(desk, qtbot, gateway)
    qtbot.waitUntil(gateway.entered.is_set)
    # Another connection changes the collection while SAM is running.
    other = next(c for c in original.candidates if c.candidate_id != parent_id)
    project = desk.presenter._active_project
    project.remove_candidate(desk.presenter._selected_image_id, original.job.job_id, other.candidate_id)
    gateway.gate.set()
    wait_split_finished(desk, qtbot)
    persisted = project.get_segmentation_result(original.job.job_id)
    assert any(c.candidate_id == parent_id for c in persisted.candidates)
    assert len(persisted.candidates) == len(original.candidates)-1
    assert "could not be saved" in desk.window.statusBar().currentMessage()
