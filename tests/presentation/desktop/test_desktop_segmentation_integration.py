from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import httpx
from PIL import Image
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QGraphicsPixmapItem, QGraphicsPolygonItem
from sqlalchemy import text

from orba.infrastructure.project_initialization import upgrade_project_database

from orba.application.sam_ports import (
    SamMaskCandidate,
    SamSegmentationResponse,
    SamServerHealth,
    SamServerUnavailableError,
)
from orba.infrastructure import project_database
from orba.presentation.desktop import composition
from orba.presentation.desktop.composition import compose_desktop
from orba.presentation.desktop.presenter import (
    SegmentationExecutionFailureReason,
    SegmentationRunRequest,
)
from orba.presentation.desktop.qt_segmentation_executor import (
    QtSegmentationExecutor,
)
from orba.presentation.desktop.view_models import (
    SamConnectionSource,
)


def test_composed_desktop_runs_mock_and_displays_candidate_review(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))

        desktop.window.run_segmentation_button.click()
        assert desktop.window.job_status_display.text() == "Analyzing…"
        assert not desktop.window.run_segmentation_button.isEnabled()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text()
            == "Analysis ready"
        )

        job = _single_job(database_path)
        assert job["strategy_name"] == "mock"
        assert job["status"] == "completed"
        assert job["visualization_path"] is not None
        assert Path(job["visualization_path"]).is_file()
        assert Path(job["visualization_path"]).is_relative_to(
            tmp_path / "user-data" / "DNAO-Analysis" / "artifacts"
        )
        assert _candidate_count(database_path, job["job_id"]) == 2
        assert desktop.presenter._current_segmentation_job_id == job["job_id"]
        assert desktop.window.job_status_display.text() == "Analysis ready"
        assert desktop.window.save_overlay_image_button.isEnabled()
        assert desktop.window.development_notice_label.isVisibleTo(desktop.window)
        assert desktop.window.overlay_checkbox.isChecked()
        assert desktop.window.candidate_list.count() == 2
        assert desktop.window.candidate_list.item(0).text() == "Candidate 1"
        assert desktop.window.image_view.selected_candidate_id is not None
        first_candidate_id = desktop.window.image_view.selected_candidate_id
        assert desktop.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == first_candidate_id
        assert not desktop.window.candidate_preview.pixmap().isNull()
        assert len(_candidate_items(desktop.window.image_view)) == 2
        assert sum(
            isinstance(item, QGraphicsPolygonItem)
            for item in desktop.window.image_view.scene().items()
        ) == 2
        desktop.window.next_candidate_button.click()
        second_candidate_id = desktop.window.image_view.selected_candidate_id
        assert second_candidate_id != first_candidate_id
        assert desktop.window.candidate_position_display.text() == "Candidate 2 of 2"
        desktop.window.previous_candidate_button.click()
        assert desktop.window.image_view.selected_candidate_id == first_candidate_id

        second_item = _candidate_items(desktop.window.image_view)[second_candidate_id]
        QTest.mouseClick(
            desktop.window.image_view.viewport(),
            Qt.MouseButton.LeftButton,
            pos=desktop.window.image_view.mapFromScene(
                second_item.polygon().boundingRect().center()
            ),
        )

        assert desktop.window.image_view.selected_candidate_id == second_candidate_id
        assert (
            desktop.window.candidate_list.currentItem().data(
                Qt.ItemDataRole.UserRole
            )
            == second_candidate_id
        )
        assert desktop.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == second_candidate_id
        assert desktop.window.candidate_position_display.text() == "Candidate 2 of 2"
        assert not desktop.window.candidate_preview.pixmap().isNull()
        saved_overlay_path = tmp_path / "saved-overlay.png"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda *_args: (str(tmp_path / "saved-overlay"), "PNG images"),
        )
        managed_overlay_path = Path(str(job["visualization_path"]))
        managed_overlay_bytes = managed_overlay_path.read_bytes()

        desktop.window.save_overlay_image_button.click()

        qtbot.waitUntil(lambda: saved_overlay_path.is_file() and not desktop.candidate_executor.is_active)
        assert saved_overlay_path.read_bytes() == managed_overlay_bytes
        assert managed_overlay_path.read_bytes() == managed_overlay_bytes
        assert desktop.window.image_view.selected_candidate_id == second_candidate_id
        assert _job_by_id(database_path, str(job["job_id"]))[
            "visualization_path"
        ] == str(managed_overlay_path)
        assert any(
            isinstance(item, QGraphicsPixmapItem)
            for item in desktop.window.image_view.scene().items()
        )
        with desktop.presenter._active_project._connection._engine.connect() as connection:
            assert connection.execute(text("PRAGMA query_only")).scalar_one() == 1
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_composed_desktop_restores_results_across_images_and_restart(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    image_a_path = tmp_path / "a.png"
    image_b_path = tmp_path / "b.png"
    database_path.parent.mkdir(parents=True)
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=96).save(image_a_path)
    Image.new("L", (48, 32), color=160).save(image_b_path)
    monkeypatch.chdir(tmp_path)
    first_desktop = compose_desktop(qapp)
    second_desktop = None
    qtbot.addWidget(first_desktop.window)

    try:
        assert first_desktop.attempt_default_project_connection()
        first_desktop.window.register_image_requested.emit(str(image_a_path))
        image_a_id = first_desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole)
        first_desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: first_desktop.window.job_status_display.text()
            == "Analysis ready"
        )
        job_a_id = first_desktop.presenter._current_segmentation_job_id
        candidate_a_id = first_desktop.window.image_view.selected_candidate_id
        assert job_a_id is not None
        assert candidate_a_id is not None
        candidate_a_ids = set(_candidate_items(first_desktop.window.image_view))
        overlay_a_path = _job_by_id(database_path, job_a_id)[
            "visualization_path"
        ]
        assert isinstance(overlay_a_path, str)
        Path(overlay_a_path).unlink()

        first_desktop.window.register_image_requested.emit(str(image_b_path))
        image_b_id = first_desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole)
        first_desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: first_desktop.window.job_status_display.text()
            == "Analysis ready"
        )
        job_b_id = first_desktop.presenter._current_segmentation_job_id
        candidate_b_id = first_desktop.window.image_view.selected_candidate_id
        assert job_b_id is not None
        assert candidate_b_id is not None
        assert job_b_id != job_a_id
        assert candidate_b_id != candidate_a_id
        candidate_b_items = _candidate_items(first_desktop.window.image_view)
        candidate_b_ids = set(candidate_b_items)
        assert candidate_b_ids.isdisjoint(candidate_a_ids)
        candidate_b_second_id = next(
            candidate_id
            for candidate_id in candidate_b_ids
            if candidate_id != candidate_b_id
        )
        QTest.mouseClick(
            first_desktop.window.image_view.viewport(),
            Qt.MouseButton.LeftButton,
            pos=first_desktop.window.image_view.mapFromScene(
                candidate_b_items[candidate_b_second_id]
                .polygon()
                .boundingRect()
                .center()
            ),
        )
        assert (
            first_desktop.window.image_view.selected_candidate_id
            == candidate_b_second_id
        )

        assert first_desktop.window.select_registered_image(image_a_id)
        assert first_desktop.presenter._current_segmentation_job_id == job_a_id
        assert first_desktop.window.image_view.selected_candidate_id == candidate_a_id
        assert first_desktop.window.candidate_count_display.text() == "2"
        assert set(_candidate_items(first_desktop.window.image_view)) == candidate_a_ids
        assert not first_desktop.window.candidate_preview.pixmap().isNull()
        assert first_desktop.window.save_overlay_image_button.isEnabled()

        assert first_desktop.window.select_registered_image(image_b_id)
        assert first_desktop.presenter._current_segmentation_job_id == job_b_id
        assert first_desktop.window.image_view.selected_candidate_id == candidate_b_id
        assert set(_candidate_items(first_desktop.window.image_view)) == candidate_b_ids

        assert first_desktop.window.select_registered_image(image_a_id)
        assert first_desktop.presenter._current_segmentation_job_id == job_a_id
        assert first_desktop.window.image_view.selected_candidate_id == candidate_a_id
        assert first_desktop.window.save_overlay_image_button.isEnabled()

        first_desktop.shutdown()
        first_desktop.window.close()
        second_desktop = compose_desktop(qapp)
        qtbot.addWidget(second_desktop.window)
        assert second_desktop.attempt_default_project_connection()

        assert second_desktop.window.select_registered_image(image_a_id)
        assert second_desktop.presenter._current_segmentation_job_id == job_a_id
        assert second_desktop.window.image_view.selected_candidate_id == candidate_a_id
        assert second_desktop.window.candidate_count_display.text() == "2"
        assert len(_candidate_items(second_desktop.window.image_view)) == 2
        assert second_desktop.window.save_overlay_image_button.isEnabled()
        restored_items = _candidate_items(second_desktop.window.image_view)
        restored_second_id = next(
            candidate_id
            for candidate_id in restored_items
            if candidate_id != candidate_a_id
        )
        restored_second_item = restored_items[restored_second_id]

        QTest.mouseClick(
            second_desktop.window.image_view.viewport(),
            Qt.MouseButton.LeftButton,
            pos=second_desktop.window.image_view.mapFromScene(
                restored_second_item.polygon().boundingRect().center()
            ),
        )

        assert (
            second_desktop.window.image_view.selected_candidate_id
            == restored_second_id
        )
        assert second_desktop.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == restored_second_id
    finally:
        if second_desktop is not None:
            second_desktop.shutdown()
            second_desktop.window.close()
        first_desktop.shutdown()
        first_desktop.window.close()


def test_composed_desktop_successful_rerun_replaces_clickable_candidate_mapping(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis ready"
        )
        first_job_id = desktop.presenter._current_segmentation_job_id
        first_candidate_ids = set(_candidate_items(desktop.window.image_view))

        desktop.window.run_segmentation_button.click()
        assert desktop.window.job_status_display.text() == (
            "Analyzing… previous completed result shown"
        )
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis ready"
        )

        second_job_id = desktop.presenter._current_segmentation_job_id
        second_items = _candidate_items(desktop.window.image_view)
        second_candidate_ids = set(second_items)
        assert second_job_id != first_job_id
        assert second_candidate_ids.isdisjoint(first_candidate_ids)
        selected_id = desktop.window.image_view.selected_candidate_id
        assert selected_id in second_candidate_ids
        target_id = next(
            candidate_id
            for candidate_id in second_candidate_ids
            if candidate_id != selected_id
        )

        QTest.mouseClick(
            desktop.window.image_view.viewport(),
            Qt.MouseButton.LeftButton,
            pos=desktop.window.image_view.mapFromScene(
                second_items[target_id].polygon().boundingRect().center()
            ),
        )

        assert desktop.window.image_view.selected_candidate_id == target_id
        assert desktop.window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == target_id
        assert (
            desktop.window.candidate_list.currentItem().data(
                Qt.ItemDataRole.UserRole
            )
            == target_id
        )
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_composed_desktop_overlay_toggle_preserves_source_transparency(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "transparent-source.png"
    _upgrade_to_head(database_path)
    source = Image.new("RGBA", (40, 30), (0, 0, 0, 0))
    source.putpixel((1, 1), (230, 230, 230, 128))
    source.paste(Image.new("RGBA", (32, 22), (70, 50, 30, 255)), (4, 4))
    source.paste(Image.new("RGBA", (2, 22), (240, 180, 20, 255)), (37, 4))
    source.save(image_path)
    source_bytes = image_path.read_bytes()
    monkeypatch.chdir(tmp_path)
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text()
            == "Analysis ready"
        )

        job = _single_job(database_path)
        visualization_path = job["visualization_path"]
        assert isinstance(visualization_path, str)
        overlay_path = Path(visualization_path)
        overlay_bytes = overlay_path.read_bytes()
        with Image.open(overlay_path) as persisted_overlay:
            assert persisted_overlay.mode == "RGBA"
            assert persisted_overlay.size == source.size
            assert persisted_overlay.getpixel((0, 0)) == source.getpixel((0, 0))
            assert persisted_overlay.getpixel((1, 1)) == source.getpixel((1, 1))
            assert persisted_overlay.getpixel((38, 10)) == source.getpixel((38, 10))
            assert persisted_overlay.getpixel((12, 10)) != source.getpixel((12, 10))

        assert desktop.window.overlay_checkbox.isChecked()
        overlay_item = _pixmap_item(desktop.window.image_view)
        assert overlay_item.pixmap().size().width() == source.width
        assert overlay_item.pixmap().size().height() == source.height
        assert overlay_item.pixmap().hasAlphaChannel()
        overlay_size = overlay_item.pixmap().size()
        assert _pixel_rgba(overlay_item, 0, 0) == source.getpixel((0, 0))
        assert _pixel_rgba(overlay_item, 12, 10) == source.getpixel((12, 10))
        candidate_items = _candidate_items(desktop.window.image_view)
        selected_id = desktop.window.image_view.selected_candidate_id
        assert selected_id is not None
        unselected_ids = set(candidate_items) - {selected_id}
        assert len(unselected_ids) == 1
        unselected_id = unselected_ids.pop()
        assert candidate_items[selected_id].isVisible()
        assert candidate_items[unselected_id].isVisible()

        for _ in range(2):
            desktop.window.overlay_checkbox.click()
            assert not desktop.window.overlay_checkbox.isChecked()
            source_item = _pixmap_item(desktop.window.image_view)
            assert source_item.pixmap().size() == overlay_size
            assert source_item.pixmap().hasAlphaChannel()
            assert _pixel_rgba(source_item, 0, 0) == source.getpixel((0, 0))
            assert _pixel_rgba(source_item, 12, 10) == source.getpixel((12, 10))
            assert candidate_items[selected_id].isVisible()
            assert not candidate_items[unselected_id].isVisible()
            QTest.mouseClick(
                desktop.window.image_view.viewport(),
                Qt.MouseButton.LeftButton,
                pos=desktop.window.image_view.mapFromScene(
                    candidate_items[unselected_id].polygon().boundingRect().center()
                ),
            )
            assert desktop.window.image_view.selected_candidate_id == selected_id

            desktop.window.overlay_checkbox.click()
            assert desktop.window.overlay_checkbox.isChecked()
            repeated_overlay_item = _pixmap_item(desktop.window.image_view)
            assert repeated_overlay_item.pixmap().hasAlphaChannel()
            assert _pixel_rgba(repeated_overlay_item, 0, 0) == source.getpixel(
                (0, 0)
            )
            assert _pixel_rgba(repeated_overlay_item, 12, 10) == source.getpixel(
                (12, 10)
            )
            assert candidate_items[selected_id].isVisible()
            assert candidate_items[unselected_id].isVisible()

        assert image_path.read_bytes() == source_bytes
        assert overlay_path.read_bytes() == overlay_bytes
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_composed_desktop_missing_source_fails_safely_and_remains_retryable(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        selected_image_id = desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole)
        image_path.unlink()

        desktop.window.run_segmentation_button.click()
        assert desktop.window.job_status_display.text() == "Analyzing…"
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text()
            == "Analysis failed"
        )

        job = _single_job(database_path)
        assert job["status"] == "failed"
        assert _candidate_count(database_path, job["job_id"]) == 0
        assert desktop.window.job_status_display.text() == "Analysis failed"
        assert desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole) == selected_image_id
        assert desktop.window.run_segmentation_button.isEnabled()
        assert desktop.window.statusBar().currentMessage() == (
            "The registered source image could not be found."
        )

        Image.new("L", (40, 30), color=128).save(image_path)
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text()
            == "Analysis ready"
        )
        assert _job_count(database_path) == 2
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_composed_desktop_runs_sam_with_per_run_configuration(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    gateway = FixedSamGateway()
    monkeypatch.setattr(
        "orba.infrastructure.segmentation_strategy_factory.HttpSamGateway",
        lambda url: gateway.record_url(url),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.strategy_selector.setCurrentText("SAM")
        _connect_sam(desktop, "http://sam.test")

        desktop.window.run_segmentation_button.click()

        assert desktop.window.job_status_display.text() == "Analyzing…"
        assert not desktop.window.strategy_selector.isEnabled()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis ready"
        )

        job = _single_job(database_path)
        settings = json.loads(str(job["settings_json"]))
        assert job["strategy_name"] == "sam"
        assert job["status"] == "completed"
        assert _candidate_count(database_path, job["job_id"]) == 1
        assert desktop.window.strategy_selector.currentData() == "sam"
        assert desktop.window.statusBar().currentMessage() == (
            "SAM analysis completed."
        )
        assert gateway.urls == ["http://sam.test"]
        assert gateway.calls == 1
        assert "sam_server_url" not in settings
        assert settings["service"] == {
            "transport": "http",
            "endpoint": "/segment",
        }
        assert settings["filtering"]["min_confidence"] == 0.0
        assert settings["filtering"]["min_area_px"] is None
        assert settings["filtering"]["max_area_px"] is None
        assert settings["filtering"]["nms_enabled"] is True
        assert settings["filtering"]["nms_iou_threshold"] == 0.3
        assert settings["filtering"]["max_relative_area"] == 0.5
        assert settings["filtering"]["max_bbox_width_fraction"] == 0.95
        assert settings["filtering"]["max_bbox_height_fraction"] == 0.95
        assert settings["filtering_result"] == {
            "min_area_px": 1,
            "min_area_mode": "automatic",
            "automatic_min_area_fraction": 0.0004,
        }
        assert settings["preprocessing_result"]["roi"] == {
            "x": 0,
            "y": 0,
            "width": 40,
            "height": 30,
        }
        assert settings["preprocessing_result"]["roi_detection"]["method"] == "scalar_full_frame"
        assert settings["sam_result"] == {"model_name": "test-sam", "points_per_side": 32}
        assert settings["automatic_mask_generator"] == {"points_per_side": 32}
        assert desktop.window.strategy_selector.isEnabled()
        assert desktop.window.sam_connection_button.isEnabled()

        grid = desktop.window.sam_point_grid_selector
        grid.setCurrentIndex(grid.findData(64))
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(lambda: desktop.window.run_segmentation_button.isEnabled())
        second_id = desktop.presenter._current_segmentation_job_id
        assert second_id != job["job_id"]
        second = _job_by_id(database_path, second_id)
        assert second["status"] == "completed"
        second_settings = json.loads(second["settings_json"])
        assert second_settings["automatic_mask_generator"]["points_per_side"] == 64
        assert second_settings["sam_result"]["points_per_side"] == 64
        assert _candidate_count(database_path, second_id) == 1
        assert _candidate_count(database_path, job["job_id"]) == 1
        assert _job_by_id(database_path, job["job_id"]) == job
    finally:
        desktop.shutdown()
        desktop.window.close()


@pytest.mark.parametrize("image_mode", ["RGB", "RGBA"])
def test_composed_desktop_retries_opaque_color_with_full_image_and_restores_result(
    qapp, qtbot, tmp_path: Path, monkeypatch, image_mode: str,
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "color.png"
    _upgrade_to_head(database_path)
    source = Image.new("RGB", (40, 30))
    source.putdata([(0, 0, 0), (255, 0, 0), (0, 255, 0), (255, 255, 255)] * 300)
    source.convert(image_mode).save(image_path)
    original_bytes = image_path.read_bytes()
    gateway = FixedSamGateway()
    monkeypatch.setattr(
        "orba.infrastructure.segmentation_strategy_factory.HttpSamGateway",
        lambda _url: gateway,
    )
    desktop = compose_desktop(qapp)
    restarted = None
    qtbot.addWidget(desktop.window)
    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        image_id = desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole)
        desktop.window.select_sam_strategy()
        _connect_sam(desktop, "http://sam.test")
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis failed"
        )

        failed_job = _single_job(database_path)
        assert "opaque color" in failed_job["error_message"]
        failed_settings = json.loads(failed_job["settings_json"])
        assert failed_settings["preprocessing"]["roi_mode"] == "automatic"
        assert gateway.calls == 0
        assert 'select "Full image"' in desktop.window.statusBar().currentMessage()
        assert desktop.window.afm_scan_region_selector.isEnabled()

        desktop.window.afm_scan_region_selector.setCurrentIndex(1)
        desktop.window.run_segmentation_button.click()
        assert not desktop.window.afm_scan_region_selector.isEnabled()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis ready"
        )

        result = desktop.presenter._current_segmentation_result
        assert result is not None
        assert gateway.calls == 1
        prepared = gateway.prepared_inputs[0]
        expected_rgb = bytes([0] * 3 + [76] * 3 + [150] * 3 + [255] * 3) * 300
        assert prepared.rgb_bytes == expected_rgb
        assert (prepared.prepared_width_px, prepared.prepared_height_px) == (40, 30)
        assert result.candidates[0].contour_points == ((2, 2), (12, 2), (12, 12), (2, 12))
        job = _job_by_id(database_path, result.job.job_id)
        settings = json.loads(job["settings_json"])
        assert settings["preprocessing"]["roi_mode"] == "full_image"
        assert settings["preprocessing_result"]["source_mode"] == image_mode
        assert settings["preprocessing_result"]["alpha_handling"] == "composite_black"
        assert settings["preprocessing_result"]["coordinate_transform"] == {
            "type": "axis_aligned_scale_translate",
            "offset_x_px": 0,
            "offset_y_px": 0,
            "scale_x": 1.0,
            "scale_y": 1.0,
        }
        with Image.open(job["visualization_path"]) as overlay:
            assert overlay.size == source.size
            assert overlay.getpixel((6, 6)) != source.convert("RGBA").getpixel((6, 6))
        desktop.presenter.image_selected(None)
        desktop.presenter.image_selected(image_id)
        assert desktop.window.afm_scan_region_selector.currentData() == "full_image"
        assert image_path.read_bytes() == original_bytes

        desktop.shutdown()
        desktop.window.close()
        restarted = compose_desktop(qapp)
        qtbot.addWidget(restarted.window)
        restarted.presenter.connect_to_path(database_path)
        restarted.presenter.image_selected(image_id)
        restored = restarted.presenter._current_segmentation_result
        assert restored is not None
        assert restored.job.job_id == result.job.job_id
        assert restored.candidates == result.candidates
        assert restored.settings == settings
        assert restarted.window.afm_scan_region_selector.currentData() == "automatic"
        candidate_items = _candidate_items(restarted.window.image_view)
        polygon = next(iter(candidate_items.values())).polygon()
        restored_points = [(point.x(), point.y()) for point in polygon]
        assert restored_points == list(result.candidates[0].contour_points)
    finally:
        desktop.shutdown()
        desktop.window.close()
        if restarted is not None:
            restarted.shutdown()
            restarted.window.close()


def test_composed_desktop_sam_failure_persists_without_mock_fallback(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    gateway = UnavailableSamGateway()
    monkeypatch.setattr(
        "orba.infrastructure.segmentation_strategy_factory.HttpSamGateway",
        lambda _url: gateway,
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.strategy_selector.setCurrentText("SAM")
        _connect_sam(desktop, "http://sam.test")

        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis failed"
        )

        job = _single_job(database_path)
        assert _job_count(database_path) == 1
        assert job["strategy_name"] == "sam"
        assert job["status"] == "failed"
        assert job["error_message"] == (
            "The SAM segmentation service could not be reached."
        )
        assert _candidate_count(database_path, job["job_id"]) == 0
        assert gateway.calls == 1
        assert desktop.window.statusBar().currentMessage() == (
            "The SAM segmentation service could not be reached."
        )
        assert desktop.window.run_segmentation_button.isEnabled()
        assert desktop.window.sam_connection_button.isEnabled()
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_composed_desktop_failed_rerun_keeps_previous_completed_result(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    gateway = UnavailableSamGateway()
    monkeypatch.setattr(
        "orba.infrastructure.segmentation_strategy_factory.HttpSamGateway",
        lambda _url: gateway,
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis ready"
        )
        completed_job_id = desktop.presenter._current_segmentation_job_id
        completed_candidate_id = desktop.window.image_view.selected_candidate_id
        assert completed_job_id is not None
        assert completed_candidate_id is not None

        desktop.window.strategy_selector.setCurrentText("SAM")
        _connect_sam(desktop, "http://sam.test")
        desktop.window.run_segmentation_button.click()

        assert desktop.window.job_status_display.text() == (
            "Analyzing… previous completed result shown"
        )
        assert desktop.window.image_view.selected_candidate_id == completed_candidate_id
        qtbot.waitUntil(lambda: desktop.window.run_segmentation_button.isEnabled())

        assert desktop.window.job_status_display.text() == "Analysis ready"
        assert desktop.presenter._current_segmentation_job_id == completed_job_id
        assert desktop.window.image_view.selected_candidate_id == completed_candidate_id
        assert desktop.window.candidate_count_display.text() == "2"
        assert _job_statuses(database_path) == ["completed", "failed"]
        assert desktop.window.statusBar().currentMessage() == (
            "New segmentation failed: The SAM segmentation service could not be "
            "reached. The previous completed result remains displayed."
        )
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_legacy_remote_server_fails_job_with_visible_grid_notice(qapp, qtbot, tmp_path, monkeypatch):
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30)).save(image_path)

    def legacy_segment(request):
        assert request.url.path == "/segment"
        assert json.loads(request.content)["settings"] == {"points_per_side": 128}
        return httpx.Response(200, json={"model_name": "legacy", "masks": [], "metadata": {"width": 40, "height": 30}})

    client = httpx.AsyncClient
    transport = httpx.MockTransport(legacy_segment)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs))
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)
    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.select_sam_strategy()
        _connect_sam(desktop, "http://legacy.test")
        grid = desktop.window.sam_point_grid_selector
        grid.setCurrentIndex(grid.findData(128))
        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(lambda: desktop.window.job_status_display.text() == "Analysis failed")
        job = _single_job(database_path)
        settings = json.loads(job["settings_json"])
        assert job["status"] == "failed"
        assert settings["automatic_mask_generator"]["points_per_side"] == 128
        assert "sam_result" not in settings
        assert _candidate_count(database_path, job["job_id"]) == 0
        assert "128 × 128" in job["error_message"]
        assert "Update the SAM server" in desktop.window.segmentation_notice.message.text()
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_composed_desktop_valid_empty_sam_result_is_ready(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "orba.infrastructure.segmentation_strategy_factory.HttpSamGateway",
        lambda _url: EmptySamGateway(),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(image_path))
        desktop.window.strategy_selector.setCurrentText("SAM")
        _connect_sam(desktop, "http://sam.test")

        desktop.window.run_segmentation_button.click()
        qtbot.waitUntil(
            lambda: desktop.window.job_status_display.text() == "Analysis ready"
        )

        job = _single_job(database_path)
        assert job["strategy_name"] == "sam"
        assert job["status"] == "completed"
        assert _candidate_count(database_path, job["job_id"]) == 0
        assert desktop.window.candidate_count_display.text() == "0"
        assert desktop.window.strategy_selector.currentData() == "sam"
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_writable_session_lifecycle_is_owned_by_worker_thread(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (40, 30), color=128).save(image_path)
    adapter = composition.ExistingProjectDatabaseFactory(
        artifact_root=tmp_path / "artifacts"
    ).open(database_path)
    image_id = adapter.register_image(image_path)

    runner_threads = []
    factory_threads = []
    session_threads = []
    commit_threads = []
    rollback_threads = []
    close_threads = []
    dispose_threads = []
    original_run = composition.run_configured_segmentation_in_existing_project
    original_create_factory = project_database.create_session_factory
    original_create_engine = (
        project_database._create_existing_writable_sqlite_engine
    )

    def record_run(*args, **kwargs):
        runner_threads.append(threading.get_ident())
        return original_run(*args, **kwargs)

    def instrumented_create_factory(engine):
        factory_threads.append(threading.get_ident())
        session_factory = original_create_factory(engine)

        def create_session():
            session_threads.append(threading.get_ident())
            session = session_factory()
            original_commit = session.commit
            original_rollback = session.rollback
            original_close = session.close

            def record_commit():
                commit_threads.append(threading.get_ident())
                original_commit()

            def record_rollback():
                rollback_threads.append(threading.get_ident())
                original_rollback()

            def record_close():
                close_threads.append(threading.get_ident())
                original_close()

            session.commit = record_commit
            session.rollback = record_rollback
            session.close = record_close
            return session

        return create_session

    def instrumented_create_engine(path):
        engine = original_create_engine(path)
        original_dispose = engine.dispose

        def record_dispose():
            dispose_threads.append(threading.get_ident())
            original_dispose()

        engine.dispose = record_dispose
        return engine

    monkeypatch.setattr(
        composition,
        "run_configured_segmentation_in_existing_project",
        record_run,
    )
    monkeypatch.setattr(
        project_database,
        "create_session_factory",
        instrumented_create_factory,
    )
    monkeypatch.setattr(
        project_database,
        "_create_existing_writable_sqlite_engine",
        instrumented_create_engine,
    )

    executor = QtSegmentationExecutor()
    successes = []
    failures = []
    main_thread_id = threading.get_ident()
    try:
        assert executor.submit(
            runner=adapter,
            request=SegmentationRunRequest(
                request_token=1,
                image_id=image_id,
            ),
            on_success=successes.append,
            on_failure=failures.append,
        )
        qtbot.waitUntil(lambda: len(successes) == 1)

        assert executor.submit(
            runner=adapter,
            request=SegmentationRunRequest(
                request_token=2,
                image_id="missing-image-id",
            ),
            on_success=successes.append,
            on_failure=failures.append,
        )
        qtbot.waitUntil(lambda: len(failures) == 1)

        assert len(runner_threads) == 2
        assert all(thread_id != main_thread_id for thread_id in runner_threads)
        assert factory_threads == runner_threads
        assert session_threads == runner_threads
        assert commit_threads == [runner_threads[0]]
        assert rollback_threads == [runner_threads[1]]
        assert close_threads == runner_threads
        assert dispose_threads == runner_threads
        assert (
            failures[0].reason
            is SegmentationExecutionFailureReason.REGISTERED_IMAGE_NOT_FOUND
        )
        with adapter._connection._engine.connect() as connection:
            assert connection.execute(text("PRAGMA query_only")).scalar_one() == 1
    finally:
        executor.shutdown()
        adapter.close()


def _upgrade_to_head(database_path: Path) -> None:
    upgrade_project_database(database_path, revision="head")


def _single_job(database_path: Path) -> dict[str, object]:
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT job_id, strategy_name, status, visualization_path, "
            "error_message, settings_json "
            "FROM segmentation_jobs"
        ).fetchone()
        assert row is not None
        return dict(row)


def _job_by_id(database_path: Path, job_id: str) -> dict[str, object]:
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT job_id, strategy_name, status, visualization_path, "
            "error_message, settings_json FROM segmentation_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        assert row is not None
        return dict(row)


def _candidate_count(database_path: Path, job_id: str | None) -> int:
    assert job_id is not None
    with sqlite3.connect(database_path) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM segmentation_candidates WHERE job_id = ?",
            (job_id,),
        ).fetchone()[0]


def _pixmap_item(view) -> QGraphicsPixmapItem:
    items = [
        item
        for item in view.scene().items()
        if isinstance(item, QGraphicsPixmapItem)
    ]
    assert len(items) == 1
    return items[0]


def _candidate_items(view) -> dict[str, QGraphicsPolygonItem]:
    return {
        str(item.data(0)): item
        for item in view.scene().items()
        if isinstance(item, QGraphicsPolygonItem)
    }


def _pixel_rgba(
    item: QGraphicsPixmapItem, x: int, y: int
) -> tuple[int, int, int, int]:
    color = item.pixmap().toImage().pixelColor(x, y)
    return color.red(), color.green(), color.blue(), color.alpha()


def _job_count(database_path: Path) -> int:
    with sqlite3.connect(database_path) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM segmentation_jobs"
        ).fetchone()[0]


def _job_statuses(database_path: Path) -> list[str]:
    with sqlite3.connect(database_path) as connection:
        return [
            str(row[0])
            for row in connection.execute(
                "SELECT status FROM segmentation_jobs ORDER BY created_at, job_id"
            ).fetchall()
        ]


def _connect_sam(desktop, url: str) -> None:
    desktop.sam_connection_controller._attempt_url = url
    desktop.sam_connection_controller._connect(
        SamServerHealth(
            reachable=True,
            compatible=True,
            model_loaded=True,
            usable=True,
            model_name="test-sam",
            detail="ok",
        ),
        SamConnectionSource.EXISTING,
    )


class FixedSamGateway:
    def __init__(self) -> None:
        self.urls: list[str] = []
        self.calls = 0
        self.prepared_inputs = []

    def record_url(self, url: str):
        self.urls.append(url)
        return self

    def segment(self, prepared_input, *, points_per_side):
        self.calls += 1
        self.prepared_inputs.append(prepared_input)
        return SamSegmentationResponse(
            model_name="test-sam",
            metadata={"points_per_side": points_per_side},
            masks=[
                SamMaskCandidate(
                    contour_points=((2, 2), (12, 2), (12, 12), (2, 12)),
                    confidence=0.9,
                    area_px=100.0,
                )
            ],
        )

    def health(self):
        raise NotImplementedError


class UnavailableSamGateway:
    def __init__(self) -> None:
        self.calls = 0

    def segment(self, _prepared_input, *, points_per_side):
        self.calls += 1
        raise SamServerUnavailableError()

    def health(self):
        raise NotImplementedError


class EmptySamGateway:
    def segment(self, _prepared_input, *, points_per_side):
        return SamSegmentationResponse(
            model_name="test-sam",
            metadata={"points_per_side": points_per_side},
            masks=[],
        )

    def health(self):
        raise NotImplementedError
