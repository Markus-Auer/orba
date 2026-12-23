from __future__ import annotations

import ast
import inspect
from pathlib import Path

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGraphicsPolygonItem,
    QMessageBox,
    QPushButton,
    QWidget,
)

from orba.presentation.desktop import (
    candidate_preview,
    image_view,
    main,
    main_window,
)
from orba.presentation.desktop.image_view import ImageView
from orba.presentation.desktop.main_window import MainWindow
from orba.presentation.desktop.view_models import (
    AnalysisState,
    CurrentSegmentationResultViewData,
    FolderRegistrationSummarySeverity,
    FolderRegistrationSummaryViewData,
    ImageListItemViewData,
    SegmentationCandidateViewData,
    SamConnectionState,
    SamConnectionViewData,
    SelectedImageViewData,
)


def test_main_window_can_be_shown_and_closed(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    window.show()

    assert window.isVisible()
    assert window.windowTitle() == "ORBA"
    assert window.statusBar().currentMessage() == "Not connected"
    window.close()


def test_main_window_has_three_panels_and_empty_image_view(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.main_splitter.count() == 3
    assert window.main_splitter.widget(0).objectName() == "leftPanel"
    assert window.main_splitter.widget(1).objectName() == "centerPanel"
    assert window.main_splitter.widget(2).objectName() == "rightPanelScrollArea"
    assert isinstance(window.image_view, ImageView)
    assert "No image selected" in [item.toPlainText() for item in window.image_view.scene().items()]


def test_controls_have_expected_initial_state(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    assert [
        window.strategy_selector.itemText(index)
        for index in range(window.strategy_selector.count())
    ] == ["Mock (development)", "SAM"]
    assert [
        window.strategy_selector.itemData(index)
        for index in range(window.strategy_selector.count())
    ] == ["mock", "sam"]
    assert window.connect_button.isEnabled()
    assert window.connect_button.text() == "Open Project…"
    assert window.create_project_button.isEnabled()
    assert window.create_project_button.text() == "Create Project"
    assert window.strategy_selector.isEnabled()
    assert not window.register_image_button.isEnabled()
    assert window.register_image_button.text() == "Register Image…"
    assert not window.register_folder_button.isEnabled()
    assert window.register_folder_button.text() == "Register Folder…"
    assert window.remove_image_button.text() == "Remove from Project"
    assert not window.remove_image_button.isEnabled()
    assert not window.refresh_button.isEnabled()
    assert not window.image_list.isEnabled()
    assert not window.candidate_list.isEnabled()
    assert not window.previous_candidate_button.isEnabled()
    assert not window.next_candidate_button.isEnabled()
    assert not window.overlay_checkbox.isEnabled()
    assert not window.run_segmentation_button.isEnabled()
    assert window.findChild(QPushButton, "refreshResultsButton") is None
    assert window.findChild(QPushButton, "openArtifactButton") is None
    assert window.findChild(QPushButton, "saveArtifactCopyButton") is None
    assert window.save_overlay_image_button.text() == "Save Overlay Image As…"
    assert not window.save_overlay_image_button.isEnabled()
    assert window.sam_connection_display.text() == "Not connected"
    assert window.sam_connection_display.isReadOnly()
    assert window.sam_connection_button.isEnabled()
    assert not window.afm_scan_region_selector.isEnabled()
    assert window.afm_scan_region_selector.objectName() == "afmScanRegionSelector"
    assert window.afm_scan_region_selector.currentData() == "automatic"
    assert [window.afm_scan_region_selector.itemText(i) for i in range(2)] == [
        "Automatic (detect scan region)", "Full image (no cropping)",
    ]


def test_setting_dependencies_only_update_related_controls(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    for name in ("confidence_input", "minimum_area_input", "maximum_area_input",
                 "maximum_area_enabled_checkbox", "nms_enabled_checkbox", "nms_iou_input"):
        assert not hasattr(window, name)

    window.strategy_selector.setCurrentText("SAM")
    assert window.sam_connection_button.isEnabled()
    assert not window.run_segmentation_button.isEnabled()




def test_reads_canonical_mock_and_sam_defaults_with_selected_scan_region(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    mock_configuration = window.read_segmentation_run_configuration()

    assert mock_configuration.strategy_name == "mock"
    assert mock_configuration.sam_roi_mode == "automatic"
    assert mock_configuration.sam_server_url is None
    assert mock_configuration.min_confidence == 0.0
    assert window.development_notice_label.isVisibleTo(window)

    window.strategy_selector.setCurrentText("SAM")
    window.set_sam_connection(
        SamConnectionViewData(
            state=SamConnectionState.CONNECTED,
            server_url="http://sam.test",
            model_name="test-sam",
        )
    )
    window.afm_scan_region_selector.setCurrentIndex(1)

    sam_configuration = window.read_segmentation_run_configuration()

    assert sam_configuration.strategy_name == "sam"
    assert sam_configuration.sam_roi_mode == "full_image"
    assert sam_configuration.sam_server_url == "http://sam.test"
    assert sam_configuration.min_confidence == 0.0
    assert sam_configuration.min_area_px is None
    assert sam_configuration.max_area_px is None
    assert sam_configuration.nms_enabled is True
    assert sam_configuration.nms_iou_threshold == 0.3
    assert not window.development_notice_label.isVisibleTo(window)


def test_scan_region_selection_is_session_only_and_gated_by_sam_and_busy(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.strategy_selector.setCurrentText("SAM")
    assert window.afm_scan_region_selector.isEnabled()
    window.afm_scan_region_selector.setCurrentIndex(1)

    window.set_browsing_busy(True)
    assert not window.afm_scan_region_selector.isEnabled()
    window.set_browsing_busy(False)
    assert window.afm_scan_region_selector.isEnabled()
    assert window.afm_scan_region_selector.currentData() == "full_image"
    window.select_mock_strategy()
    assert not window.afm_scan_region_selector.isEnabled()
    assert window.read_segmentation_run_configuration().sam_roi_mode == "automatic"
    window.select_sam_strategy()
    assert window.afm_scan_region_selector.currentData() == "full_image"

    restarted = MainWindow()
    qtbot.addWidget(restarted)
    assert restarted.afm_scan_region_selector.currentData() == "automatic"


def test_sam_point_grid_choices_and_run_configuration(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    selector = window.sam_point_grid_selector
    assert not selector.isEnabled()
    assert selector.currentData() == 32
    assert [selector.itemText(i) for i in range(selector.count())] == [
        "16 × 16 — Fast (256 prompts)", "32 × 32 — Standard (1,024 prompts)",
        "64 × 64 — Detailed (4,096 prompts)", "128 × 128 — Very Detailed (16,384 prompts)",
    ]
    window.select_sam_strategy()
    assert selector.isEnabled()
    for side in (16, 32, 64, 128):
        selector.setCurrentIndex(selector.findData(side))
        assert window.read_segmentation_run_configuration().sam_points_per_side == side
    window.set_browsing_busy(True)
    assert not selector.isEnabled()
    window.set_browsing_busy(False)
    window.select_mock_strategy()
    assert not selector.isEnabled()
    window.select_sam_strategy()
    assert selector.currentData() == 128


def test_browsing_view_renders_connected_images_and_empty_state(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    items = (
        ImageListItemViewData("stable-1", "sample.png", "20 × 10 px"),
        ImageListItemViewData("stable-2", "other.tif", None),
    )

    window.show_connected_project("/projects/current.sqlite3")
    window.show_registered_images(items)

    assert window.database_path_display.text() == "/projects/current.sqlite3"
    assert window.register_image_button.isEnabled()
    assert window.refresh_button.isEnabled()
    assert window.image_list.isEnabled()
    assert window.image_list.item(0).text() == "sample.png"
    assert window.image_list.item(0).data(Qt.ItemDataRole.UserRole) == "stable-1"
    assert window.image_list.item(0).toolTip() == "20 × 10 px"
    assert window.image_list.item(1).data(Qt.ItemDataRole.UserRole) == "stable-2"

    window.show_registered_images(())

    placeholder = window.image_list.item(0)
    assert window.image_list.count() == 1
    assert placeholder.text() == "No registered images."
    assert placeholder.data(Qt.ItemDataRole.UserRole) is None
    assert not placeholder.flags() & Qt.ItemFlag.ItemIsSelectable
    assert not placeholder.flags() & Qt.ItemFlag.ItemIsEnabled

    selected = QSignalSpy(window.image_selected)
    window.image_list.setCurrentRow(0)
    assert selected.count() == 0


def test_selected_image_essential_metadata_and_path_tooltip_are_clearable(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    details = SelectedImageViewData(
        image_id="stable-id",
        display_name="sample.tif",
        dimensions_text="20 × 10 px",
        format_text="TIF",
        source_path_text="/a/long/source/path/sample.tif",
        file_size_text="1.5 KiB (1,536 bytes)",
        registered_at_text="2026-07-14T12:34:56+02:00",
        sha256_text="a" * 64,
        source_path="/a/long/source/path/sample.tif",
    )

    window.show_selected_image(details)

    fields_and_values = (
        (window.image_name_display, details.display_name),
        (window.image_dimensions_display, details.dimensions_text),
    )
    assert window.image_name_display.toolTip() == details.source_path_text
    assert all(field.isReadOnly() for field, _value in fields_and_values)
    assert all(field.text() == value for field, value in fields_and_values)

    window.clear_selected_image()

    assert all(field.text() == "—" for field, _value in fields_and_values)
    assert window.image_name_display.toolTip() == ""
    for name in ("imageIdDisplay", "imagePathDisplay", "imageSha256Display", "minimumAreaInput", "nmsIouThresholdInput"):
        assert window.findChild(QWidget, name) is None


def test_busy_state_preserves_connected_content_and_only_gates_browsing_actions(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("old.sqlite3")
    window.show_registered_images((ImageListItemViewData("id", "old.png", None),))

    window.set_browsing_busy(True)

    assert not window.connect_button.isEnabled()
    assert not window.create_project_button.isEnabled()
    assert not window.register_image_button.isEnabled()
    assert not window.register_folder_button.isEnabled()
    assert not window.refresh_button.isEnabled()
    assert not window.image_list.isEnabled()
    assert window.database_path_display.text() == "old.sqlite3"
    assert window.image_list.item(0).text() == "old.png"
    assert not window.run_segmentation_button.isEnabled()
    assert not window.strategy_selector.isEnabled()
    assert not window.sam_connection_button.isEnabled()

    window.set_browsing_busy(False)
    assert window.connect_button.isEnabled()
    assert window.create_project_button.isEnabled()
    assert window.register_image_button.isEnabled()
    assert window.register_folder_button.isEnabled()
    assert window.refresh_button.isEnabled()
    assert window.strategy_selector.isEnabled()


def test_run_control_and_analysis_states_follow_selection_and_busy_state(
    qtbot,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    window.show_registered_images(
        (ImageListItemViewData("stable-id", "sample.png", None),)
    )
    window.show_selected_image(
        SelectedImageViewData(
            image_id="stable-id",
            display_name="sample.png",
            dimensions_text="20 × 10 px",
            format_text="PNG",
            source_path_text="/images/sample.png",
            file_size_text="123 bytes",
            registered_at_text="2026-01-01T00:00:00+00:00",
            sha256_text="a" * 64,
            source_path="/images/sample.png",
        )
    )

    assert window.run_segmentation_button.isEnabled()
    assert not window.save_overlay_image_button.isEnabled()
    with qtbot.waitSignal(window.run_segmentation_requested):
        window.run_segmentation_button.click()

    window.set_browsing_busy(True)
    window.set_analysis_state(AnalysisState.ANALYZING)
    assert not window.run_segmentation_button.isEnabled()
    assert not window.image_list.isEnabled()
    assert window.job_status_display.text() == "Analyzing…"

    window.set_browsing_busy(False)
    window.set_analysis_state(AnalysisState.READY)
    window.show_current_segmentation_result(
        CurrentSegmentationResultViewData(
            job_id="job-id",
            candidate_count_text="2",
            confidence_text="0.70 average",
            area_text="4.0–8.0 px²",
            provenance_text=(
                "Development mock result — not scientific analysis"
            ),
        )
    )
    window.set_overlay_available(True)
    window.set_save_overlay_available(True)

    assert window.run_segmentation_button.isEnabled()
    assert window.save_overlay_image_button.isEnabled()
    assert window.overlay_checkbox.isEnabled()
    assert window.job_status_display.text() == "Analysis ready"
    assert "Development mock result" in window.development_notice_label.text()
    assert "Candidate data remains in the project" in (
        window.save_overlay_image_button.toolTip()
    )
    with qtbot.waitSignal(window.save_overlay_image_requested):
        window.save_overlay_image_button.click()

    window.set_browsing_busy(True)
    window.set_analysis_state(AnalysisState.ANALYZING)
    assert not window.save_overlay_image_button.isEnabled()
    assert window.job_status_display.text() == (
        "Analyzing… previous completed result shown"
    )

    window.set_analysis_state(AnalysisState.FAILED)
    assert window.job_status_display.text() == "Analysis failed"


def test_candidate_review_selects_navigates_hides_and_preserves_by_stable_id(
    qtbot, tmp_path: Path
) -> None:
    image_path = tmp_path / "sample.png"
    image = QImage(QSize(100, 80), QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(image_path))
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    window.show_selected_image(_selected_image(str(image_path)))
    window.show_source_image(str(image_path))
    candidates = (
        _candidate_view("first", 1, ((5, 5), (25, 5), (25, 25), (5, 25))),
        _candidate_view("second", 2, ((50, 40), (75, 40), (75, 65), (50, 65))),
    )
    result = _current_result("job-1", candidates)

    window.show_current_segmentation_result(result)
    window.set_analysis_state(AnalysisState.READY)
    window.set_overlay_available(True)
    window.set_overlay_visible(True)
    assert window.select_candidate("first")

    assert window.candidate_list.count() == 2
    assert window.candidate_list.item(0).text() == "Candidate 1"
    assert (
        window.candidate_list.item(0).data(Qt.ItemDataRole.UserRole) == "first"
    )
    assert window.candidate_list.item(0).toolTip() == ""
    assert window.image_view.selected_candidate_id == "first"
    assert window.candidate_position_display.text() == "Candidate 1 of 2"
    assert window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == "first"
    assert window.selected_candidate_confidence_display.text() == "0.80"
    assert not window.previous_candidate_button.isEnabled()
    assert window.next_candidate_button.isEnabled()

    with qtbot.waitSignal(window.next_candidate_requested):
        window.next_candidate_button.click()
    assert window.select_candidate("second")

    assert window.image_view.selected_candidate_id == "second"
    assert window.candidate_position_display.text() == "Candidate 2 of 2"
    assert window.previous_candidate_button.isEnabled()
    assert not window.next_candidate_button.isEnabled()

    window.set_overlay_visible(False)
    items = _candidate_items(window.image_view)
    assert not items["first"].isVisible()
    assert items["second"].isVisible()
    assert not window.candidate_preview.pixmap().isNull()

    window.show_current_segmentation_result(result)
    assert window.image_view.selected_candidate_id is None
    assert window.select_candidate("second")
    assert window.image_view.selected_candidate_id == "second"

    window.show_current_segmentation_result(_current_result("job-2", candidates))
    assert window.image_view.selected_candidate_id is None
    assert window.select_candidate("first")
    assert window.image_view.selected_candidate_id == "first"


def test_image_and_list_candidate_requests_share_stable_id_selection_path(
    qtbot, tmp_path: Path
) -> None:
    image_path = tmp_path / "sample.png"
    image = QImage(QSize(100, 80), QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(image_path))
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1000, 700)
    window.show()
    window.show_connected_project("project.sqlite3")
    window.show_selected_image(_selected_image(str(image_path)))
    window.show_source_image(str(image_path))
    candidates = (
        _candidate_view("candidate-a", 1, ((5, 5), (25, 5), (25, 25), (5, 25))),
        _candidate_view("candidate-b", 2, ((40, 25), (65, 25), (65, 50), (40, 50))),
        _candidate_view("candidate-c", 3, ((70, 50), (95, 50), (95, 75), (70, 75))),
    )
    window.show_current_segmentation_result(_current_result("job-1", candidates))
    window.set_analysis_state(AnalysisState.READY)
    window.set_overlay_available(True)
    window.set_overlay_visible(True)
    requested = QSignalSpy(window.candidate_selection_requested)
    window.candidate_selection_requested.connect(window.select_candidate)

    QTest.mouseClick(
        window.image_view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=window.image_view.mapFromScene(QPointF(52, 37)),
    )

    assert requested.count() == 1
    assert requested.at(0)[0] == "candidate-b"
    assert (
        window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole)
        == "candidate-b"
    )
    assert window.image_view.selected_candidate_id == "candidate-b"
    assert window.candidate_position_display.text() == "Candidate 2 of 3"
    assert window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == "candidate-b"
    assert window.selected_candidate_confidence_display.text() == "0.80"
    assert not window.candidate_preview.pixmap().isNull()

    window.candidate_list.setCurrentItem(window.candidate_list.item(2))

    assert requested.count() == 2
    assert requested.at(1)[0] == "candidate-c"
    assert window.image_view.selected_candidate_id == "candidate-c"
    assert window.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole) == "candidate-c"


def test_programmatic_candidate_selection_scrolls_without_recursive_request(
    qtbot, tmp_path: Path
) -> None:
    image_path = tmp_path / "sample.png"
    image = QImage(QSize(100, 80), QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(image_path))
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1000, 700)
    window.candidate_list.setFixedHeight(70)
    window.show()
    window.show_connected_project("project.sqlite3")
    window.show_selected_image(_selected_image(str(image_path)))
    window.show_source_image(str(image_path))
    candidates = tuple(
        _candidate_view(
            f"candidate-{index}",
            index + 1,
            (
                ((index % 10) * 9, (index // 10) * 20),
                (((index % 10) * 9) + 6, (index // 10) * 20),
                (((index % 10) * 9) + 6, ((index // 10) * 20) + 6),
                ((index % 10) * 9, ((index // 10) * 20) + 6),
            ),
        )
        for index in range(20)
    )
    window.show_current_segmentation_result(_current_result("job-1", candidates))
    requested = QSignalSpy(window.candidate_selection_requested)

    assert window.select_candidate("candidate-19")

    selected_item = window.candidate_list.currentItem()
    assert selected_item is not None
    assert selected_item.data(Qt.ItemDataRole.UserRole) == "candidate-19"
    assert window.candidate_list.viewport().rect().intersects(
        window.candidate_list.visualItemRect(selected_item)
    )
    assert requested.count() == 0


def test_zero_candidates_and_clear_show_non_selectable_empty_state(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    window.show_selected_image(_selected_image("/images/sample.png"))

    window.show_current_segmentation_result(_current_result("job-1", ()))

    placeholder = window.candidate_list.item(0)
    assert placeholder.text() == "No candidates in current result."
    assert not placeholder.flags() & Qt.ItemFlag.ItemIsSelectable
    assert not window.candidate_list.isEnabled()
    assert window.candidate_list.currentItem() is None

    window.clear_current_segmentation_result()
    assert window.candidate_list.item(0).text() == "No current result."
    assert _candidate_items(window.image_view) == {}


def test_window_close_is_blocked_only_while_analysis_is_running(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.set_analysis_state(AnalysisState.ANALYZING)

    assert not window.close()
    assert window.isVisible()
    assert window.statusBar().currentMessage() == (
        "Analysis is still running. Wait for it to finish before closing."
    )

    window.set_analysis_state(AnalysisState.READY)
    assert window.close()
    assert not window.isVisible()


def test_register_image_picker_emits_selected_path_with_expected_filter(
    qtbot, monkeypatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    calls = []

    def choose_path(*args):
        calls.append(args)
        return ("relative/SAMPLE.TIFF", "Image files")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose_path)

    with qtbot.waitSignal(window.register_image_requested) as requested:
        window.register_image_button.click()

    assert requested.args == ["relative/SAMPLE.TIFF"]
    assert calls[0][1:] == (
        "Register Image",
        ".",
        "Image files (*.png *.PNG *.tif *.TIF *.tiff *.TIFF)",
    )


def test_cancelled_register_image_picker_emits_nothing(
    qtbot, monkeypatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    original_status = window.statusBar().currentMessage()
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args: ("", "Image files"),
    )
    requested = QSignalSpy(window.register_image_requested)

    window.register_image_button.click()

    assert requested.count() == 0
    assert window.statusBar().currentMessage() == original_status


def test_register_folder_picker_emits_selected_folder_and_remembers_it(
    qtbot, monkeypatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("projects/project.sqlite3")
    calls = []

    def choose_folder(*args):
        calls.append(args)
        return "datasets/current"

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose_folder)

    with qtbot.waitSignal(window.register_folder_requested) as requested:
        window.register_folder_button.click()

    assert requested.args == ["datasets/current"]
    assert calls[0][1:] == ("Register Folder", "projects")
    assert window._registration_picker_initial_directory() == "datasets/current"


def test_cancelled_register_folder_picker_emits_nothing(qtbot, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "")
    requested = QSignalSpy(window.register_folder_requested)

    window.register_folder_button.click()

    assert requested.count() == 0


def test_folder_registration_summary_uses_one_expandable_dialog(
    qtbot, monkeypatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: shown.append(self))

    window.show_folder_registration_summary(
        FolderRegistrationSummaryViewData(
            title="Folder Registration Complete",
            message="Registered: 2",
            details_text="bad.png: unreadable",
            severity=FolderRegistrationSummarySeverity.WARNING,
        )
    )

    assert len(shown) == 1
    assert shown[0].windowTitle() == "Folder Registration Complete"
    assert shown[0].text() == "Registered: 2"
    assert shown[0].detailedText() == "bad.png: unreadable"
    assert shown[0].icon() is QMessageBox.Icon.Warning


def test_remove_button_enablement_follows_connection_selection_and_busy_state(
    qtbot,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)

    assert not window.remove_image_button.isEnabled()
    assert "original image file is not deleted" in (
        window.remove_image_button.toolTip()
    )

    window.show_connected_project("project.sqlite3")
    window.show_registered_images(
        (ImageListItemViewData("image-id", "sample.png", None),)
    )
    window.image_list.setCurrentRow(0)
    assert not window.remove_image_button.isEnabled()

    window.show_selected_image(_selected_image("/images/sample.png"))
    assert window.remove_image_button.isEnabled()

    window.set_browsing_busy(True)
    assert not window.remove_image_button.isEnabled()

    window.set_browsing_busy(False)
    assert window.remove_image_button.isEnabled()

    window.clear_selected_image()
    assert not window.remove_image_button.isEnabled()


def test_remove_confirmation_cancel_and_remove_use_stable_id(
    qtbot,
    monkeypatch,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    window.show_registered_images(
        (ImageListItemViewData("stable-id", "sample.png", None),)
    )
    window.image_list.setCurrentRow(0)
    window.show_selected_image(_selected_image("/images/sample.png"))
    requested = QSignalSpy(window.remove_image_requested)
    captured_dialogs = []

    def cancel_dialog(dialog: QMessageBox) -> int:
        captured_dialogs.append(dialog)
        cancel = dialog.button(QMessageBox.StandardButton.Cancel)
        assert dialog.defaultButton() is cancel
        assert dialog.escapeButton() is cancel
        cancel.click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", cancel_dialog)

    window.remove_image_button.click()

    assert requested.count() == 0
    dialog = captured_dialogs[-1]
    assert dialog.windowTitle() == "Remove Image from Project?"
    assert dialog.text() == 'Remove "sample.png" from this project?'
    assert "all segmentation runs and candidates" in dialog.informativeText()
    assert "original image file will NOT be deleted" in dialog.informativeText()
    assert "cannot be undone" in dialog.informativeText()

    def confirm_dialog(dialog: QMessageBox) -> int:
        remove = next(
            button for button in dialog.buttons() if button.text() == "Remove"
        )
        remove.click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", confirm_dialog)

    window.remove_image_button.click()

    assert requested.count() == 1
    assert requested.at(0)[0] == "stable-id"


def test_programmatic_selection_uses_stable_id_regardless_of_row_order(
    qtbot,
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    window.show_registered_images(
        (
            ImageListItemViewData("third-id", "same-name.png", None),
            ImageListItemViewData("target-id", "same-name.png", None),
            ImageListItemViewData("first-id", "other.png", None),
        )
    )

    with qtbot.waitSignal(window.image_selected) as selected:
        found = window.select_registered_image("target-id")

    assert found
    assert selected.args == ["target-id"]
    assert window.image_list.currentRow() == 1
    assert not window.select_registered_image("missing-id")

    window.show_registered_images(())
    placeholder = window.image_list.item(0)
    assert not window.select_registered_image("target-id")
    assert window.image_list.currentItem() is None
    assert placeholder.data(Qt.ItemDataRole.UserRole) is None


def test_stable_image_selection_signal_and_clearing(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show_connected_project("project.sqlite3")
    window.show_registered_images((ImageListItemViewData("stable-id", "row", None),))

    with qtbot.waitSignal(window.image_selected) as selected:
        window.image_list.setCurrentRow(0)
    assert selected.args == ["stable-id"]

    with qtbot.waitSignal(window.image_selected) as cleared:
        window.clear_image_selection()
    assert cleared.args == [None]


def test_connection_error_is_modal_and_browsing_error_is_status_only(
    qtbot, monkeypatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    modal_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *args: modal_calls.append(args),
    )

    window.show_connection_error("Cannot connect")
    assert modal_calls[0][1:] == ("Project Connection Error", "Cannot connect")
    assert window.statusBar().currentMessage() == "Project connection failed"

    window.show_browsing_error("Refresh failed")
    assert len(modal_calls) == 1
    assert window.statusBar().currentMessage() == "Refresh failed"


def test_desktop_modules_respect_the_presentation_import_boundary() -> None:
    for module in (main, main_window, image_view, candidate_preview):
        tree = ast.parse(inspect.getsource(module))
        imported_modules = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        }

        assert not any(name.startswith("orba.application") for name in imported_modules)
        assert not any(name.startswith("orba.infrastructure") for name in imported_modules)
        assert not any(name.startswith("orba.domain") for name in imported_modules)


def test_main_launches_window_and_returns_event_loop_result(monkeypatch, qapp) -> None:
    from orba.presentation.desktop import main as desktop_main

    events = []

    class FakeWindow:
        def show(self) -> None:
            events.append("show")

    class FakeComposition:
        window = FakeWindow()

        def startup(self) -> None:
            events.append("startup")

    monkeypatch.setattr(
        desktop_main,
        "compose_desktop",
        lambda _application, **_options: FakeComposition(),
    )
    monkeypatch.setattr(QApplication, "exec", lambda _application: 17)
    monkeypatch.setattr(
        desktop_main.QTimer, "singleShot", lambda _delay, callback: callback()
    )

    assert desktop_main.main([]) == 17
    assert events == ["show", "startup"]


def _selected_image(path: str) -> SelectedImageViewData:
    return SelectedImageViewData(
        image_id="image-id",
        display_name=Path(path).name,
        dimensions_text="100 × 80 px",
        format_text="PNG",
        source_path_text=path,
        file_size_text="100 bytes",
        registered_at_text="2026-01-01T00:00:00+00:00",
        sha256_text="a" * 64,
        source_path=path,
    )


def _candidate_view(
    candidate_id: str,
    review_number: int,
    contour_points: tuple[tuple[int, int], ...],
) -> SegmentationCandidateViewData:
    return SegmentationCandidateViewData(
        candidate_id=candidate_id,
        review_number=review_number,
        display_text=f"Candidate {review_number}",
        confidence_text="0.80",
        area_text="400.0 px²",
        source_text="SAM",
        contour_points=contour_points,
    )


def _current_result(
    job_id: str,
    candidates: tuple[SegmentationCandidateViewData, ...],
) -> CurrentSegmentationResultViewData:
    return CurrentSegmentationResultViewData(
        job_id=job_id,
        candidate_count_text=str(len(candidates)),
        confidence_text="0.80 average" if candidates else "—",
        area_text="400.0 px²" if candidates else "—",
        provenance_text="SAM",
        candidates=candidates,
    )


def _candidate_items(view: ImageView) -> dict[str, QGraphicsPolygonItem]:
    return {
        str(item.data(0)): item
        for item in view.scene().items()
        if isinstance(item, QGraphicsPolygonItem)
    }


def test_segmentation_notice_is_visible_on_return_and_details_are_plain_text(qtbot, monkeypatch):
    from orba.presentation.desktop.view_models import SegmentationNotice
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.center_tabs.setCurrentIndex(1)
    window.show_segmentation_notice(SegmentationNotice('Segmentation failed', 'Check SAM Connection.',
        'Reason: sam_server_unavailable\nJob: saved-job', action='connect'))
    assert not window.center_tabs.tabIcon(0).isNull()
    assert window.segmentation_notice.notice is not None
    window.center_tabs.setCurrentIndex(0)
    assert window.segmentation_notice.isVisible()
    assert window.segmentation_notice.message.text() == 'Check SAM Connection.'
    dialogs = []
    monkeypatch.setattr(QMessageBox, 'exec', lambda dialog: dialogs.append(dialog))
    window.segmentation_notice.details.click()
    assert 'sam_server_unavailable' in dialogs[0].text()
    assert dialogs[0].textFormat() == Qt.TextFormat.PlainText
    window.show_segmentation_notice(None)
    assert window.segmentation_notice.isHidden()
    assert window.center_tabs.tabIcon(0).isNull()
