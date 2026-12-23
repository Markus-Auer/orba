from __future__ import annotations

import sqlite3
from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from orba.infrastructure.project_initialization import upgrade_project_database

from orba.application.run_configured_segmentation import (
    RunConfiguredSegmentationCommand,
)
from orba.application.segmentation_ports import (
    SegmentationRunConfiguration,
)
from orba.infrastructure.project_database import (
    open_existing_project_database,
    run_configured_segmentation_in_existing_project,
)
from orba.presentation.desktop import composition


def test_composed_desktop_removes_complete_image_graph_and_restores_next_image(
    qapp,
    qtbot,
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path = tmp_path / "project.sqlite3"
    artifact_root = tmp_path / "artifacts"
    first_source = tmp_path / "research" / "first.png"
    second_source = tmp_path / "research" / "second.png"
    first_source.parent.mkdir()
    Image.new("L", (24, 16), color=64).save(first_source)
    Image.new("L", (24, 16), color=192).save(second_source)
    first_source_bytes = first_source.read_bytes()
    second_source_bytes = second_source.read_bytes()
    _upgrade_to_head(database_path)
    project_factory = composition.ExistingProjectDatabaseFactory(
        artifact_root=artifact_root
    )
    monkeypatch.setattr(
        composition,
        "ExistingProjectDatabaseFactory",
        lambda **_kwargs: project_factory,
    )
    desktop = composition.compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        assert desktop.presenter.connect_to_path(database_path)
        desktop.window.register_image_requested.emit(str(first_source))
        first_image_id = _selected_image_id(desktop.window)
        desktop.window.register_image_requested.emit(str(second_source))
        second_image_id = _selected_image_id(desktop.window)

        first_run = _run_segmentation(
            database_path,
            artifact_root,
            first_image_id,
        )
        second_first_run = _run_segmentation(
            database_path,
            artifact_root,
            first_image_id,
        )
        second_image_run = _run_segmentation(
            database_path,
            artifact_root,
            second_image_id,
        )
        desktop.presenter.refresh_requested()
        assert desktop.window.select_registered_image(first_image_id)
        assert desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole) == first_image_id
        assert desktop.window.job_status_display.text() == "Analysis ready"
        first_candidate_ids = set(desktop.window._candidates_by_id)
        assert first_candidate_ids

        desktop.window.remove_image_requested.emit(first_image_id)

        assert _listed_image_ids(desktop.window) == [second_image_id]
        assert desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole) == second_image_id
        assert desktop.window.job_status_display.text() == "Analysis ready"
        assert set(desktop.window._candidates_by_id)
        assert not first_candidate_ids.intersection(
            desktop.window._candidates_by_id
        )
        assert desktop.window.overlay_checkbox.isChecked()
        assert first_source.read_bytes() == first_source_bytes
        assert second_source.read_bytes() == second_source_bytes
        assert first_run.visualization_path is not None
        assert second_first_run.visualization_path is not None
        assert second_image_run.visualization_path is not None
        assert not Path(first_run.visualization_path).exists()
        assert not Path(second_first_run.visualization_path).exists()
        assert Path(second_image_run.visualization_path).exists()
        assert _row_counts(database_path) == (1, 1, 2)

        desktop.window.remove_image_requested.emit(second_image_id)

        assert _listed_image_ids(desktop.window) == []
        assert desktop.window.image_list.item(0).text() == "No registered images."
        assert desktop.window.image_list.currentItem() is None
        assert desktop.window.job_status_display.text() == "Not analyzed"
        assert desktop.window._candidates_by_id == {}
        assert not desktop.window.overlay_checkbox.isChecked()
        assert not Path(second_image_run.visualization_path).exists()
        assert first_source.read_bytes() == first_source_bytes
        assert second_source.read_bytes() == second_source_bytes
        assert _row_counts(database_path) == (0, 0, 0)
    finally:
        desktop.presenter.shutdown()
        desktop.window.close()

    reopened = open_existing_project_database(database_path)
    try:
        assert reopened.list_registered_images() == ()
    finally:
        reopened.close()


def test_remove_all_button_confirms_and_clears_the_project(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    artifact_root = tmp_path / "artifacts"
    _upgrade_to_head(database_path)
    project_factory = composition.ExistingProjectDatabaseFactory(artifact_root=artifact_root)
    monkeypatch.setattr(composition, "ExistingProjectDatabaseFactory", lambda **_: project_factory)
    desktop = composition.compose_desktop(qapp)
    window = desktop.window
    qtbot.addWidget(window)

    try:
        assert not window.remove_all_images_button.isEnabled()
        assert desktop.presenter.connect_to_path(database_path)
        assert not window.remove_all_images_button.isEnabled()
        sources = {}
        overlays = []
        for index, color in enumerate((64, 192)):
            source = tmp_path / f"source-{index}.png"
            Image.new("L", (24, 16), color=color).save(source)
            sources[source] = source.read_bytes()
            window.register_image_requested.emit(str(source))
            run = _run_segmentation(database_path, artifact_root, _selected_image_id(window))
            assert run.visualization_path is not None
            overlays.append(Path(run.visualization_path))
        desktop.presenter.refresh_requested()
        window.image_list.setCurrentItem(None)
        assert not window.remove_image_button.isEnabled()
        assert window.remove_all_images_button.isEnabled()
        window.set_browsing_busy(True)
        assert not window.remove_all_images_button.isEnabled()
        window.set_browsing_busy(False)

        def cancel(dialog: QMessageBox) -> int:
            button = dialog.button(QMessageBox.StandardButton.Cancel)
            assert dialog.defaultButton() is button
            assert dialog.escapeButton() is button
            button.click()
            return 0

        monkeypatch.setattr(QMessageBox, "exec", cancel)
        window.remove_all_images_button.click()
        assert _row_counts(database_path) == (2, 2, 4)
        assert all(path.exists() for path in overlays)

        def confirm(dialog: QMessageBox) -> int:
            assert dialog.text() == "Remove all registered images from this project?"
            button = next(button for button in dialog.buttons() if button.text() == "Remove all")
            button.click()
            return 0

        assert window.select_registered_image(_listed_image_ids(window)[0])
        assert window.job_status_display.text() == "Analysis ready"
        monkeypatch.setattr(QMessageBox, "exec", confirm)
        assert window.remove_all_images_button.text() == "Remove all"
        window.remove_all_images_button.click()

        assert _row_counts(database_path) == (0, 0, 0)
        assert all(not path.exists() for path in overlays)
        assert all(path.read_bytes() == contents for path, contents in sources.items())
        assert window.image_list.item(0).text() == "No registered images."
        assert window.image_list.currentItem() is None
        assert window.job_status_display.text() == "Not analyzed"
        assert not window.remove_all_images_button.isEnabled()
    finally:
        desktop.presenter.shutdown()
        window.close()


def _run_segmentation(
    database_path: Path,
    artifact_root: Path,
    image_id: str,
):
    return run_configured_segmentation_in_existing_project(
        database_path,
        RunConfiguredSegmentationCommand(
            image_id=image_id,
            configuration=SegmentationRunConfiguration(),
        ),
        artifact_root,
    )


def _selected_image_id(window) -> str:
    item = window.image_list.currentItem()
    assert item is not None
    image_id = item.data(Qt.ItemDataRole.UserRole)
    assert isinstance(image_id, str)
    return image_id


def _listed_image_ids(window) -> list[str]:
    return [
        image_id
        for row in range(window.image_list.count())
        if isinstance(
            image_id := window.image_list.item(row).data(
                Qt.ItemDataRole.UserRole
            ),
            str,
        )
    ]


def _row_counts(database_path: Path) -> tuple[int, int, int]:
    with sqlite3.connect(database_path) as connection:
        return (
            connection.execute(
                "SELECT COUNT(*) FROM registered_images"
            ).fetchone()[0],
            connection.execute(
                "SELECT COUNT(*) FROM segmentation_jobs"
            ).fetchone()[0],
            connection.execute(
                "SELECT COUNT(*) FROM segmentation_candidates"
            ).fetchone()[0],
        )


def _upgrade_to_head(database_path: Path) -> None:
    upgrade_project_database(database_path, revision="head")
