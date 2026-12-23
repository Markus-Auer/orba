from __future__ import annotations

import sqlite3
from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGraphicsPixmapItem, QMessageBox

from orba.infrastructure.project_initialization import upgrade_project_database

from orba.presentation.desktop.composition import compose_desktop


def test_composed_desktop_registers_refreshes_selects_and_rejects_duplicate(
    qapp, qtbot, tmp_path: Path
) -> None:
    database_path = tmp_path / "project.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade_to_head(database_path)
    Image.new("L", (24, 16), color=128).save(image_path)
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)

        desktop.window.register_image_requested.emit(str(image_path))

        assert _registered_image_count(database_path) == 1
        assert desktop.window.image_list.count() == 1
        selected_item = desktop.window.image_list.currentItem()
        assert selected_item is not None
        image_id = selected_item.data(Qt.ItemDataRole.UserRole)
        assert isinstance(image_id, str)
        assert desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole) == image_id
        assert desktop.window.image_name_display.text() == image_path.name
        assert desktop.window.image_name_display.toolTip() == str(image_path.resolve())
        assert desktop.window.image_dimensions_display.text() == "24 × 16 px"
        assert any(
            isinstance(item, QGraphicsPixmapItem)
            for item in desktop.window.image_view.scene().items()
        )
        assert desktop.window.statusBar().currentMessage() == (
            "Image registered successfully."
        )

        desktop.window.register_image_requested.emit(str(image_path))

        assert _registered_image_count(database_path) == 1
        assert desktop.window.image_list.currentItem() is selected_item
        assert desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole) == image_id
        assert desktop.window.statusBar().currentMessage() == (
            "This image is already registered in the project."
        )
    finally:
        desktop.presenter.shutdown()
        desktop.window.close()


def test_composed_desktop_registers_folder_with_partial_success_and_safe_rerun(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "project.sqlite3"
    folder = tmp_path / "images"
    folder.mkdir()
    _upgrade_to_head(database_path)
    first = folder / "a.png"
    duplicate = folder / "a-copy.png"
    second = folder / "b.tif"
    corrupt = folder / "corrupt.png"
    Image.new("L", (24, 16), color=64).save(first)
    duplicate.write_bytes(first.read_bytes())
    Image.new("L", (12, 20), color=192).save(second)
    corrupt.write_bytes(b"not an image")
    (folder / "notes.txt").write_text("ignored", encoding="utf-8")
    source_bytes = {path.name: path.read_bytes() for path in folder.iterdir()}
    shown_dialogs = []
    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda dialog: shown_dialogs.append(dialog),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.presenter.connect_to_path(database_path)

        desktop.window.register_folder_requested.emit(str(folder))
        assert not desktop.window.register_folder_button.isEnabled()
        qtbot.waitUntil(
            lambda: not desktop.folder_registration_executor.is_active,
            timeout=5000,
        )
        qtbot.waitUntil(lambda: len(shown_dialogs) == 1)

        assert _registered_image_count(database_path) == 2
        assert desktop.window.image_list.count() == 2
        assert desktop.window.image_list.currentItem() is not None
        assert "Registered: 2" in shown_dialogs[-1].text()
        assert "Already registered: 1" in shown_dialogs[-1].text()
        assert "Failed: 1" in shown_dialogs[-1].text()
        assert "corrupt.png" in shown_dialogs[-1].detailedText()
        assert desktop.window.register_folder_button.isEnabled()

        desktop.window.register_folder_requested.emit(str(folder))
        qtbot.waitUntil(
            lambda: not desktop.folder_registration_executor.is_active,
            timeout=5000,
        )
        qtbot.waitUntil(lambda: len(shown_dialogs) == 2)

        assert _registered_image_count(database_path) == 2
        assert "Registered: 0" in shown_dialogs[-1].text()
        assert "Already registered: 3" in shown_dialogs[-1].text()
        assert "Failed: 1" in shown_dialogs[-1].text()
        assert {path.name: path.read_bytes() for path in folder.iterdir()} == source_bytes
    finally:
        desktop.shutdown()
        desktop.window.close()


def _upgrade_to_head(database_path: Path) -> None:
    upgrade_project_database(database_path, revision="head")


def _registered_image_count(database_path: Path) -> int:
    with sqlite3.connect(database_path) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM registered_images"
        ).fetchone()[0]
