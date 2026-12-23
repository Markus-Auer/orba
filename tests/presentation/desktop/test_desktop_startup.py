from __future__ import annotations

import sqlite3
from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from orba.infrastructure.project_initialization import upgrade_project_database

from orba.infrastructure.project_database import (
    EXPECTED_PROJECT_DATABASE_REVISION,
    register_image_in_existing_project,
)
from orba.presentation.desktop.composition import compose_desktop




def test_valid_default_database_connects_and_loads_registered_images(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade(database_path, "head")
    Image.new("L", (24, 16), color=128).save(image_path)
    registered = register_image_in_existing_project(database_path, image_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("startup must not open a file picker")
        ),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        assert desktop.attempt_default_project_connection() is True

        assert desktop.window.database_path_display.text() == str(
            database_path.resolve()
        )
        assert desktop.window.image_list.count() == 1
        assert (
            desktop.window.image_list.item(0).data(Qt.ItemDataRole.UserRole)
            == registered.image_id
        )
        assert desktop.window.register_image_button.isEnabled()
        assert desktop.window.refresh_button.isEnabled()
        assert desktop.window.run_segmentation_button.isEnabled() is False
        assert desktop.window.image_list.currentItem() is None
        assert "Connected to project with 1 registered image" in (
            desktop.window.statusBar().currentMessage()
        )
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_missing_default_database_is_bootstrapped_without_a_picker(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("startup must not open a file picker")
        ),
    )
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("a missing default is not an error")
        ),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        assert desktop.attempt_default_project_connection() is True

        assert desktop.window.connect_button.isEnabled()
        assert (tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3").is_file()
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_startup_shows_sam_dialog_and_continue_without_keeps_desktop_usable(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    image_path = tmp_path / "sample.png"
    _upgrade(database_path, "head")
    Image.new("L", (24, 16), color=128).save(image_path)
    register_image_in_existing_project(database_path, image_path)
    monkeypatch.chdir(tmp_path)
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        desktop.window.show()
        desktop.startup()

        assert desktop.sam_dialog.isVisible()
        assert desktop.window.database_path_display.text() == str(
            database_path.resolve()
        )
        desktop.sam_dialog.none_radio.setChecked(True)
        desktop.sam_dialog.continue_button.click()

        assert not desktop.sam_dialog.isVisible()
        assert desktop.window.register_image_button.isEnabled()
        assert desktop.window.image_list.isEnabled()
        assert desktop.window.sam_connection_display.text() == "Not connected"
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_invalid_default_is_preserved_and_manual_alternative_can_open(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    default_path = tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    default_path.parent.mkdir(parents=True)
    original_bytes = b"not a SQLite database"
    default_path.write_bytes(original_bytes)
    alternative_path = tmp_path / "alternative.sqlite3"
    _upgrade(alternative_path, "head")
    monkeypatch.chdir(tmp_path)
    modal_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *args: modal_calls.append(args),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        assert desktop.attempt_default_project_connection() is False

        assert default_path.read_bytes() == original_bytes
        assert desktop.window.database_path_display.text() == "Not connected"
        assert desktop.window.connect_button.isEnabled()
        assert "default project database" in modal_calls[-1][2].lower()

        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda *_args: (str(alternative_path), "SQLite databases"),
        )
        desktop.window.connect_button.click()

        assert desktop.window.database_path_display.text() == str(
            alternative_path.resolve()
        )
        assert desktop.window.refresh_button.isEnabled()
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_outdated_default_is_backed_up_and_migrated(
    qapp, qtbot, tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    _upgrade(database_path, "0001_initial_schema")
    monkeypatch.chdir(tmp_path)
    modal_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *args: modal_calls.append(args),
    )
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)

    try:
        assert desktop.attempt_default_project_connection() is True

        assert _revision(database_path) == "0009_automatic_occupancy"
        backup, = database_path.parent.glob("DNAO-backups/*/backup.sqlite3")
        assert _revision(backup) == "0001_initial_schema"
        assert desktop.window.database_path_display.text() == str(database_path)
        assert not modal_calls
        assert desktop.window.connect_button.isEnabled()
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_create_project_switches_to_new_empty_database(qapp, qtbot, tmp_path, monkeypatch):
    old_path = tmp_path / "old.sqlite3"
    _upgrade(old_path, "head")
    image_path = tmp_path / "sample.png"
    Image.new("L", (24, 16)).save(image_path)
    register_image_in_existing_project(old_path, image_path)
    new_path = tmp_path / "new.sqlite3"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(new_path.with_suffix("")), ""))
    desktop = compose_desktop(qapp, database_path=old_path)
    qtbot.addWidget(desktop.window)
    try:
        assert desktop.attempt_default_project_connection()
        assert desktop.window.image_list.count() == 1
        desktop.window.create_project_button.click()
        assert desktop.window.database_path_display.text() == str(new_path)
        assert desktop.window.image_list.count() == 1
        assert desktop.window.image_list.item(0).text() == "No registered images."
        assert desktop.window.register_image_button.isEnabled()
        assert _revision(new_path) == EXPECTED_PROJECT_DATABASE_REVISION
        assert desktop.presenter.connect_to_path(old_path)
        assert desktop.window.image_list.count() == 1
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_create_project_cancel_and_existing_file_preserve_current_project(qapp, qtbot, tmp_path, monkeypatch):
    old_path = tmp_path / "old.sqlite3"
    _upgrade(old_path, "head")
    existing = tmp_path / "existing.sqlite3"
    existing.write_bytes(b"existing data")
    selections = iter(["", str(existing)])
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (next(selections), ""))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[2]))
    desktop = compose_desktop(qapp, database_path=old_path)
    qtbot.addWidget(desktop.window)
    try:
        assert desktop.attempt_default_project_connection()
        desktop.window.create_project_button.click()
        assert not errors
        assert desktop.window.database_path_display.text() == str(old_path)
        desktop.window.create_project_button.click()
        assert "already exists" in errors[-1]
        assert existing.read_bytes() == b"existing data"
        assert desktop.window.database_path_display.text() == str(old_path)
    finally:
        desktop.shutdown()
        desktop.window.close()


def _upgrade(database_path: Path, revision: str) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    upgrade_project_database(database_path, revision=revision)


def _revision(database_path: Path) -> str:
    with sqlite3.connect(database_path) as connection:
        row = connection.execute("SELECT version_num FROM alembic_version").fetchone()
    assert row is not None
    return str(row[0])


def test_explicit_old_project_cancel_then_update(qapp, qtbot, tmp_path, monkeypatch):
    from orba.presentation.desktop.project_opening import QtProjectOpening
    from orba.presentation.desktop.presenter import ProjectConnectionSource
    path = tmp_path / "selected.sqlite3"
    _upgrade(path, "0007_binding_site_regions")
    desktop = compose_desktop(qapp)
    qtbot.addWidget(desktop.window)
    choices = iter([False, True])
    seen = []
    def confirm(self, selected):
        seen.append(selected)
        return next(choices)
    monkeypatch.setattr(QtProjectOpening, "confirm_update", confirm)
    try:
        assert desktop.attempt_default_project_connection()
        previous = desktop.window.database_path_display.text()
        assert not desktop.presenter.connect_to_path(path, source=ProjectConnectionSource.MANUAL)
        assert desktop.window.database_path_display.text() == previous
        assert _revision(path) == "0007_binding_site_regions" and not (tmp_path / "DNAO-backups").exists()
        assert desktop.presenter.connect_to_path(path)
        assert desktop.window.database_path_display.text() == str(path)
        assert seen == [path, path]
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_explicit_startup_upgrade_failure_shows_backup(qapp, qtbot, tmp_path, monkeypatch):
    from orba.infrastructure import project_migration
    from orba.presentation.desktop.project_opening import QtProjectOpening
    path = tmp_path / "selected.sqlite3"
    _upgrade(path, "0007_binding_site_regions")
    monkeypatch.setattr(QtProjectOpening, "confirm_update", lambda self, path: True)
    def fail(*args):
        raise RuntimeError("Injected failure after backup")
    monkeypatch.setattr(project_migration, "_upgrade_transaction", fail)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[2]))
    desktop = compose_desktop(qapp, database_path=path)
    qtbot.addWidget(desktop.window)
    try:
        assert not desktop.attempt_default_project_connection()
        backup, = tmp_path.glob("DNAO-backups/*/backup.sqlite3")
        assert str(backup) in errors[-1]
        assert desktop.window.database_path_display.text() == "Not connected"
        assert _revision(backup) == _revision(path) == "0007_binding_site_regions"
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_progress_stays_responsive_during_upgrade(qapp, qtbot, tmp_path, monkeypatch):
    from threading import Event
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QProgressDialog
    from orba.infrastructure import project_migration
    from orba.presentation.desktop.project_opening import QtProjectOpening

    path = tmp_path / "slow.sqlite3"
    _upgrade(path, "0007_binding_site_regions")
    monkeypatch.setattr(QtProjectOpening, "confirm_update", lambda *_: True)
    original = project_migration._backup
    release = Event()
    def slow_backup(*args):
        if not release.wait(5):
            raise TimeoutError("The UI did not show migration progress")
        return original(*args)
    monkeypatch.setattr(project_migration, "_backup", slow_backup)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_: None)
    desktop = compose_desktop(qapp, database_path=path)
    qtbot.addWidget(desktop.window)
    observed = []
    def check_progress():
        for dialog in desktop.window.findChildren(QProgressDialog):
            if dialog.isVisible() and "Backing up" in dialog.labelText():
                observed.append(desktop.window.project_opening_active)
                release.set()
    timer = QTimer()
    timer.timeout.connect(check_progress)
    timer.start(40)
    try:
        assert desktop.attempt_default_project_connection()
        assert observed and all(observed)
    finally:
        timer.stop()
        release.set()
        desktop.shutdown()
        desktop.window.close()
