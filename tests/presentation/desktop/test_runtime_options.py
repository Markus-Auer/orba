from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from orba.application.segmentation_ports import SegmentationRunConfiguration
from orba.infrastructure.project_initialization import upgrade_project_database
from orba.infrastructure.runtime_paths import RuntimePaths
from orba.presentation.desktop import composition
from orba.presentation.desktop.qt_sam_adapters import QtSamPreferences
from orba.presentation.desktop.runtime_options import parse_runtime_options
from orba.presentation.desktop.sam_setup_dialog import SamSetupDialog
from orba.presentation.desktop.view_models import SamLaunchMode, SamSetupValues


def test_desktop_options_preserve_qt_arguments():
    options, qt = parse_runtime_options([
        "--db-path", "project with spaces.sqlite3", "--artifact-root", "artifacts",
        "--sam-server-executable", "server executable",
        "-platform", "offscreen",
    ])
    assert options.database_path == Path("project with spaces.sqlite3")
    assert options.artifact_root == Path("artifacts")
    assert options.sam_server_executable == Path("server executable")
    assert qt == ["-platform", "offscreen"]


@pytest.mark.parametrize("same_as_default", [False, True])
def test_explicit_database_path_is_never_bootstrapped(qapp, qtbot, tmp_path, monkeypatch, same_as_default):
    runtime = RuntimePaths.discover()
    path = runtime.default_project.database_path if same_as_default else tmp_path / "missing" / "research.sqlite3"
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    desktop = composition.compose_desktop(qapp, runtime_paths=runtime, database_path=path)
    qtbot.addWidget(desktop.window)
    try:
        assert desktop.attempt_default_project_connection() is False
        assert not path.parent.exists()
        assert errors
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_artifact_override_is_used_for_managed_bootstrap(qapp, qtbot, tmp_path):
    root = tmp_path / "custom artifacts"
    desktop = composition.compose_desktop(qapp, artifact_root=root)
    qtbot.addWidget(desktop.window)
    try:
        assert desktop.attempt_default_project_connection() is True
        assert root.is_dir()
        assert desktop.presenter._active_project.project_paths.artifact_root == root
    finally:
        desktop.shutdown()
        desktop.window.close()


def test_manual_project_switch_retains_configured_root_and_stored_references(tmp_path):
    root = tmp_path / "selected artifacts"
    factory = composition.ExistingProjectDatabaseFactory(artifact_root=root)
    image = tmp_path / "image.png"
    Image.new("L", (40, 30)).save(image)
    projects = []
    for name in ("first", "second"):
        database = tmp_path / name / "research.sqlite3"
        upgrade_project_database(database)
        project = factory.open(database)
        try:
            image_id = project.register_image(image)
            result = project.run_segmentation(image_id, SegmentationRunConfiguration())
            assert Path(result.visualization_path).is_relative_to(root)
        finally:
            project.close()
        # Preserve a legacy relative reference when reopening another project.
        reference = f"legacy/{name}.png"
        with sqlite3.connect(database) as connection:
            connection.execute(
                "update segmentation_jobs set visualization_path = ? where job_id = ?",
                (reference, result.job_id),
            )
        projects.append((database, result.job_id, reference, database.read_bytes()))

    for database, job_id, reference, before in projects:
        project = factory.open(database)
        try:
            assert project.project_paths.database_path == database
            assert project.project_paths.artifact_root == root
            assert project.get_segmentation_result(job_id).job.visualization_path == reference
        finally:
            project.close()
        assert database.read_bytes() == before
        assert not (database.parent / "artifacts").exists()


def test_bootstrap_failure_keeps_open_project_available_and_shows_sam_dialog(qapp, qtbot, monkeypatch):
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    def fail(*args, **kwargs):
        raise composition.DefaultProjectInitializationError("injected")
    monkeypatch.setattr("orba.presentation.desktop.project_opening.ensure_default_project", fail)
    desktop = composition.compose_desktop(qapp)
    qtbot.addWidget(desktop.window)
    try:
        desktop.startup()
        assert errors
        assert desktop.window.connect_button.isEnabled()
        assert desktop.sam_dialog.isVisible()
        assert desktop.window.database_path_display.text() == "Not connected"
    finally:
        desktop.shutdown()
        desktop.sam_dialog.close()
        desktop.window.close()


def test_missing_terminal_disables_only_debug_mode(qtbot):
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    dialog.set_values(SamSetupValues(launch_mode=SamLaunchMode.TERMINAL))
    dialog.set_launch_capabilities({SamLaunchMode.DIRECT: (True, ""), SamLaunchMode.TERMINAL: (False, "No terminal")})
    assert dialog.local_radio.isEnabled()
    assert dialog.values().launch_mode is SamLaunchMode.DIRECT
    assert not dialog.launch_mode_selector.model().item(1).isEnabled()
    dialog.set_launch_capabilities({SamLaunchMode.DIRECT: (False, "Missing server"), SamLaunchMode.TERMINAL: (False, "No terminal")})
    assert dialog.local_radio.isEnabled()
    assert dialog.values().backend == "sam3"
    assert not dialog.backend_selector.model().item(0).isEnabled()


def test_frozen_dialog_ignores_saved_terminal_choice_and_offers_only_direct(qtbot):
    dialog = SamSetupDialog(allow_terminal=False)
    qtbot.addWidget(dialog)
    dialog.set_values(SamSetupValues(launch_mode=SamLaunchMode.TERMINAL))
    assert dialog.launch_mode_selector.count() == 1
    assert dialog.values().launch_mode is SamLaunchMode.DIRECT


def test_client_only_installation_can_select_external_sam3(qtbot):
    dialog = SamSetupDialog(allow_terminal=False)
    qtbot.addWidget(dialog)
    dialog.set_launch_capabilities({SamLaunchMode.DIRECT: (False, "Missing SAM2")})
    assert dialog.local_radio.isEnabled()
    assert dialog.values().backend == "sam3"
    assert not dialog.backend_selector.model().item(0).isEnabled()


@pytest.mark.parametrize("raw", [None, "invalid", "terminal"])
def test_launch_preferences_preserve_old_settings_and_default_to_direct(tmp_path, raw):
    settings = QSettings(str(tmp_path / "sam.ini"), QSettings.Format.IniFormat)
    settings.setValue("sam/v1/sam_repo_path", "/existing repo")
    if raw is not None:
        settings.setValue("sam/v1/launch_mode", raw)
    preferences = QtSamPreferences(settings)
    values = preferences.load()
    assert values.sam_repo_path == "/existing repo"
    assert values.launch_mode is (SamLaunchMode.TERMINAL if raw == "terminal" else SamLaunchMode.DIRECT)
    expected = replace(values, launch_mode=SamLaunchMode.TERMINAL)
    preferences.save(expected)
    assert preferences.load() == expected
