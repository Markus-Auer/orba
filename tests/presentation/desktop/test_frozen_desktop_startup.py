from __future__ import annotations

import shutil
import pytest
from dataclasses import replace

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from orba.infrastructure.runtime_paths import RuntimePaths
from orba.presentation.desktop.composition import compose_desktop
from orba.presentation.desktop.qt_sam_adapters import QtSamPreferences
from orba.presentation.desktop.view_models import (
    SamLaunchMode,
    SamSetupMode,
    SamSetupValues,
)


@pytest.mark.parametrize("server_staged", [False, True])
@pytest.mark.parametrize("platform_name", ["win32", "linux"])
def test_frozen_startup_preserves_external_sam3_and_continues(
    qapp, qtbot, tmp_path, monkeypatch, server_staged, platform_name,
):
    source_runtime = RuntimePaths.discover()
    install = tmp_path / "installed desktop"
    package = install / "_internal" / "orba"
    shutil.copytree(
        source_runtime.migration_directory,
        package / "infrastructure" / "migrations",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    runtime = replace(
        source_runtime,
        user_data_directory=tmp_path / "user data",
        user_state_directory=tmp_path / "user state",
        user_log_directory=tmp_path / "user logs",
        frozen=True,
        platform_name=platform_name,
        python_executable=None,
        executable_directory=install,
        bundle_directory=install / "_internal",
        resource_directory=package,
    )
    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    preferences = QtSamPreferences(settings)
    if server_staged:
        runtime.sam_server_executable.parent.mkdir(parents=True)
        runtime.sam_server_executable.touch()
        runtime.sam_server_executable.chmod(0o755)
    # Retained source-development preferences must not offer an unusable launch.
    preferences.save(SamSetupValues(mode=SamSetupMode.LOCAL, launch_mode=SamLaunchMode.TERMINAL))
    monkeypatch.setattr(
        "orba.presentation.desktop.composition.QtSamPreferences",
        lambda: preferences,
    )

    def unexpected_error(*args):
        raise AssertionError("Frozen startup with packaged migrations should succeed.")

    monkeypatch.setattr(QMessageBox, "critical", unexpected_error)
    outside = tmp_path / "unrelated directory"
    outside.mkdir()
    monkeypatch.chdir(outside)
    desktop = compose_desktop(qapp, runtime_paths=runtime)
    qtbot.addWidget(desktop.window)

    try:
        desktop.window.show()
        desktop.startup()

        assert runtime.default_project.database_path.is_file()
        assert desktop.sam_dialog.isVisible()
        assert desktop.sam_dialog.local_radio.isEnabled()
        if not server_staged:
            assert desktop.sam_dialog.values().backend == "sam3"
            sam2_item = desktop.sam_dialog.backend_selector.model().item(0)
            assert not sam2_item.isEnabled()
            assert "unavailable" in sam2_item.toolTip()
        assert desktop.sam_dialog.existing_radio.isEnabled()
        assert desktop.sam_dialog.none_radio.isEnabled()
        assert desktop.sam_dialog.launch_mode_selector.count() == 1
        assert desktop.sam_dialog.launch_mode_selector.itemData(0) == SamLaunchMode.DIRECT.value

        desktop.sam_dialog.none_radio.setChecked(True)
        desktop.sam_dialog.continue_button.click()

        assert not desktop.sam_dialog.isVisible()
        assert desktop.sam_connection_controller.connected_url is None
        assert desktop.window.register_image_button.isEnabled()
        assert desktop.window.image_list.isEnabled()
        assert desktop.window.strategy_selector.currentData() == "mock"
        for topic in ("segmentation", "alignment", "shape", "protein"):
            desktop.window.show_workflow_help(topic)
            help_dialog = desktop.window.workflow_help
            assert help_dialog.isVisible() and help_dialog.topic == topic
            assert "Scientific limitations" in help_dialog.browser.toPlainText()
            help_dialog.close()
        assert not list(outside.iterdir())
    finally:
        desktop.shutdown()
        desktop.window.close()
