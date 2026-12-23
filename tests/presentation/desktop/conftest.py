from __future__ import annotations

import os
import pytest


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolate_shape_display_preferences(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from orba.presentation.desktop import shape_reference_preferences
    monkeypatch.setattr(shape_reference_preferences, "QSettings", lambda *args: QSettings(
        str(tmp_path / "shape-display.ini"), QSettings.Format.IniFormat))


@pytest.fixture(autouse=True)
def accept_existing_result_reruns(monkeypatch):
    """Existing integration scenarios explicitly request reruns; avoid modal waits.

    Warning-specific tests override this answer and assert its invocation.
    """
    from orba.presentation.desktop.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "confirm_segmentation_rerun", lambda self, count: True)
