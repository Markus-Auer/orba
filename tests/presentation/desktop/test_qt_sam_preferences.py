from __future__ import annotations

from PySide6.QtCore import QSettings

from orba.presentation.desktop.qt_sam_adapters import (
    QtSamPreferences,
)
from orba.presentation.desktop.view_models import (
    SamSetupMode,
    SamSetupValues,
)


def test_preferences_round_trip_in_isolated_ini(tmp_path) -> None:
    settings = QSettings(
        str(tmp_path / "settings.ini"), QSettings.Format.IniFormat
    )
    preferences = QtSamPreferences(settings)
    expected = SamSetupValues(
        mode=SamSetupMode.LOCAL,
        sam_repo_path="/SAM repo",
        model_checkpoint="/models/checkpoint.pt",
        model_config="configs/model.yaml",
        device="cuda",
        port=8010,
        remote_url="http://sam.test:8008",
    )

    preferences.save(expected)

    assert QtSamPreferences(settings).load() == expected
    assert settings.value("sam/v1/state") is None
    assert not any(
        marker in key
        for key in settings.allKeys()
        for marker in ("owned", "pid", "process", "control", "shutdown")
    )


def test_preferences_never_store_credential_bearing_url(tmp_path) -> None:
    settings = QSettings(
        str(tmp_path / "settings.ini"), QSettings.Format.IniFormat
    )
    preferences = QtSamPreferences(settings)

    preferences.save(
        SamSetupValues(
            mode=SamSetupMode.NONE,
            remote_url="https://user:secret@sam.test",
        )
    )

    assert settings.value("sam/v1/remote_url") is None
    assert "secret" not in (tmp_path / "settings.ini").read_text()
