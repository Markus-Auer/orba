from __future__ import annotations

from pathlib import Path

from orba.infrastructure.database import (
    resolve_default_database_path,
)


def test_default_database_path_resolves_from_injected_base_without_side_effects(
    tmp_path: Path,
) -> None:
    expected = tmp_path / "analysis.sqlite3"

    resolved = resolve_default_database_path(tmp_path)

    assert resolved == expected.resolve(strict=False)
    assert not expected.exists()


def test_default_database_path_is_independent_of_current_working_directory(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    resolved = resolve_default_database_path()

    assert resolved == tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3"
    assert not (tmp_path / ".dnao").exists()
