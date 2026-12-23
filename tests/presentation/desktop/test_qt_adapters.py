from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox

from orba.presentation.desktop.presenter import (
    OverlayImageSaveOutcome,
)
from orba.presentation.desktop.qt_adapters import (
    QtOverlayImageExporter,
    QtProjectPathSelector,
)


def test_selected_path_is_returned_unchanged(monkeypatch, qapp) -> None:
    calls = []

    def select(*args):
        calls.append(args)
        return ("relative/project.sqlite3", "SQLite databases")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", select)

    assert QtProjectPathSelector().choose_existing_database() == "relative/project.sqlite3"
    assert calls[0][1:] == (
        "Open Project Database",
        "",
        "SQLite databases (*.sqlite *.sqlite3 *.db);;All files (*)",
    )


def test_cancel_returns_none(monkeypatch, qapp) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: ("", "All files"))

    assert QtProjectPathSelector().choose_existing_database() is None


def test_selector_starts_at_existing_suggested_database(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    database_path = tmp_path / ".dnao" / "analysis.sqlite3"
    database_path.parent.mkdir()
    database_path.write_bytes(b"candidate")
    calls = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args: (calls.append(args) or ("", "All files")),
    )

    QtProjectPathSelector(
        suggested_database_path=database_path
    ).choose_existing_database()

    assert calls[0][2] == str(database_path)


def test_selector_starts_inside_existing_default_directory_without_creating_file(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    database_path = tmp_path / ".dnao" / "analysis.sqlite3"
    database_path.parent.mkdir()
    calls = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args: (calls.append(args) or ("", "All files")),
    )

    QtProjectPathSelector(
        suggested_database_path=database_path
    ).choose_existing_database()

    assert calls[0][2] == str(database_path.parent)
    assert not database_path.exists()


def test_selector_starts_at_project_root_when_default_directory_is_missing(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    database_path = tmp_path / ".dnao" / "analysis.sqlite3"
    calls = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args: (calls.append(args) or ("", "All files")),
    )

    QtProjectPathSelector(
        suggested_database_path=database_path
    ).choose_existing_database()

    assert calls[0][2] == str(tmp_path)
    assert not database_path.parent.exists()


def test_selector_remembers_last_selected_directory_for_process_lifetime(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    selected_path = tmp_path / "other" / "project.sqlite3"
    calls = []
    results = [(str(selected_path), "SQLite databases"), ("", "All files")]

    def choose(*args):
        calls.append(args)
        return results.pop(0)

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    selector = QtProjectPathSelector(
        suggested_database_path=tmp_path / ".dnao" / "analysis.sqlite3"
    )

    assert selector.choose_existing_database() == str(selected_path)
    assert selector.choose_existing_database() is None

    assert calls[1][2] == str(selected_path.parent)


def test_overlay_exporter_reports_readable_regular_files(tmp_path: Path) -> None:
    source = tmp_path / "overlay.png"
    source.write_bytes(b"png bytes")
    exporter = QtOverlayImageExporter()

    assert exporter.is_readable(str(source))
    assert not exporter.is_readable(str(tmp_path))
    assert not exporter.is_readable(str(tmp_path / "missing.png"))


def test_overlay_export_cancellation_does_nothing(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    source = tmp_path / "overlay.png"
    source.write_bytes(b"source")
    calls = []

    def cancel(*args):
        calls.append(args)
        return ("", "PNG images")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel)

    result = QtOverlayImageExporter().save_copy(
        str(source),
        str(tmp_path / "sample_segmentation_overlay.png"),
    )

    assert result.outcome is OverlayImageSaveOutcome.CANCELLED
    assert result.destination is None
    assert source.read_bytes() == b"source"
    assert calls[0][1:] == (
        "Save Overlay Image As…",
        str(tmp_path / "sample_segmentation_overlay.png"),
        "PNG images (*.png)",
    )


def test_overlay_export_atomically_copies_png_and_preserves_source(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    source = tmp_path / "managed-overlay.png"
    destination_without_extension = tmp_path / "research-copy"
    destination = tmp_path / "research-copy.png"
    source.write_bytes(b"generated overlay")
    destination.write_bytes(b"old copy")
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(destination_without_extension), "PNG images"),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args: QMessageBox.StandardButton.Yes,
    )

    result = QtOverlayImageExporter().save_copy(
        str(source),
        str(tmp_path / "suggested.png"),
    )

    assert result.outcome is OverlayImageSaveOutcome.SAVED
    assert result.destination == str(destination)
    assert destination.read_bytes() == b"generated overlay"
    assert source.read_bytes() == b"generated overlay"
    assert not list(tmp_path.glob(".research-copy.png.*.tmp"))


def test_overlay_export_respects_overwrite_rejection_after_adding_extension(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    source = tmp_path / "managed-overlay.png"
    selected_path = tmp_path / "research-copy"
    destination = tmp_path / "research-copy.png"
    source.write_bytes(b"generated overlay")
    destination.write_bytes(b"existing copy")
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(selected_path), "PNG images"),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args: QMessageBox.StandardButton.No,
    )

    result = QtOverlayImageExporter().save_copy(
        str(source),
        str(tmp_path / "suggested.png"),
    )

    assert result.outcome is OverlayImageSaveOutcome.CANCELLED
    assert destination.read_bytes() == b"existing copy"
    assert source.read_bytes() == b"generated overlay"


def test_overlay_export_rejects_managed_source_as_destination(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    source = tmp_path / "overlay.png"
    source.write_bytes(b"source")
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(source), "PNG images"),
    )

    result = QtOverlayImageExporter().save_copy(str(source), str(source))

    assert result.outcome is OverlayImageSaveOutcome.FAILED
    assert source.read_bytes() == b"source"


def test_overlay_export_distinguishes_missing_source_from_copy_failure(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    exporter = QtOverlayImageExporter()
    missing = tmp_path / "missing.png"
    assert exporter.save_copy(str(missing), str(tmp_path / "copy.png")).outcome is (
        OverlayImageSaveOutcome.SOURCE_UNAVAILABLE
    )

    source = tmp_path / "overlay.png"
    source.write_bytes(b"source")
    destination = tmp_path / "copy.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(destination), "PNG images"),
    )

    def fail_copy(_source, _destination):
        raise OSError("copy failed")

    monkeypatch.setattr(
        "orba.presentation.desktop.qt_adapters.shutil.copyfile",
        fail_copy,
    )

    result = exporter.save_copy(str(source), str(destination))

    assert result.outcome is OverlayImageSaveOutcome.FAILED
    assert not destination.exists()
    assert not list(tmp_path.glob(".copy.png.*.tmp"))


def test_overlay_export_reports_source_removed_after_dialog(
    monkeypatch, qapp, tmp_path: Path
) -> None:
    source = tmp_path / "overlay.png"
    destination = tmp_path / "copy.png"
    source.write_bytes(b"source")

    def remove_source_before_copy(*_args):
        source.unlink()
        return (str(destination), "PNG images")

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        remove_source_before_copy,
    )

    result = QtOverlayImageExporter().save_copy(
        str(source),
        str(destination),
    )

    assert result.outcome is OverlayImageSaveOutcome.SOURCE_UNAVAILABLE
    assert not destination.exists()
    assert not list(tmp_path.glob(".copy.png.*.tmp"))
