from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from orba.presentation.desktop.presenter import (
    OverlayImageSaveOutcome,
    OverlayImageSaveResult,
)


class QtProjectPathSelector:
    """Select project database paths without validating them."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        suggested_database_path: Path | str | None = None,
    ) -> None:
        self._parent = parent
        self._suggested_database_path = (
            Path(suggested_database_path)
            if suggested_database_path is not None
            else None
        )
        self._last_directory: Path | None = None

    def choose_existing_database(self) -> str | None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self._parent,
            "Open Project Database",
            self._initial_location(),
            "SQLite databases (*.sqlite *.sqlite3 *.db);;All files (*)",
        )
        if not path:
            return None
        self._last_directory = Path(path).parent
        return path

    def choose_new_database(self) -> Path | None:
        location = Path(self._initial_location())
        if location.is_file():
            location = location.parent
        path, _selected_filter = QFileDialog.getSaveFileName(
            self._parent,
            "Create Project Database",
            str(location / "project.sqlite3"),
            "SQLite databases (*.sqlite *.sqlite3 *.db)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return None
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".sqlite3")
        self._last_directory = destination.parent
        return destination

    def _initial_location(self) -> str:
        if self._last_directory is not None:
            return str(self._last_directory)
        if self._suggested_database_path is None:
            return ""
        if self._suggested_database_path.is_file():
            return str(self._suggested_database_path)
        if self._suggested_database_path.parent.is_dir():
            return str(self._suggested_database_path.parent)
        return str(self._suggested_database_path.parent.parent)


class QtOverlayImageExporter:
    def __init__(self, parent: QWidget | None = None) -> None:
        self._parent = parent

    def is_readable(self, source_path: str) -> bool:
        path = Path(source_path)
        if not path.is_file():
            return False
        try:
            with path.open("rb") as source:
                source.read(1)
        except OSError:
            return False
        return True

    def choose_destination(self, suggested_destination: str) -> Path | None:
        selected, _ = QFileDialog.getSaveFileName(
            self._parent, "Save Overlay Image As…", suggested_destination, "PNG images (*.png)",
        )
        if not selected:
            return None
        destination = Path(selected)
        if destination.suffix.lower() != ".png":
            destination = Path(f"{destination}.png")
            if destination.exists() and QMessageBox.question(
                self._parent, "Replace Overlay Image?", f"{destination.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return None
        return destination

    def save_copy(
        self,
        source_path: str,
        suggested_destination: str,
    ) -> OverlayImageSaveResult:
        if not self.is_readable(source_path):
            return OverlayImageSaveResult(
                OverlayImageSaveOutcome.SOURCE_UNAVAILABLE
            )

        selected_path, _selected_filter = QFileDialog.getSaveFileName(
            self._parent,
            "Save Overlay Image As…",
            suggested_destination,
            "PNG images (*.png)",
        )
        if not selected_path:
            return OverlayImageSaveResult(OverlayImageSaveOutcome.CANCELLED)

        destination = Path(selected_path)
        extension_was_appended = destination.suffix.lower() != ".png"
        if extension_was_appended:
            destination = Path(f"{destination}.png")

        if (
            extension_was_appended
            and destination.exists()
            and QMessageBox.question(
                self._parent,
                "Replace Overlay Image?",
                f"{destination.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return OverlayImageSaveResult(OverlayImageSaveOutcome.CANCELLED)

        source = Path(source_path)
        if self._same_file(source, destination):
            return OverlayImageSaveResult(OverlayImageSaveOutcome.FAILED)

        temporary_path: Path | None = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            shutil.copyfile(source, temporary_path)
            os.replace(temporary_path, destination)
        except OSError:
            outcome = (
                OverlayImageSaveOutcome.SOURCE_UNAVAILABLE
                if not self.is_readable(source_path)
                else OverlayImageSaveOutcome.FAILED
            )
            return OverlayImageSaveResult(outcome)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

        return OverlayImageSaveResult(
            OverlayImageSaveOutcome.SAVED,
            str(destination),
        )

    @staticmethod
    def _same_file(source: Path, destination: Path) -> bool:
        try:
            if source.resolve() == destination.resolve():
                return True
        except OSError:
            pass

        if not destination.exists():
            return False
        try:
            return source.samefile(destination)
        except OSError:
            return False
