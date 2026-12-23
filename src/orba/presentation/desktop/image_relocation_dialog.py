"""Interactive image relocation, with worker-owned filesystem and database work."""
from pathlib import Path
from threading import Event
import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QProgressBar, QVBoxLayout,
)

from orba.application.image_relocation import RelocationCancelled
from orba.infrastructure.project_image_relocation import find_missing_images, relocate_images
from orba.presentation.desktop.project_opening import ProjectTask

logger = logging.getLogger(__name__)


class ImageRelocationDialog(QDialog):
    def __init__(self, path, availability, workers_active, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Missing image files")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.resize(550, 320)
        self.path = path
        self.availability = availability
        self.workers_active = workers_active
        self.relocated = []
        self.task = None
        self.cancelled = Event()
        self.close_after_search = False

        layout = QVBoxLayout(self)
        description = QLabel("Some registered images could not be found at their original locations. "
                             "Select the directory containing the original images to restore access.")
        description.setWordWrap(True)
        layout.addWidget(description)
        counts = QFormLayout()
        self.total = QLabel()
        self.available = QLabel()
        self.missing = QLabel()
        counts.addRow("Registered images", self.total)
        counts.addRow("Available images", self.available)
        counts.addRow("Missing images", self.missing)
        layout.addLayout(counts)
        layout.addWidget(QLabel("Image directory"))
        row = QHBoxLayout()
        self.directory = QLineEdit()
        self.directory.setObjectName("relocationDirectory")
        self.browse = QPushButton("Browse…")
        row.addWidget(self.directory)
        row.addWidget(self.browse)
        layout.addLayout(row)
        self.recursive = QCheckBox("Search subdirectories")
        self.recursive.setChecked(True)
        layout.addWidget(self.recursive)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.details_button = QPushButton("Show details")
        self.details_button.setCheckable(True)
        self.details_button.hide()
        layout.addWidget(self.details_button)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.hide()
        layout.addWidget(self.details)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton("Cancel search")
        self.cancel_button.hide()
        self.skip = QPushButton("Skip for now")
        self.locate = QPushButton("Locate images")
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.skip)
        buttons.addWidget(self.locate)
        layout.addLayout(buttons)
        self.browse.clicked.connect(self._browse)
        self.directory.textChanged.connect(self._controls)
        self.locate.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self._cancel)
        self.skip.clicked.connect(self.reject)
        self.details_button.toggled.connect(self.details.setVisible)
        self._counts()
        self._controls()

    def _counts(self):
        self.total.setText(str(self.availability.total))
        self.available.setText(str(self.availability.available))
        self.missing.setText(str(len(self.availability.missing)))

    def _controls(self):
        idle = self.task is None
        searchable = idle and bool(self.availability.missing)
        self.directory.setEnabled(searchable)
        self.browse.setEnabled(searchable)
        self.recursive.setEnabled(searchable)
        self.locate.setEnabled(searchable and bool(self.directory.text().strip()))
        self.skip.setEnabled(idle)
        self.skip.setText("Skip for now" if self.availability.missing else "Done")
        self.cancel_button.setVisible(not idle)
        self.cancel_button.setEnabled(not idle and not self.cancelled.is_set())
        self.progress.setVisible(not idle)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select image directory", self.directory.text())
        if folder:
            self.directory.setText(folder)

    def _start(self):
        if self.task is not None or not self.directory.text().strip() or not self.availability.missing:
            return
        if self.workers_active():
            self.status.setText("Wait for active project operations to finish, then locate images again.")
            return
        folder = Path(self.directory.text().strip())
        recursive = self.recursive.isChecked()
        self.cancelled.clear()
        self.close_after_search = False
        self.task = ProjectTask(lambda progress: relocate_images(
            self.path, folder, recursive, check=self._check, progress=progress))
        self.task.progress.connect(self._progress)
        self.task.finished.connect(self._finished)
        self.status.setText("Searching for images…")
        self._controls()
        self.task.start()

    def _check(self):
        if self.cancelled.is_set():
            raise RelocationCancelled()

    def _progress(self, message):
        if not self.cancelled.is_set():
            self.status.setText(message)

    def _cancel(self):
        self.cancelled.set()
        self.status.setText("Cancelling search…")
        self._controls()

    def reject(self):
        if self.task is not None:
            self.close_after_search = True
            self._cancel()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.task is not None:
            self.close_after_search = True
            self._cancel()
            event.ignore()
        else:
            super().closeEvent(event)

    def _finished(self):
        if self.task is None:
            return
        task, self.task = self.task, None
        task.wait()
        if isinstance(task.error, RelocationCancelled):
            self.status.setText("Search cancelled. Previously relocated images are saved.")
        elif task.error is not None:
            logger.error("Image relocation failed", exc_info=(type(task.error), task.error, task.error.__traceback__))
            self.status.setText(f"Could not complete relocation: {task.error}")
        else:
            result = task.result
            self.availability = result.availability
            self.relocated.extend(result.relocated)
            self._counts()
            self.status.setText(f"Relocated {len(result.relocated)} image(s). "
                                f"{len(self.availability.missing)} remaining missing. "
                                f"{len(self.relocated)} relocated in this session.")
            details = [f"Missing: {image.display_name} — {image.original_path}"
                       for image in self.availability.missing]
            details.extend(result.errors)
            self.details.setPlainText('\n'.join(details))
            self.details_button.setVisible(bool(details))
            if not details:
                self.details_button.setChecked(False)
        task.deleteLater()
        self._controls()
        if self.close_after_search:
            super().reject()


def show_image_relocation(opening, database_path, *, manual=False):
    """Use the same availability check before project publication and on demand."""
    try:
        availability = opening.run_task("Checking registered image files…", lambda _: find_missing_images(database_path),
                                    title="Checking image files")
    except Exception as error:
        logger.exception("Could not check registered image files")
        QMessageBox.warning(opening.window, "Image availability", f"Could not check registered image files: {error}")
        return ()
    if not availability.missing:
        if manual:
            opening.window.show_status_message("No registered image files are missing.")
        return ()
    dialog = ImageRelocationDialog(database_path, availability, opening.workers_active, opening.window)
    opening.window.project_opening_active = True
    try:
        dialog.exec()
    finally:
        if dialog.task is not None:
            dialog.cancelled.set()
            dialog._finished()
        opening.window.project_opening_active = False
        dialog.deleteLater()
    return tuple(dialog.relocated)
