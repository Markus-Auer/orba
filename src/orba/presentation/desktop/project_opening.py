"""Desktop consent and delayed progress for opening an existing project."""
from pathlib import Path

from PySide6.QtCore import QEventLoop, QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import QMessageBox, QProgressDialog

from orba.infrastructure.project_initialization import create_project_database, ensure_default_project
from orba.infrastructure.project_migration import ProjectMigrationError, ProjectUpgrade, inspect_project, upgrade_existing_project
from orba.infrastructure.project_database import open_existing_project_database
from orba.presentation.desktop.presenter import ProjectConnectionSource


class ProjectTask(QThread):
    progress = Signal(str)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.operation(self.progress.emit)
        except Exception as error:
            self.error = error


class QtProjectOpening:
    def __init__(self, window, runtime, paths):
        self.window = window
        self.runtime = runtime
        self.paths = paths
        self.workers_active = lambda: False

    def run_task(self, message, operation, *, title="Opening project"):
        task = ProjectTask(operation)
        loop = QEventLoop()
        dialog = QProgressDialog(message, "", 0, 0, self.window)
        dialog.setCancelButton(None)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        dialog.setMinimumDuration(2**31 - 1)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(dialog.show)
        task.progress.connect(dialog.setLabelText)
        task.finished.connect(loop.quit)
        self.window.project_opening_active = True
        self.window.setEnabled(False)
        try:
            timer.start(450)
            task.start()
            loop.exec()
            task.wait()
        finally:
            timer.stop()
            dialog.close()
            dialog.deleteLater()
            self.window.setEnabled(True)
            self.window.project_opening_active = False
        if task.error is not None:
            raise task.error
        return task.result

    def confirm_update(self, path):
        dialog = QMessageBox(self.window)
        dialog.setWindowTitle("Update project")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"Update {path.name} to open it with this version of ORBA?")
        dialog.setInformativeText(f"A backup will be saved in {path.parent / 'DNAO-backups'} before the update.")
        accept = dialog.addButton("Update and Open Project", QMessageBox.ButtonRole.AcceptRole)
        cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        return dialog.clickedButton() == accept

    def open(self, path, source):
        path = Path(path)
        if source is ProjectConnectionSource.CREATE:
            def create(_progress):
                create_project_database(path, migration_directory=self.runtime.migration_directory)
                return open_existing_project_database(path)

            return self.run_task("Creating your project…", create, title="Creating project")

        managed = source is ProjectConnectionSource.DEFAULT_STARTUP

        def inspect(_progress):
            if managed:
                try:
                    path.lstat()
                except FileNotFoundError:
                    ensure_default_project(self.runtime, artifact_root=self.paths.artifact_root)
                self.paths.artifact_root.mkdir(parents=True, exist_ok=True)
            return inspect_project(path, self.runtime)

        project = self.run_task("Checking your project…", inspect)
        if not isinstance(project, ProjectUpgrade):
            return project
        if self.workers_active():
            raise ProjectMigrationError("Wait for active project operations to finish, then open the project again.", path=path)
        if not managed and not self.confirm_update(path):
            return None

        def upgrade(progress):
            upgrade_existing_project(project, self.runtime, automatic=managed, progress=progress)
            return open_existing_project_database(path)

        return self.run_task("Backing up your project…", upgrade)
