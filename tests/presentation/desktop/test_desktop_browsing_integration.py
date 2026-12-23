from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt

from orba.application.image_queries import (
    RegisteredImageDetails,
    RegisteredImageSummary,
)
from orba.application.sam_startup import (
    LocalSamProcessState,
    LocalSamProcessStatus,
    LocalSamStopOutcome,
    LocalSamStopResult,
)
from orba.presentation.desktop import composition
from orba.presentation.desktop.main_window import MainWindow
from orba.presentation.desktop.presenter import (
    DesktopBrowsingPresenter,
    ProjectOpenFailure,
    ProjectOpenFailureReason,
    ProjectQueryFailure,
)


class UnusedSegmentationExecutor:
    def submit(self, **_kwargs):
        raise AssertionError("segmentation execution is not expected")


class UnusedFolderRegistrationExecutor:
    def submit(self, **_kwargs):
        raise AssertionError("folder registration is not expected")


class UnusedOverlayImageExporter:
    def is_readable(self, _source_path: str) -> bool:
        return False

    def save_copy(self, _source_path: str, _suggested_destination: str):
        raise AssertionError("overlay-image export is not expected")


class ShutdownRecorder:
    def __init__(self, name: str, events: list[str]) -> None:
        self._name = name
        self._events = events

    def shutdown(self) -> None:
        self._events.append(self._name)


class OwnedSamProcess:
    def __init__(self) -> None:
        self.stop_calls = 0

    def status(self) -> LocalSamProcessStatus:
        return LocalSamProcessStatus(LocalSamProcessState.RUNNING)

    def stop(self) -> LocalSamStopResult:
        self.stop_calls += 1
        return LocalSamStopResult(LocalSamStopOutcome.GRACEFUL)


def test_connect_refresh_failure_replacement_and_shutdown(qtbot, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(
        "orba.presentation.desktop.main_window.QMessageBox.critical",
        lambda *_args: None,
    )
    old = FakeProject(
        [(_summary("old", "old.png"),), (_summary("refreshed", "new.png"),)]
    )
    failed_candidate = FakeProject([ProjectQueryFailure("failed")])
    factory = FakeFactory([old, failed_candidate])
    selector = FakeSelector("old.sqlite3")
    presenter = DesktopBrowsingPresenter(
        view=window,
        path_selector=selector,
        project_factory=factory,
        folder_registration_executor=UnusedFolderRegistrationExecutor(),
        segmentation_executor=UnusedSegmentationExecutor(),
        overlay_image_exporter=UnusedOverlayImageExporter(),
    )

    window.connect_requested.connect(presenter.connect_requested)
    window.refresh_requested.connect(presenter.refresh_requested)
    window.connect_requested.emit()

    assert window.database_path_display.text() == "old.sqlite3"
    assert window.image_list.item(0).text() == "old.png"

    window.refresh_requested.emit()
    assert window.image_list.item(0).text() == "new.png"

    selector.path = "replacement.sqlite3"
    window.connect_requested.emit()
    assert failed_candidate.close_calls == 1
    assert old.close_calls == 0
    assert window.database_path_display.text() == "old.sqlite3"
    assert window.image_list.item(0).text() == "new.png"

    presenter.shutdown()
    presenter.shutdown()
    assert old.close_calls == 1


def test_cancellation_and_failed_initial_connection_leave_window_disconnected(
    qtbot, monkeypatch
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(
        "orba.presentation.desktop.main_window.QMessageBox.critical",
        lambda *_args: None,
    )
    selector = FakeSelector(None)
    factory = FakeFactory([])
    presenter = DesktopBrowsingPresenter(
        view=window,
        path_selector=selector,
        project_factory=factory,
        folder_registration_executor=UnusedFolderRegistrationExecutor(),
        segmentation_executor=UnusedSegmentationExecutor(),
        overlay_image_exporter=UnusedOverlayImageExporter(),
    )

    presenter.connect_requested()
    assert factory.paths == []
    assert window.database_path_display.text() == "Not connected"

    selector.path = "bad.sqlite3"
    factory.results.append(
        ProjectOpenFailure(ProjectOpenFailureReason.INVALID_DATABASE)
    )
    presenter.connect_requested()
    assert window.database_path_display.text() == "Not connected"
    assert not window.refresh_button.isEnabled()
    assert not window.image_list.isEnabled()


def test_composition_shuts_down_active_project_on_application_quit(
    qapp, monkeypatch
) -> None:
    project = FakeProject([()])
    factory = FakeFactory([project])
    monkeypatch.setattr(
        composition, "ExistingProjectDatabaseFactory", lambda **_kwargs: factory
    )

    desktop = composition.compose_desktop(qapp)
    desktop.presenter.connect_to_path("project.sqlite3")
    qapp.aboutToQuit.emit()
    qapp.aboutToQuit.emit()

    assert project.close_calls == 1
    desktop.window.close()


def test_composition_waits_for_workers_before_stopping_sam() -> None:
    events = []
    desktop = composition.DesktopComposition(
        window=object(),
        path_selector=object(),
        project_factory=object(),
        folder_registration_executor=ShutdownRecorder("folder", events),
        segmentation_executor=ShutdownRecorder("segmentation", events),
        candidate_executor=ShutdownRecorder("candidate", events),
        overlay_image_exporter=object(),
        sam_dialog=object(),
        sam_task_executor=object(),
        sam_connection_controller=ShutdownRecorder("sam", events),
        presenter=ShutdownRecorder("project", events),
        default_database_path=Path("unused.sqlite3"),
        runtime_paths=composition.RuntimePaths.discover(),
        project_paths=composition.RuntimePaths.discover().default_project,
    )

    desktop.shutdown()

    assert events == ["folder", "segmentation", "candidate", "sam", "project"]


def test_application_quit_stops_controller_owned_sam(
    qapp, qtbot, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    desktop = composition.compose_desktop(qapp)
    qtbot.addWidget(desktop.window)
    process = OwnedSamProcess()
    desktop.sam_connection_controller._local_launches.append(process)
    desktop.sam_connection_controller._owned_local_servers.append(process)

    desktop.window.show()
    assert desktop.window.close()
    qapp.aboutToQuit.emit()

    assert process.stop_calls == 1


def test_composition_routes_stable_image_id_to_details_and_view(
    qapp, monkeypatch, tmp_path
) -> None:
    source_path = tmp_path / "missing-source.png"
    details = RegisteredImageDetails(
        image_id="stable-id",
        display_name="visible label.png",
        width_px=20,
        height_px=10,
        image_format="png",
        registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        original_path=str(source_path),
        content_sha256="a" * 64,
        file_size_bytes=123,
    )
    project = FakeProject(
        [(_summary("stable-id", "visible label.png"),)],
        details={"stable-id": details},
    )
    factory = FakeFactory([project])
    monkeypatch.setattr(
        composition, "ExistingProjectDatabaseFactory", lambda **_kwargs: factory
    )
    desktop = composition.compose_desktop(qapp)
    desktop.presenter.connect_to_path("project.sqlite3")

    desktop.window.image_list.setCurrentRow(0)

    assert project.detail_calls == ["stable-id"]
    assert desktop.window.image_list.currentItem().data(Qt.ItemDataRole.UserRole) == "stable-id"
    assert desktop.window.image_name_display.text() == "visible label.png"
    assert desktop.window.image_name_display.toolTip() == str(source_path)
    assert "missing" in desktop.window.statusBar().currentMessage()
    desktop.presenter.shutdown()
    desktop.window.close()


class FakeSelector:
    def __init__(self, path) -> None:
        self.path = path

    def choose_existing_database(self):
        return self.path


class FakeFactory:
    def __init__(self, results) -> None:
        self.results = results
        self.paths = []

    def open(self, path, *, source):
        self.paths.append(path)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        result.database_path = Path(path)
        return result


class FakeProject:
    def __init__(self, list_results, details=None) -> None:
        self.list_results = list_results
        self.details = details or {}
        self.list_calls = 0
        self.detail_calls = []
        self.close_calls = 0

    def list_registered_images(self):
        index = min(self.list_calls, len(self.list_results) - 1)
        self.list_calls += 1
        result = self.list_results[index]
        if isinstance(result, Exception):
            raise result
        return result

    def get_registered_image(self, image_id):
        self.detail_calls.append(image_id)
        if image_id not in self.details:
            raise AssertionError("detail loading is not configured")
        return self.details[image_id]

    def get_latest_completed_segmentation_result(self, _image_id):
        return None

    def close(self):
        self.close_calls += 1


def _summary(image_id: str, name: str) -> RegisteredImageSummary:
    return RegisteredImageSummary(
        image_id=image_id,
        display_name=name,
        width_px=20,
        height_px=10,
        image_format="png",
        registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
