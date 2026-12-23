from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QTimer

from orba.application.register_images import (
    RegisteredBatchImage,
    RegisterImagesResult,
)
from orba.presentation.desktop.presenter import (
    FolderRegistrationFailureReason,
    FolderRegistrationRequest,
    ProjectFolderRegistrationFailure,
)
from orba.presentation.desktop.qt_folder_registration_executor import (
    QtFolderRegistrationExecutor,
)


class BlockingRunner:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread_id: int | None = None

    def register_images_from_folder(self, folder_path: Path) -> RegisterImagesResult:
        self.thread_id = threading.get_ident()
        self.started.set()
        assert self.release.wait(timeout=5)
        return RegisterImagesResult(
            registered=(RegisteredBatchImage(folder_path / "a.png", "id-a"),)
        )


class ImmediateRunner:
    def register_images_from_folder(self, folder_path: Path) -> RegisterImagesResult:
        return RegisterImagesResult()


class FailingRunner:
    def register_images_from_folder(self, folder_path: Path) -> RegisterImagesResult:
        raise ProjectFolderRegistrationFailure(
            FolderRegistrationFailureReason.PROJECT_FAILED,
            unprocessed_paths=(folder_path / "a.png",),
        )


def test_submit_is_non_blocking_and_callback_runs_on_gui_thread(qtbot) -> None:
    main_thread_id = threading.get_ident()
    runner = BlockingRunner()
    executor = QtFolderRegistrationExecutor()
    successes = []
    callback_threads = []

    assert executor.submit(
        runner=runner,
        request=FolderRegistrationRequest(1, Path("images")),
        on_success=lambda completion: (
            successes.append(completion),
            callback_threads.append(threading.get_ident()),
        ),
        on_failure=lambda _failure: None,
    )
    qtbot.waitUntil(runner.started.is_set)
    assert runner.thread_id != main_thread_id
    responsive = []
    QTimer.singleShot(0, lambda: responsive.append(True))
    qtbot.waitUntil(lambda: responsive == [True])

    runner.release.set()
    qtbot.waitUntil(lambda: len(successes) == 1)

    assert callback_threads == [main_thread_id]
    assert successes[0].result.registered[0].image_id == "id-a"
    assert not executor.is_active
    executor.shutdown()


def test_second_submission_is_rejected_while_active(qtbot) -> None:
    runner = BlockingRunner()
    executor = QtFolderRegistrationExecutor()
    successes = []
    request = FolderRegistrationRequest(1, Path("images"))

    assert executor.submit(
        runner=runner,
        request=request,
        on_success=successes.append,
        on_failure=lambda _failure: None,
    )
    qtbot.waitUntil(runner.started.is_set)
    assert not executor.submit(
        runner=ImmediateRunner(),
        request=FolderRegistrationRequest(2, Path("other")),
        on_success=lambda _completion: None,
        on_failure=lambda _failure: None,
    )
    runner.release.set()
    qtbot.waitUntil(lambda: len(successes) == 1)
    executor.shutdown()


def test_project_failure_preserves_safe_partial_metadata(qtbot) -> None:
    executor = QtFolderRegistrationExecutor()
    failures = []

    assert executor.submit(
        runner=FailingRunner(),
        request=FolderRegistrationRequest(7, Path("images")),
        on_success=lambda _completion: None,
        on_failure=failures.append,
    )
    qtbot.waitUntil(lambda: len(failures) == 1)

    assert failures[0].reason is FolderRegistrationFailureReason.PROJECT_FAILED
    assert failures[0].unprocessed_paths == (Path("images/a.png"),)
    assert not executor.is_active
    executor.shutdown()


def test_shutdown_rejects_future_submissions() -> None:
    executor = QtFolderRegistrationExecutor()
    executor.shutdown()

    assert not executor.submit(
        runner=ImmediateRunner(),
        request=FolderRegistrationRequest(1, Path("images")),
        on_success=lambda _completion: None,
        on_failure=lambda _failure: None,
    )
