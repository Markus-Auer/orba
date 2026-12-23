from __future__ import annotations

import logging
from dataclasses import dataclass

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot

from orba.application.register_images import RegisterImagesResult
from orba.presentation.desktop.presenter import (
    FolderRegistrationCompletion,
    FolderRegistrationExecutionFailure,
    FolderRegistrationFailureCallback,
    FolderRegistrationFailureReason,
    FolderRegistrationRequest,
    FolderRegistrationRunner,
    FolderRegistrationSuccessCallback,
    ProjectFolderRegistrationFailure,
)


logger = logging.getLogger(__name__)


class _WorkerSignals(QObject):
    succeeded = Signal(object)
    failed = Signal(object)


class _FolderRegistrationRunnable(QRunnable):
    def __init__(
        self,
        *,
        runner: FolderRegistrationRunner,
        request: FolderRegistrationRequest,
        signals: _WorkerSignals,
    ) -> None:
        super().__init__()
        self._runner = runner
        self._request = request
        self._signals = signals

    @Slot()
    def run(self) -> None:
        try:
            result = self._runner.register_images_from_folder(
                self._request.folder_path
            )
        except ProjectFolderRegistrationFailure as error:
            logger.exception("Background folder registration failed")
            self._signals.failed.emit(
                FolderRegistrationExecutionFailure(
                    request_token=self._request.request_token,
                    folder_path=self._request.folder_path,
                    reason=error.reason,
                    partial_result=error.partial_result,
                    unprocessed_paths=error.unprocessed_paths,
                )
            )
        except Exception:
            logger.exception("Unexpected background folder registration failure")
            self._signals.failed.emit(
                FolderRegistrationExecutionFailure(
                    request_token=self._request.request_token,
                    folder_path=self._request.folder_path,
                    reason=FolderRegistrationFailureReason.EXECUTION_FAILED,
                    partial_result=RegisterImagesResult(),
                )
            )
        else:
            self._signals.succeeded.emit(
                FolderRegistrationCompletion(
                    request_token=self._request.request_token,
                    folder_path=self._request.folder_path,
                    result=result,
                )
            )


@dataclass
class _ActiveWork:
    request: FolderRegistrationRequest
    runnable: _FolderRegistrationRunnable
    signals: _WorkerSignals
    on_success: FolderRegistrationSuccessCallback
    on_failure: FolderRegistrationFailureCallback


class QtFolderRegistrationExecutor(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread_pool = QThreadPool(self)
        self._thread_pool.setMaxThreadCount(1)
        self._active_work: _ActiveWork | None = None
        self._accepting_submissions = True

    @property
    def is_active(self) -> bool:
        return self._active_work is not None

    def submit(
        self,
        *,
        runner: FolderRegistrationRunner,
        request: FolderRegistrationRequest,
        on_success: FolderRegistrationSuccessCallback,
        on_failure: FolderRegistrationFailureCallback,
    ) -> bool:
        if not self._accepting_submissions or self._active_work is not None:
            return False

        signals = _WorkerSignals()
        runnable = _FolderRegistrationRunnable(
            runner=runner,
            request=request,
            signals=signals,
        )
        signals.succeeded.connect(
            self._on_succeeded,
            Qt.ConnectionType.QueuedConnection,
        )
        signals.failed.connect(
            self._on_failed,
            Qt.ConnectionType.QueuedConnection,
        )
        self._active_work = _ActiveWork(
            request=request,
            runnable=runnable,
            signals=signals,
            on_success=on_success,
            on_failure=on_failure,
        )
        try:
            self._thread_pool.start(runnable)
        except Exception:
            logger.exception("Could not submit background folder registration")
            self._active_work = None
            return False
        return True

    @Slot(object)
    def _on_succeeded(self, completion: FolderRegistrationCompletion) -> None:
        active_work = self._take_matching_work(completion.request_token)
        if active_work is not None:
            active_work.on_success(completion)

    @Slot(object)
    def _on_failed(self, failure: FolderRegistrationExecutionFailure) -> None:
        active_work = self._take_matching_work(failure.request_token)
        if active_work is not None:
            active_work.on_failure(failure)

    def shutdown(self) -> None:
        if not self._accepting_submissions and self._active_work is None:
            return
        self._accepting_submissions = False
        self._thread_pool.waitForDone()
        self._active_work = None

    def _take_matching_work(self, request_token: int) -> _ActiveWork | None:
        active_work = self._active_work
        if (
            active_work is None
            or active_work.request.request_token != request_token
        ):
            return None
        self._active_work = None
        return active_work
