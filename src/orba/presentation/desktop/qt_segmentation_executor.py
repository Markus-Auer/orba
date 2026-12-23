from __future__ import annotations

import logging
from dataclasses import dataclass

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot

from orba.presentation.desktop.presenter import (
    RegisteredImageNotFound,
    SegmentationExecutionFailure,
    SegmentationExecutionFailureReason,
    SegmentationFailureCallback,
    SegmentationRunCompletion,
    SegmentationRunRequest,
    SegmentationRunner,
    SegmentationSuccessCallback,
)


logger = logging.getLogger(__name__)


class _WorkerSignals(QObject):
    succeeded = Signal(object)
    failed = Signal(object)


class _SegmentationRunnable(QRunnable):
    def __init__(
        self,
        *,
        runner: SegmentationRunner,
        request: SegmentationRunRequest,
        signals: _WorkerSignals,
    ) -> None:
        super().__init__()
        self._runner = runner
        self._request = request
        self._signals = signals

    @Slot()
    def run(self) -> None:
        try:
            result = self._runner.run_segmentation(
                self._request.image_id,
                self._request.configuration,
            )
        except RegisteredImageNotFound:
            self._signals.failed.emit(
                SegmentationExecutionFailure(
                    request_token=self._request.request_token,
                    image_id=self._request.image_id,
                    reason=(
                        SegmentationExecutionFailureReason.REGISTERED_IMAGE_NOT_FOUND
                    ),
                )
            )
        except Exception as error:
            logger.exception("Background segmentation execution failed")
            self._signals.failed.emit(
                SegmentationExecutionFailure(
                    request_token=self._request.request_token,
                    image_id=self._request.image_id,
                    reason=SegmentationExecutionFailureReason.EXECUTION_FAILED,
                    details=f"Exception type: {type(error).__name__}. See application log for traceback.",
                )
            )
        else:
            self._signals.succeeded.emit(
                SegmentationRunCompletion(
                    request_token=self._request.request_token,
                    image_id=result.image_id,
                    job_id=result.job_id,
                    status=result.status.value,
                    failure_reason=result.failure_reason,
                    error_message=(result.error_message if self._request.configuration.sam_exemplar_box else None),
                )
            )


@dataclass
class _ActiveWork:
    request: SegmentationRunRequest
    runnable: _SegmentationRunnable
    signals: _WorkerSignals
    on_success: SegmentationSuccessCallback
    on_failure: SegmentationFailureCallback


class QtSegmentationExecutor(QObject):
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
        runner: SegmentationRunner,
        request: SegmentationRunRequest,
        on_success: SegmentationSuccessCallback,
        on_failure: SegmentationFailureCallback,
    ) -> bool:
        if not self._accepting_submissions or self._active_work is not None:
            return False

        signals = _WorkerSignals()
        runnable = _SegmentationRunnable(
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
            logger.exception("Could not submit background segmentation")
            self._active_work = None
            return False
        return True

    @Slot(object)
    def _on_succeeded(self, completion: SegmentationRunCompletion) -> None:
        active_work = self._take_matching_work(completion.request_token)
        if active_work is not None:
            active_work.on_success(completion)

    @Slot(object)
    def _on_failed(self, failure: SegmentationExecutionFailure) -> None:
        active_work = self._take_matching_work(failure.request_token)
        if active_work is not None:
            active_work.on_failure(failure)

    def shutdown(self) -> None:
        if not self._accepting_submissions and self._active_work is None:
            return
        self._accepting_submissions = False
        self._thread_pool.waitForDone()
        self._active_work = None

    def _take_matching_work(
        self, request_token: int
    ) -> _ActiveWork | None:
        active_work = self._active_work
        if (
            active_work is None
            or active_work.request.request_token != request_token
        ):
            return None
        self._active_work = None
        return active_work
