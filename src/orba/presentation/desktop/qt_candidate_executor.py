from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot

logger = logging.getLogger(__name__)


class _TaskSignals(QObject):
    succeeded = Signal(int, object)
    failed = Signal(int, object)


class _Task(QRunnable):
    def __init__(
        self,
        token: int,
        operation: Callable[[], object],
        signals: _TaskSignals,
    ) -> None:
        super().__init__()
        self._token = token
        self._operation = operation
        self._signals = signals

    @Slot()
    def run(self) -> None:
        try:
            result = self._operation()
        except Exception as error:
            logger.exception("Background candidate operation failed")
            self._signals.failed.emit(self._token, error)
        else:
            self._signals.succeeded.emit(self._token, result)


CandidateTaskSuccess = Callable[[int, object], None]
CandidateTaskFailure = Callable[[int, Exception], None]


@dataclass
class _ActiveTask:
    runnable: _Task
    signals: _TaskSignals
    on_success: CandidateTaskSuccess
    on_failure: CandidateTaskFailure


class QtCandidateExecutor(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread_pool = QThreadPool(self)
        self._thread_pool.setMaxThreadCount(1)
        self._active: _ActiveTask | None = None
        self._accepting = True

    @property
    def is_active(self) -> bool:
        return self._active is not None

    def submit(
        self,
        *,
        token: int,
        operation: Callable[[], object],
        on_success: CandidateTaskSuccess,
        on_failure: CandidateTaskFailure,
    ) -> bool:
        if not self._accepting or self._active is not None:
            return False
        signals = _TaskSignals()
        runnable = _Task(token, operation, signals)
        signals.succeeded.connect(self._on_success, Qt.ConnectionType.QueuedConnection)
        signals.failed.connect(self._on_failure, Qt.ConnectionType.QueuedConnection)
        self._active = _ActiveTask(runnable, signals, on_success, on_failure)
        try:
            self._thread_pool.start(runnable)
        except Exception:
            logger.exception("Could not submit candidate operation")
            self._active = None
            return False
        return True

    @Slot(int, object)
    def _on_success(self, token: int, result: object) -> None:
        active = self._active
        self._active = None
        if active is not None:
            active.on_success(token, result)

    @Slot(int, object)
    def _on_failure(self, token: int, error: Any) -> None:
        active = self._active
        self._active = None
        if active is not None:
            active.on_failure(
                token,
                error if isinstance(error, Exception) else RuntimeError(str(error)),
            )

    def shutdown(self) -> None:
        self._accepting = False
        self._thread_pool.waitForDone()
        self._active = None
