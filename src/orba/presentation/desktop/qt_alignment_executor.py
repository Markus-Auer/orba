"""Cancellable scientific work with progress and queued GUI-thread delivery."""
from __future__ import annotations

import logging
from time import monotonic
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot, Qt
from orba.application.alignment_ports import CancellationToken

logger = logging.getLogger(__name__)


class _Signals(QObject):
    updated = Signal(int, object)
    finished = Signal(int, object, object)


class _Work(QRunnable):
    def __init__(self, token, operation, cancel, signals):
        super().__init__()
        self.token, self.operation, self.cancel, self.signals = token, operation, cancel, signals

    @Slot()
    def run(self):
        last_progress = [0.0]
        def update(value):
            if isinstance(value, tuple) and value and value[0] == "progress":
                now = monotonic()
                if value[1] not in (0, value[2]) and now - last_progress[0] < .05:
                    return
                last_progress[0] = now
            self.signals.updated.emit(self.token, value)
        try:
            result = self.operation(self.cancel, update)
        except Exception as error:
            from orba.application.alignment_ports import AlignmentCancelled
            if not isinstance(error, AlignmentCancelled):
                logger.exception("Alignment operation failed")
            self.signals.finished.emit(self.token, None, error)
        else:
            self.signals.finished.emit(self.token, result, None)


class QtAlignmentExecutor(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.active = None
        self.accepting = True

    @property
    def is_active(self):
        return self.active is not None

    def submit(self, token, operation, updated, finished):
        if self.active or not self.accepting:
            return False
        cancel, signals = CancellationToken(), _Signals()
        work = _Work(token, operation, cancel, signals)
        signals.updated.connect(self._updated, Qt.ConnectionType.QueuedConnection)
        signals.finished.connect(self._finished, Qt.ConnectionType.QueuedConnection)
        self.active = (token, work, signals, cancel, updated, finished)
        try:
            self.pool.start(work)
        except Exception:
            logger.exception("Could not submit alignment work")
            self.active = None
            return False
        return True

    @Slot(int, object)
    def _updated(self, token, value):
        if self.active and self.active[0] == token:
            self.active[4](value)

    @Slot(int, object, object)
    def _finished(self, token, result, error):
        if self.active and self.active[0] == token:
            active, self.active = self.active, None
            active[5](result, error)

    def cancel(self):
        if self.active:
            self.active[3].cancel()

    def shutdown(self):
        self.accepting = False
        self.cancel()
        self.pool.waitForDone()
        self.active = None
