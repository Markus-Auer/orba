from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QSettings, QThreadPool, Qt, Signal, Slot

from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    normalize_sam_server_url,
)

from orba.presentation.desktop.view_models import (
    SamLaunchMode,
    SamSetupMode,
    SamSetupValues,
)


logger = logging.getLogger(__name__)


class QtSamPreferences:
    PREFIX = "sam/v1"

    def __init__(self, settings: QSettings | None = None) -> None:
        self._settings = settings or QSettings(
            "DNA Origami Analysis", "DNA Origami Analysis"
        )

    def load(self) -> SamSetupValues:
        raw_mode = str(
            self._settings.value(f"{self.PREFIX}/mode", SamSetupMode.NONE.value)
        )
        try:
            mode = SamSetupMode(raw_mode)
        except ValueError:
            mode = SamSetupMode.NONE
        try:
            launch_mode = SamLaunchMode(str(self._settings.value(f"{self.PREFIX}/launch_mode", "direct")))
        except ValueError:
            launch_mode = SamLaunchMode.DIRECT
        device = str(self._settings.value(f"{self.PREFIX}/device", "cpu"))
        if device not in {"cpu", "cuda"}:
            device = "cpu"
        port = self._settings.value(f"{self.PREFIX}/port", 8008, type=int)
        if not 1 <= port <= 65535:
            port = 8008
        sam3_port = self._settings.value(f"{self.PREFIX}/sam3/port", 8008, type=int)
        return SamSetupValues(
            mode=mode,
            launch_mode=launch_mode,
            sam_repo_path=str(
                self._settings.value(f"{self.PREFIX}/sam_repo_path", "")
            ),
            model_checkpoint=str(
                self._settings.value(f"{self.PREFIX}/model_checkpoint", "")
            ),
            model_config=str(
                self._settings.value(f"{self.PREFIX}/model_config", "")
            ),
            device=device,
            port=port,
            backend="sam3" if self._settings.value(f"{self.PREFIX}/backend") == "sam3" else "sam2",
            sam3_checkpoint=str(self._settings.value(f"{self.PREFIX}/sam3/checkpoint", "")),
            sam3_port=sam3_port if 1 <= sam3_port <= 65535 else 8008,
            sam3_python=str(self._settings.value(f"{self.PREFIX}/sam3/python", "")),
            remote_url=str(
                self._settings.value(
                    f"{self.PREFIX}/remote_url", "http://127.0.0.1:8008"
                )
            ),
        )

    def save(self, values: SamSetupValues) -> None:
        self._settings.setValue(f"{self.PREFIX}/mode", values.mode.value)
        self._settings.setValue(f"{self.PREFIX}/launch_mode", values.launch_mode.value)
        self._settings.setValue(
            f"{self.PREFIX}/sam_repo_path", values.sam_repo_path
        )
        self._settings.setValue(
            f"{self.PREFIX}/model_checkpoint", values.model_checkpoint
        )
        self._settings.setValue(
            f"{self.PREFIX}/model_config", values.model_config
        )
        self._settings.setValue(f"{self.PREFIX}/device", values.device)
        self._settings.setValue(f"{self.PREFIX}/port", values.port)
        self._settings.setValue(f"{self.PREFIX}/backend", values.backend)
        self._settings.setValue(f"{self.PREFIX}/sam3/checkpoint", values.sam3_checkpoint)
        self._settings.setValue(f"{self.PREFIX}/sam3/port", values.sam3_port)
        self._settings.setValue(f"{self.PREFIX}/sam3/python", values.sam3_python)
        try:
            safe_remote_url = normalize_sam_server_url(values.remote_url)
        except InvalidSegmentationConfigurationError:
            safe_remote_url = None
        if safe_remote_url is not None:
            self._settings.setValue(
                f"{self.PREFIX}/remote_url", safe_remote_url
            )
        self._settings.sync()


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
            logger.exception("Background SAM connection operation failed")
            self._signals.failed.emit(self._token, error)
        else:
            self._signals.succeeded.emit(self._token, result)


SamTaskSuccess = Callable[[int, object], None]
SamTaskFailure = Callable[[int, Exception], None]


@dataclass
class _ActiveTask:
    runnable: _Task
    signals: _TaskSignals
    on_success: SamTaskSuccess
    on_failure: SamTaskFailure


class QtSamTaskExecutor(QObject):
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
        on_success: SamTaskSuccess,
        on_failure: SamTaskFailure,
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
            logger.exception("Could not submit SAM connection operation")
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
