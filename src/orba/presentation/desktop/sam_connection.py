from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from PySide6.QtCore import QObject, QTimer

from orba.application.sam_ports import (
    SamHealthChecker,
    SamServerHealth,
)
from orba.application.sam_startup import (
    InvalidLocalSamConfigurationError,
    LocalSamProcessState,
    LocalSamProcessStatus,
    LocalSamServerConfiguration,
    LocalSamStopOutcome,
    LocalSamStopResult,
)
from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    normalize_sam_server_url,
)
from orba.presentation.desktop.sam_setup_dialog import (
    SamSetupDialog,
)
from orba.presentation.desktop.view_models import (
    SamConnectionSource,
    SamConnectionState,
    SamConnectionViewData,
    SamLaunchMode,
    SamSetupMode,
    SamSetupValues,
)


logger = logging.getLogger(__name__)


class SamConnectionHost(Protocol):
    def set_sam_connection(self, connection: SamConnectionViewData) -> None: ...

    def select_sam_strategy(self) -> None: ...

    def select_mock_strategy(self) -> None: ...

    def show_status_message(self, message: str) -> None: ...


class SamServerProcess(Protocol):
    def status(self) -> LocalSamProcessStatus: ...

    def stop(self) -> LocalSamStopResult: ...


class SamPreferences(Protocol):
    def load(self) -> SamSetupValues: ...

    def save(self, values: SamSetupValues) -> None: ...


class SamTaskExecutor(Protocol):
    @property
    def is_active(self) -> bool: ...

    def submit(
        self,
        *,
        token: int,
        operation: Callable[[], object],
        on_success: Callable[[int, object], None],
        on_failure: Callable[[int, Exception], None],
    ) -> bool: ...

    def shutdown(self) -> None: ...


class SamConnectionController(QObject):
    POLL_INTERVAL_MS = 1000
    COMMAND_DISPATCH_TIMEOUT_SECONDS = 10.0
    STARTUP_TIMEOUT_SECONDS = 300.0
    HEALTH_TIMEOUT_SECONDS = 3.0

    def __init__(
        self,
        *,
        host: SamConnectionHost,
        dialog: SamSetupDialog,
        preferences: SamPreferences,
        task_executor: SamTaskExecutor,
        health_checker_factory: Callable[[str, float], SamHealthChecker],
        port_checker: Callable[[str, int], bool],
        process_launcher: Callable[
            [LocalSamServerConfiguration, str], SamServerProcess
        ],
        local_launch_capability: Callable[[str], tuple[bool, str]],
        quit_application: Callable[[], None],
        configuration_resolver: Callable[[LocalSamServerConfiguration], LocalSamServerConfiguration] = lambda value: value,
        clock: Callable[[], float] = time.monotonic,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._host = host
        self._dialog = dialog
        self._preferences = preferences
        self._task_executor = task_executor
        self._health_checker_factory = health_checker_factory
        self._port_checker = port_checker
        self._process_launcher = process_launcher
        self._configuration_resolver = configuration_resolver
        self._launch_mode = SamLaunchMode.DIRECT
        self._local_launch_capability = local_launch_capability
        self._quit_application = quit_application
        self._clock = clock
        self._poll_timer = QTimer(self)
        self._poll_timer.setSingleShot(True)
        self._poll_timer.timeout.connect(self._poll_local_health)
        self._connection = SamConnectionViewData(SamConnectionState.DISCONNECTED)
        self._dialog_snapshot = self._connection
        self._startup_dialog = False
        self._attempt_token = 0
        self._attempt_kind: str | None = None
        self._attempt_url: str | None = None
        self._local_configuration: LocalSamServerConfiguration | None = None
        self._starting_process: SamServerProcess | None = None
        self._local_launches: list[SamServerProcess] = []
        self._owned_local_servers: list[SamServerProcess] = []
        self._dispatch_deadline = 0.0
        self._deadline = 0.0
        self._last_process_state: LocalSamProcessState | None = None
        self._shutdown = False

        self._dialog.continue_requested.connect(self._continue_requested)
        self._dialog.rejected.connect(self._dialog_rejected)
        self._host.set_sam_connection(self._connection)

    @property
    def connected_url(self) -> str | None:
        if self._connection.state is SamConnectionState.CONNECTED:
            return self._connection.server_url
        return None

    @property
    def connection(self) -> SamConnectionViewData:
        return self._connection

    @property
    def point_prompts_available(self) -> bool:
        return self.connected_url is not None and self._connection.point_prompts_version == 1

    @property
    def box_corrections_available(self) -> bool:
        return self._connection.box_corrections_available and self.connected_url is not None

    def disable_point_prompts(self) -> None:
        self._set_connection(replace(self._connection, point_prompts_version=None))

    def show_startup_dialog(self) -> None:
        self.open_dialog(startup=True)

    def request_connection(self) -> None:
        self.open_dialog(startup=False)

    def open_dialog(self, *, startup: bool = False) -> None:
        if self._shutdown or self._dialog.isVisible():
            return
        self._startup_dialog = startup
        self._dialog_snapshot = self._connection
        values = self._preferences.load()
        if self._connection.server_url:
            values = replace(values, remote_url=self._connection.server_url)
        self._dialog.set_values(values)
        self._dialog.set_busy(False)
        self._update_launch_capabilities()
        self._dialog.clear_status()
        self._dialog.open()

    def _update_launch_capabilities(self) -> None:
        self._dialog.set_launch_capabilities({
            mode: self._local_launch_capability(mode.value) for mode in SamLaunchMode
        })

    def mark_failed(self, detail: str) -> None:
        if self._connection.state is not SamConnectionState.CONNECTED:
            return
        self._set_connection(
            SamConnectionViewData(
                state=SamConnectionState.FAILED,
                server_url=self._connection.server_url,
                model_name=self._connection.model_name,
                detail=detail,
                source=self._connection.source,
            )
        )

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        self._invalidate_attempt(clear_process=False)
        self._task_executor.shutdown()
        for process in tuple(self._local_launches):
            self._stop_local_launch(process, reason="desktop shutdown")
        self._local_launches.clear()
        self._owned_local_servers.clear()
        self._starting_process = None

    def _continue_requested(self, raw_values: object) -> None:
        if self._shutdown or not isinstance(raw_values, SamSetupValues):
            return
        if raw_values.mode is SamSetupMode.NONE:
            self._continue_without_sam(raw_values)
        elif raw_values.mode is SamSetupMode.EXISTING:
            self._connect_existing(raw_values)
        else:
            self._start_local(raw_values)

    def _continue_without_sam(self, values: SamSetupValues) -> None:
        self._invalidate_attempt()
        self._preferences.save(replace(values, mode=SamSetupMode.NONE))
        self._set_connection(SamConnectionViewData(SamConnectionState.DISCONNECTED))
        self._host.select_mock_strategy()
        self._dialog.accept()

    def _connect_existing(self, values: SamSetupValues) -> None:
        try:
            url = normalize_sam_server_url(values.remote_url)
        except InvalidSegmentationConfigurationError as error:
            self._dialog.show_error(str(error))
            return

        self._preferences.save(
            replace(values, mode=SamSetupMode.EXISTING, remote_url=url)
        )
        self._begin_attempt("remote", url)
        self._submit_health(self._remote_health_completed)

    def _start_local(self, values: SamSetupValues) -> None:
        try:
            is_sam3 = values.backend == "sam3"
            checkpoint = values.sam3_checkpoint if is_sam3 else values.model_checkpoint
            configuration = LocalSamServerConfiguration(
                sam_repo_path=Path(values.sam_repo_path.strip()) if not is_sam3 and values.sam_repo_path.strip() else None,
                model_checkpoint=Path(checkpoint.strip()) if checkpoint.strip() else None,
                model_config=(values.model_config.strip() or None) if not is_sam3 else None,
                device="cuda" if is_sam3 else values.device,
                port=values.sam3_port if is_sam3 else values.port,
                backend=values.backend,
                python_executable=Path(values.sam3_python.strip()) if is_sam3 and values.sam3_python.strip() else None,
            )
            configuration = self._configuration_resolver(configuration)
        except InvalidLocalSamConfigurationError as error:
            self._dialog.show_error(str(error))
            return

        if is_sam3:
            normalized = replace(
                values, mode=SamSetupMode.LOCAL,
                sam3_checkpoint=str(configuration.model_checkpoint or ""),
                sam3_python=str(configuration.python_executable or "") if values.sam3_python.strip() else "",
            )
        else:
            normalized = replace(
                values, mode=SamSetupMode.LOCAL,
                sam_repo_path=str(configuration.sam_repo_path or ""),
                model_checkpoint=str(configuration.model_checkpoint or ""),
                model_config=configuration.model_config or "",
                device=configuration.device.value, port=configuration.port,
            )
        self._preferences.save(normalized)
        self._begin_attempt("local_preflight", configuration.server_url)
        self._local_configuration = configuration
        self._launch_mode = SamLaunchMode.DIRECT if is_sam3 else values.launch_mode
        self._submit_health(self._local_preflight_completed)

    def _begin_attempt(self, kind: str, url: str) -> None:
        self._invalidate_attempt()
        self._attempt_kind = kind
        self._attempt_url = url
        self._set_connection(
            SamConnectionViewData(
                SamConnectionState.CHECKING,
                server_url=url,
                detail="Checking SAM service…",
            )
        )
        self._dialog.set_busy(True, "Checking SAM service…")

    def _submit_health(
        self, callback: Callable[[int, SamServerHealth], None]
    ) -> None:
        url = self._attempt_url
        if url is None:
            self._fail("No SAM server URL is configured.")
            return
        token = self._attempt_token
        accepted = self._task_executor.submit(
            token=token,
            operation=lambda: self._health_checker_factory(
                url, self.HEALTH_TIMEOUT_SECONDS
            ).health(),
            on_success=lambda result_token, result: callback(
                result_token, self._require_health(result)
            ),
            on_failure=self._operation_failed,
        )
        if not accepted:
            self._fail("The SAM connection check could not be started.")

    @staticmethod
    def _require_health(result: object) -> SamServerHealth:
        if not isinstance(result, SamServerHealth):
            raise TypeError("Health checker returned an invalid result")
        return result

    def _remote_health_completed(
        self, token: int, health: SamServerHealth
    ) -> None:
        if not self._matches(token, "remote"):
            return
        if health.usable:
            self._connect(health, SamConnectionSource.EXISTING)
            return
        self._fail(health.detail)

    def _local_preflight_completed(
        self, token: int, health: SamServerHealth
    ) -> None:
        if not self._matches(token, "local_preflight"):
            return
        if health.usable:
            if not self._matches_local_backend(health):
                return
            self._connect(health, SamConnectionSource.EXISTING)
            return
        if health.reachable:
            self._fail(health.detail)
            return

        configuration = self._local_configuration
        if configuration is None:
            self._fail("The local SAM configuration is no longer available.")
            return
        self._attempt_kind = "port_check"
        accepted = self._task_executor.submit(
            token=token,
            operation=lambda: self._port_checker(
                configuration.host, configuration.port
            ),
            on_success=self._port_check_completed,
            on_failure=self._port_check_failed,
        )
        if not accepted:
            self._fail("The local SAM port could not be checked.")

    def _port_check_failed(self, token: int, error: Exception) -> None:
        if not self._matches(token, "port_check"):
            return
        self._fail(f"Local SAM port availability could not be determined: {error}")

    def _port_check_completed(self, token: int, occupied: object) -> None:
        if not self._matches(token, "port_check"):
            return
        if occupied is not False:
            self._fail(
                "The selected port is already occupied by a service that is not "
                "a usable SAM server."
            )
            return
        configuration = self._local_configuration
        if configuration is None:
            self._fail("The local SAM configuration is no longer available.")
            return
        try:
            process = self._process_launcher(configuration, self._launch_mode.value)
        except RuntimeError as error:
            self._fail(str(error))
            return
        except OSError:
            self._fail("The local SAM server command could not be launched.")
            return

        self._starting_process = process
        self._local_launches.append(process)
        self._attempt_kind = "local_startup"
        started_at = self._clock()
        self._dispatch_deadline = (
            started_at + self.COMMAND_DISPATCH_TIMEOUT_SECONDS
        )
        self._deadline = started_at + self.STARTUP_TIMEOUT_SECONDS
        self._last_process_state = None
        logger.info(
            "Local SAM startup accepted url=%s dispatch_deadline=%ss "
            "readiness_deadline=%ss",
            self._attempt_url,
            self.COMMAND_DISPATCH_TIMEOUT_SECONDS,
            self.STARTUP_TIMEOUT_SECONDS,
        )
        self._set_connection(
            SamConnectionViewData(
                SamConnectionState.STARTING_LOCAL,
                server_url=self._attempt_url,
                detail="Starting SAM locally…",
            )
        )
        self._dialog.set_busy(True, "Starting SAM and loading the model…")
        self._poll_local_health()

    def _poll_local_health(self) -> None:
        if self._shutdown or self._attempt_kind != "local_startup":
            return
        process = self._starting_process
        if process is None:
            self._fail("The local SAM process is no longer available.")
            return
        status = process.status()
        if status.state is not self._last_process_state:
            logger.info(
                "Local SAM child status changed state=%s exit_code=%s detail=%s",
                status.state.value,
                status.exit_code,
                status.detail,
            )
            self._last_process_state = status.state
        if status.state is LocalSamProcessState.RUNNING:
            self._record_local_server_ownership(process, status)
        if status.state is LocalSamProcessState.LAUNCH_FAILED:
            logger.error("Local SAM child launch failed: %s", status.detail)
            self._fail(
                "The local SAM executable could not start the server."
            )
            return
        diagnostics = (f"See server log: {status.diagnostic_log_path}" if status.diagnostic_log_path else "See the server terminal for details.")
        if status.state is LocalSamProcessState.STOPPED:
            self._fail(
                f"The local SAM server stopped before it became ready. {diagnostics}"
            )
            return
        if status.state is LocalSamProcessState.EXITED:
            exit_code = status.exit_code
            if exit_code is None:
                self._fail(
                    f"The local SAM server exited before it became ready. {diagnostics}"
                )
            else:
                self._fail(
                    f"The local SAM server exited with code {exit_code}. {diagnostics}"
                )
            return
        now = self._clock()
        if (
            status.state is LocalSamProcessState.DISPATCH_PENDING
            and now >= self._dispatch_deadline
        ):
            self._fail(
                "The terminal opened but did not execute the ORBA SAM command."
                if self._launch_mode is SamLaunchMode.TERMINAL else "The local SAM command did not start."
            )
            return
        if now >= self._deadline:
            self._fail(
                "SAM did not become ready within 300 seconds. You can retry, "
                "change settings, or continue without SAM."
                + (f" {diagnostics}" if status.diagnostic_log_path else "")
            )
            return
        self._submit_health(self._local_poll_completed)

    def _local_poll_completed(
        self, token: int, health: SamServerHealth
    ) -> None:
        if not self._matches(token, "local_startup"):
            return
        if health.usable:
            if not self._matches_local_backend(health):
                return
            process = self._starting_process
            if process is None:
                self._fail("The local SAM process is no longer available.")
                return
            status = process.status()
            if status.state is not LocalSamProcessState.RUNNING:
                self._poll_timer.start(self.POLL_INTERVAL_MS)
                return
            self._record_local_server_ownership(process, status)
            logger.info(
                "Local SAM health is ready url=%s model=%s",
                self._attempt_url,
                health.model_name,
            )
            self._connect(health, SamConnectionSource.LAUNCHED_LOCAL)
            return
        if health.reachable:
            logger.warning(
                "Local SAM responded but is unusable url=%s detail=%s",
                self._attempt_url,
                health.detail,
            )
            process = self._starting_process
            log_path = process.status().diagnostic_log_path if process is not None else None
            self._fail(health.detail + (f" See server log: {log_path}" if log_path else ""))
            return
        self._poll_timer.start(self.POLL_INTERVAL_MS)

    def _operation_failed(self, token: int, _error: Exception) -> None:
        if token != self._attempt_token:
            return
        self._fail("The SAM connection operation failed unexpectedly.")

    def _matches_local_backend(self, health: SamServerHealth) -> bool:
        configuration = self._local_configuration
        if configuration is None:
            self._fail("The local SAM configuration is no longer available.")
            return False
        actual = health.backend_identity
        if actual == configuration.backend or (actual is None and configuration.backend == "sam2"):
            return True
        self._fail("The selected port is serving a different SAM backend. Connect explicitly or choose another port.")
        return False

    def _connect(
        self, health: SamServerHealth, source: SamConnectionSource
    ) -> None:
        url = self._attempt_url
        if url is None:
            self._fail("The SAM server URL is no longer available.")
            return
        self._invalidate_attempt(clear_process=False)
        self._starting_process = None
        self._set_connection(
            SamConnectionViewData(
                state=SamConnectionState.CONNECTED,
                server_url=url,
                model_name=health.model_name,
                detail=health.detail,
                source=source,
                point_prompts_version=health.point_prompts_version if health.backend_identity != "sam3" else None,
                backend=health.backend_identity,
                exemplar_boxes_version=health.exemplar_boxes_version,
            )
        )
        self._host.select_sam_strategy()
        self._dialog.accept()

    def _fail(self, message: str) -> None:
        url = self._attempt_url
        process = self._starting_process
        logger.warning("SAM connection attempt failed url=%s detail=%s", url, message)
        self._invalidate_attempt(clear_process=False)
        self._starting_process = None
        if process is not None:
            result = self._stop_local_launch(
                process,
                reason="failed local startup",
            )
            if result.outcome is LocalSamStopOutcome.FAILED:
                message = (
                    f"{message} Automatic cleanup of the launched SAM process "
                    "failed; cleanup will be retried when the desktop closes."
                )
        self._set_connection(
            SamConnectionViewData(
                SamConnectionState.FAILED,
                server_url=url,
                detail=message,
            )
        )
        self._dialog.set_busy(False)
        self._update_launch_capabilities()
        self._dialog.show_error(message)

    def _dialog_rejected(self) -> None:
        if self._shutdown:
            return
        process = self._starting_process
        self._invalidate_attempt(clear_process=False)
        self._starting_process = None
        stop_result = None
        if process is not None:
            stop_result = self._stop_local_launch(
                process,
                reason="cancelled local startup",
            )
        if self._startup_dialog:
            self._quit_application()
            return
        self._set_connection(self._dialog_snapshot)
        if process is not None:
            message = "Local SAM startup was stopped."
            if (
                stop_result is not None
                and stop_result.outcome is LocalSamStopOutcome.FAILED
            ):
                message = (
                    "Stopped waiting for local SAM. Cleanup will be retried "
                    "when the desktop closes."
                )
            self._host.show_status_message(message)

    def _set_connection(self, connection: SamConnectionViewData) -> None:
        logger.info(
            "SAM connection state changed from=%s to=%s source=%s url=%s",
            self._connection.state.value,
            connection.state.value,
            connection.source.value if connection.source is not None else None,
            connection.server_url,
        )
        self._connection = connection
        self._host.set_sam_connection(connection)

    def _invalidate_attempt(self, *, clear_process: bool = True) -> None:
        self._attempt_token += 1
        self._poll_timer.stop()
        self._attempt_kind = None
        self._attempt_url = None
        self._local_configuration = None
        self._dispatch_deadline = 0.0
        self._deadline = 0.0
        self._last_process_state = None
        if clear_process:
            self._starting_process = None

    def _matches(self, token: int, kind: str) -> bool:
        return (
            not self._shutdown
            and token == self._attempt_token
            and self._attempt_kind == kind
        )

    def _record_local_server_ownership(
        self,
        process: SamServerProcess,
        status: LocalSamProcessStatus,
    ) -> None:
        if process in self._owned_local_servers:
            return
        self._owned_local_servers.append(process)
        logger.info(
            "Local SAM ownership recorded pid=%s url=%s",
            status.process_id,
            self._attempt_url,
        )

    def _stop_local_launch(
        self,
        process: SamServerProcess,
        *,
        reason: str,
    ) -> LocalSamStopResult:
        owned = process in self._owned_local_servers
        logger.info(
            "Stopping desktop local SAM launch reason=%s owned_server=%s",
            reason,
            owned,
        )
        try:
            result = process.stop()
        except Exception as error:
            logger.exception(
                "Desktop local SAM cleanup raised unexpectedly reason=%s",
                reason,
            )
            return LocalSamStopResult(LocalSamStopOutcome.FAILED, str(error))

        if result.outcome is LocalSamStopOutcome.FAILED:
            logger.warning(
                "Desktop local SAM cleanup failed reason=%s detail=%s",
                reason,
                result.detail,
            )
            return result

        logger.info(
            "Desktop local SAM cleanup completed reason=%s outcome=%s",
            reason,
            result.outcome.value,
        )
        self._remove_local_launch(process)
        return result

    def _remove_local_launch(self, process: SamServerProcess) -> None:
        if process in self._local_launches:
            self._local_launches.remove(process)
        if process in self._owned_local_servers:
            self._owned_local_servers.remove(process)
