from __future__ import annotations

import errno
import json
import logging
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol, Sequence

from orba.infrastructure.runtime_paths import RuntimePaths

from orba.application.sam_startup import (
    LocalSamProcessState,
    LocalSamProcessStatus,
    LocalSamServerConfiguration,
    LocalSamStopOutcome,
    LocalSamStopResult,
)


logger = logging.getLogger(__name__)


STOP_COMPLETION_TIMEOUT_SECONDS = 7.0
STOP_STATUS_POLL_INTERVAL_SECONDS = 0.05


class SamServerLaunchError(RuntimeError):
    """A visible local SAM server process could not be launched."""


class TerminalBackend(str, Enum):
    GNOME = "gnome-terminal"
    KONSOLE = "konsole"
    XFCE = "xfce4-terminal"
    XTERM = "xterm"
    GENERIC = "x-terminal-emulator"


@dataclass(frozen=True)
class VisibleTerminalCommand:
    backend: TerminalBackend
    executable: str
    argv: tuple[str, ...]


class SamServerProcess(Protocol):
    def status(self) -> LocalSamProcessStatus: ...

    def stop(self) -> LocalSamStopResult: ...


@dataclass
class DetachedSamServerProcess:
    _terminal_process: subprocess.Popen[bytes]
    _status_file: Path
    _shutdown_file: Path
    _state_directory: Path
    terminal_backend: TerminalBackend

    def status(self) -> LocalSamProcessStatus:
        try:
            raw_record = self._status_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            return LocalSamProcessStatus(LocalSamProcessState.DISPATCH_PENDING)
        except OSError as error:
            logger.warning("Could not read local SAM runner status: %s", error)
            return LocalSamProcessStatus(LocalSamProcessState.DISPATCH_PENDING)

        try:
            record = json.loads(raw_record)
            state = LocalSamProcessState(record["state"])
            exit_code = record.get("exit_code")
            detail = record.get("detail", "")
            process_id = record.get("pid")
            raw_stop_outcome = record.get("stop_outcome")
            stop_outcome = (
                LocalSamStopOutcome(raw_stop_outcome)
                if raw_stop_outcome is not None
                else None
            )
            if exit_code is not None and (
                isinstance(exit_code, bool) or not isinstance(exit_code, int)
            ):
                raise ValueError("invalid exit code")
            if process_id is not None and (
                isinstance(process_id, bool) or not isinstance(process_id, int)
            ):
                raise ValueError("invalid process id")
            if not isinstance(detail, str):
                raise ValueError("invalid detail")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            logger.warning("Ignoring malformed local SAM runner status record")
            return LocalSamProcessStatus(LocalSamProcessState.DISPATCH_PENDING)
        return LocalSamProcessStatus(
            state,
            exit_code=exit_code,
            detail=detail,
            process_id=process_id,
            stop_outcome=stop_outcome,
        )

    def stop(
        self,
        *,
        timeout_seconds: float = STOP_COMPLETION_TIMEOUT_SECONDS,
        poll_interval_seconds: float = STOP_STATUS_POLL_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> LocalSamStopResult:
        initial_status = self.status()
        if (
            initial_status.state is LocalSamProcessState.EXITED
            and initial_status.exit_code == 0
        ):
            result = LocalSamStopResult(
                LocalSamStopOutcome.ALREADY_EXITED,
                "The SAM server and terminal runner had already exited.",
            )
            self._clean_state_files()
            return result
        if initial_status.state is LocalSamProcessState.STOPPED:
            result = self._stop_result(initial_status)
            if result.outcome is not LocalSamStopOutcome.FAILED:
                self._clean_state_files()
            return result

        try:
            self._shutdown_file.touch(exist_ok=True)
        except OSError as error:
            detail = f"Could not request local SAM shutdown: {error}"
            logger.warning(detail)
            return LocalSamStopResult(LocalSamStopOutcome.FAILED, detail)

        deadline = clock() + timeout_seconds
        while clock() < deadline:
            status = self.status()
            if status.state is LocalSamProcessState.STOPPED:
                result = self._stop_result(status)
                if result.outcome is not LocalSamStopOutcome.FAILED:
                    self._clean_state_files()
                return result
            sleep(poll_interval_seconds)

        detail = (
            "The local SAM terminal runner did not confirm shutdown within "
            f"{timeout_seconds:g} seconds."
        )
        logger.warning(detail)
        return LocalSamStopResult(LocalSamStopOutcome.FAILED, detail)

    @staticmethod
    def _stop_result(status: LocalSamProcessStatus) -> LocalSamStopResult:
        outcome = status.stop_outcome or LocalSamStopOutcome.FAILED
        return LocalSamStopResult(outcome, status.detail)

    def _clean_state_files(self) -> None:
        for path in (self._shutdown_file, self._status_file):
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Could not remove local SAM state file: %s", error)
        try:
            self._state_directory.rmdir()
        except FileNotFoundError:
            pass
        except OSError as error:
            logger.warning("Could not remove local SAM state directory: %s", error)


def build_sam_server_argv(
    configuration: LocalSamServerConfiguration, *,
    python_executable: str | Path | None = None,
    command_prefix: Sequence[str] | None = None,
) -> tuple[str, ...]:
    if command_prefix is None:
        if python_executable is None:
            raise SamServerLaunchError("A Python interpreter or standalone SAM executable is required.")
        command_prefix = (str(python_executable), "-m", "orba.infrastructure.sam_server.cli")
    argv = [*command_prefix, "--backend", configuration.backend]
    for flag, value in (
        ("--sam-repo-path", configuration.sam_repo_path),
        ("--model-checkpoint", configuration.model_checkpoint),
        ("--model-config", configuration.model_config),
    ):
        if value is not None:
            argv.extend((flag, str(value)))
    argv.extend(("--device", configuration.device.value, "--host", configuration.host, "--port", str(configuration.port)))
    return tuple(argv)


def is_tcp_port_occupied(
    host: str,
    port: int,
    *,
    timeout_seconds: float = 3.0,
) -> bool:
    """Probe IPv4 TCP occupancy; errors other than refusal are inconclusive."""
    # Windows can take about two seconds to report loopback connection refusal.
    # Include Winsock's code explicitly for consistent classification on any OS.
    refusal_codes = {errno.ECONNREFUSED, 10061}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout_seconds)
        try:
            result = probe.connect_ex((host, port))
        except OSError as error:
            if (
                isinstance(error, ConnectionRefusedError)
                or error.errno in refusal_codes
                or getattr(error, "winerror", None) in refusal_codes
            ):
                return False
            raise
    logger.debug(
        "Local SAM TCP probe host=%s port=%s timeout=%s result=%s error_name=%s",
        host, port, timeout_seconds, result, errno.errorcode.get(result),
    )
    if result == 0:
        return True
    if result in refusal_codes:
        return False
    raise OSError(
        result,
        f"TCP probe for {host}:{port} failed "
        f"({errno.errorcode.get(result, 'unknown socket error')}; "
        f"timeout {timeout_seconds:g} seconds).",
    )


def resolve_server_working_directory() -> Path:
    return RuntimePaths.discover().user_state_directory


def build_visible_terminal_command(
    runner_argv: Sequence[str],
    *,
    working_directory: str | Path | None = None,
    platform_name: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> VisibleTerminalCommand:
    current_platform = platform_name or sys.platform
    if not current_platform.startswith("linux"):
        raise SamServerLaunchError(
            "Starting SAM in a visible terminal is currently supported only on Linux."
        )

    terminal = _find_terminal(which)
    if terminal is None:
        raise SamServerLaunchError(
            "No supported terminal application was found. Install a terminal "
            "emulator or connect to an existing SAM server."
        )

    directory = Path(
        working_directory or resolve_server_working_directory()
    ).resolve()
    command = tuple(str(value) for value in runner_argv)
    title = "ORBA — SAM server"
    executable, backend = terminal
    if backend is TerminalBackend.GNOME:
        argv = (
            executable,
            "--wait",
            f"--title={title}",
            f"--working-directory={directory}",
            "--",
            *command,
        )
    elif backend is TerminalBackend.KONSOLE:
        argv = (
            executable,
            "--separate",
            "--title",
            title,
            "--workdir",
            str(directory),
            "-e",
            *command,
        )
    elif backend is TerminalBackend.XFCE:
        argv = (
            executable,
            "--disable-server",
            f"--title={title}",
            f"--working-directory={directory}",
            "--execute",
            *command,
        )
    else:
        argv = (executable, "-T", title, "-e", *command)
    return VisibleTerminalCommand(backend, executable, argv)


def build_visible_terminal_argv(
    runner_argv: Sequence[str],
    *,
    working_directory: str | Path | None = None,
    platform_name: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> tuple[str, ...]:
    return build_visible_terminal_command(
        runner_argv,
        working_directory=working_directory,
        platform_name=platform_name,
        which=which,
    ).argv


def launch_visible_terminal_server(
    server_argv: Sequence[str],
    *,
    python_executable: str | Path,
    working_directory: str | Path | None = None,
    platform_name: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
) -> SamServerProcess:
    executable = str(python_executable)
    directory = Path(
        working_directory or resolve_server_working_directory()
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state_directory = Path(tempfile.mkdtemp(prefix="dnao-sam-"))
    status_file = state_directory / "status.json"
    shutdown_file = state_directory / "shutdown.request"
    runner_argv = (
        executable,
        "-m",
        "orba.infrastructure.sam_terminal_runner",
        "--status-file",
        str(status_file),
        "--shutdown-file",
        str(shutdown_file),
        "--working-directory",
        str(directory),
        "--",
        *(str(value) for value in server_argv),
    )
    try:
        terminal = build_visible_terminal_command(
            runner_argv,
            working_directory=directory,
            platform_name=platform_name,
            which=which,
        )
    except Exception:
        _clean_launch_state_directory(state_directory)
        raise

    logger.info(
        "Launching local SAM terminal backend=%s interpreter=%s prefix=%s "
        "virtual_env_present=%s conda_prefix_present=%s cwd=%s",
        terminal.backend.value,
        executable,
        sys.prefix,
        "VIRTUAL_ENV" in os.environ,
        "CONDA_PREFIX" in os.environ,
        directory,
    )
    logger.info("Local SAM server argv: %s", shlex.join(server_argv))
    logger.debug("Local SAM terminal argv: %s", shlex.join(terminal.argv))
    try:
        process = popen(
            terminal.argv,
            shell=False,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        _clean_launch_state_directory(state_directory)
        logger.exception("The local SAM terminal launch failed")
        raise SamServerLaunchError(
            "The terminal application could not be launched."
        ) from error
    logger.info("Local SAM terminal launch accepted pid=%s", process.pid)
    return DetachedSamServerProcess(
        process,
        status_file,
        shutdown_file,
        state_directory,
        terminal.backend,
    )


def _clean_launch_state_directory(directory: Path) -> None:
    for name in ("shutdown.request", "status.json"):
        (directory / name).unlink(missing_ok=True)
    directory.rmdir()


def _find_terminal(
    which: Callable[[str], str | None],
) -> tuple[str, TerminalBackend] | None:
    for name, backend in (
        ("gnome-terminal", TerminalBackend.GNOME),
        ("konsole", TerminalBackend.KONSOLE),
        ("xfce4-terminal", TerminalBackend.XFCE),
        ("xterm", TerminalBackend.XTERM),
        ("x-terminal-emulator", TerminalBackend.GENERIC),
    ):
        candidate = which(name)
        if candidate is not None:
            return candidate, backend
    return None
