from __future__ import annotations

import argparse
import json
import os
import select
import shlex
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from orba.infrastructure.sam_process_shutdown import stop_owned_process

from orba.application.sam_startup import (
    LocalSamProcessState,
    LocalSamStopOutcome,
)


PROCESS_POLL_INTERVAL_SECONDS = 0.1
GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 5.0
FORCE_SHUTDOWN_TIMEOUT_SECONDS = 1.0


def run_server_in_terminal(
    server_argv: Sequence[str],
    *,
    status_file: Path,
    shutdown_file: Path,
    working_directory: Path,
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    wait_for_input: Callable[[str], object] = input,
    sleep: Callable[[float], None] = time.sleep,
    output: TextIO = sys.stdout,
    graceful_timeout_seconds: float = GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
    force_timeout_seconds: float = FORCE_SHUTDOWN_TIMEOUT_SECONDS,
) -> int:
    command = tuple(str(value) for value in server_argv)
    directory = Path(working_directory).resolve()
    _print_diagnostic("Python executable", sys.executable, output)
    _print_diagnostic("Python prefix", sys.prefix, output)
    _print_diagnostic("Working directory", str(directory), output)
    _print_diagnostic(
        "VIRTUAL_ENV present", str("VIRTUAL_ENV" in os.environ), output
    )
    _print_diagnostic(
        "CONDA_PREFIX present", str("CONDA_PREFIX" in os.environ), output
    )
    _print_diagnostic("SAM command", shlex.join(command), output)
    output.flush()
    _write_status(status_file, LocalSamProcessState.RUNNER_STARTED)

    if _shutdown_requested(shutdown_file):
        _write_stopped_status(
            status_file,
            LocalSamStopOutcome.NO_SERVER,
            detail="Shutdown was requested before the SAM server started.",
        )
        return 0

    try:
        process = popen(command, cwd=str(directory), shell=False)
    except OSError as error:
        detail = f"{type(error).__name__}: {error}"
        _write_status(
            status_file,
            LocalSamProcessState.LAUNCH_FAILED,
            detail=detail,
        )
        print(
            "The configured Python executable could not start the ORBA SAM "
            "server.",
            file=output,
        )
        traceback.print_exc(file=output)
        output.flush()
        stopped = _wait_after_failure(
            shutdown_file,
            wait_for_input=wait_for_input,
            sleep=sleep,
        )
        if stopped:
            _write_stopped_status(
                status_file,
                LocalSamStopOutcome.NO_SERVER,
                detail="The SAM server process was never created.",
            )
            return 0
        return 127

    _write_status(
        status_file,
        LocalSamProcessState.RUNNING,
        pid=getattr(process, "pid", None),
    )
    while True:
        if _shutdown_requested(shutdown_file):
            return _stop_server_process(
                process,
                status_file=status_file,
                output=output,
                graceful_timeout_seconds=graceful_timeout_seconds,
                force_timeout_seconds=force_timeout_seconds,
            )
        exit_code = process.poll()
        if exit_code is not None:
            break
        sleep(PROCESS_POLL_INTERVAL_SECONDS)

    _write_status(
        status_file,
        LocalSamProcessState.EXITED,
        exit_code=exit_code,
        pid=getattr(process, "pid", None),
    )
    if exit_code != 0:
        print(
            f"The local SAM server exited with code {exit_code}.",
            file=output,
        )
        output.flush()
        if _wait_after_failure(
            shutdown_file,
            wait_for_input=wait_for_input,
            sleep=sleep,
        ):
            _write_stopped_status(
                status_file,
                LocalSamStopOutcome.ALREADY_EXITED,
                exit_code=exit_code,
                pid=getattr(process, "pid", None),
                detail="The SAM server had already exited.",
            )
            return 0
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the ORBA SAM server inside a visible terminal."
    )
    parser.add_argument("--status-file", required=True, type=Path)
    parser.add_argument("--shutdown-file", required=True, type=Path)
    parser.add_argument("--working-directory", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(argv)
    command = list(arguments.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a SAM server command is required after --")
    return run_server_in_terminal(
        command,
        status_file=arguments.status_file,
        shutdown_file=arguments.shutdown_file,
        working_directory=arguments.working_directory,
    )


def _write_status(
    path: Path,
    state: LocalSamProcessState,
    *,
    exit_code: int | None = None,
    detail: str = "",
    pid: int | None = None,
    stop_outcome: LocalSamStopOutcome | None = None,
) -> None:
    record = {
        "state": state.value,
        "exit_code": exit_code,
        "detail": detail,
        "pid": pid,
        "stop_outcome": (
            stop_outcome.value if stop_outcome is not None else None
        ),
    }
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary_path.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temporary_path, path)


def _print_diagnostic(label: str, value: str, output: TextIO) -> None:
    print(f"{label}: {value}", file=output)


def _stop_server_process(
    process: subprocess.Popen[bytes],
    *,
    status_file: Path,
    output: TextIO,
    graceful_timeout_seconds: float,
    force_timeout_seconds: float,
) -> int:
    print("Stopping the desktop-owned SAM server…", file=output)
    output.flush()
    result = stop_owned_process(
        process, graceful_timeout_seconds=graceful_timeout_seconds,
        force_timeout_seconds=force_timeout_seconds,
    )
    _write_stopped_status(
        status_file, result.outcome, exit_code=process.poll(),
        pid=getattr(process, "pid", None), detail=result.detail,
    )
    print(result.detail, file=output)
    output.flush()
    return 1 if result.outcome is LocalSamStopOutcome.FAILED else 0


def _write_stopped_status(
    status_file: Path,
    outcome: LocalSamStopOutcome,
    *,
    exit_code: int | None = None,
    pid: int | None = None,
    detail: str = "",
) -> None:
    _write_status(
        status_file,
        LocalSamProcessState.STOPPED,
        exit_code=exit_code,
        detail=detail,
        pid=pid,
        stop_outcome=outcome,
    )


def _shutdown_requested(shutdown_file: Path) -> bool:
    try:
        return shutdown_file.exists()
    except OSError:
        return False


def _wait_after_failure(
    shutdown_file: Path,
    *,
    wait_for_input: Callable[[str], object],
    sleep: Callable[[float], None],
) -> bool:
    if _shutdown_requested(shutdown_file):
        return True

    if wait_for_input is not input:
        try:
            wait_for_input("Press Enter to close this terminal…")
        except (EOFError, OSError):
            pass
        return _shutdown_requested(shutdown_file)

    print("Press Enter to close this terminal…", end="", flush=True)
    while True:
        if _shutdown_requested(shutdown_file):
            print()
            return True
        try:
            readable, _writable, _exceptional = select.select(
                [sys.stdin], [], [], PROCESS_POLL_INTERVAL_SECONDS
            )
        except (OSError, ValueError):
            sleep(PROCESS_POLL_INTERVAL_SECONDS)
            continue
        if readable:
            try:
                sys.stdin.readline()
            except (EOFError, OSError):
                pass
            return False


if __name__ == "__main__":
    raise SystemExit(main())
