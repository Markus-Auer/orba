from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from typing import BinaryIO, Callable
from uuid import uuid4

from orba.application.sam_startup import (
    InvalidLocalSamConfigurationError,
    LocalSamProcessState,
    LocalSamProcessStatus,
    LocalSamServerConfiguration,
    LocalSamStopOutcome,
    LocalSamStopResult,
)
from orba.infrastructure.runtime_paths import RuntimePaths
from orba.infrastructure.sam_configuration import resolve_local_sam_configuration
from orba.infrastructure.sam_process_shutdown import stop_owned_process
from orba.infrastructure.sam_server_process import (
    SamServerLaunchError,
    SamServerProcess,
    build_sam_server_argv,
    build_visible_terminal_command,
    launch_visible_terminal_server,
)


logger = logging.getLogger(__name__)
_dll_launch_lock = RLock()


class WindowsDllDirectories:
    def __init__(self) -> None:
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.GetDllDirectoryW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p]
        self._kernel.GetDllDirectoryW.restype = ctypes.c_uint32
        self._kernel.SetDllDirectoryW.argtypes = [ctypes.c_wchar_p]
        self._kernel.SetDllDirectoryW.restype = ctypes.c_int

    def get(self) -> str | None:
        size = self._kernel.GetDllDirectoryW(0, None)
        if not size:
            return None
        buffer = ctypes.create_unicode_buffer(size + 1)
        self._kernel.GetDllDirectoryW(len(buffer), buffer)
        return buffer.value

    def set(self, directory: str | None) -> None:
        if not self._kernel.SetDllDirectoryW(directory):
            raise ctypes.WinError(ctypes.get_last_error())


def launch_external_process(
    argv: tuple[str, ...],
    *,
    runtime_paths: RuntimePaths,
    popen: Callable = subprocess.Popen,
    dll_directories: WindowsDllDirectories | None = None,
    **kwargs,
):
    """Isolate a standalone child's library search from the frozen client."""
    if not runtime_paths.frozen:
        return popen(argv, shell=False, **kwargs)
    environment = dict(os.environ)
    if runtime_paths.platform_name.startswith("linux"):
        original = environment.get("LD_LIBRARY_PATH_ORIG")
        if original is None:
            environment.pop("LD_LIBRARY_PATH", None)
        else:
            environment["LD_LIBRARY_PATH"] = original
    if runtime_paths.bundle_directory is not None:
        bundle = runtime_paths.bundle_directory.resolve()
        entries = environment.get("PATH", "").split(os.pathsep)
        environment["PATH"] = os.pathsep.join(
            entry
            for entry in entries
            if not entry or not Path(entry).resolve().is_relative_to(bundle)
        )
    kwargs["env"] = environment
    if runtime_paths.platform_name != "win32":
        return popen(argv, shell=False, **kwargs)
    api = dll_directories or WindowsDllDirectories()
    with _dll_launch_lock:
        previous = api.get()
        api.set(None)
        try:
            return popen(argv, shell=False, **kwargs)
        finally:
            try:
                api.set(previous)
            except OSError:
                # Do not lose the retained child if restoration fails after a successful spawn.
                logger.exception("Could not restore the client's DLL search directory")


@dataclass(frozen=True)
class SamLaunchSpecification:
    argv: tuple[str, ...]
    working_directory: Path
    diagnostic_log_path: Path
    runtime_paths: RuntimePaths


@dataclass
class DirectSamServerProcess:
    _process: subprocess.Popen[bytes]
    _log_file: BinaryIO
    diagnostic_log_path: Path
    platform_name: str
    _stop_result: LocalSamStopResult | None = field(default=None, init=False)

    def status(self) -> LocalSamProcessStatus:
        exit_code = self._process.poll()
        if exit_code is not None:
            self._log_file.close()
        if self._stop_result is not None:
            state = LocalSamProcessState.STOPPED
        elif exit_code is None:
            state = LocalSamProcessState.RUNNING
        else:
            state = LocalSamProcessState.EXITED
        return LocalSamProcessStatus(
            state,
            exit_code=exit_code,
            process_id=getattr(self._process, "pid", None),
            stop_outcome=self._stop_result.outcome if self._stop_result else None,
            diagnostic_log_path=str(self.diagnostic_log_path),
        )

    def stop(self) -> LocalSamStopResult:
        if self._stop_result is not None:
            return self._stop_result
        result = stop_owned_process(self._process, platform_name=self.platform_name)
        if result.outcome is not LocalSamStopOutcome.FAILED:
            self._stop_result = result
            self._log_file.close()
        return result


def launch_direct_server(
    specification: SamLaunchSpecification, *, popen: Callable = subprocess.Popen,
) -> DirectSamServerProcess:
    log_file = None
    try:
        specification.working_directory.mkdir(parents=True, exist_ok=True)
        specification.diagnostic_log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = specification.diagnostic_log_path.open("xb")
        options = dict(
            cwd=str(specification.working_directory),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        if specification.runtime_paths.platform_name == "win32":
            options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        else:
            options["start_new_session"] = True
        process = launch_external_process(
            specification.argv, runtime_paths=specification.runtime_paths, popen=popen, **options,
        )
    except Exception as error:
        if log_file is not None:
            log_file.close()
        if not isinstance(error, OSError):
            raise
        raise SamServerLaunchError(
            "The local SAM server could not be launched. Check its executable "
            f"and log directory: {specification.diagnostic_log_path.parent}"
        ) from error
    return DirectSamServerProcess(
        process, log_file, specification.diagnostic_log_path, specification.runtime_paths.platform_name,
    )


class LocalSamLauncher:
    def __init__(
        self, runtime_paths: RuntimePaths, *, server_executable: Path | None = None,
        which: Callable[[str], str | None] = shutil.which, popen: Callable = subprocess.Popen,
    ) -> None:
        self.runtime_paths = runtime_paths
        if server_executable is not None:
            self.server_executable = server_executable.expanduser().resolve()
        elif runtime_paths.frozen:
            self.server_executable = runtime_paths.sam_server_executable
        else:
            self.server_executable = None
        self._which = which
        self._popen = popen

    def command_prefix(self) -> tuple[str, ...]:
        executable = self.server_executable or self.runtime_paths.python_executable
        if executable is None or not executable.is_file() or (
            self.runtime_paths.platform_name != "win32" and not os.access(executable, os.X_OK)
        ):
            raise SamServerLaunchError(
                "The local SAM executable is unavailable. Install the standalone server, "
                "supply --sam-server-executable, or connect to an existing SAM service."
            )
        if self.server_executable is not None:
            return (str(executable),)
        return (str(executable), "-m", "orba.infrastructure.sam_server.cli")

    def capability(self, mode: str = "direct") -> tuple[bool, str]:
        try:
            self.command_prefix()
            if mode == "terminal":
                if self.runtime_paths.frozen or self.runtime_paths.python_executable is None:
                    raise SamServerLaunchError(
                        "Visible-terminal launch is available only in source development."
                    )
                build_visible_terminal_command(
                    (str(self.runtime_paths.python_executable),),
                    working_directory=self.runtime_paths.user_state_directory,
                    platform_name=self.runtime_paths.platform_name, which=self._which,
                )
            elif mode != "direct":
                raise SamServerLaunchError("Unknown local SAM launch mode.")
        except SamServerLaunchError as error:
            return False, str(error)
        return True, ""

    def resolve_configuration(
        self, configuration: LocalSamServerConfiguration,
    ) -> LocalSamServerConfiguration:
        if configuration.backend == "sam3":
            executable = configuration.python_executable or self.runtime_paths.python_executable
            if executable is None:
                raise InvalidLocalSamConfigurationError(
                    "Choose a Python executable from an environment with the SAM3 server installed."
                )
            # Keep the venv interpreter path even when it is a symlink.
            executable = executable.expanduser().absolute()
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise InvalidLocalSamConfigurationError("Choose a valid SAM3 Python executable.")
            configuration = replace(configuration, python_executable=executable)
        return resolve_local_sam_configuration(
            configuration, standalone=self.server_executable is not None,
        )

    def launch(self, configuration: LocalSamServerConfiguration, mode: str = "direct") -> SamServerProcess:
        configuration = self.resolve_configuration(configuration)
        if configuration.backend == "sam3":
            if mode != "direct":
                raise SamServerLaunchError("SAM3 local startup uses direct launch.")
            argv = build_sam_server_argv(configuration, python_executable=configuration.python_executable)
        else:
            available, detail = self.capability(mode)
            if not available:
                raise SamServerLaunchError(detail)
            argv = build_sam_server_argv(configuration, command_prefix=self.command_prefix())
        if mode == "terminal":
            return launch_visible_terminal_server(
                argv, python_executable=self.runtime_paths.python_executable,
                working_directory=self.runtime_paths.user_state_directory,
                platform_name=self.runtime_paths.platform_name, which=self._which,
                popen=self._popen,
            )
        return launch_direct_server(
            SamLaunchSpecification(
                argv, self.runtime_paths.user_state_directory,
                self.runtime_paths.user_log_directory / "sam" / f"{uuid4().hex}.log",
                self.runtime_paths,
            ), popen=self._popen,
        )
