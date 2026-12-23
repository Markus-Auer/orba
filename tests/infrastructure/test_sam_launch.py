from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import pytest

from orba.application.sam_startup import (
    LocalSamProcessState, LocalSamServerConfiguration, LocalSamStopOutcome,
)
from orba.infrastructure.runtime_paths import RuntimePaths
from orba.infrastructure.sam_launch import (
    LocalSamLauncher, SamLaunchSpecification, launch_direct_server, launch_external_process,
)
from orba.infrastructure.sam_server_process import SamServerLaunchError, build_sam_server_argv


def test_source_command_and_no_terminal_direct_capability():
    paths = RuntimePaths.discover(frozen=False)
    launcher = LocalSamLauncher(paths, which=lambda _name: None)
    assert launcher.command_prefix() == (sys.executable, "-m", "orba.infrastructure.sam_server.cli")
    assert launcher.capability("direct") == (True, "")
    assert launcher.capability("terminal")[0] is False


@pytest.mark.parametrize("alternate_python", [False, True])
def test_sam3_source_launch_uses_active_or_selected_python(tmp_path, alternate_python):
    checkpoint = tmp_path / "sam3.1_multiplex.pt"
    checkpoint.touch()
    paths = replace(
        RuntimePaths.discover(frozen=False),
        user_state_directory=tmp_path / "state", user_log_directory=tmp_path / "logs",
    )
    interpreter = tmp_path / "venv" / "bin" / "python"
    if alternate_python:
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(paths.python_executable)
    calls = []
    launcher = LocalSamLauncher(paths, popen=lambda argv, **_: calls.append(argv) or FakeProcess())
    process = launcher.launch(LocalSamServerConfiguration(
        backend="sam3", model_checkpoint=checkpoint, device="cuda",
        python_executable=interpreter if alternate_python else None,
    ))
    expected = interpreter if alternate_python else paths.python_executable
    assert calls == [(
        str(expected), "-m", "orba.infrastructure.sam_server.cli",
        "--backend", "sam3", "--model-checkpoint", str(checkpoint),
        "--device", "cuda", "--host", "127.0.0.1", "--port", "8008",
    )]
    assert process.stop().outcome is LocalSamStopOutcome.GRACEFUL


def test_frozen_sam3_launch_uses_selected_external_python(tmp_path):
    checkpoint = tmp_path / "sam3.1_multiplex.pt"
    checkpoint.touch()
    paths = replace(RuntimePaths.discover(frozen=True, platform_name="linux", executable=tmp_path / "desktop"),
                    user_state_directory=tmp_path / "state", user_log_directory=tmp_path / "logs")
    python = tmp_path / "external environment" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    python.chmod(0o700)
    calls = []
    launcher = LocalSamLauncher(paths, popen=lambda argv, **_: calls.append(argv) or FakeProcess())
    configuration = LocalSamServerConfiguration(backend="sam3", model_checkpoint=checkpoint, device="cuda",
                                                python_executable=python)
    process = launcher.launch(configuration)
    assert calls == [(str(python), "-m", "orba.infrastructure.sam_server.cli", "--backend", "sam3",
                      "--model-checkpoint", str(checkpoint), "--device", "cuda", "--host", "127.0.0.1", "--port", "8008")]
    process.stop()
    from orba.application.sam_startup import InvalidLocalSamConfigurationError
    with pytest.raises(InvalidLocalSamConfigurationError, match="Choose a Python executable"):
        launcher.launch(replace(configuration, python_executable=None))


def test_xterm_alone_enables_linux_debug_launch():
    launcher = LocalSamLauncher(RuntimePaths.discover(frozen=False, platform_name="linux"), which=lambda name: "/usr/bin/xterm" if name == "xterm" else None)
    assert launcher.capability("terminal") == (True, "")


def test_frozen_executable_selection_and_explicit_override(tmp_path):
    paths = RuntimePaths.discover(frozen=True, executable=tmp_path / "desktop")
    paths.sam_server_executable.parent.mkdir(parents=True)
    paths.sam_server_executable.touch()
    paths.sam_server_executable.chmod(0o700)
    launcher = LocalSamLauncher(paths, which=lambda _name: None)
    assert launcher.command_prefix() == (str(paths.sam_server_executable),)
    assert launcher.capability("direct") == (True, "")
    assert launcher.capability("terminal")[0] is False
    override = tmp_path / "independent server with spaces"
    override.touch()
    override.chmod(0o700)
    assert LocalSamLauncher(paths, server_executable=override).command_prefix() == (str(override),)
    argv = build_sam_server_argv(LocalSamServerConfiguration(), command_prefix=launcher.command_prefix())
    assert "-m" not in argv
    assert "--sam-repo-path" not in argv
    assert "None" not in argv


def test_missing_or_non_executable_server_fails_without_desktop_fallback(tmp_path):
    paths = RuntimePaths.discover(frozen=True, executable=tmp_path / "desktop")
    launcher = LocalSamLauncher(paths)
    assert launcher.capability()[0] is False
    assert "--sam-server-executable" in launcher.capability()[1]
    paths.sam_server_executable.parent.mkdir(parents=True)
    paths.sam_server_executable.touch()
    paths.sam_server_executable.chmod(0o600)
    with pytest.raises(SamServerLaunchError):
        launcher.command_prefix()


@pytest.mark.parametrize("platform_name", ["win32", "linux"])
def test_frozen_without_server_never_invokes_desktop_as_python(tmp_path, platform_name):
    executable = tmp_path / ("DNAO-Analysis.exe" if platform_name == "win32" else "DNAO-Analysis")
    executable.touch()
    paths = RuntimePaths.discover(frozen=True, platform_name=platform_name, executable=executable)

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("A desktop-only bundle must not start a subprocess without a server.")

    launcher = LocalSamLauncher(paths, popen=unexpected_spawn)

    for mode in ("direct", "terminal"):
        available, explanation = launcher.capability(mode)
        assert available is False
        assert "local SAM executable is unavailable" in explanation
        with pytest.raises(SamServerLaunchError, match="unavailable"):
            launcher.launch(LocalSamServerConfiguration(), mode)
    assert not paths.sam_server_executable.exists()


class FakeProcess:
    pid = 123
    def __init__(self, *, ignore_terminate=False, fail_kill=False):
        self.exit_code = None
        self.ignore_terminate = ignore_terminate
        self.fail_kill = fail_kill
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_timeouts = []

    def poll(self):
        return self.exit_code

    def terminate(self):
        self.terminate_calls += 1
        if not self.ignore_terminate:
            self.exit_code = -15

    def kill(self):
        self.kill_calls += 1
        if self.fail_kill:
            raise OSError("injected failure")
        self.exit_code = -9

    def wait(self, timeout):
        self.wait_timeouts.append(timeout)
        if self.exit_code is None:
            raise subprocess.TimeoutExpired("fake", timeout)
        return self.exit_code


def specification(tmp_path, *, platform="linux"):
    return SamLaunchSpecification(
        ("/server with spaces", "--value", "a b"), tmp_path / "state",
        tmp_path / "logs" / "server.log", RuntimePaths.discover(frozen=False, platform_name=platform),
    )


@pytest.mark.parametrize("ignored,expected", [(False, LocalSamStopOutcome.GRACEFUL), (True, LocalSamStopOutcome.FORCED)])
def test_direct_launch_argv_logs_and_bounded_stop(tmp_path, ignored, expected):
    calls = []
    process = FakeProcess(ignore_terminate=ignored)
    spec = specification(tmp_path)
    handle = launch_direct_server(spec, popen=lambda *args, **kwargs: calls.append((args, kwargs)) or process)
    assert calls[0][0] == (spec.argv,)
    assert calls[0][1]["shell"] is False
    assert calls[0][1]["cwd"] == str(spec.working_directory)
    assert calls[0][1]["stdin"] == subprocess.DEVNULL
    assert calls[0][1]["stdout"] is handle._log_file
    assert calls[0][1]["stderr"] == subprocess.STDOUT
    assert "env" not in calls[0][1]
    assert handle.status().state is LocalSamProcessState.RUNNING
    assert handle.status().diagnostic_log_path == str(spec.diagnostic_log_path)
    assert handle.stop().outcome is expected
    assert handle.stop().outcome is expected
    assert process.terminate_calls == 1
    assert process.wait_timeouts == ([5.0, 1.0] if ignored else [5.0])
    assert handle._log_file.closed
    assert spec.diagnostic_log_path.is_file()


def test_failed_direct_stop_retains_handle_for_retry(tmp_path):
    process = FakeProcess(ignore_terminate=True, fail_kill=True)
    handle = launch_direct_server(specification(tmp_path), popen=lambda *a, **k: process)
    try:
        assert handle.stop().outcome is LocalSamStopOutcome.FAILED
        process.fail_kill = False
        assert handle.stop().outcome is LocalSamStopOutcome.FORCED
        assert process.terminate_calls == 2
    finally:
        handle._log_file.close()


def test_direct_early_exit_and_windows_forced_termination(tmp_path):
    process = FakeProcess()
    handle = launch_direct_server(specification(tmp_path, platform="win32"), popen=lambda *a, **k: process)
    assert handle.stop().outcome is LocalSamStopOutcome.FORCED
    other = FakeProcess()
    spec = replace(specification(tmp_path), diagnostic_log_path=tmp_path / "second.log")
    handle = launch_direct_server(spec, popen=lambda *a, **k: other)
    other.exit_code = 2
    assert handle.status().state is LocalSamProcessState.EXITED
    assert handle.status().exit_code == 2
    assert handle._log_file.closed
    assert handle.stop().outcome is LocalSamStopOutcome.ALREADY_EXITED


def test_spawn_failure_closes_diagnostic_handle(tmp_path):
    handles = []
    def fail(*args, **kwargs):
        handles.append(kwargs["stdout"])
        raise FileNotFoundError("missing")
    with pytest.raises(SamServerLaunchError):
        launch_direct_server(specification(tmp_path), popen=fail)
    assert handles[0].closed


@pytest.mark.parametrize("original", [None, "/system/lib"])
def test_frozen_linux_child_environment_is_sanitized_without_parent_mutation(tmp_path, monkeypatch, original):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/client/bundle")
    if original is None:
        monkeypatch.delenv("LD_LIBRARY_PATH_ORIG", raising=False)
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", original)
    paths = RuntimePaths.discover(frozen=True, platform_name="linux", bundle_directory=tmp_path / "bundle")
    calls = []
    launch_external_process(("server",), runtime_paths=paths, popen=lambda *a, **k: calls.append(k))
    assert calls[0]["env"].get("LD_LIBRARY_PATH") == original
    import os
    assert os.environ["LD_LIBRARY_PATH"] == "/client/bundle"


@pytest.mark.parametrize("fail_spawn", [False, True])
def test_windows_dll_directory_is_restored_even_after_spawn_failure(fail_spawn):
    changes = []
    class DllApi:
        def get(self): return "client bundle"
        def set(self, value): changes.append(value)
    def spawn(*args, **kwargs):
        assert changes == [None]
        if fail_spawn:
            raise OSError("spawn failed")
        return "child"
    paths = RuntimePaths.discover(frozen=True, platform_name="win32")
    if fail_spawn:
        with pytest.raises(OSError):
            launch_external_process(("server",), runtime_paths=paths, popen=spawn, dll_directories=DllApi())
    else:
        assert launch_external_process(("server",), runtime_paths=paths, popen=spawn, dll_directories=DllApi()) == "child"
    assert changes == [None, "client bundle"]


def test_staged_windows_server_launches_directly_without_resource_overrides(tmp_path, monkeypatch):
    import orba.infrastructure.sam_launch as sam_launch

    runtime = replace(
        RuntimePaths.discover(), frozen=True, platform_name="win32", python_executable=None,
        executable_directory=tmp_path / "DNAO Analysis", user_state_directory=tmp_path / "state",
        user_log_directory=tmp_path / "logs",
    )
    server = runtime.executable_directory / "server/dnao-sam-server.exe"
    server.parent.mkdir(parents=True)
    server.touch()
    calls = []
    process = FakeProcess()
    class DllApi:
        def get(self): return "desktop DLLs"
        def set(self, value): pass
    monkeypatch.setattr(sam_launch, "WindowsDllDirectories", DllApi)
    launcher = LocalSamLauncher(runtime, popen=lambda *a, **k: calls.append((a, k)) or process)
    assert launcher.capability() == (True, "")
    handle = launcher.launch(LocalSamServerConfiguration())
    try:
        argv = calls[0][0][0]
        options = calls[0][1]
        assert argv[0] == str(server)
        assert "-m" not in argv
        assert not {"--model-checkpoint", "--model-config", "--sam-repo-path"}.intersection(argv)
        assert options["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        assert options["cwd"] == str(runtime.user_state_directory)
        assert options["stdout"] is handle._log_file
        assert options["stderr"] == subprocess.STDOUT
        assert handle.stop().outcome is LocalSamStopOutcome.FORCED
    finally:
        handle._log_file.close()


def test_real_lightweight_direct_child_is_stopped(tmp_path):
    spec = replace(specification(tmp_path), argv=(sys.executable, "-c", "import time; time.sleep(60)"))
    handle = launch_direct_server(spec)
    try:
        assert handle.status().state is LocalSamProcessState.RUNNING
        assert handle.stop().outcome in {LocalSamStopOutcome.GRACEFUL, LocalSamStopOutcome.ALREADY_EXITED}
        assert handle._process.poll() is not None
    finally:
        if handle._process.poll() is None:
            handle._process.kill()
            handle._process.wait(timeout=2)
        handle._log_file.close()
