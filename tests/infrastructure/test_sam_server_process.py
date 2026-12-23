from __future__ import annotations

import errno
import json
import socket
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from orba.application.sam_startup import (
    LocalSamProcessState,
    LocalSamServerConfiguration,
    LocalSamStopOutcome,
)
from orba.infrastructure.sam_server_process import (
    DetachedSamServerProcess,
    SamServerLaunchError,
    TerminalBackend,
    VisibleTerminalCommand,
    build_sam_server_argv,
    build_visible_terminal_argv,
    is_tcp_port_occupied,
    launch_visible_terminal_server,
)


@pytest.fixture
def tcp_probe(monkeypatch):
    probe = MagicMock()
    probe.__enter__.return_value = probe
    factory = MagicMock(return_value=probe)
    monkeypatch.setattr(socket, "socket", factory)
    return probe, factory


@pytest.mark.parametrize(
    "result,expected",
    [(0, True), (errno.ECONNREFUSED, False), (10061, False)],
    ids=["connected", "native-refusal", "windows-refusal"],
)
def test_tcp_probe_classifies_connections_and_refusals(tcp_probe, result, expected):
    probe, factory = tcp_probe
    probe.connect_ex.return_value = result

    assert is_tcp_port_occupied("127.0.0.1", 8010) is expected

    factory.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout.assert_called_once_with(3.0)
    probe.connect_ex.assert_called_once_with(("127.0.0.1", 8010))
    probe.__exit__.assert_called_once()


def test_tcp_probe_honors_timeout_override(tcp_probe):
    probe, _factory = tcp_probe
    probe.connect_ex.return_value = 0

    assert is_tcp_port_occupied("127.0.0.1", 8010, timeout_seconds=5.0) is True

    probe.settimeout.assert_called_once_with(5.0)


@pytest.mark.parametrize(
    "result",
    [
        10035, 10060, errno.EWOULDBLOCK, errno.ETIMEDOUT,
        errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EACCES, 10013, 12345,
    ],
    ids=[
        "windows-would-block", "windows-timeout", "native-would-block",
        "native-timeout", "host-unreachable", "network-unreachable",
        "permission-denied", "windows-permission-denied", "unexpected",
    ],
)
def test_tcp_probe_does_not_infer_occupancy_from_other_errors(tcp_probe, result):
    probe, _factory = tcp_probe
    probe.connect_ex.return_value = result

    with pytest.raises(OSError, match="127.0.0.1:8010") as raised:
        is_tcp_port_occupied("127.0.0.1", 8010)

    assert raised.value.errno == result
    assert str(result) in str(raised.value)
    probe.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        ConnectionRefusedError(),
        OSError(errno.ECONNREFUSED, "refused"),
        OSError(10061, "Windows refusal"),
    ],
)
def test_tcp_probe_normalizes_raised_connection_refusal(tcp_probe, error):
    probe, _factory = tcp_probe
    probe.connect_ex.side_effect = error

    assert is_tcp_port_occupied("127.0.0.1", 8010) is False

    probe.__exit__.assert_called_once()


def test_tcp_probe_recognizes_refusal_in_winerror(tcp_probe):
    probe, _factory = tcp_probe
    error = OSError(errno.EINVAL, "Windows refusal")
    error.winerror = 10061
    probe.connect_ex.side_effect = error

    assert is_tcp_port_occupied("127.0.0.1", 8010) is False

    probe.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        PermissionError(errno.EACCES, "denied"),
        OSError(errno.ENETUNREACH, "unreachable"),
    ],
)
def test_tcp_probe_preserves_other_socket_exceptions(tcp_probe, error):
    probe, _factory = tcp_probe
    probe.connect_ex.side_effect = error

    with pytest.raises(OSError) as raised:
        is_tcp_port_occupied("127.0.0.1", 8010)

    assert raised.value is error
    probe.__exit__.assert_called_once()


def test_tcp_probe_reports_real_loopback_listener_as_occupied():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        assert is_tcp_port_occupied(*listener.getsockname()) is True


def test_tcp_probe_reports_real_non_listening_port_as_free():
    # Keep the dynamic port bound during the probe so another test cannot take it.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as non_listener:
        non_listener.bind(("127.0.0.1", 0))

        assert is_tcp_port_occupied(*non_listener.getsockname()) is False


def test_server_command_is_safe_argv_with_paths_containing_spaces(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "SAM repo"
    config = repo / "sam2" / "configs" / "model file.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model: test")
    checkpoint = tmp_path / "model checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    configuration = LocalSamServerConfiguration(
        sam_repo_path=repo,
        model_checkpoint=checkpoint,
        model_config="configs/model file.yaml",
        device="cpu",
        port=8008,
    )

    argv = build_sam_server_argv(
        configuration, python_executable="/tmp/fake-env/bin/python"
    )

    assert argv == (
        "/tmp/fake-env/bin/python",
        "-m",
        "orba.infrastructure.sam_server.cli",
        "--backend",
        "sam2",
        "--sam-repo-path",
        str(repo.resolve()),
        "--model-checkpoint",
        str(checkpoint.resolve()),
        "--model-config",
        "configs/model file.yaml",
        "--device",
        "cpu",
        "--host",
        "127.0.0.1",
        "--port",
        "8008",
    )
    rendered = " ".join(argv)
    assert "conda activate" not in rendered
    assert "dnao" not in argv
    assert "dna" not in argv


def test_direct_gnome_terminal_uses_native_wait_and_working_directory(
    tmp_path: Path,
) -> None:
    command = ("/python with spaces", "-m", "runner", "--path", "/a b")

    result = build_visible_terminal_argv(
        command,
        working_directory=tmp_path,
        platform_name="linux",
        which=lambda name: "/usr/bin/gnome-terminal"
        if name == "gnome-terminal"
        else None,
    )

    assert result[:5] == (
        "/usr/bin/gnome-terminal",
        "--wait",
        "--title=ORBA — SAM server",
        f"--working-directory={tmp_path.resolve()}",
        "--",
    )
    assert result[5:] == command


def test_debian_terminal_alias_uses_generic_contract_even_when_it_resolves_to_gnome(
    tmp_path: Path,
) -> None:
    command = ("python", "-m", "runner", "--value", "with spaces")
    wrapper = tmp_path / "gnome-terminal.wrapper"
    wrapper.touch()
    alias = tmp_path / "x-terminal-emulator"
    alias.symlink_to(wrapper)

    result = build_visible_terminal_argv(
        command,
        working_directory=tmp_path,
        platform_name="linux",
        which=lambda name: str(alias)
        if name == "x-terminal-emulator"
        else None,
    )

    assert result == (
        str(alias),
        "-T",
        "ORBA — SAM server",
        "-e",
        *command,
    )
    assert "--wait" not in result
    assert not any(value.startswith("--working-directory") for value in result)


def test_direct_known_terminal_is_preferred_over_generic_alias(tmp_path: Path) -> None:
    requested = []

    def which(name: str) -> str | None:
        requested.append(name)
        if name in {"gnome-terminal", "x-terminal-emulator"}:
            return f"/usr/bin/{name}"
        return None

    result = build_visible_terminal_argv(
        ("runner",), working_directory=tmp_path, which=which
    )

    assert result[0] == "/usr/bin/gnome-terminal"
    assert requested == ["gnome-terminal"]


def test_local_launch_is_rejected_on_unsupported_platform() -> None:
    with pytest.raises(SamServerLaunchError, match="only on Linux"):
        build_visible_terminal_argv(
            ("python", "server"), platform_name="win32", which=lambda _name: None
        )


def test_local_launch_reports_missing_terminal() -> None:
    with pytest.raises(SamServerLaunchError, match="No supported terminal"):
        build_visible_terminal_argv(
            ("python", "server"),
            platform_name="linux",
            which=lambda _name: None,
        )


def test_launcher_uses_runner_and_detached_process_without_replacing_environment(
    monkeypatch, tmp_path: Path
) -> None:
    from orba.infrastructure import sam_server_process

    calls = []
    fake_process = FakePopen()
    terminal_commands = []

    def build_terminal(runner_argv, **_kwargs):
        terminal_commands.append(tuple(runner_argv))
        return VisibleTerminalCommand(
            TerminalBackend.GENERIC,
            "/usr/bin/x-terminal-emulator",
            ("terminal", "-e", *runner_argv),
        )

    monkeypatch.setattr(
        sam_server_process,
        "build_visible_terminal_command",
        build_terminal,
    )

    handle = launch_visible_terminal_server(
        ("server", "--path", "/a b"),
        python_executable="/tmp/fake-env/bin/python",
        working_directory=tmp_path,
        popen=lambda *args, **kwargs: calls.append((args, kwargs)) or fake_process,
    )

    runner = terminal_commands[0]
    assert runner[:3] == (
        "/tmp/fake-env/bin/python",
        "-m",
        "orba.infrastructure.sam_terminal_runner",
    )
    assert "--shutdown-file" in runner
    assert runner[-4:] == ("--", "server", "--path", "/a b")
    assert calls[0][1]["shell"] is False
    assert calls[0][1]["start_new_session"] is True
    assert "env" not in calls[0][1]
    assert handle.status().state is LocalSamProcessState.DISPATCH_PENDING


def test_terminal_client_exit_is_not_treated_as_server_exit(tmp_path: Path) -> None:
    state_directory = tmp_path / "state"
    state_directory.mkdir()
    status_file = state_directory / "missing-status.json"
    handle = DetachedSamServerProcess(
        FakePopen(exit_code=0),
        status_file,
        state_directory / "shutdown.request",
        state_directory,
        TerminalBackend.GENERIC,
    )

    assert handle.status().state is LocalSamProcessState.DISPATCH_PENDING


def test_runner_status_reports_child_exit_code(tmp_path: Path) -> None:
    state_directory = tmp_path / "state"
    state_directory.mkdir()
    status_file = state_directory / "status.json"
    status_file.write_text(
        json.dumps({"state": "server_exited", "exit_code": 2, "detail": ""})
    )
    handle = DetachedSamServerProcess(
        FakePopen(exit_code=0),
        status_file,
        state_directory / "shutdown.request",
        state_directory,
        TerminalBackend.GNOME,
    )

    status = handle.status()

    assert status.state is LocalSamProcessState.EXITED
    assert status.exit_code == 2


def test_process_stop_requests_private_runner_and_cleans_state(tmp_path: Path) -> None:
    state_directory = tmp_path / "state"
    state_directory.mkdir()
    status_file = state_directory / "status.json"
    shutdown_file = state_directory / "shutdown.request"
    _write_status(status_file, "server_running", pid=456)
    now = [0.0]

    handle = DetachedSamServerProcess(
        FakePopen(),
        status_file,
        shutdown_file,
        state_directory,
        TerminalBackend.GNOME,
    )

    def publish_stop(_seconds: float) -> None:
        _write_status(
            status_file,
            "stopped",
            pid=456,
            stop_outcome="graceful",
            detail="stopped",
        )
        now[0] += 0.1

    result = handle.stop(clock=lambda: now[0], sleep=publish_stop)

    assert result.outcome is LocalSamStopOutcome.GRACEFUL
    assert result.detail == "stopped"
    assert not state_directory.exists()


def test_process_stop_timeout_is_bounded_and_preserves_retry_state(
    tmp_path: Path,
) -> None:
    state_directory = tmp_path / "state"
    state_directory.mkdir()
    status_file = state_directory / "status.json"
    shutdown_file = state_directory / "shutdown.request"
    _write_status(status_file, "server_running", pid=456)
    now = [0.0]
    handle = DetachedSamServerProcess(
        FakePopen(),
        status_file,
        shutdown_file,
        state_directory,
        TerminalBackend.GNOME,
    )

    result = handle.stop(
        timeout_seconds=0.2,
        poll_interval_seconds=0.1,
        clock=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )

    assert result.outcome is LocalSamStopOutcome.FAILED
    assert shutdown_file.exists()
    assert status_file.exists()


def test_lightweight_child_process_is_stopped_through_real_runner(
    monkeypatch,
) -> None:
    from orba.infrastructure import sam_server_process

    def direct_runner(runner_argv, **_kwargs):
        return VisibleTerminalCommand(
            TerminalBackend.GENERIC,
            runner_argv[0],
            tuple(runner_argv),
        )

    monkeypatch.setattr(
        sam_server_process,
        "build_visible_terminal_command",
        direct_runner,
    )
    handle = launch_visible_terminal_server(
        (sys.executable, "-c", "import time; time.sleep(60)"),
        python_executable=sys.executable,
    )

    try:
        deadline = time.monotonic() + 5.0
        while handle.status().state is not LocalSamProcessState.RUNNING:
            assert time.monotonic() < deadline
            time.sleep(0.02)

        result = handle.stop()

        assert result.outcome is LocalSamStopOutcome.GRACEFUL
        assert handle._terminal_process.wait(timeout=2.0) == 0
    finally:
        if handle._terminal_process.poll() is None:
            handle._terminal_process.kill()
            handle._terminal_process.wait(timeout=2.0)


def _write_status(
    path: Path,
    state: str,
    *,
    pid: int | None = None,
    stop_outcome: str | None = None,
    detail: str = "",
) -> None:
    path.write_text(
        json.dumps(
            {
                "state": state,
                "exit_code": None,
                "detail": detail,
                "pid": pid,
                "stop_outcome": stop_outcome,
            }
        )
    )


class FakePopen:
    pid = 321

    def __init__(self, *, exit_code=None) -> None:
        self.exit_code = exit_code

    def poll(self):
        return self.exit_code
