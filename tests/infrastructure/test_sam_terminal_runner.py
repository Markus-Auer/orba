from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

from orba.infrastructure.sam_terminal_runner import (
    run_server_in_terminal,
)


def test_runner_publishes_running_then_normal_exit(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    calls = []
    observed_states = []
    process = FakeChild(
        exit_code=0,
        on_poll=lambda: observed_states.append(
            json.loads(status_file.read_text())["state"]
        ),
    )

    result = run_server_in_terminal(
        ("fake executable", "--path", "/a b"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *args, **kwargs: calls.append((args, kwargs)) or process,
        wait_for_input=lambda _prompt: (_ for _ in ()).throw(
            AssertionError("normal shutdown must not wait")
        ),
        output=io.StringIO(),
    )

    assert result == 0
    assert calls[0][0] == (("fake executable", "--path", "/a b"),)
    assert calls[0][1] == {"cwd": str(tmp_path.resolve()), "shell": False}
    assert "env" not in calls[0][1]
    assert observed_states == ["server_running"]
    assert json.loads(status_file.read_text())["state"] == "server_exited"


def test_runner_reports_executable_not_found_and_holds_terminal(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    waits = []
    output = io.StringIO()

    result = run_server_in_terminal(
        ("missing-python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            FileNotFoundError("missing-python")
        ),
        wait_for_input=lambda prompt: waits.append(prompt),
        output=output,
    )

    status = json.loads(status_file.read_text())
    assert result == 127
    assert status["state"] == "launch_failed"
    assert "FileNotFoundError" in status["detail"]
    assert waits == ["Press Enter to close this terminal…"]
    assert "could not start" in output.getvalue()


def test_runner_reports_nonzero_exit_and_holds_terminal(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    waits = []
    output = io.StringIO()

    result = run_server_in_terminal(
        ("python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: FakeChild(exit_code=2),
        wait_for_input=lambda prompt: waits.append(prompt),
        output=output,
    )

    status = json.loads(status_file.read_text())
    assert result == 2
    assert status["state"] == "server_exited"
    assert status["exit_code"] == 2
    assert waits == ["Press Enter to close this terminal…"]
    assert "exited with code 2" in output.getvalue()


def test_runner_gracefully_stops_only_its_live_child(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    process = FakeChild(running=True)

    result = run_server_in_terminal(
        ("python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: process,
        sleep=lambda _seconds: shutdown_file.touch(),
        output=io.StringIO(),
    )

    status = json.loads(status_file.read_text())
    assert result == 0
    assert process.terminate_calls == 1
    assert process.kill_calls == 0
    assert process.wait_timeouts == [5.0]
    assert status["state"] == "stopped"
    assert status["stop_outcome"] == "graceful"


def test_runner_force_kills_child_after_graceful_timeout(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    process = FakeChild(running=True, ignore_terminate=True)

    result = run_server_in_terminal(
        ("python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: process,
        sleep=lambda _seconds: shutdown_file.touch(),
        output=io.StringIO(),
    )

    status = json.loads(status_file.read_text())
    assert result == 0
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_timeouts == [5.0, 1.0]
    assert status["stop_outcome"] == "forced"


def test_runner_force_kills_when_graceful_signal_fails(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    process = FakeChild(running=True, terminate_error=OSError("denied"))

    result = run_server_in_terminal(
        ("python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: process,
        sleep=lambda _seconds: shutdown_file.touch(),
        output=io.StringIO(),
    )

    assert result == 0
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert json.loads(status_file.read_text())["stop_outcome"] == "forced"


def test_runner_shutdown_before_spawn_creates_no_child(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    shutdown_file.touch()
    launches = []

    result = run_server_in_terminal(
        ("python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: launches.append(True),
        output=io.StringIO(),
    )

    assert result == 0
    assert launches == []
    assert json.loads(status_file.read_text())["stop_outcome"] == "no_server"


def test_runner_releases_failed_terminal_when_shutdown_is_requested(
    tmp_path: Path,
) -> None:
    status_file = tmp_path / "status.json"
    shutdown_file = tmp_path / "shutdown.request"
    process = FakeChild(exit_code=2)

    result = run_server_in_terminal(
        ("python", "-m", "server"),
        status_file=status_file,
        shutdown_file=shutdown_file,
        working_directory=tmp_path,
        popen=lambda *_args, **_kwargs: process,
        wait_for_input=lambda _prompt: shutdown_file.touch(),
        output=io.StringIO(),
    )

    status = json.loads(status_file.read_text())
    assert result == 0
    assert process.terminate_calls == 0
    assert process.kill_calls == 0
    assert status["stop_outcome"] == "already_exited"


class FakeChild:
    pid = 456

    def __init__(
        self,
        *,
        exit_code: int | None = None,
        running: bool = False,
        ignore_terminate: bool = False,
        terminate_error: OSError | None = None,
        on_poll=lambda: None,
    ) -> None:
        self.exit_code = exit_code
        self.running = running
        self.ignore_terminate = ignore_terminate
        self.terminate_error = terminate_error
        self.on_poll = on_poll
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_timeouts = []

    def poll(self):
        self.on_poll()
        return None if self.running else self.exit_code

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self.terminate_error is not None:
            raise self.terminate_error
        if not self.ignore_terminate:
            self.running = False
            self.exit_code = -15

    def kill(self) -> None:
        self.kill_calls += 1
        self.running = False
        self.exit_code = -9

    def wait(self, timeout=None) -> int:
        self.wait_timeouts.append(timeout)
        if self.running:
            raise subprocess.TimeoutExpired("fake", timeout)
        assert self.exit_code is not None
        return self.exit_code
