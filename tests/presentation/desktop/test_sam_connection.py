from __future__ import annotations

import errno
import socket
from collections import deque
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from orba.application.sam_ports import SamServerHealth
from orba.application.sam_startup import (
    LocalSamProcessState,
    LocalSamProcessStatus,
    LocalSamStopOutcome,
    LocalSamStopResult,
)
from orba.infrastructure.sam_server_process import is_tcp_port_occupied
from orba.presentation.desktop.sam_connection import (
    SamConnectionController,
)
from orba.presentation.desktop.sam_setup_dialog import (
    SamSetupDialog,
)
from orba.presentation.desktop.view_models import (
    SamConnectionSource,
    SamConnectionState,
    SamLaunchMode,
    SamSetupMode,
    SamSetupValues,
)


def test_connect_existing_accepts_only_usable_health(qapp, qtbot) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_health(usable=True)],
    )

    controller.open_dialog()
    dialog.continue_requested.emit(
        SamSetupValues(
            mode=SamSetupMode.EXISTING,
            remote_url="http://sam.test/",
        )
    )

    assert controller.connected_url == "http://sam.test"
    assert controller.connection.state is SamConnectionState.CONNECTED
    assert controller.connection.source is SamConnectionSource.EXISTING
    assert host.selected_strategy == "sam"
    assert not dialog.isVisible()


def test_reachable_server_without_loaded_model_remains_retryable(qapp, qtbot) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[
            _health(
                usable=False,
                model_loaded=False,
                detail="SAM model is not loaded",
            )
        ],
    )

    controller.open_dialog()
    dialog.continue_requested.emit(
        SamSetupValues(
            mode=SamSetupMode.EXISTING,
            remote_url="http://sam.test",
        )
    )

    assert controller.connected_url is None
    assert controller.connection.state is SamConnectionState.FAILED
    assert dialog.isVisible()
    assert "not loaded" in dialog.status_label.text()


def test_continue_without_sam_launches_nothing(qapp, qtbot) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    launches = []
    controller = _controller(qapp, host, dialog, launches=launches)

    controller.open_dialog()
    dialog.continue_requested.emit(SamSetupValues(mode=SamSetupMode.NONE))

    assert controller.connection.state is SamConnectionState.DISCONNECTED
    assert launches == []
    assert host.selected_strategy == "mock"


def test_local_start_reuses_healthy_server_without_launch(qapp, qtbot, tmp_path) -> None:
    values = _local_values(tmp_path)
    launches = []
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_health(usable=True)],
        launches=launches,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(values)

    assert controller.connected_url == "http://127.0.0.1:8008"
    assert controller.connection.source is SamConnectionSource.EXISTING
    assert launches == []


def test_local_sam3_selection_does_not_reuse_sam2_on_the_same_port(qapp, qtbot, tmp_path):
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    launches = []
    controller = _controller(
        qapp, FakeHost(), dialog, launches=launches,
        health_results=[replace(_health(usable=True), backend="sam2")],
    )
    controller.open_dialog()
    dialog.continue_requested.emit(SamSetupValues(
        mode=SamSetupMode.LOCAL, backend="sam3", sam3_checkpoint=str(tmp_path / "model.pt"),
    ))
    assert controller.connected_url is None
    assert "different SAM backend" in dialog.status_label.text()
    assert launches == []


def test_local_start_launches_and_waits_until_usable(qapp, qtbot, tmp_path) -> None:
    values = _local_values(tmp_path)
    launches = []
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable(), _health(usable=True)],
        launches=launches,
        port_occupied=False,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(values)

    assert len(launches) == 1
    assert controller.connection.state is SamConnectionState.CONNECTED
    assert controller.connection.source is SamConnectionSource.LAUNCHED_LOCAL
    assert controller.connected_url == "http://127.0.0.1:8008"


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_desktop_owned_local_server_is_stopped_once_on_shutdown(
    qapp, qtbot, tmp_path, launch_mode
) -> None:
    process = FakeProcess()
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable(), _health(usable=True)],
        process=process,
        port_occupied=False,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))
    controller.shutdown()
    controller.shutdown()

    assert process.stop_calls == 1


def test_external_localhost_server_is_not_stopped_on_shutdown(qapp, qtbot) -> None:
    process = FakeProcess()
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_health(usable=True)],
        process=process,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(
        SamSetupValues(
            mode=SamSetupMode.EXISTING,
            remote_url="http://127.0.0.1:8008",
        )
    )
    controller.shutdown()

    assert process.stop_calls == 0


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_preflight_reused_server_is_not_stopped_on_shutdown(
    qapp, qtbot, tmp_path, launch_mode
) -> None:
    process = FakeProcess()
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_health(usable=True)],
        process=process,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))
    controller.shutdown()

    assert process.stop_calls == 0


def test_continue_without_sam_has_no_shutdown_target(qapp, qtbot) -> None:
    process = FakeProcess()
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(qapp, host, dialog, process=process)

    controller.open_dialog()
    dialog.continue_requested.emit(SamSetupValues(mode=SamSetupMode.NONE))
    controller.shutdown()

    assert process.stop_calls == 0


def test_local_port_conflict_does_not_launch(qapp, qtbot, tmp_path) -> None:
    launches = []
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable()],
        launches=launches,
        port_occupied=True,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path))

    assert controller.connection.state is SamConnectionState.FAILED
    assert "occupied" in controller.connection.detail
    assert launches == []


def test_local_process_exit_before_ready_is_reported(qapp, qtbot, tmp_path) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable()],
        process=FakeProcess(
            LocalSamProcessStatus(LocalSamProcessState.EXITED, exit_code=2)
        ),
        port_occupied=False,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path))

    assert controller.connection.state is SamConnectionState.FAILED
    assert "exited with code 2" in controller.connection.detail


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_failed_local_start_is_cleaned_and_not_retried_at_shutdown(
    qapp, qtbot, tmp_path, launch_mode
) -> None:
    process = FakeProcess(
        LocalSamProcessStatus(LocalSamProcessState.EXITED, exit_code=2)
    )
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable()],
        process=process,
        port_occupied=False,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))
    controller.shutdown()

    assert process.stop_calls == 1
    assert process.stop_outcomes == [LocalSamStopOutcome.ALREADY_EXITED]


def test_local_child_launch_failure_is_reported_concisely(
    qapp, qtbot, tmp_path
) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable()],
        process=FakeProcess(
            LocalSamProcessStatus(
                LocalSamProcessState.LAUNCH_FAILED,
                detail="FileNotFoundError: private diagnostic",
            )
        ),
        port_occupied=False,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path))

    assert controller.connection.state is SamConnectionState.FAILED
    assert controller.connection.detail == (
        "The local SAM executable could not start the server."
    )
    assert "private diagnostic" not in dialog.status_label.text()


def test_missing_runner_status_reaches_dispatch_timeout(qapp, qtbot, tmp_path) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    now = [0.0]
    results = deque([_unreachable(), _unreachable()])
    controller = SamConnectionController(
        host=host,
        dialog=dialog,
        preferences=FakePreferences(),
        task_executor=ImmediateExecutor(),
        health_checker_factory=lambda _url, _timeout: FakeHealthChecker(results),
        port_checker=lambda _host, _port: False,
        process_launcher=lambda _configuration, _mode: FakeProcess(
            LocalSamProcessStatus(LocalSamProcessState.DISPATCH_PENDING)
        ),
        local_launch_capability=lambda _mode: (True, ""),
        quit_application=qapp.quit,
        clock=lambda: now[0],
        parent=qapp,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path))
    now[0] = 10.0
    controller._poll_local_health()

    assert controller.connection.state is SamConnectionState.FAILED
    assert controller.connection.detail == (
        "The local SAM command did not start."
    )


def test_local_startup_timeout_is_retryable(qapp, qtbot, tmp_path) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    now = [0.0]
    results = deque([_unreachable(), _unreachable()])
    controller = SamConnectionController(
        host=host,
        dialog=dialog,
        preferences=FakePreferences(),
        task_executor=ImmediateExecutor(),
        health_checker_factory=lambda _url, _timeout: FakeHealthChecker(results),
        port_checker=lambda _host, _port: False,
        process_launcher=lambda _argv, _mode: FakeProcess(),
        local_launch_capability=lambda _mode: (True, ""),
        quit_application=qapp.quit,
        clock=lambda: now[0],
        parent=qapp,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path))
    now[0] = 301.0
    controller._poll_local_health()

    assert controller.connection.state is SamConnectionState.FAILED
    assert "300 seconds" in controller.connection.detail
    assert dialog.continue_button.isEnabled()


def test_slow_local_start_can_become_ready_before_300_seconds(
    qapp, qtbot, tmp_path
) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    now = [0.0]
    results = deque([_unreachable(), _unreachable(), _health(usable=True)])
    controller = SamConnectionController(
        host=host,
        dialog=dialog,
        preferences=FakePreferences(),
        task_executor=ImmediateExecutor(),
        health_checker_factory=lambda _url, _timeout: FakeHealthChecker(results),
        port_checker=lambda _host, _port: False,
        process_launcher=lambda _configuration, _mode: FakeProcess(),
        local_launch_capability=lambda _mode: (True, ""),
        quit_application=qapp.quit,
        clock=lambda: now[0],
        parent=qapp,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path))
    assert controller.connection.state is SamConnectionState.STARTING_LOCAL

    now[0] = 299.0
    controller._poll_local_health()

    assert controller.connection.state is SamConnectionState.CONNECTED


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_two_desktops_only_owner_stops_shared_server(qapp, qtbot, tmp_path, launch_mode) -> None:
    owned_process = FakeProcess()
    owner_dialog = SamSetupDialog()
    connecting_dialog = SamSetupDialog()
    qtbot.addWidget(owner_dialog)
    qtbot.addWidget(connecting_dialog)
    owner = _controller(
        qapp,
        FakeHost(),
        owner_dialog,
        health_results=[_unreachable(), _health(usable=True)],
        process=owned_process,
        port_occupied=False,
    )
    connector = _controller(
        qapp,
        FakeHost(),
        connecting_dialog,
        health_results=[_health(usable=True)],
    )

    values = _local_values(tmp_path, launch_mode)
    owner.open_dialog()
    owner_dialog.continue_requested.emit(values)
    connector.open_dialog()
    connecting_dialog.continue_requested.emit(values)

    connector.shutdown()
    assert owned_process.stop_calls == 0
    owner.shutdown()
    assert owned_process.stop_calls == 1


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_reconnecting_to_external_server_retains_owned_local_for_shutdown(
    qapp, qtbot, tmp_path, launch_mode
) -> None:
    process = FakeProcess()
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp,
        host,
        dialog,
        health_results=[_unreachable(), _health(usable=True)],
        process=process,
        port_occupied=False,
    )
    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))

    controller._attempt_url = "http://sam.external:8008"
    controller._connect(_health(usable=True), SamConnectionSource.EXISTING)
    controller.shutdown()

    assert controller.connection.server_url == "http://sam.external:8008"
    assert process.stop_calls == 1


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_multiple_owned_local_servers_are_all_stopped(qapp, qtbot, tmp_path, launch_mode) -> None:
    processes = deque([FakeProcess(), FakeProcess()])
    health_results = deque(
        [
            _unreachable(),
            _health(usable=True),
            _unreachable(),
            _health(usable=True),
        ]
    )
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    launched = []

    def launch(configuration, mode):
        launched.append(configuration)
        return processes.popleft()

    controller = SamConnectionController(
        host=host,
        dialog=dialog,
        preferences=FakePreferences(),
        task_executor=ImmediateExecutor(),
        health_checker_factory=lambda _url, _timeout: FakeHealthChecker(
            health_results
        ),
        port_checker=lambda _host, _port: False,
        process_launcher=launch,
        local_launch_capability=lambda _mode: (True, ""),
        quit_application=qapp.quit,
        parent=qapp,
    )
    first = _local_values(tmp_path, launch_mode)
    controller.open_dialog()
    dialog.continue_requested.emit(first)
    first_process = controller._owned_local_servers[0]
    controller.open_dialog()
    dialog.continue_requested.emit(replace(first, port=8009))
    second_process = controller._owned_local_servers[1]

    controller.shutdown()

    assert len(launched) == 2
    assert first_process.stop_calls == 1
    assert second_process.stop_calls == 1


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_failed_cleanup_is_retained_for_shutdown_retry(qapp, qtbot, tmp_path, launch_mode) -> None:
    process = FakeProcess(
        stop_results=[
            LocalSamStopResult(LocalSamStopOutcome.FAILED, "still running"),
            LocalSamStopResult(LocalSamStopOutcome.GRACEFUL),
        ]
    )
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    now = [0.0]
    results = deque([_unreachable(), _unreachable()])
    controller = SamConnectionController(
        host=host,
        dialog=dialog,
        preferences=FakePreferences(),
        task_executor=ImmediateExecutor(),
        health_checker_factory=lambda _url, _timeout: FakeHealthChecker(results),
        port_checker=lambda _host, _port: False,
        process_launcher=lambda _configuration, _mode: process,
        local_launch_capability=lambda _mode: (True, ""),
        quit_application=qapp.quit,
        clock=lambda: now[0],
        parent=qapp,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))
    now[0] = 301.0
    controller._poll_local_health()
    controller.shutdown()

    assert process.stop_calls == 2


def test_shutdown_continues_after_one_owned_launch_raises(qapp, qtbot) -> None:
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(qapp, host, dialog)
    failing = RaisingStopProcess()
    succeeding = FakeProcess()
    controller._local_launches.extend((failing, succeeding))
    controller._owned_local_servers.extend((failing, succeeding))

    controller.shutdown()

    assert failing.stop_calls == 1
    assert succeeding.stop_calls == 1


@pytest.fixture
def tcp_probe(monkeypatch):
    probe = MagicMock()
    probe.__enter__.return_value = probe
    monkeypatch.setattr(socket, "socket", Mock(return_value=probe))
    return probe


@pytest.mark.parametrize("port", [8008, 8010])
def test_windows_refusal_launches_direct_cuda_with_model_bearing_defaults(
    qapp, qtbot, tcp_probe, port
):
    tcp_probe.connect_ex.return_value = 10061
    process = FakeProcess()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp, FakeHost(), dialog,
        health_results=[_unreachable(), _health(usable=True)],
        process=process,
        port_checker=is_tcp_port_occupied,
    )
    launcher = Mock(wraps=controller._process_launcher)
    controller._process_launcher = launcher
    health_factory = Mock(wraps=controller._health_checker_factory)
    controller._health_checker_factory = health_factory
    values = SamSetupValues(
        mode=SamSetupMode.LOCAL,
        launch_mode=SamLaunchMode.DIRECT,
        device="cuda",
        port=port,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(values)

    assert controller.connection.source is SamConnectionSource.LAUNCHED_LOCAL
    assert controller.connected_url == f"http://127.0.0.1:{port}"
    launcher.assert_called_once()
    configuration, mode = launcher.call_args.args
    assert mode == "direct"
    assert configuration.host == "127.0.0.1"
    assert configuration.device.value == "cuda"
    assert configuration.sam_repo_path is None
    assert configuration.model_checkpoint is None
    assert configuration.model_config is None
    tcp_probe.settimeout.assert_called_once_with(3.0)
    tcp_probe.connect_ex.assert_called_once_with((configuration.host, port))
    assert [call.args[0] for call in health_factory.call_args_list] == [
        configuration.server_url,
        configuration.server_url,
    ]
    assert controller._owned_local_servers == [process]
    controller.shutdown()
    assert process.stop_calls == 1


@pytest.mark.parametrize("result", [10035, 10060, errno.EHOSTUNREACH, errno.EACCES])
def test_local_probe_failure_reports_uncertainty_without_launch(
    qapp, qtbot, tcp_probe, result
):
    tcp_probe.connect_ex.return_value = result
    launches = []
    process = FakeProcess()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp, FakeHost(), dialog,
        health_results=[_unreachable()],
        launches=launches,
        process=process,
        port_checker=is_tcp_port_occupied,
    )

    controller.open_dialog()
    dialog.continue_requested.emit(
        SamSetupValues(mode=SamSetupMode.LOCAL, port=8010)
    )

    assert controller.connection.state is SamConnectionState.FAILED
    assert "could not be determined" in controller.connection.detail
    assert "127.0.0.1:8010" in controller.connection.detail
    assert str(result) in controller.connection.detail
    assert "already occupied" not in controller.connection.detail
    assert dialog.status_label.text() == controller.connection.detail
    assert dialog.continue_button.isEnabled()
    assert launches == []
    controller.shutdown()
    assert process.stop_calls == 0


def test_non_http_listener_blocks_local_launch_and_survives_shutdown(qapp, qtbot):
    launches = []
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp, FakeHost(), dialog,
        health_results=[_unreachable()],
        launches=launches,
        port_checker=is_tcp_port_occupied,
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(2)
        port = listener.getsockname()[1]

        controller.open_dialog()
        dialog.continue_requested.emit(
            SamSetupValues(mode=SamSetupMode.LOCAL, port=port)
        )

        assert controller.connection.state is SamConnectionState.FAILED
        assert "already occupied" in controller.connection.detail
        assert launches == []
        controller.shutdown()
        assert is_tcp_port_occupied("127.0.0.1", port) is True


@pytest.mark.parametrize("scenario", ["local-reuse", "incompatible-http", "remote"])
def test_health_outcomes_skip_occupancy_probe_and_local_launch(qapp, qtbot, scenario):
    health = _health(usable=True)
    if scenario == "incompatible-http":
        health = replace(
            health,
            compatible=False,
            model_loaded=False,
            usable=False,
            detail="The service returned an invalid SAM health response.",
        )
    port_checker = Mock(side_effect=AssertionError("Unexpected TCP probe"))
    launches = []
    process = FakeProcess()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp, FakeHost(), dialog,
        health_results=[health],
        launches=launches,
        process=process,
        port_checker=port_checker,
    )
    mode = SamSetupMode.EXISTING if scenario == "remote" else SamSetupMode.LOCAL

    controller.open_dialog()
    dialog.continue_requested.emit(SamSetupValues(mode=mode))

    if scenario == "incompatible-http":
        assert controller.connection.state is SamConnectionState.FAILED
        assert controller.connection.detail == health.detail
    else:
        assert controller.connection.source is SamConnectionSource.EXISTING
        assert controller.connected_url == "http://127.0.0.1:8008"
    port_checker.assert_not_called()
    assert launches == []
    controller.shutdown()
    assert process.stop_calls == 0


@pytest.mark.parametrize("new_attempt", [False, True])
@pytest.mark.parametrize("outcome", [False, True, OSError(10035, "timed out")])
def test_stale_port_check_callbacks_cannot_launch_or_change_connection(
    qapp, qtbot, new_attempt, outcome
):
    class DeferredPortCheckExecutor(ImmediateExecutor):
        submissions = 0

        def submit(self, **task):
            self.submissions += 1
            if self.submissions == 2:
                self.pending_task = task
                return True
            return super().submit(**task)

    executor = DeferredPortCheckExecutor()
    launches = []
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(
        qapp, FakeHost(), dialog,
        health_results=[_unreachable(), _health(usable=True)],
        launches=launches,
        task_executor=executor,
    )
    controller.open_dialog()
    dialog.continue_requested.emit(SamSetupValues(mode=SamSetupMode.LOCAL))
    pending = executor.pending_task
    dialog.reject()
    if new_attempt:
        controller.open_dialog()
        dialog.continue_requested.emit(SamSetupValues(mode=SamSetupMode.EXISTING))
    previous_connection = controller.connection

    callback = (
        pending["on_failure"] if isinstance(outcome, Exception)
        else pending["on_success"]
    )
    callback(pending["token"], outcome)

    assert controller.connection == previous_connection
    assert launches == []
    controller.shutdown()


def _controller(
    qapp,
    host,
    dialog,
    *,
    health_results=(),
    launches=None,
    process=None,
    port_occupied=False,
    port_checker=None,
    task_executor=None,
):
    results = deque(health_results)
    launches = launches if launches is not None else []
    process = process or FakeProcess()

    def launch(argv, mode):
        launches.append(argv)
        return process

    return SamConnectionController(
        host=host,
        dialog=dialog,
        preferences=FakePreferences(),
        task_executor=task_executor or ImmediateExecutor(),
        health_checker_factory=lambda _url, _timeout: FakeHealthChecker(results),
        port_checker=port_checker or (lambda _host, _port: port_occupied),
        process_launcher=launch,
        local_launch_capability=lambda _mode: (True, ""),
        quit_application=qapp.quit,
        parent=qapp,
    )


def _local_values(tmp_path: Path, launch_mode=SamLaunchMode.DIRECT) -> SamSetupValues:
    repo = tmp_path / "sam repo"
    config = repo / "sam2" / "configs" / "model.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model: test")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    return SamSetupValues(
        mode=SamSetupMode.LOCAL,
        launch_mode=launch_mode,
        sam_repo_path=str(repo),
        model_checkpoint=str(checkpoint),
        model_config="configs/model.yaml",
        device="cpu",
        port=8008,
    )


def _health(
    *,
    usable: bool,
    model_loaded: bool | None = None,
    detail: str = "ok",
) -> SamServerHealth:
    loaded = usable if model_loaded is None else model_loaded
    return SamServerHealth(
        reachable=True,
        compatible=True,
        model_loaded=loaded,
        usable=usable,
        model_name="test-sam" if loaded else "unavailable",
        detail=detail,
    )


def _unreachable() -> SamServerHealth:
    return SamServerHealth(
        reachable=False,
        compatible=False,
        model_loaded=False,
        usable=False,
        model_name=None,
        detail="unreachable",
    )


class FakeHost:
    def __init__(self) -> None:
        self.connections = []
        self.selected_strategy = None
        self.messages = []

    def set_sam_connection(self, connection) -> None:
        self.connections.append(connection)

    def select_sam_strategy(self) -> None:
        self.selected_strategy = "sam"

    def select_mock_strategy(self) -> None:
        self.selected_strategy = "mock"

    def show_status_message(self, message) -> None:
        self.messages.append(message)


class FakePreferences:
    def __init__(self) -> None:
        self.values = SamSetupValues()

    def load(self):
        return self.values

    def save(self, values) -> None:
        self.values = values


class ImmediateExecutor:
    is_active = False

    def submit(self, *, token, operation, on_success, on_failure):
        try:
            result = operation()
        except Exception as error:
            on_failure(token, error)
        else:
            on_success(token, result)
        return True

    def shutdown(self) -> None:
        pass


class FakeHealthChecker:
    def __init__(self, results) -> None:
        self._results = results

    def health(self):
        return self._results.popleft()


class FakeProcess:
    def __init__(self, status=None, *, stop_results=()) -> None:
        self.current_status = status or LocalSamProcessStatus(
            LocalSamProcessState.RUNNING
        )
        self._stop_results = deque(stop_results)
        self.stop_calls = 0
        self.stop_outcomes = []

    def status(self) -> LocalSamProcessStatus:
        return self.current_status

    def stop(self) -> LocalSamStopResult:
        self.stop_calls += 1
        if self._stop_results:
            result = self._stop_results.popleft()
        elif self.current_status.state is LocalSamProcessState.EXITED:
            result = LocalSamStopResult(LocalSamStopOutcome.ALREADY_EXITED)
        elif self.current_status.state in {
            LocalSamProcessState.DISPATCH_PENDING,
            LocalSamProcessState.RUNNER_STARTED,
            LocalSamProcessState.LAUNCH_FAILED,
        }:
            result = LocalSamStopResult(LocalSamStopOutcome.NO_SERVER)
        else:
            result = LocalSamStopResult(LocalSamStopOutcome.GRACEFUL)
        self.stop_outcomes.append(result.outcome)
        if result.outcome is not LocalSamStopOutcome.FAILED:
            self.current_status = LocalSamProcessStatus(
                LocalSamProcessState.STOPPED,
                stop_outcome=result.outcome,
            )
        return result


class RaisingStopProcess(FakeProcess):
    def stop(self) -> LocalSamStopResult:
        self.stop_calls += 1
        raise RuntimeError("cleanup failed")


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_cancelling_local_startup_stops_only_its_launch(qapp, qtbot, tmp_path, launch_mode):
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    process = FakeProcess()
    controller = _controller(qapp, host, dialog, health_results=[_unreachable(), _unreachable()], process=process)
    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))
    assert controller.connection.state is SamConnectionState.STARTING_LOCAL
    dialog.reject()
    controller.shutdown()
    assert process.stop_calls == 1
    assert host.selected_strategy is None


@pytest.mark.parametrize("launch_mode", list(SamLaunchMode))
def test_controller_passes_selected_launch_mode_to_launcher(qapp, qtbot, tmp_path, launch_mode):
    host = FakeHost()
    dialog = SamSetupDialog()
    qtbot.addWidget(dialog)
    controller = _controller(qapp, host, dialog, health_results=[_unreachable(), _health(usable=True)])
    calls = []
    process = FakeProcess()
    controller._process_launcher = lambda configuration, mode: calls.append(mode) or process
    controller.open_dialog()
    dialog.continue_requested.emit(_local_values(tmp_path, launch_mode))
    assert calls == [launch_mode.value]
    controller.shutdown()
