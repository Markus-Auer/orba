from __future__ import annotations

import gc
import threading
import weakref
from types import SimpleNamespace

from PySide6.QtCore import QTimer

from orba.application.run_segmentation import SegmentationFailureReason
from orba.application.segmentation_ports import SamRoiMode, SegmentationRunConfiguration
from orba.domain.segmentation import SegmentationJobStatus
from orba.presentation.desktop.presenter import (
    RegisteredImageNotFound,
    SegmentationExecutionFailureReason,
    SegmentationRunRequest,
)
from orba.presentation.desktop.qt_segmentation_executor import (
    QtSegmentationExecutor,
)


class BlockingRunner:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread_id: int | None = None

    def run_segmentation(self, image_id: str, configuration):
        self.thread_id = threading.get_ident()
        self.started.set()
        assert self.release.wait(timeout=5)
        return _result(image_id=image_id)


class FailingRunner:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.thread_id: int | None = None

    def run_segmentation(self, _image_id: str, configuration):
        self.thread_id = threading.get_ident()
        raise self.error


class ImmediateRunner:
    def run_segmentation(self, image_id: str, configuration):
        return _result(image_id=image_id)


def test_submit_is_non_blocking_and_dispatches_success_on_gui_thread(
    qapp, qtbot
) -> None:
    main_thread_id = threading.get_ident()
    runner = BlockingRunner()
    executor = QtSegmentationExecutor()
    successes = []
    failures = []
    callback_thread_ids = []
    request = SegmentationRunRequest(request_token=1, image_id="image-1")

    accepted = executor.submit(
        runner=runner,
        request=request,
        on_success=lambda result: (
            successes.append(result),
            callback_thread_ids.append(threading.get_ident()),
        ),
        on_failure=failures.append,
    )

    assert accepted
    qtbot.waitUntil(runner.started.is_set)
    assert executor.is_active
    assert runner.thread_id != main_thread_id
    assert successes == []

    event_loop_responsive = []
    QTimer.singleShot(0, lambda: event_loop_responsive.append(True))
    qtbot.waitUntil(lambda: event_loop_responsive == [True])

    runner.release.set()
    qtbot.waitUntil(lambda: len(successes) == 1)

    assert failures == []
    assert callback_thread_ids == [main_thread_id]
    assert successes[0].job_id == "job-1"
    assert successes[0].image_id == "image-1"
    assert not executor.is_active
    executor.shutdown()


def test_second_submission_is_rejected_and_worker_references_are_cleaned(
    qtbot,
) -> None:
    runner = BlockingRunner()
    executor = QtSegmentationExecutor()
    successes = []
    request = SegmentationRunRequest(request_token=1, image_id="image-1")

    assert executor.submit(
        runner=runner,
        request=request,
        on_success=successes.append,
        on_failure=lambda _failure: None,
    )
    qtbot.waitUntil(runner.started.is_set)
    active_work = executor._active_work
    assert active_work is not None
    runnable_reference = weakref.ref(active_work.runnable)
    signals_reference = weakref.ref(active_work.signals)

    assert not executor.submit(
        runner=ImmediateRunner(),
        request=SegmentationRunRequest(
            request_token=2,
            image_id="image-2",
        ),
        on_success=lambda _completion: None,
        on_failure=lambda _failure: None,
    )

    del active_work
    runner.release.set()
    qtbot.waitUntil(lambda: len(successes) == 1)
    gc.collect()

    assert not executor.is_active
    assert runnable_reference() is None
    assert signals_reference() is None
    executor.shutdown()


def test_exception_emits_one_safe_failure_on_gui_thread(qtbot) -> None:
    main_thread_id = threading.get_ident()
    runner = FailingRunner(RuntimeError("technical secret"))
    executor = QtSegmentationExecutor()
    successes = []
    failures = []
    callback_thread_ids = []

    assert executor.submit(
        runner=runner,
        request=SegmentationRunRequest(
            request_token=7,
            image_id="image-7",
        ),
        on_success=successes.append,
        on_failure=lambda failure: (
            failures.append(failure),
            callback_thread_ids.append(threading.get_ident()),
        ),
    )
    qtbot.waitUntil(lambda: len(failures) == 1)

    assert successes == []
    assert runner.thread_id != main_thread_id
    assert callback_thread_ids == [main_thread_id]
    assert failures[0].request_token == 7
    assert failures[0].image_id == "image-7"
    assert (
        failures[0].reason
        is SegmentationExecutionFailureReason.EXECUTION_FAILED
    )
    assert not executor.is_active
    executor.shutdown()


def test_missing_registered_image_has_specific_safe_failure(qtbot) -> None:
    executor = QtSegmentationExecutor()
    failures = []

    assert executor.submit(
        runner=FailingRunner(RegisteredImageNotFound("image-1")),
        request=SegmentationRunRequest(
            request_token=1,
            image_id="image-1",
        ),
        on_success=lambda _completion: None,
        on_failure=failures.append,
    )
    qtbot.waitUntil(lambda: len(failures) == 1)

    assert (
        failures[0].reason
        is SegmentationExecutionFailureReason.REGISTERED_IMAGE_NOT_FOUND
    )
    executor.shutdown()


def test_immediate_completion_cannot_beat_signal_setup(qtbot) -> None:
    executor = QtSegmentationExecutor()
    successes = []

    assert executor.submit(
        runner=ImmediateRunner(),
        request=SegmentationRunRequest(
            request_token=1,
            image_id="image-1",
        ),
        on_success=successes.append,
        on_failure=lambda _failure: None,
    )
    qtbot.waitUntil(lambda: len(successes) == 1)

    assert successes[0].job_id == "job-1"
    assert not executor.is_active
    executor.shutdown()


def test_shutdown_waits_for_worker_and_suppresses_queued_callback(
    qapp,
) -> None:
    runner = BlockingRunner()
    executor = QtSegmentationExecutor()
    successes = []

    assert executor.submit(
        runner=runner,
        request=SegmentationRunRequest(
            request_token=1,
            image_id="image-1",
        ),
        on_success=successes.append,
        on_failure=lambda _failure: None,
    )
    assert runner.started.wait(timeout=5)

    release_shutdown = threading.Event()

    def release_worker() -> None:
        assert release_shutdown.wait(timeout=5)
        runner.release.set()

    releaser = threading.Thread(target=release_worker)
    releaser.start()
    release_shutdown.set()
    executor.shutdown()
    releaser.join(timeout=5)
    qapp.processEvents()

    assert not releaser.is_alive()
    assert successes == []
    assert not executor.is_active
    assert not executor.submit(
        runner=ImmediateRunner(),
        request=SegmentationRunRequest(
            request_token=2,
            image_id="image-2",
        ),
        on_success=lambda _completion: None,
        on_failure=lambda _failure: None,
    )


def test_worker_forwards_roi_configuration_and_typed_roi_failure(qapp, qtbot) -> None:
    configurations = []

    class RoiFailureRunner:
        def run_segmentation(self, image_id, configuration):
            configurations.append(configuration)
            result = _result(image_id=image_id)
            result.status = SegmentationJobStatus.FAILED
            result.failure_reason = SegmentationFailureReason.ROI_DETECTION_FAILED
            return result

    executor = QtSegmentationExecutor()
    successes = []
    failures = []
    configuration = SegmentationRunConfiguration(sam_roi_mode=SamRoiMode.FULL_IMAGE)
    try:
        assert executor.submit(
            runner=RoiFailureRunner(),
            request=SegmentationRunRequest(request_token=1, image_id="image-1", configuration=configuration),
            on_success=successes.append,
            on_failure=failures.append,
        )
        qtbot.waitUntil(lambda: len(successes) == 1)
        assert configurations == [configuration]
        assert successes[0].failure_reason is SegmentationFailureReason.ROI_DETECTION_FAILED
        assert failures == []
    finally:
        executor.shutdown()


def _result(*, image_id: str):
    return SimpleNamespace(
        job_id="job-1",
        image_id=image_id,
        status=SegmentationJobStatus.COMPLETED,
        failure_reason=None,
    )
