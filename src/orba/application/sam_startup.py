from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class InvalidLocalSamConfigurationError(ValueError):
    """A local SAM server configuration cannot produce a usable server."""


class SamDevice(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"


class LocalSamProcessState(str, Enum):
    DISPATCH_PENDING = "dispatch_pending"
    RUNNER_STARTED = "runner_started"
    RUNNING = "server_running"
    LAUNCH_FAILED = "launch_failed"
    EXITED = "server_exited"
    STOPPED = "stopped"


class LocalSamStopOutcome(str, Enum):
    NO_SERVER = "no_server"
    ALREADY_EXITED = "already_exited"
    GRACEFUL = "graceful"
    FORCED = "forced"
    FAILED = "failed"


@dataclass(frozen=True)
class LocalSamProcessStatus:
    state: LocalSamProcessState
    exit_code: int | None = None
    detail: str = ""
    # Diagnostic only. Process control must use the retained launch capability.
    process_id: int | None = None
    stop_outcome: LocalSamStopOutcome | None = None
    diagnostic_log_path: str | None = None


@dataclass(frozen=True)
class LocalSamStopResult:
    outcome: LocalSamStopOutcome
    detail: str = ""


@dataclass(frozen=True)
class LocalSamServerConfiguration:
    sam_repo_path: Path | None = None
    model_checkpoint: Path | None = None
    model_config: str | None = None
    device: SamDevice = SamDevice.CPU
    port: int = 8008
    host: str = "127.0.0.1"
    backend: str = "sam2"
    python_executable: Path | None = None

    def __post_init__(self) -> None:
        try:
            device = SamDevice(self.device)
        except (TypeError, ValueError) as error:
            raise InvalidLocalSamConfigurationError(
                "Device must be CPU or CUDA."
            ) from error

        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise InvalidLocalSamConfigurationError(
                "Port must be a whole number between 1 and 65535."
            )
        if not 1 <= self.port <= 65535:
            raise InvalidLocalSamConfigurationError(
                "Port must be between 1 and 65535."
            )
        if self.host != "127.0.0.1" or self.backend not in ("sam2", "sam3"):
            raise InvalidLocalSamConfigurationError(
                "Local startup supports SAM2 and SAM3 on 127.0.0.1."
            )
        if self.backend == "sam3" and device is not SamDevice.CUDA:
            raise InvalidLocalSamConfigurationError("SAM 3.1 exemplar segmentation requires CUDA.")

        object.__setattr__(self, "device", device)

    @property
    def server_url(self) -> str:
        return f"http://{self.host}:{self.port}"
