from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from typing import Protocol

from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.segmentation_ports import DEFAULT_SAM_POINTS_PER_SIDE, SamExemplarBox


class SamGatewayError(RuntimeError):
    """Base class for safe SAM service failures."""


class SamServerUnavailableError(SamGatewayError):
    def __init__(self) -> None:
        super().__init__("The SAM segmentation service could not be reached.")


class SamServerTimeoutError(SamGatewayError):
    def __init__(self) -> None:
        super().__init__("The SAM segmentation service did not respond in time.")


class SamServerHttpError(SamGatewayError):
    def __init__(self, status_code: int, detail: str | None = None) -> None:
        self.status_code = status_code
        super().__init__(detail or "The SAM segmentation service returned an error.")


class SamInvalidResponseError(SamGatewayError):
    def __init__(self) -> None:
        super().__init__("The SAM segmentation service returned an invalid response.")


class SamPointUnsupportedError(SamGatewayError):
    def __init__(self, detail: str = "This SAM server does not support point prompts. Update the server and reconnect.") -> None:
        super().__init__(detail)


class SamGridUnconfirmedError(SamGatewayError):
    def __init__(self, points_per_side: int) -> None:
        super().__init__(
            f"The SAM server did not confirm the requested {points_per_side} × {points_per_side} grid. "
            "Update the SAM server and reconnect."
        )


@dataclass(frozen=True)
class SamMaskCandidate:
    contour_points: tuple[tuple[int, int], ...]
    confidence: float
    area_px: float | None = None


@dataclass(frozen=True)
class SamSegmentationResponse:
    model_name: str
    masks: list[SamMaskCandidate]
    metadata: dict[str, object]


@dataclass(frozen=True)
class SamServerHealth:
    reachable: bool
    compatible: bool
    model_loaded: bool
    usable: bool
    model_name: str | None
    detail: str
    point_prompts_version: int | None = None
    backend: str | None = None
    exemplar_boxes_version: int | None = None

    @property
    def backend_identity(self) -> str | None:
        return sam_backend_identity(self.model_name, self.backend)


@dataclass(frozen=True)
class SamPromptPoint:
    x: float
    y: float
    label: int

    def __post_init__(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in (self.x, self.y)):
            raise ValueError("Prompt coordinates must be finite numbers")
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label not in (0, 1):
            raise ValueError("Prompt labels must be 0 or 1")


@dataclass(frozen=True)
class SamPointPrediction:
    model_name: str
    masks: tuple[SamMaskCandidate, ...]
    default_mask_index: int | None
    warnings: tuple[str, ...] = ()
    model_provenance: dict[str, object] = field(default_factory=dict)

    @property
    def backend_identity(self) -> str | None:
        return sam_backend_identity(self.model_name, self.model_provenance.get("backend"))


def sam_backend_identity(model_name: str | None, backend: object = None) -> str | None:
    if isinstance(backend, str) and backend in ("sam2", "sam3"):
        return backend
    if model_name is not None:
        prefix, separator, _ = model_name.partition(":")
        if separator and prefix in ("sam2", "sam3"):
            return prefix
    return None


class SamPointGateway(Protocol):
    def segment_points(self, prepared_input: PreparedSamInput, points: tuple[SamPromptPoint, ...],
                       *, multimask_output: bool = True) -> SamPointPrediction: ...


class SamHealthChecker(Protocol):
    def health(self) -> SamServerHealth:
        raise NotImplementedError


class SamGateway(Protocol):
    def segment(self, prepared_input: PreparedSamInput, *,
                points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE) -> SamSegmentationResponse:
        raise NotImplementedError

    def segment_exemplar(self, prepared_input: PreparedSamInput, *,
                         exemplar_box: SamExemplarBox) -> SamSegmentationResponse: ...

    def health(self) -> SamServerHealth:
        raise NotImplementedError
