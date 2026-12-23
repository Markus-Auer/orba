from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

from orba.domain.images import RegisteredImage
from orba.domain.segmentation import SegmentationCandidate


DEFAULT_SAM_SERVER_URL = "http://127.0.0.1:8008"
DEFAULT_SAM_POINTS_PER_SIDE = 32
SAM_POINTS_PER_SIDE_OPTIONS = (16, 32, 64, 128)
SamExemplarBox = tuple[float, float, float, float]


class SegmentationSourceMissingError(Exception):
    """The registered source image no longer exists."""


class SegmentationSourceUnreadableError(Exception):
    """The registered source image cannot be decoded."""


class SegmentationVisualizationError(Exception):
    """A segmentation visualization artifact could not be written."""


class SegmentationPreprocessingError(Exception):
    """The source image could not be prepared safely for segmentation."""


class SegmentationRoiDetectionError(SegmentationPreprocessingError):
    """The AFM scan region could not be identified automatically."""


class InvalidSegmentationConfigurationError(ValueError):
    """A configured segmentation run contains invalid user input."""


def validate_sam_points_per_side(value: object) -> int:
    if type(value) is not int or value not in SAM_POINTS_PER_SIDE_OPTIONS:
        raise InvalidSegmentationConfigurationError(
            "points_per_side must be an integer: 16, 32, 64 or 128."
        )
    return value


def validate_sam_exemplar_box(value: object) -> SamExemplarBox:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(
        _is_finite_number(coordinate) for coordinate in value
    ):
        raise InvalidSegmentationConfigurationError("Draw an exemplar box with four finite coordinates.")
    x0, y0, x1, y1 = map(float, value)
    if not (0 <= x0 < x1 and 0 <= y0 < y1):
        raise InvalidSegmentationConfigurationError("The exemplar box must enclose a positive area.")
    return x0, y0, x1, y1


class SegmentationStrategyName(str, Enum):
    MOCK = "mock"
    SAM = "sam"


class SamRoiMode(str, Enum):
    AUTOMATIC = "automatic"
    FULL_IMAGE = "full_image"


class SamExemplarRefinementOutcome(str, Enum):
    REFINED = "refined"
    ALREADY_TIGHT = "already_tight"
    OUTSIDE_SCAN = "outside_scan"
    NO_FOREGROUND = "no_foreground"
    LOW_CONTRAST = "low_contrast"
    AMBIGUOUS = "ambiguous"
    POSSIBLY_CLIPPED = "possibly_clipped"
    EXCESSIVE_REDUCTION = "excessive_reduction"


@dataclass(frozen=True)
class SamExemplarRefinement:
    original_box: SamExemplarBox
    refined_box: SamExemplarBox | None
    outcome: SamExemplarRefinementOutcome
    version: int
    parameters: dict[str, int | float]
    measurements: dict[str, int | float]

    def as_metadata(self, effective_box: SamExemplarBox) -> dict[str, object]:
        return {
            "original_box_xyxy": list(self.original_box),
            "refined_box_xyxy": list(self.refined_box) if self.refined_box is not None else None,
            "applied": effective_box == self.refined_box,
            "outcome": self.outcome.value,
            "version": self.version,
            "parameters": self.parameters,
            "measurements": self.measurements,
        }


@dataclass(frozen=True)
class SegmentationRunConfiguration:
    strategy: SegmentationStrategyName = SegmentationStrategyName.MOCK
    sam_server_url: str | None = DEFAULT_SAM_SERVER_URL
    min_confidence: float = 0.0
    min_area_px: float | None = None
    max_area_px: float | None = None
    nms_enabled: bool = True
    nms_iou_threshold: float = 0.3
    write_visualization: bool = True
    sam_roi_mode: SamRoiMode = SamRoiMode.AUTOMATIC
    sam_points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE
    sam_exemplar_box: SamExemplarBox | None = None
    sam_exemplar_refinement: SamExemplarRefinement | None = None

    def __post_init__(self) -> None:
        try:
            strategy = SegmentationStrategyName(self.strategy)
        except (TypeError, ValueError) as error:
            raise InvalidSegmentationConfigurationError(f"Unknown segmentation strategy: {self.strategy}") from error
        
        object.__setattr__(self, "strategy", strategy)

        try:
            roi_mode = SamRoiMode(self.sam_roi_mode)
        except (TypeError, ValueError) as error:
            raise InvalidSegmentationConfigurationError(f"Unknown AFM scan region mode: {self.sam_roi_mode}") from error
        
        object.__setattr__(self, "sam_roi_mode", roi_mode)

        _validate_unit_interval(self.min_confidence, "Minimum mask score")
        _validate_unit_interval(self.nms_iou_threshold, "NMS IoU threshold")
        
        if self.min_area_px is not None and (not _is_finite_number(self.min_area_px) or self.min_area_px < 0):
            raise InvalidSegmentationConfigurationError("Minimum area must be a non-negative finite number.")
        
        if self.max_area_px is not None:
            if not _is_finite_number(self.max_area_px) or self.max_area_px < 0:
                raise InvalidSegmentationConfigurationError("Maximum area must be a non-negative finite number or disabled.")
            
            if self.min_area_px is not None and self.max_area_px < self.min_area_px:
                raise InvalidSegmentationConfigurationError("Maximum area must be greater than or equal to minimum area.")


        if strategy is SegmentationStrategyName.SAM:
            if self.sam_exemplar_box is None:
                validate_sam_points_per_side(self.sam_points_per_side)
            else:
                object.__setattr__(self, "sam_exemplar_box", validate_sam_exemplar_box(self.sam_exemplar_box))
            object.__setattr__(self, "sam_server_url", normalize_sam_server_url(self.sam_server_url))
        elif self.sam_exemplar_box is not None:
            raise InvalidSegmentationConfigurationError("An exemplar box requires the SAM strategy.")

        refinement = self.sam_exemplar_refinement
        if refinement is not None and (
            self.sam_exemplar_box is None
            or self.sam_exemplar_box not in (refinement.original_box, refinement.refined_box)
        ):
            raise InvalidSegmentationConfigurationError("Refinement must belong to the selected exemplar.")


class SegmentationStrategy(Protocol):
    name: str
    settings: dict[str, object]

    def segment(self, image: RegisteredImage, job_id: str) -> "SegmentationStrategyResult":
        raise NotImplementedError


@dataclass(frozen=True)
class SegmentationStrategyResult:
    candidates: list[SegmentationCandidate]
    runtime_metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SegmentationStrategySettings:
    sam_server_url: str
    min_confidence: float
    min_area_px: float | None
    max_area_px: float | None
    nms_enabled: bool
    nms_iou_threshold: float
    sam_roi_mode: SamRoiMode = SamRoiMode.AUTOMATIC
    sam_points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE
    sam_exemplar_box: SamExemplarBox | None = None
    sam_exemplar_refinement: SamExemplarRefinement | None = None


class SegmentationStrategyFactory(Protocol):
    def create(
        self,
        strategy_name: SegmentationStrategyName,
        settings: SegmentationStrategySettings,
    ) -> SegmentationStrategy:
        raise NotImplementedError


class SegmentationVisualizationWriter(Protocol):
    def write(self, *, image: RegisteredImage, candidates: list[SegmentationCandidate], output_path: Path,) -> Path:
        raise NotImplementedError


def _validate_unit_interval(value: float, label: str) -> None:
    if not _is_finite_number(value) or not 0.0 <= value <= 1.0:
        raise InvalidSegmentationConfigurationError(
            f"{label} must be between 0.0 and 1.0."
        )


def normalize_sam_server_url(value: str | None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidSegmentationConfigurationError(
            "SAM URL is required when the SAM strategy is selected."
        )

    try:
        parsed = urlsplit(value.strip())
        port = parsed.port
    except ValueError as error:
        raise InvalidSegmentationConfigurationError(
            "SAM URL must contain a valid port."
        ) from error

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise InvalidSegmentationConfigurationError(
            "SAM URL must be a valid HTTP or HTTPS service URL."
        )
    if parsed.username is not None or parsed.password is not None:
        raise InvalidSegmentationConfigurationError(
            "SAM URL must not contain credentials."
        )
    if parsed.query or parsed.fragment:
        raise InvalidSegmentationConfigurationError(
            "SAM URL must not contain a query string or fragment."
        )

    hostname = parsed.hostname
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    netloc = hostname if port is None else f"{hostname}:{port}"
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.lower(), netloc, path, "", ""))


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and isfinite(float(value))
    )
