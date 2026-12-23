from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from orba.application.image_queries import (RegisteredImageDetails, RegisteredImageSummary)
from orba.application.segmentation_ports import (
    DEFAULT_SAM_POINTS_PER_SIDE, SamExemplarBox, SamExemplarRefinement, SegmentationRunConfiguration,
)
from orba.application.segmentation_queries import (
    SegmentationCandidateDetails,
    SegmentationResultDetails,
)


class AnalysisState(str, Enum):
    NOT_ANALYZED = "not_analyzed"
    ANALYZING = "analyzing"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class SegmentationNotice:
    title: str
    message: str
    details: str = ""
    severity: str = "error"
    action: str = ""


class SamConnectionState(str, Enum):
    DISCONNECTED = "disconnected"
    CHECKING = "checking"
    STARTING_LOCAL = "starting_local"
    CONNECTED = "connected"
    FAILED = "failed"


class SamConnectionSource(str, Enum):
    EXISTING = "existing"
    LAUNCHED_LOCAL = "launched_local"


class SamLaunchMode(str, Enum):
    DIRECT = "direct"
    TERMINAL = "terminal"


class SamSetupMode(str, Enum):
    LOCAL = "local"
    EXISTING = "existing"
    NONE = "none"


@dataclass(frozen=True)
class SamConnectionViewData:
    state: SamConnectionState
    server_url: str | None = None
    model_name: str | None = None
    detail: str = ""
    source: SamConnectionSource | None = None
    point_prompts_version: int | None = None
    backend: str | None = None
    exemplar_boxes_version: int | None = None

    @property
    def box_corrections_available(self) -> bool:
        return (self.state is SamConnectionState.CONNECTED and self.backend == "sam3"
                and self.exemplar_boxes_version == 1)


@dataclass(frozen=True)
class SamSetupValues:
    mode: SamSetupMode = SamSetupMode.NONE
    sam_repo_path: str = ""
    model_checkpoint: str = ""
    model_config: str = ""
    device: str = "cpu"
    port: int = 8008
    remote_url: str = "http://127.0.0.1:8008"
    launch_mode: SamLaunchMode = SamLaunchMode.DIRECT
    backend: str = "sam2"
    sam3_checkpoint: str = ""
    sam3_port: int = 8008
    sam3_python: str = ""


class FolderRegistrationSummarySeverity(str, Enum):
    INFORMATION = "information"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class FolderRegistrationSummaryViewData:
    title: str
    message: str
    details_text: str
    severity: FolderRegistrationSummarySeverity


@dataclass(frozen=True)
class SegmentationConfigurationViewData:
    strategy_name: str
    sam_server_url: str | None
    min_confidence: float
    min_area_px: float | None
    max_area_px: float | None
    nms_enabled: bool
    nms_iou_threshold: float
    write_visualization: bool
    sam_roi_mode: str = "automatic"
    sam_points_per_side: int = DEFAULT_SAM_POINTS_PER_SIDE
    sam_exemplar_box: SamExemplarBox | None = None
    sam_exemplar_refinement: SamExemplarRefinement | None = None

    @classmethod
    def with_defaults(cls, *, strategy_name: str, sam_server_url: str | None,
                      sam_roi_mode: str, sam_points_per_side: int,
                      sam_exemplar_box: SamExemplarBox | None = None,
                      sam_exemplar_refinement: SamExemplarRefinement | None = None) -> SegmentationConfigurationViewData:
        defaults = SegmentationRunConfiguration()
        return cls(strategy_name=strategy_name, sam_server_url=sam_server_url, sam_roi_mode=sam_roi_mode,
                   sam_points_per_side=sam_points_per_side if strategy_name == "sam" else defaults.sam_points_per_side,
                   sam_exemplar_box=sam_exemplar_box,
                   sam_exemplar_refinement=sam_exemplar_refinement,
                   min_confidence=defaults.min_confidence, min_area_px=defaults.min_area_px,
                   max_area_px=defaults.max_area_px, nms_enabled=defaults.nms_enabled,
                   nms_iou_threshold=defaults.nms_iou_threshold, write_visualization=defaults.write_visualization)


@dataclass(frozen=True)
class ImageListItemViewData:
    image_id: str
    display_text: str
    tooltip_text: str | None


@dataclass(frozen=True)
class SelectedImageViewData:
    image_id: str
    display_name: str
    dimensions_text: str
    format_text: str
    source_path_text: str
    file_size_text: str
    registered_at_text: str
    sha256_text: str
    source_path: str


@dataclass(frozen=True)
class SegmentationCandidateViewData:
    candidate_id: str
    review_number: int
    display_text: str
    confidence_text: str
    area_text: str
    source_text: str
    contour_points: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class CurrentSegmentationResultViewData:
    job_id: str
    candidate_count_text: str
    confidence_text: str
    area_text: str
    provenance_text: str
    candidates: tuple[SegmentationCandidateViewData, ...] = ()
    sam_backend: str | None = None


def map_image_summaries(summaries: tuple[RegisteredImageSummary, ...]) -> tuple[ImageListItemViewData, ...]:
    return tuple(map_image_summary(summary) for summary in summaries)


def map_image_summary(summary: RegisteredImageSummary) -> ImageListItemViewData:
    dimensions = format_dimensions(summary.width_px, summary.height_px)
    image_format = summary.image_format.upper()
    registered_at = format_timestamp(summary.registered_at)

    return ImageListItemViewData(image_id=summary.image_id, display_text=summary.display_name, tooltip_text=f"{dimensions} · {image_format} · {registered_at}")


def map_selected_image(details: RegisteredImageDetails) -> SelectedImageViewData:
    return SelectedImageViewData(
        image_id=details.image_id,
        display_name=details.display_name,
        dimensions_text=format_dimensions(details.width_px, details.height_px),
        format_text=details.image_format.upper(),
        source_path_text=details.original_path,
        file_size_text=format_file_size(details.file_size_bytes),
        registered_at_text=format_timestamp(details.registered_at),
        sha256_text=details.content_sha256,
        source_path=details.original_path,
    )


def map_segmentation_result(
    details: SegmentationResultDetails,
) -> CurrentSegmentationResultViewData:
    statistics = details.statistics
    average_confidence = statistics.average_confidence
    if average_confidence is None:
        confidence_text = "—"
    else:
        confidence_text = f"{average_confidence:.2f} average"

    minimum_area = statistics.minimum_area_px
    maximum_area = statistics.maximum_area_px
    if minimum_area is None or maximum_area is None:
        area_text = "—"
    elif minimum_area == maximum_area:
        area_text = f"{minimum_area:.1f} px²"
    else:
        area_text = f"{minimum_area:.1f}–{maximum_area:.1f} px²"

    sam_result = details.settings.get("sam_result")
    backend = sam_result.get("backend") if isinstance(sam_result, dict) else None
    backend = backend if backend in ("sam2", "sam3") else None
    if details.job.strategy_name == "mock":
        provenance_text = "Mock (development) — not scientific analysis"
    elif details.job.strategy_name == "sam":
        provenance_text = "SAM 3.1 exemplar" if backend == "sam3" else "SAM"
    else:
        provenance_text = details.job.strategy_name

    point_count = sum(candidate.source == "sam_points" for candidate in details.candidates)
    if point_count:
        provenance_text += f" + {point_count} SAM2 point-prompt candidate(s)"
    box_count = sum(candidate.source == "sam_box" for candidate in details.candidates)
    if box_count:
        provenance_text += f" + {box_count} SAM3 box-prompt candidate(s)"
    box_split_ids = {
        candidate_id
        for correction in details.settings.get("candidate_corrections_v1", {}).values()
        if correction.get("prompt_type") == "exemplar_box" and correction.get("operation") == "split"
        for candidate_id in correction.get("child_candidate_ids", ())
    }

    ordered_candidates = sorted(details.candidates, key=candidate_spatial_key)
    candidates = tuple(
        SegmentationCandidateViewData(
            candidate_id=candidate.candidate_id,
            review_number=index,
            display_text=f"Candidate {index}",
            confidence_text=f"{candidate.confidence:.2f}",
            area_text=f"{candidate.area_px:.1f} px²",
            source_text="SAM3 box split correction" if candidate.candidate_id in box_split_ids else _format_candidate_source(candidate.source),
            contour_points=tuple(candidate.contour_points),
        )
        for index, candidate in enumerate(ordered_candidates, start=1)
    )

    return CurrentSegmentationResultViewData(
        job_id=details.job.job_id,
        candidate_count_text=str(statistics.candidate_count),
        confidence_text=confidence_text,
        area_text=area_text,
        provenance_text=provenance_text,
        candidates=candidates,
        sam_backend=backend,
    )


def candidate_spatial_key(
    candidate: SegmentationCandidateDetails,
) -> tuple[float, float, str]:
    xs = [point[0] for point in candidate.contour_points]
    ys = [point[1] for point in candidate.contour_points]
    center_x = (min(xs) + max(xs)) / 2.0
    center_y = (min(ys) + max(ys)) / 2.0
    return center_y, center_x, candidate.candidate_id


def _format_candidate_source(source: str) -> str:
    if source == "sam_split":
        return "SAM2 split correction"
    if source == "sam_points":
        return "SAM2 point prompts"
    if source == "sam_box":
        return "SAM3 box prompt"
    if source == "mock":
        return "Mock (development)"
    if source == "sam":
        return "SAM"
    return source


def format_dimensions(width_px: int, height_px: int) -> str:
    return f"{width_px} × {height_px} px"


def format_timestamp(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def format_file_size(size_bytes: int) -> str:
    byte_label = "byte" if size_bytes == 1 else "bytes"
    exact_size = f"{size_bytes:,} {byte_label}"

    if size_bytes < 1024:
        return exact_size

    units = ("KiB", "MiB", "GiB", "TiB")
    scaled_size = float(size_bytes)
    
    unit = units[0]
    for unit in units:
        scaled_size /= 1024.0
        if scaled_size < 1024.0 or unit == units[-1]:
            break

    return f"{scaled_size:.1f} {unit} ({exact_size})"
