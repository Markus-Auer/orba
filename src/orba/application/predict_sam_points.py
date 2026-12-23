from __future__ import annotations

from dataclasses import dataclass

from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.sam_ports import SamMaskCandidate, SamPointGateway, SamPromptPoint, SamPointUnsupportedError
from orba.domain.segmentation import SegmentationCandidate, polygon_area


@dataclass(frozen=True)
class PointCandidatePrediction:
    candidates: tuple[SegmentationCandidate, ...]
    default_index: int | None
    prompt_metadata: dict[str, object]
    warnings: tuple[str, ...]


def map_prompt_mask(job_id: str, prepared: PreparedSamInput, mask: SamMaskCandidate,
                    source: str) -> SegmentationCandidate:
    geometry = prepared.geometry
    contour = tuple(
        (min(geometry.roi_x_px + geometry.roi_width_px - 1, max(geometry.roi_x_px, x)),
         min(geometry.roi_y_px + geometry.roi_height_px - 1, max(geometry.roi_y_px, y)))
        for x, y in (geometry.map_point_to_original(p) for p in mask.contour_points)
    )
    if len(set(contour)) < 3 or polygon_area(contour) <= 0:
        raise ValueError("The predicted contour is degenerate in source coordinates")
    return SegmentationCandidate.create(
        job_id=job_id, contour_points=contour, confidence=mask.confidence, source=source,
        area_px=geometry.map_area_to_original(mask.area_px if mask.area_px is not None else polygon_area(mask.contour_points)),
    )


def predict_sam_points(job_id: str, prepared: PreparedSamInput, points: tuple[SamPromptPoint, ...],
                       gateway: SamPointGateway, *, source: str = "sam_points",
                       multimask_output: bool | None = None) -> PointCandidatePrediction:
    if not points or not any(p.label == 1 for p in points):
        raise ValueError("Add at least one positive point")
    mapped = tuple(SamPromptPoint(*prepared.geometry.map_point_to_prepared((p.x, p.y)), p.label) for p in points)
    response = gateway.segment_points(
        prepared,
        mapped,
        multimask_output=len(points) == 1 if multimask_output is None else multimask_output,
    )
    if prepared.runtime_metadata.get("required_point_backend") == "sam2" and response.backend_identity != "sam2":
        raise SamPointUnsupportedError("Connect explicitly to a point-capable SAM2 server to correct this SAM3 job.")
    geometry = prepared.geometry
    candidates = tuple(map_prompt_mask(job_id, prepared, mask, source) for mask in response.masks)
    metadata = {
        "points": [{"x": p.x, "y": p.y, "label": p.label} for p in points],
        "preprocessing": {"roi_mode": prepared.settings.get("roi_mode"),
                          "version": prepared.settings.get("preprocessor_version"),
                          "geometry": geometry.as_dict()},
        "model_name": response.model_name,
        "model_provenance": response.model_provenance,
    }
    return PointCandidatePrediction(candidates, response.default_mask_index, metadata, response.warnings)
