"""Select the intended object from a full-scan exemplar prediction."""
from __future__ import annotations

from dataclasses import replace
from math import isfinite

from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.predict_sam_points import PointCandidatePrediction, map_prompt_mask
from orba.application.sam_ports import SamGateway, SamInvalidResponseError
from orba.application.segmentation_ports import SamExemplarBox
from orba.domain.segmentation import polygon_area


MINIMUM_BOX_IOU = 0.5
MINIMUM_MASK_BOX_CONTAINMENT = 0.8
AMBIGUITY_IOU_MARGIN = 0.05


def predict_sam_box(job_id: str, prepared: PreparedSamInput, box: SamExemplarBox,
                    gateway: SamGateway, *, source: str = "sam_box") -> PointCandidatePrediction:
    geometry = prepared.geometry
    mapped_box = geometry.map_exemplar_to_prepared(box)
    response = gateway.segment_exemplar(prepared, exemplar_box=mapped_box)
    provenance = response.metadata.get("model_provenance")
    if not isinstance(provenance, dict) or provenance.get("backend") != "sam3":
        raise SamInvalidResponseError()

    x0, y0, x1, y1 = mapped_box
    box_area = (x1 - x0) * (y1 - y0)
    matches = []
    for index, mask in enumerate(response.masks):
        if not mask.contour_points or any(
            not (isfinite(x) and isfinite(y) and 0 <= x < prepared.prepared_width_px
                 and 0 <= y < prepared.prepared_height_px)
            for x, y in mask.contour_points
        ):
            continue
        xs, ys = zip(*mask.contour_points)
        left, top, right, bottom = min(xs), min(ys), max(xs) + 1, max(ys) + 1
        mask_box_area = (right - left) * (bottom - top)
        intersection = max(0, min(right, x1) - max(left, x0)) * max(0, min(bottom, y1) - max(top, y0))
        iou = intersection / (box_area + mask_box_area - intersection)
        # Reject distant objects, small fragments and merged objects extending far beyond the box.
        if iou < MINIMUM_BOX_IOU or intersection / mask_box_area < MINIMUM_MASK_BOX_CONTAINMENT:
            continue
        try:
            candidate = map_prompt_mask(job_id, prepared, mask, source)
        except ValueError:
            continue
        if candidate.area_px > 0:
            if source == "sam_split":
                candidate = replace(candidate, area_px=polygon_area(candidate.contour_points))
            matches.append((iou, index, candidate))

    metadata = {
        "prompt_type": "exemplar_box",
        "source_box_xyxy": list(box),
        "prepared_box_xyxy": list(mapped_box),
        "matching_policy": "bbox-iou-v1",
        "preprocessing": {"roi_mode": prepared.settings.get("roi_mode"),
                          "version": prepared.settings.get("preprocessor_version"),
                          "geometry": geometry.as_dict()},
        "model_name": response.model_name,
        "model_provenance": provenance,
    }
    matches.sort(key=lambda match: match[0], reverse=True)
    if not matches:
        return PointCandidatePrediction((), None, metadata, ("No matching mask. Draw a tighter box and retry.",))
    if len(matches) > 1 and matches[0][0] - matches[1][0] < AMBIGUITY_IOU_MARGIN:
        return PointCandidatePrediction((), None, metadata, ("Ambiguous masks. Draw a more precise box and retry.",))
    iou, index, candidate = matches[0]
    metadata.update(returned_mask_index=index, box_iou=iou)
    return PointCandidatePrediction((candidate,), 0, metadata, ())
