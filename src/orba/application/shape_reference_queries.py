"""Geometry dependencies are distinct from descriptive alignment provenance."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json

from orba.application.alignment_ports import AlignmentInput
from orba.application.alignment_serialization import frozen_frame, transform_payload
from orba.domain.average_shape import AverageShapeSettings
from orba.domain.binding_sites import BindingSiteMap
from orba.domain.segmentation import polygon_area

ALGORITHM_VERSION = "mask-occupancy-v1"


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value) -> str:
    return sha256(canonical(value).encode()).hexdigest()


def contributor_rows(snapshot: AlignmentInput, definition: BindingSiteMap) -> tuple[dict, ...]:
    alignments = {a.candidate_id: a for a in snapshot.collection.alignments} if snapshot.collection else {}
    result = []
    for candidate in sorted(snapshot.candidates, key=lambda c: c.candidate_id):
        alignment = alignments.get(candidate.candidate_id)
        reason = None
        if alignment is None:
            reason = "missing alignment"
        elif alignment.quality == "unalignable":
            reason = "unalignable"
        elif (polygon_area(candidate.contour_points) <= 0 or any(
                x < 0 or y < 0 or x >= snapshot.image.width_px or y >= snapshot.image.height_px
                for x, y in candidate.contour_points)):
            reason = "invalid contour"
        result.append({"candidate_id": candidate.candidate_id,
                       "included": candidate.candidate_id not in definition.excluded_ids,
                       "quality": alignment.quality.value if alignment else "missing",
                       "reasons": list(alignment.reasons) if alignment else [], "unusable": reason})
    return tuple(result)


def source_manifest(snapshot: AlignmentInput, definition: BindingSiteMap) -> dict:
    settings = asdict(AverageShapeSettings(definition.threshold))
    alignments = {a.candidate_id: a for a in snapshot.collection.alignments} if snapshot.collection else {}
    rows = contributor_rows(snapshot, definition)
    eligibility = {row["candidate_id"]: row["unusable"] for row in rows}
    candidates = []
    for candidate in sorted(snapshot.candidates, key=lambda c: c.candidate_id):
        alignment = alignments.get(candidate.candidate_id)
        included = candidate.candidate_id not in definition.excluded_ids
        candidates.append({"candidate_id": candidate.candidate_id, "contour": candidate.contour_points,
                           "included": included,
                           "eligibility": eligibility[candidate.candidate_id] if included else "excluded",
                           "transform": transform_payload(alignment.effective_transform)
                           if included and alignment and eligibility[candidate.candidate_id] is None else None})
    geometry = {"image_id": snapshot.image.image_id, "job_id": snapshot.job_id,
                "source_sha256": snapshot.image.content_sha256,
                "dimensions": [snapshot.image.width_px, snapshot.image.height_px], "roi": snapshot.roi,
                "algorithm": ALGORITHM_VERSION, "parameters": settings,
                "interpolation": "nearest", "sampling": "source-pixel-centers",
                "topology": "all-components-and-holes; exterior-input-polygons",
                "excluded_ids": sorted(set(definition.excluded_ids)), "candidates": candidates}
    provenance = {"collection": asdict(snapshot.collection) if snapshot.collection else None,
                  "contributors": rows,
                  "candidates": [asdict(c) for c in sorted(snapshot.candidates, key=lambda c: c.candidate_id)]}
    # Domain timestamps become portable strings; no mutable database/array state escapes.
    provenance["candidates"] = [dict(c, created_at=c["created_at"].isoformat()) for c in provenance["candidates"]]
    return json.loads(canonical({"geometry": geometry, "provenance": provenance}))


def geometry_fingerprint(snapshot: AlignmentInput, definition: BindingSiteMap) -> str:
    return fingerprint(source_manifest(snapshot, definition)["geometry"])


def reference_overlay_unavailable(snapshot, computation) -> str | None:
    """Allow stale geometry only when the displayed shape's frozen frame still matches.

    Candidate-row corrections and collection revisions do not define this frame.
    Missing legacy reflection fields retain the serialization helper's default.
    """
    if computation is None:
        return "Generate an average shape first."
    if snapshot.collection is None:
        return "No saved alignment reference."
    try:
        geometry = computation.shape.manifest["geometry"]
        saved = computation.shape.manifest["provenance"]["collection"]
        if saved is None:
            return "No saved reference information for this shape."
        expected = {"image_id": snapshot.image.image_id, "job_id": snapshot.job_id,
                    "source_sha256": snapshot.image.content_sha256,
                    "dimensions": [snapshot.image.width_px, snapshot.image.height_px], "roi": snapshot.roi}
        old_frame = frozen_frame(saved["source_sha256"], saved["reference"])
        new_frame = frozen_frame(snapshot.collection.source_sha256, asdict(snapshot.collection.reference))
        if (canonical({key: geometry[key] for key in expected}) != canonical(expected)
                or computation.shape.job_id != snapshot.job_id
                or snapshot.collection.source_sha256 != snapshot.image.content_sha256
                or saved["job_id"] != snapshot.job_id or fingerprint(old_frame) != fingerprint(new_frame)):
            return "Reference frame changed; recalculate the average shape."
    except (KeyError, TypeError, ValueError):
        return "Saved reference information is unavailable or invalid."
    return None
