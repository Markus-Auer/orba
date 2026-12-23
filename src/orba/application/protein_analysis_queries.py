"""Scientific dependencies include every candidate's saved effective pose."""
from dataclasses import asdict, replace
from datetime import datetime

from orba.application.shape_reference_queries import fingerprint
from orba.application.alignment_serialization import transform_payload, frozen_frame
from orba.domain.protein_analysis import (
    ALGORITHM_VERSION, SCORE_VERSION, DISK_EPSILON, FIT_PASSES, LUMA, MAD_LIMIT, MIN_BODY, MIN_COVERAGE, ROUND_OFF,
)
from orba.domain.images import RegisteredImage


def source_image(run):
    value = dict(run.manifest["image"])
    value["registered_at"] = datetime.fromisoformat(value["registered_at"])
    return RegisteredImage(**value)


def resolve_run_source(run, registered_image):
    """Use a relocated path only for the exact identity captured by this run."""
    captured = source_image(run)
    if registered_image is not None and (
            captured.image_id, captured.content_sha256, captured.file_size_bytes,
            captured.width_px, captured.height_px, captured.image_format) == (
            registered_image.image_id, registered_image.content_sha256, registered_image.file_size_bytes,
            registered_image.width_px, registered_image.height_px, registered_image.image_format):
        return replace(captured, original_path=registered_image.original_path)
    return captured


def spatial_key(candidate):
    xs, ys = zip(*candidate.contour_points)
    return (min(ys)+max(ys))/2, (min(xs)+max(xs))/2, candidate.candidate_id


def frame_identity(collection):
    if collection is None:
        return None
    return frozen_frame(collection.source_sha256, asdict(collection.reference))


def binding_geometry(alignment, definition, shape, artifact_digest):
    rows = {a.candidate_id: a for a in alignment.collection.alignments} if alignment.collection else {}
    candidates = []
    for number, candidate in enumerate(sorted(alignment.candidates, key=spatial_key), 1):
        row = rows.get(candidate.candidate_id)
        candidates.append({"candidate_id": candidate.candidate_id, "candidate_number": number,
            "contour": candidate.contour_points, "source": candidate.source,
            "transform": transform_payload(row.effective_transform) if row else None,
            "orientation_required": bool(row and row.quality in {"ambiguous", "needs_review"}),
            "unalignable": bool(row and row.quality == "unalignable")})
    return {"image_id": alignment.image.image_id, "job_id": alignment.job_id,
        "source_sha256": alignment.image.content_sha256,
        "dimensions": [alignment.image.width_px, alignment.image.height_px], "roi": alignment.roi,
        "frame": frame_identity(alignment.collection), "candidates": candidates,
        "map_id": definition.map_id, "shape_id": definition.shape_id, "shape_digest": artifact_digest,
        "shape_geometry_fingerprint": shape.geometry_fingerprint,
        "sites": [{"site_id": s.site_id, "number": s.number, "x": s.position.x, "y": s.position.y, "radius": s.radius}
                  for s in sorted(definition.sites, key=lambda s: s.number)]}


def protein_manifest(alignment, definition, shape, artifact_digest, settings):
    geometry = binding_geometry(alignment, definition, shape, artifact_digest)
    recipe = {"background": "valid body only, median-centered least-squares plane, MAD rejection",
              "minimum_body_samples": MIN_BODY, "maximum_fit_passes": FIT_PASSES,
              "mad_multiplier": MAD_LIMIT, "mad_normalization": 1.4826, "roundoff_eps_multiplier": ROUND_OFF,
              "threshold": "per-body Otsu on all distinct corrected intensities",
              "tie_break": "lowest maximizing split; midpoint, rounded below upper level",
              "bright": "corrected_intensity > threshold", "minimum_coverage": MIN_COVERAGE,
              "validity": "finite opaque source pixels inside ROI excluding neighboring contours",
              "pixel_geometry_epsilon": DISK_EPSILON, "rendered_rgb_weights": list(LUMA),
              "score": "bright_pixels / valid_pixels in the closed native pixel-center disk"}
    dependencies = {**geometry,
        "algorithm": ALGORITHM_VERSION, "score_version": SCORE_VERSION, "settings": asdict(settings), "recipe": recipe}
    return {"dependencies": dependencies, "recipe": recipe, "sites": dependencies["sites"], "candidates": geometry["candidates"],
        "image": {**asdict(alignment.image), "registered_at": alignment.image.registered_at.isoformat()},
        "alignment": asdict(alignment.collection) if alignment.collection else None,
        "binding_site_map": asdict(definition), "shape": asdict(shape),
        "coordinate_convention": "source pixel centers; x right, y down; vertical-centroid reflection before clockwise rotation; uncalibrated",
        "calibration_state": "uncalibrated", "decoder": "Pillow first frame; no additional EXIF transpose",
        "interpretation": "Bright footprint fraction relative to this DNAO's corrected intensity distribution. "
                          "Ordinary surface variations can be bright even on a particle-free DNAO.",
        "representation_semantics": "Native scalar units or rendered RGB luminance; physical calibration unavailable",
        "input_fingerprint": fingerprint(dependencies)}
