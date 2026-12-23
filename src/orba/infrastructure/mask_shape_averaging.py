"""Equal-weight occupancy of rigidly aligned exterior polygons, streamed at native scale."""
from __future__ import annotations

from math import ceil, floor

import cv2
import numpy as np

from orba.application.average_shape_ports import ShapeComputation, ShapeRaster
from orba.application.shape_reference_queries import contributor_rows, fingerprint, source_manifest
from orba.domain.average_shape import AverageShape, AverageShapeSettings
from orba.domain.images import new_id, utc_now
from orba.infrastructure.candidate_crops import load_source, polygon_mask


def raster_arrays(raster: ShapeRaster):
    shape = (raster.height, raster.width)
    return (np.frombuffer(raster.consensus, np.uint8).reshape(shape),
            np.frombuffer(raster.foreground, dtype="<u4").reshape(shape),
            np.frombuffer(raster.support, dtype="<u4").reshape(shape))


def make_raster(origin, consensus, foreground, support):
    h, w = consensus.shape
    return ShapeRaster(tuple(origin), w, h, consensus.astype(np.uint8).tobytes(),
                       foreground.astype("<u4").tobytes(), support.astype("<u4").tobytes())


def consensus_mask(foreground, support, count, threshold):
    # Integer counts avoid divisions at ties; threshold itself is a persisted parameter.
    return (support >= ceil(.5 * count)) & (foreground >= threshold * support)


def affine_to_raster_matrix(transform, canvas_origin, crop_origin=(0, 0)):
    """Map crop-local pixel centers into a scientific raster, without rescaling."""
    zero = transform.apply(crop_origin)
    x = transform.apply((crop_origin[0] + 1, crop_origin[1]))
    y = transform.apply((crop_origin[0], crop_origin[1] + 1))
    return np.array([[x[0]-zero[0], y[0]-zero[0], zero[0]-canvas_origin[0]],
                     [x[1]-zero[1], y[1]-zero[1], zero[1]-canvas_origin[1]]], np.float64)


class MaskOccupancyShapeProcessor:
    def compute(self, snapshot, definition, cancel, progress=lambda *_: None):
        settings = AverageShapeSettings(definition.threshold)
        cancel.check()
        source = load_source(snapshot.image, cancel)
        valid = source.valid.copy()
        # Intensity/AFM display values are deliberately not used for shape generation.
        del source
        if snapshot.roi is not None:
            x, y, w, h = snapshot.roi
            observed = np.zeros_like(valid)
            observed[max(0, y):min(valid.shape[0], y+h), max(0, x):min(valid.shape[1], x+w)] = True
            valid &= observed
        valid = valid.astype(np.uint8)
        candidates = {c.candidate_id: c for c in snapshot.candidates}
        alignments = {a.candidate_id: a for a in snapshot.collection.alignments} if snapshot.collection else {}
        rows = [dict(row) for row in contributor_rows(snapshot, definition)]

        def local_mask(candidate):
            points = np.array(candidate.contour_points, dtype=np.int32)
            left, top = points.min(axis=0)
            right, bottom = points.max(axis=0) + 1
            mask = polygon_mask((int(bottom-top), int(right-left)), candidate.contour_points, (left, top))
            return (int(left), int(top)), mask.astype(np.uint8)

        usable = []
        bounds = []
        for index, row in enumerate(rows):
            cancel.check()
            progress(index, len(rows), "Checking shape contributors")
            if not row["included"] or row["unusable"]:
                continue
            candidate = candidates[row["candidate_id"]]
            origin, mask = local_mask(candidate)
            x, y = origin
            if not mask.any() or not (mask & valid[y:y+mask.shape[0], x:x+mask.shape[1]]).any():
                row["unusable"] = "no valid foreground support"
                continue
            usable.append(candidate.candidate_id)
            transform = alignments[candidate.candidate_id].effective_transform
            # Pixel cells, not just centers, establish clipping-safe transformed extents.
            bounds.extend(transform.apply((px+dx, py+dy)) for px, py in candidate.contour_points
                          for dx, dy in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)))
            if any(px in (0, snapshot.image.width_px-1) or py in (0, snapshot.image.height_px-1)
                   for px, py in candidate.contour_points):
                row["reasons"] = [*row["reasons"], "candidate touches image boundary"]
        if not usable:
            raise ValueError("No usable included aligned DNAOs; check alignments, exclusions and source support")
        points = np.array(bounds)
        low, high = points.min(axis=0), points.max(axis=0)
        padding = max(settings.minimum_padding, ceil(settings.padding_fraction * float((high-low).max())))
        origin = (floor(low[0])-padding, floor(low[1])-padding)
        width, height = ceil(high[0])-origin[0]+padding+1, ceil(high[1])-origin[1]+padding+1
        if max(width, height) > 8192 or width * height > 16_777_216:
            raise ValueError(f"Shape canvas {width} × {height} exceeds native-resolution limits; inspect contributors/exclusions")
        foreground = np.zeros((height, width), np.uint32)
        support = np.zeros_like(foreground)

        def warped(identity):
            cancel.check()
            crop_origin, mask = local_mask(candidates[identity])
            transform = alignments[identity].effective_transform
            observation = cv2.warpAffine(valid, affine_to_raster_matrix(transform, origin), (width, height),
                                         flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            geometry = cv2.warpAffine(mask, affine_to_raster_matrix(transform, origin, crop_origin), (width, height),
                                      flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return geometry & observation, observation

        for index, identity in enumerate(usable):
            mask, observation = warped(identity)
            foreground += mask
            support += observation
            progress(index+1, len(usable), f"Averaging {index+1} of {len(usable)} DNAOs")
        consensus = consensus_mask(foreground, support, len(usable), settings.threshold)
        if not consensus.any():
            raise ValueError("The consensus is empty; review alignment, contributors or threshold")
        ious = {}
        for identity in usable:
            mask, observation = warped(identity)
            joint = observation.astype(bool) & (support >= ceil(.5 * len(usable)))
            union = np.count_nonzero((mask.astype(bool) | consensus) & joint)
            ious[identity] = float(np.count_nonzero(mask.astype(bool) & consensus & joint) / union) if union else 0.
        occupancy = np.divide(foreground, support, out=np.zeros_like(foreground, dtype=np.float32), where=support > 0)
        known = support > 0
        sensitivity = {}
        for threshold in (.4, .6):
            alternative = consensus_mask(foreground, support, len(usable), threshold)
            sensitivity[str(threshold)] = {"area": int(alternative.sum()),
                "iou": float((alternative & consensus).sum() / (alternative | consensus).sum())}
        warnings = []
        cy, cx = np.nonzero(consensus)
        if len(usable) == 1:
            warnings.append("Single-candidate reference; not a population average")
        elif len(usable) < 5:
            warnings.append("Small sample: fewer than five contributing DNAOs")
        if any(row["quality"] in {"ambiguous", "needs_review"} and row["candidate_id"] in usable for row in rows):
            warnings.append("Some contributing alignments are ambiguous or need review; scores are heuristic")
        if any(c.source == "mock" for c in snapshot.candidates if c.candidate_id in usable):
            warnings.append("Contains mock development candidates; not a scientific detection")
        diagnostics = {"contributing_count": len(usable), "contributing_ids": usable,
                       "excluded_count": sum(not row["included"] for row in rows),
                       "unavailable_count": sum(row["included"] and row["unusable"] == "missing alignment" for row in rows),
                       "unusable_count": sum(row["included"] and row["unusable"] not in (None, "missing alignment") for row in rows),
                       "contributors": rows, "warnings": warnings, "area": int(consensus.sum()),
                       "consensus_extent": [int(cx.max()-cx.min()+1), int(cy.max()-cy.min()+1)],
                       "components": int(cv2.connectedComponents(consensus.astype(np.uint8))[0]-1),
                       "candidate_iou": ious, "threshold_sensitivity": sensitivity,
                       "occupancy_histogram": np.histogram(occupancy[known], bins=np.linspace(0, 1, 11))[0].tolist(),
                       "variable_occupancy_fraction": float(np.count_nonzero(known & (occupancy > .1) & (occupancy < .9)) / max(1, known.sum()))}
        manifest = source_manifest(snapshot, definition)
        shape = AverageShape(new_id(), snapshot.job_id, origin, width, height,
                             fingerprint(manifest["geometry"]), fingerprint(manifest["provenance"]),
                             manifest, diagnostics, utc_now().isoformat())
        cancel.check()
        return ShapeComputation(shape, make_raster(origin, consensus, foreground, support))


def rotate_computation(computation, turns, manifest):
    """Exact clockwise quarter-turn, including the scientific position of array centers."""
    old = computation.shape
    origin, width, height = old.origin, old.width, old.height
    for _ in range(turns % 4):
        origin = (-(origin[1]+height-1), origin[0])
        width, height = height, width
    arrays = [np.rot90(a, -(turns % 4)) for a in raster_arrays(computation.raster)]
    raster = make_raster(origin, *arrays)
    diagnostics = dict(old.diagnostics, exact_rotation_from=old.shape_id, clockwise_quarter_turns=turns)
    shape = AverageShape(new_id(), old.job_id, origin, width, height, fingerprint(manifest["geometry"]),
                         fingerprint(manifest["provenance"]), manifest, diagnostics, utc_now().isoformat())
    return ShapeComputation(shape, raster)
