"""Original display samples; the desktop applies the saved scientific transform."""
from math import ceil, floor

import numpy as np

from orba.application.alignment_ports import ImageBuffer
from orba.application.protein_analysis_queries import source_image
from orba.domain.alignment import RigidTransform
from orba.domain.protein_analysis import DISK_EPSILON
from orba.infrastructure.candidate_crops import load_source
from orba.infrastructure.protein_otsu import observations, site_pixels


def render_candidate(run, candidate_id, cancel, overlay_site=None, registered_source=None):
    source = load_source(registered_source if registered_source is not None else source_image(run), cancel)
    candidate = next(c for c in run.manifest["candidates"] if c["candidate_id"] == candidate_id)
    points = np.asarray(candidate["contour"])
    low = points.min(axis=0)-4
    high = points.max(axis=0)+5
    inverse = RigidTransform(**candidate["transform"]).inverse() if candidate["transform"] else None
    if inverse is not None:
        for site in run.manifest["sites"]:
            position = np.array(inverse.apply((site["x"], site["y"])))
            low = np.minimum(low, position-site["radius"]-4)
            high = np.maximum(high, position+site["radius"]+5)
    low = np.maximum((0, 0), low)
    high = np.minimum((source.valid.shape[1], source.valid.shape[0]), high)
    left, top = map(floor, low)
    right, bottom = map(ceil, high)
    if right <= left or bottom <= top or (right-left)*(bottom-top) > 16_777_216:
        raise ValueError("Candidate preview is empty or exceeds allocation limit")
    roi = run.manifest["dependencies"]["roi"]
    valid = observations(source, (left, top, right, bottom), (), roi)
    rgba = np.dstack((source.display[top:bottom, left:right], valid.astype(np.uint8)*255))
    preview = ImageBuffer(right-left, bottom-top, rgba.tobytes()), (left, top)
    cancel.check()
    if overlay_site is None:
        return preview
    result = next(c for c in run.candidates if c.candidate_id == candidate_id)
    measurement = next(m for m in result.measurements if m.site_id == overlay_site)
    if measurement.score is None:
        return preview
    neighbors = [c["contour"] for c in run.manifest["candidates"] if c["candidate_id"] != candidate_id]
    origin, valid, bright = site_pixels(source, measurement.source_x, measurement.source_y, measurement.radius,
        neighbors, roi, result.diagnostics["background"], result.diagnostics["threshold"])
    if int(valid.sum()) != measurement.valid_pixels or int(bright.sum()) != measurement.bright_pixels:
        raise ValueError("Bright-pixel preview disagrees with the saved counts")
    overlay = np.zeros((*bright.shape, 4), dtype=np.uint8)
    overlay[bright] = (0, 220, 255, 165)
    cancel.check()
    return (*preview, (overlay_site, ImageBuffer(bright.shape[1], bright.shape[0], overlay.tobytes()), origin))


def visible_footprints(preview, geometry, sites):
    """Sites with at least one displayed source pixel inside the frozen circle."""
    if preview is None or geometry["transform"] is None or geometry["unalignable"]:
        return frozenset()
    buffer, (left, top) = preview[:2]
    alpha = np.frombuffer(buffer.rgba, np.uint8).reshape(buffer.height, buffer.width, 4)[:, :, 3]
    inverse = RigidTransform(**geometry["transform"]).inverse()
    visible = set()
    for site in sites:
        x, y = inverse.apply((site["x"], site["y"]))
        x, y = x-left, y-top
        r = site["radius"]
        x0, x1 = max(0, floor(x-r)), min(buffer.width, ceil(x+r)+1)
        y0, y1 = max(0, floor(y-r)), min(buffer.height, ceil(y+r)+1)
        if x0 < x1 and y0 < y1:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            if np.any(((xx-x)**2 + (yy-y)**2 <= r*r + DISK_EPSILON) & (alpha[y0:y1, x0:x1] != 0)):
                visible.add(site["site_id"])
    return frozenset(visible)
