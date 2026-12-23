"""Native-pixel background estimation and site counting, shared with preview replay."""
from math import ceil, floor, sqrt

import numpy as np

from orba.domain.protein_analysis import DISK_EPSILON, FIT_PASSES, LUMA, MAD_LIMIT, MIN_BODY
from orba.infrastructure.candidate_crops import polygon_mask


class NativeAllocationLimit(ValueError):
    """This candidate body or disk exceeds the native-pixel work budget."""


def check_bounds(width, height):
    if max(width, height) > 8192 or width * height > 1_048_576:
        raise NativeAllocationLimit("native_allocation_limit")


def observations(source, bounds, neighbors, roi):
    left, top, right, bottom = bounds
    valid = source.valid[top:bottom, left:right].copy()
    if valid.size == 0:
        return valid
    if roi:
        x, y, w, h = roi
        yy, xx = np.ogrid[top:bottom, left:right]
        valid &= (x <= xx) & (xx < x+w) & (y <= yy) & (yy < y+h)
    if source.transparent_value is not None:
        valid &= source.values[top:bottom, left:right, 0] != source.transparent_value
    for contour in neighbors:
        points = np.asarray(contour)
        if (points[:, 0].max() >= left and points[:, 0].min() < right
                and points[:, 1].max() >= top and points[:, 1].min() < bottom):
            valid &= ~polygon_mask(valid.shape, contour, (left, top))
    return valid


def intensity(source, bounds):
    left, top, right, bottom = bounds
    raw = source.values[top:bottom, left:right].astype(np.float64)
    if raw.shape[2] == 1:
        return raw[..., 0]
    return raw[..., 0]*LUMA[0] + raw[..., 1]*LUMA[1] + raw[..., 2]*LUMA[2]


def corrected(values, x, y, plane):
    # Keep the large native intensity offset separate from the small fitted intercept.
    return (values - plane["offset"] - ((x-plane["origin_x"])*plane["slope_x"]
            + (y-plane["origin_y"])*plane["slope_y"] + plane["intercept"]))


def fit_plane(x, y, values, tolerance, cancel):
    if values.size < MIN_BODY:
        return None
    ox, oy = int(x.min()), int(y.min())
    design = np.column_stack((x-ox, y-oy, np.ones(values.size)))
    offset = float(np.median(values))
    target = values - offset
    keep = np.ones(values.size, bool)
    plane = None
    for _ in range(FIT_PASSES):
        cancel.check()
        coefficients, _, rank, _ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
        if rank < 3:
            break
        sx, sy, intercept = map(float, coefficients)
        plane = dict(origin_x=ox, origin_y=oy, offset=offset, slope_x=sx, slope_y=sy,
                     intercept=intercept, fit_samples=int(keep.sum()))
        residual = corrected(values, x, y, plane)
        deviations = np.abs(residual - np.median(residual[keep]))
        spread = max(1.4826 * np.median(deviations[keep]), tolerance)
        next_keep = deviations <= MAD_LIMIT * spread
        if next_keep.sum() < MIN_BODY or np.array_equal(keep, next_keep):
            break
        keep = next_keep
    return plane


def otsu_threshold(samples, tolerance):
    """Lowest maximizing partition, midpoint in original residual units."""
    lo, hi = float(samples.min()), float(samples.max())
    if hi-lo <= tolerance:
        return None
    levels, counts = np.unique(samples, return_counts=True)
    scaled = (levels-lo)/(hi-lo)
    mass = counts.cumsum()[:-1]
    moments = (counts*scaled).cumsum()
    remaining = samples.size - mass
    difference = moments[:-1]/mass - (moments[-1]-moments[:-1])/remaining
    variance = mass.astype(np.float64)*remaining*difference**2
    split = int(np.argmax(variance))
    lower, upper = levels[split:split+2]
    midpoint = lower + (upper-lower)/2
    # Adjacent floating-point values may round the midpoint up into the bright class.
    return float(lower if midpoint >= upper else midpoint)


def circle_pixel_count(x, y, radius):
    """Count the full pixel-center disk, including points outside the scan."""
    squared = radius*radius + DISK_EPSILON
    extent = sqrt(squared)
    count = 0
    for row in range(ceil(y-extent), floor(y+extent)+1):
        half = sqrt(max(0., squared-(row-y)**2))
        count += max(0, floor(x+half)-ceil(x-half)+1)
    return count


def site_pixels(source, x, y, radius, neighbors, roi, plane, threshold):
    # Guard the nominal disk before counting rows, even for an off-scan center.
    check_bounds(2*radius+1, 2*radius+1)
    h, w = source.valid.shape
    extent = sqrt(radius*radius + DISK_EPSILON)
    left = min(w, max(0, ceil(x-extent)))
    right = min(w, max(0, floor(x+extent)+1))
    top = min(h, max(0, ceil(y-extent)))
    bottom = min(h, max(0, floor(y+extent)+1))
    bounds = left, top, right, bottom
    yy, xx = np.ogrid[top:bottom, left:right]
    valid = observations(source, bounds, neighbors, roi)
    valid &= (xx-x)**2 + (yy-y)**2 <= radius*radius + DISK_EPSILON
    bright = None
    if threshold is not None:
        residual = corrected(intensity(source, bounds), xx, yy, plane)
        bright = valid & (residual > threshold)
    return (left, top), valid, bright
