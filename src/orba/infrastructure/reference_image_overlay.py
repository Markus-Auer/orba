"""Disposable AFM display pixels in a saved shape's scientific coordinate frame."""
from dataclasses import dataclass
import logging
import os

import cv2
import numpy as np

from orba.application.alignment_ports import AlignmentCancelled, AlignmentSettings, ImageBuffer
from orba.application.alignment_serialization import saved_reference_transform
from orba.application.shape_reference_queries import fingerprint, reference_overlay_unavailable
from orba.infrastructure.candidate_crops import _source_signature, load_source, prepare_crop
from orba.infrastructure.mask_shape_averaging import affine_to_raster_matrix

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReferenceOverlayResult:
    image: ImageBuffer | None = None
    reason: str = ""


def source_signature(image):
    """Check readability and replacement, including timestamps restored by a writer."""
    with open(image.original_path, "rb") as stream:
        signature = _source_signature(os.fstat(stream.fileno()))
        if signature != _source_signature(os.stat(image.original_path)):
            raise ValueError("Source changed during inspection")
    return signature


class ReferenceOverlayPreparer:
    """One bounded native display crop; full source/measurement arrays are temporary.

    Called on the existing shape worker. Invalidation can arrive from its GUI file
    watcher, so an in-flight preparation must not repopulate an invalidated cache.
    """
    def __init__(self):
        self._crop = None
        self._revision = 0

    def invalidate(self):
        self._revision += 1
        self._crop = None

    def prepare(self, snapshot, computation, cancel):
        reason = reference_overlay_unavailable(snapshot, computation)
        if reason:
            return ReferenceOverlayResult(reason=reason)
        revision = self._revision
        try:
            cancel.check()
            signature = source_signature(snapshot.image)
            saved = computation.shape.manifest["provenance"]["collection"]
            ref = saved["reference"]
            # Pose and target raster changes can reuse the exact same native crop.
            key = (snapshot.image.original_path, snapshot.image.content_sha256, signature,
                   fingerprint({key: ref[key] for key in ("candidate_id", "contour", "excluded_contours", "roi")}),
                   fingerprint(saved["settings"]))
            if self._crop is not None and self._crop[0] == key:
                _, origin, rgba = self._crop
            else:
                self._crop = None
                source = load_source(snapshot.image, cancel)
                crop = prepare_crop(source, ref["candidate_id"], ref["contour"], ref["excluded_contours"],
                                    ref["roi"], AlignmentSettings(**saved["settings"]))
                del source
                alpha = (crop.mask & crop.valid).astype(np.uint8) * 255
                rgba = np.dstack((crop.display, alpha))
                origin = crop.origin
                del crop
                if source_signature(snapshot.image) != signature:
                    raise ValueError("Source changed during reference preparation")
                if rgba.nbytes <= 16 * 1024 * 1024 and revision == self._revision:
                    self._crop = (key, origin, rgba)
            # Interpolate premultiplied color to keep transparent edges free of halos.
            pixels = rgba.astype(np.float32)
            pixels[..., :3] *= pixels[..., 3:4] / 255
            raster = computation.raster
            matrix = affine_to_raster_matrix(saved_reference_transform(ref), raster.origin, origin)
            rendered = cv2.warpAffine(pixels, matrix, (raster.width, raster.height), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            alpha = rendered[..., 3:4] / 255
            np.divide(rendered[..., :3], alpha, out=rendered[..., :3], where=alpha > 1e-6)
            cancel.check()
            if revision != self._revision or source_signature(snapshot.image) != signature:
                return ReferenceOverlayResult(reason="Reference source changed; reload to verify it.")
            return ReferenceOverlayResult(ImageBuffer(raster.width, raster.height,
                np.clip(rendered, 0, 255).astype(np.uint8).tobytes()))
        except AlignmentCancelled:
            raise
        except (OSError, ValueError, KeyError, TypeError, cv2.error):
            self._crop = None
            logger.warning("Could not prepare reference image overlay", exc_info=True)
            return ReferenceOverlayResult(reason="Reference source image is unavailable, changed or invalid.")
