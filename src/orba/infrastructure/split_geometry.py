from __future__ import annotations

from math import ceil

import cv2
import numpy as np

from orba.application.prepare_sam_input import PreparedSamInput
from orba.application.segmentation_corrections import (
    SplitSeedSuggestion,
    SplitSeedHypothesis,
    SplitValidationPolicy,
    SplitValidationReport,
)
from orba.domain.segmentation import SegmentationCandidate, polygon_area


class OpenCvSplitGeometryAnalyzer:
    def suggest_seeds(self, parent: SegmentationCandidate, prepared: PreparedSamInput) -> SplitSeedSuggestion:
        geometry = prepared.geometry
        points = np.asarray(parent.contour_points, dtype=np.int32)
        if polygon_area(parent.contour_points) < 2.0:
            return SplitSeedSuggestion(None, "The selected candidate is too small to split safely.")
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        padding = 1
        origin = np.array((left - padding, top - padding), dtype=np.int32)
        shape = (int(bottom - top + 1 + 2 * padding), int(right - left + 1 + 2 * padding))
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [(points - origin).reshape((-1, 1, 2))], 1)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        maxima = (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8))) & (distance > 0)
        count, labels = cv2.connectedComponents(maxima.astype(np.uint8))
        peaks: list[tuple[float, float, float]] = []
        for label in range(1, count):
            ys, xs = np.nonzero(labels == label)
            if not len(xs):
                continue
            index = int(np.argmax(distance[ys, xs]))
            peaks.append((float(xs[index] + origin[0]), float(ys[index] + origin[1]),
                          float(distance[ys[index], xs[index]])))
        pairs = []
        for index, first in enumerate(peaks):
            for second in peaks[index + 1:]:
                separation = float(np.hypot(first[0] - second[0], first[1] - second[1]))
                if separation + 1e-6 < first[2] + second[2]:
                    continue
                score = (min(first[2], second[2]), separation, first[2] + second[2],
                         -first[1], -first[0], -second[1], -second[0])
                pairs.append((score, first, second))
        hypotheses = []
        # The distance rule remains useful for distinct lobes. It is not used to
        # reject image-supported points on opposite sides of a broad ridge.
        for _, first, second in sorted(pairs, key=lambda item: item[0], reverse=True)[:3]:
            anchors = tuple(sorted(((first[0], first[1]), (second[0], second[1])), key=lambda p: (p[1], p[0])))
            hypotheses.append(SplitSeedHypothesis(anchors, "distance"))
        hypotheses.extend(self._image_hypotheses(mask, distance, origin, prepared))
        hypotheses.sort(key=lambda h: (-h.evidence.get("image_separation", 0.0), h.anchors))
        fallback = self._axis_hypothesis(mask, origin)
        if fallback is not None:
            hypotheses.append(fallback)
        unique = []
        seen = set()
        for hypothesis in hypotheses:
            key = tuple(sorted(tuple(round(v) for v in geometry.map_point_to_prepared(p))
                               for p in hypothesis.anchors))
            if key not in seen and key[0] != key[1]:
                unique.append(hypothesis)
                seen.add(key)
            if len(unique) == 3:
                break
        if not unique:
            return SplitSeedSuggestion(None, "No distinct interior seeds could be found.")
        return SplitSeedSuggestion(unique[0].anchors, hypotheses=tuple(unique))

    @staticmethod
    def _image_hypotheses(mask, distance, origin, prepared):
        """Propose interiors around image troughs, never geometric half-masks.

        All cut/contrast constants are proposal heuristics, not save criteria.
        Luminance is the SAM representation; it is not calibrated AFM height.
        """
        geometry = prepared.geometry
        rgb = np.frombuffer(prepared.rgb_bytes, np.uint8).reshape(
            prepared.prepared_height_px, prepared.prepared_width_px, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        yy, xx = np.indices(mask.shape, dtype=np.float32)
        image = cv2.remap(gray, ((xx + origin[0] - geometry.roi_x_px) / geometry.x_scale).astype(np.float32),
                          ((yy + origin[1] - geometry.roi_y_px) / geometry.y_scale).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ys, xs = np.nonzero(mask)
        coords = np.column_stack((xs, ys)).astype(float)
        center = coords.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov((coords - center).T))
        if float(np.ptp(image[mask > 0])) < 2.0:
            return []
        hypotheses = []
        for axis in axes.T:
            if axis[np.argmax(np.abs(axis))] < 0:
                axis = -axis
            projection = (coords - center) @ axis
            low, high = float(projection.min()), float(projection.max())
            bins = np.floor(projection - low).astype(int)
            interior = distance[ys, xs] >= max(2.0, float(distance.max()) * 0.15)
            profile = np.full(int(high - low) + 1, np.nan)
            for index in range(len(profile)):
                values = image[ys[(bins == index) & interior], xs[(bins == index) & interior]]
                if len(values) >= 3:
                    profile[index] = np.median(values)
            known = np.flatnonzero(np.isfinite(profile))
            if len(known) < 10:
                continue
            profile = np.interp(np.arange(len(profile)), known, profile[known]).astype(np.float32)
            profile = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), 1.2).ravel()
            # Bright bound particles dominate per-pixel percentiles. Normalize
            # the median profile against its own robust range instead.
            profile_range = max(2.0, float(np.percentile(profile[known], 80)
                                           - np.percentile(profile[known], 20)))
            band = max(3, round(len(profile) * 0.12))
            for cut in range(max(band + 1, round(len(profile) * .25)),
                             min(len(profile) - band - 1, round(len(profile) * .75))):
                if profile[cut] > min(profile[cut - 1], profile[cut + 1]):
                    continue
                shoulders = min(float(np.median(profile[cut-band:cut-1])),
                                float(np.median(profile[cut+2:cut+band+1])))
                separation = (shoulders - float(profile[cut])) / profile_range
                if separation < 0.08:
                    continue
                cut_projection = low + cut
                groups = ((projection < cut_projection - 1), (projection > cut_projection + 1))
                anchors = []
                for side in groups:
                    part = np.zeros_like(mask)
                    part[ys[side], xs[side]] = 1
                    clearance = cv2.distanceTransform(part, cv2.DIST_L2, 5)
                    best_y, best_x = np.unravel_index(int(np.argmax(clearance)), clearance.shape)
                    if clearance[best_y, best_x] < 2:
                        break
                    anchors.append((float(best_x + origin[0]), float(best_y + origin[1])))
                if len(anchors) == 2:
                    anchors.sort(key=lambda p: (p[1], p[0]))
                    hypotheses.append(SplitSeedHypothesis(tuple(anchors), "image_trough",
                         {"image_separation": min(1.0, float(separation)), "profile_cut": float(cut_projection),
                         "axis_x": float(axis[0]), "axis_y": float(axis[1])}))
        return hypotheses

    @staticmethod
    def _axis_hypothesis(mask, origin):
        """Offer interior seeds even when a touching pair has no visible trough."""
        ys, xs = np.nonzero(mask)
        if len(xs) < 4:
            return None
        coords = np.column_stack((xs, ys)).astype(float)
        centered = coords - coords.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(centered.T))
        projection = centered @ axes[:, -1]
        anchors = []
        for side in (projection < np.median(projection), projection >= np.median(projection)):
            part = np.zeros_like(mask)
            part[ys[side], xs[side]] = 1
            clearance = cv2.distanceTransform(part, cv2.DIST_L2, 5)
            y, x = np.unravel_index(int(np.argmax(clearance)), clearance.shape)
            if clearance[y, x] <= 0:
                return None
            anchors.append((float(x + origin[0]), float(y + origin[1])))
        anchors.sort(key=lambda p: (p[1], p[0]))
        return SplitSeedHypothesis(tuple(anchors), "principal_axis")

    def validate(self, parent: SegmentationCandidate,
                 children: tuple[SegmentationCandidate, SegmentationCandidate],
                 anchors: tuple[tuple[float, float], tuple[float, float]] | None,
                 prepared: PreparedSamInput, *,
                 policy: SplitValidationPolicy) -> SplitValidationReport:
        """Check technical geometry and the manual split's prompt, size and fit to the parent."""
        geometry = prepared.geometry
        minimum_area = policy.manual_minimum_area_px
        errors = []
        for index, child in enumerate(children, 1):
            if child.job_id != parent.job_id or child.source != "sam_split":
                errors.append(f"DNAO {index} has invalid split provenance.")
            if child.area_px <= 0 or len(set(child.contour_points)) < 3 or polygon_area(child.contour_points) <= 0:
                errors.append(f"DNAO {index} has empty or degenerate geometry.")
            if any(not geometry.contains_original_point(p) for p in child.contour_points):
                errors.append(f"DNAO {index} extends outside the scan region.")
            if minimum_area is not None and child.area_px < minimum_area:
                errors.append(f"DNAO {index} is below the minimum split area.")
        if errors:
            return SplitValidationReport(tuple(errors), (), {})

        if anchors is not None:
            prompt_agreement = sum(
                (cv2.pointPolygonTest(np.asarray(child.contour_points, np.float32), anchor, False) >= 0) == (i == j)
                for i, child in enumerate(children) for j, anchor in enumerate(anchors)
            )
            if minimum_area is not None and prompt_agreement != 4:
                return SplitValidationReport(("The proposed DNAOs do not match both seed points.",), (), {})

        contours = (parent.contour_points, children[0].contour_points, children[1].contour_points)
        points = np.asarray([p for contour in contours for p in contour], np.int32)
        origin = points.min(axis=0)
        shape = tuple((points.max(axis=0) - origin + 1)[::-1])
        masks = []
        for contour in contours:
            mask = np.zeros(shape, np.uint8)
            cv2.fillPoly(mask, [np.asarray(contour, np.int32)-origin], 1)
            masks.append(mask.astype(bool))
        parent_mask, first, second = masks
        shared = first & second
        intersection = int(shared.sum())
        union = first | second
        union_area = max(1, int(union.sum()))
        parent_area = int(parent_mask.sum())
        covered_parent_area = int((union & parent_mask).sum())
        outside_parent_area = union_area - covered_parent_area
        iou = intersection / union_area
        if iou >= policy.duplicate_iou:
            errors.append("The two proposed DNAOs are duplicates or nearly identical.")
        metrics = {
            "child_iou": iou,
            "overlap_of_smaller_child": intersection / max(1, min(int(first.sum()), int(second.sum()))),
            "parent_coverage": covered_parent_area / max(1, parent_area),
            "union_excess": outside_parent_area / union_area,
        }
        if anchors is not None:
            metrics["prompt_agreement"] = float(prompt_agreement)
        if minimum_area is not None:
            shared_parent_area = int((shared & parent_mask).sum())
            first_unique_parent_area = int((first & parent_mask).sum()) - shared_parent_area
            second_unique_parent_area = int((second & parent_mask).sum()) - shared_parent_area
            minimum_parent_area = max(1, ceil(minimum_area))
            if min(first_unique_parent_area, second_unique_parent_area) < minimum_parent_area:
                errors.append("Each proposed DNAO must cover enough distinct pixels of the original candidate.")
            if outside_parent_area > parent_area:
                errors.append("The proposed DNAOs add more area outside the original candidate than it contains.")
            metrics.update(
                minimum_child_area_px=minimum_area,
                first_child_area_px=children[0].area_px,
                second_child_area_px=children[1].area_px,
                minimum_unique_parent_area_px=minimum_parent_area,
                first_child_unique_parent_area_px=first_unique_parent_area,
                second_child_unique_parent_area_px=second_unique_parent_area,
                parent_area_px=parent_area,
                outside_parent_area_px=outside_parent_area,
            )
        return SplitValidationReport(tuple(errors), (), metrics)
