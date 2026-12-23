"""Small mutations of an existing completed job's candidate collection."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json

from orba.domain.repositories import (
    ImageRepository, SegmentationCandidateRepository, SegmentationJobRepository,
)
from orba.domain.images import RegisteredImage, new_id, utc_now
from orba.domain.segmentation import SegmentationCandidate, SegmentationJob, SegmentationJobStatus, polygon_area


POINT_CANDIDATE_SOURCE = "sam_points"
BOX_CANDIDATE_SOURCE = "sam_box"
POINT_METADATA_KEY = "point_prompt_candidates"
CORRECTION_METADATA_KEY = "candidate_corrections_v1"


def candidate_collection_fingerprint(candidates: list[SegmentationCandidate] | tuple[SegmentationCandidate, ...]) -> str:
    payload = [
        {
            "candidate_id": candidate.candidate_id,
            "job_id": candidate.job_id,
            "contour": candidate.contour_points,
            "confidence": candidate.confidence,
            "source": candidate.source,
            "area_px": candidate.area_px,
            "created_at": candidate.created_at.isoformat(),
        }
        for candidate in sorted(candidates, key=lambda item: item.candidate_id)
    ]
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ManageSegmentationCandidates:
    def __init__(self, images: ImageRepository, jobs: SegmentationJobRepository,
                 candidates: SegmentationCandidateRepository) -> None:
        self._images = images
        self._jobs = jobs
        self._candidates = candidates

    def _job(self, image_id: str, job_id: str) -> tuple[RegisteredImage, SegmentationJob]:
        job = self._jobs.get(job_id)
        image = self._images.get(image_id)
        if image is None or job is None or job.image_id != image_id:
            raise ValueError("The image or segmentation job no longer exists")
        if job.status is not SegmentationJobStatus.COMPLETED:
            raise ValueError("Candidates can only be changed in a completed job")
        return image, job

    def add(self, image_id: str, candidate: SegmentationCandidate,
            prompt_metadata: dict[str, object]) -> str | None:
        image, job = self._job(image_id, candidate.job_id)
        if candidate.source not in (POINT_CANDIDATE_SOURCE, BOX_CANDIDATE_SOURCE):
            raise ValueError("Only prompted candidates can be added interactively")
        if candidate.area_px <= 0 or polygon_area(candidate.contour_points) <= 0 or any(
            x >= image.width_px or y >= image.height_px for x, y in candidate.contour_points
        ):
            raise ValueError("Candidate geometry is outside the image or empty")
        existing = self._candidates.get(candidate.candidate_id)
        if existing is not None:
            if existing != candidate:
                raise ValueError("Candidate ID is already in use")
            return None
        settings = deepcopy(job.settings)
        if candidate.source == POINT_CANDIDATE_SOURCE:
            metadata = settings.setdefault(POINT_METADATA_KEY, {})
            metadata[candidate.candidate_id] = deepcopy(prompt_metadata)
        corrections = settings.setdefault(CORRECTION_METADATA_KEY, {})
        corrections[candidate.candidate_id] = {
            **deepcopy(prompt_metadata),
            "correction_id": candidate.candidate_id,
            "operation": "add",
            "candidate_id": candidate.candidate_id,
            "accepted_at": utc_now().isoformat(),
        }
        self._candidates.add_many([candidate])
        self._jobs.update(job.with_settings(settings).with_visualization_path(None))
        return job.visualization_path

    def remove(self, image_id: str, job_id: str, candidate_id: str) -> str | None:
        _, job = self._job(image_id, job_id)
        candidate = self._candidates.get(candidate_id)
        if candidate is None:
            return None
        if candidate.job_id != job_id:
            raise ValueError("Candidate does not belong to this segmentation job")
        self._candidates.remove(job_id, candidate_id)
        settings = deepcopy(job.settings)
        metadata = settings.get(POINT_METADATA_KEY, {})
        metadata.pop(candidate_id, None)
        if not metadata:
            settings.pop(POINT_METADATA_KEY, None)
        self._jobs.update(job.with_settings(settings).with_visualization_path(None))
        return job.visualization_path

    def replace_with_split(
        self,
        image_id: str,
        job_id: str,
        parent: SegmentationCandidate,
        children: tuple[SegmentationCandidate, SegmentationCandidate],
        *,
        expected_collection_fingerprint: str,
        correction_metadata: dict[str, object],
    ) -> str | None:
        image, job = self._job(image_id, job_id)
        existing = self._candidates.list_for_job(job_id)
        if candidate_collection_fingerprint(existing) != expected_collection_fingerprint:
            raise ValueError("The candidate collection changed while the split was being reviewed")
        stored_parent = self._candidates.get(parent.candidate_id)
        if stored_parent != parent or parent.job_id != job_id:
            raise ValueError("The selected candidate changed while the split was being reviewed")
        if len(children) != 2 or children[0].candidate_id == children[1].candidate_id:
            raise ValueError("A split requires two distinct candidates")
        existing_ids = {candidate.candidate_id for candidate in existing}
        for child in children:
            if child.job_id != job_id or child.source != "sam_split":
                raise ValueError("Split candidates have invalid ownership or provenance")
            if child.candidate_id in existing_ids:
                raise ValueError("A split candidate ID is already in use")
            if child.area_px <= 0 or polygon_area(child.contour_points) <= 0 or any(
                x < 0 or y < 0 or x >= image.width_px or y >= image.height_px
                for x, y in child.contour_points
            ):
                raise ValueError("Split candidate geometry is outside the image or empty")

        settings = deepcopy(job.settings)
        point_metadata = settings.get(POINT_METADATA_KEY, {})
        point_metadata.pop(parent.candidate_id, None)
        if not point_metadata:
            settings.pop(POINT_METADATA_KEY, None)
        corrections = settings.setdefault(CORRECTION_METADATA_KEY, {})
        correction_id = new_id()
        corrections[correction_id] = {
            **deepcopy(correction_metadata),
            "correction_id": correction_id,
            "operation": "split",
            "accepted_at": utc_now().isoformat(),
            "parent": {
                "candidate_id": parent.candidate_id,
                "job_id": parent.job_id,
                "contour_points": [list(point) for point in parent.contour_points],
                "confidence": parent.confidence,
                "source": parent.source,
                "area_px": parent.area_px,
                "created_at": parent.created_at.isoformat(),
            },
            "child_candidate_ids": [child.candidate_id for child in children],
        }
        self._candidates.add_many(list(children))
        if not self._candidates.remove(job_id, parent.candidate_id):
            raise ValueError("The selected candidate no longer exists")
        self._jobs.update(job.with_settings(settings).with_visualization_path(None))
        return job.visualization_path
