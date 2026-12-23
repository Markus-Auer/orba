from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from orba.domain.images import RegisteredImage
from orba.domain.segmentation import (SegmentationCandidate, SegmentationJob, SegmentationJobStatus,)
from orba.infrastructure.orm_models import (RegisteredImageRecord, SegmentationCandidateRecord, SegmentationJobRecord,)
from orba.infrastructure.conversion_utils import ConversionUtils


class SqlAlchemyImageRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, image: RegisteredImage) -> None:
        self._session.add(ConversionUtils._image_to_record(image))

    def find_by_original_path(self, original_path: str) -> RegisteredImage | None:
        record = self._session.scalar(
            select(RegisteredImageRecord).where(
                RegisteredImageRecord.original_path == original_path
            ).limit(1)
        )
        if record is None:
            return None
        return ConversionUtils._record_to_image(record)

    def find_by_content_sha256(self, content_sha256: str) -> RegisteredImage | None:
        record = self._session.scalar(
            select(RegisteredImageRecord).where(
                RegisteredImageRecord.content_sha256 == content_sha256
            ).limit(1)
        )
        if record is None:
            return None
        return ConversionUtils._record_to_image(record)

    def get(self, image_id: str) -> RegisteredImage | None:
        record = self._session.get(RegisteredImageRecord, image_id)

        if record is None:
            return None
        
        return ConversionUtils._record_to_image(record)

    def list(self) -> list[RegisteredImage]:
        records = self._session.scalars(
            select(RegisteredImageRecord).order_by(
                RegisteredImageRecord.registered_at,
                RegisteredImageRecord.image_id,
            )
        ).all()
        return [ConversionUtils._record_to_image(record) for record in records]

    def update_original_path(self, image_id: str, new_path: str) -> None:
        if not new_path:
            raise ValueError("original_path is required")
        record = self._session.get(RegisteredImageRecord, image_id)
        if record is None:
            raise ValueError(f"Registered image not found: {image_id}")
        record.original_path = new_path

    def remove(self, image_id: str) -> bool:
        record = self._session.get(RegisteredImageRecord, image_id)
        if record is None:
            return False
        self._session.delete(record)
        return True


class SqlAlchemySegmentationJobRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, job: SegmentationJob) -> None:
        self._session.add(ConversionUtils._job_to_record(job))

    def get(self, job_id: str) -> SegmentationJob | None:
        record = self._session.get(SegmentationJobRecord, job_id)

        if record is None:
            return None
        
        return ConversionUtils._record_to_job(record)

    def list_for_image(self, image_id: str) -> list[SegmentationJob]:
        records = self._session.scalars(
            select(SegmentationJobRecord)
            .where(SegmentationJobRecord.image_id == image_id)
            .order_by(
                SegmentationJobRecord.created_at,
                SegmentationJobRecord.job_id,
            )
        ).all()

        return [ConversionUtils._record_to_job(record) for record in records]

    def update(self, job: SegmentationJob) -> None:
        record = self._session.get(SegmentationJobRecord, job.job_id)

        if record is None:
            raise ValueError(f"Segmentation job not found: {job.job_id}")
        
        record.status = job.status.value
        record.started_at = ConversionUtils._datetime_to_text(job.started_at)
        record.completed_at = ConversionUtils._datetime_to_text(job.completed_at)
        record.error_message = job.error_message
        record.settings_json = json.dumps(job.settings or {}, sort_keys=True)
        record.visualization_path = job.visualization_path


class SqlAlchemySegmentationCandidateRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get(self, candidate_id: str) -> SegmentationCandidate | None:
        record = self._session.get(SegmentationCandidateRecord, candidate_id)
        return ConversionUtils._record_to_candidate(record) if record else None

    def remove(self, job_id: str, candidate_id: str) -> bool:
        record = self._session.get(SegmentationCandidateRecord, candidate_id)
        if record is None:
            return False
        if record.job_id != job_id:
            raise ValueError("Candidate does not belong to this segmentation job")
        self._session.delete(record)
        return True

    def add_many(self, candidates: list[SegmentationCandidate]) -> None:
        self._session.add_all(ConversionUtils._candidate_to_record(candidate) for candidate in candidates)

    def list_for_job(self, job_id: str) -> list[SegmentationCandidate]:
        records = self._session.scalars(
            select(SegmentationCandidateRecord)
            .where(SegmentationCandidateRecord.job_id == job_id)
            .order_by(
                SegmentationCandidateRecord.created_at,
                SegmentationCandidateRecord.candidate_id,
            )
        ).all()
        return [ConversionUtils._record_to_candidate(record) for record in records]
