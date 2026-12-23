from __future__ import annotations

import json
from datetime import datetime

from orba.domain.images import RegisteredImage
from orba.domain.segmentation import (SegmentationCandidate, SegmentationJob, SegmentationJobStatus,)
from orba.infrastructure.orm_models import (RegisteredImageRecord, SegmentationCandidateRecord, SegmentationJobRecord,)


class ConversionUtils:
    @staticmethod
    def _image_to_record(image: RegisteredImage) -> RegisteredImageRecord:
        return RegisteredImageRecord(
            image_id=image.image_id,
            original_path=image.original_path,
            display_name=image.display_name,
            content_sha256=image.content_sha256,
            file_size_bytes=image.file_size_bytes,
            width_px=image.width_px,
            height_px=image.height_px,
            image_format=image.image_format,
            registered_at=ConversionUtils._datetime_to_text(image.registered_at),
        )

    @staticmethod
    def _record_to_image(record: RegisteredImageRecord) -> RegisteredImage:
        return RegisteredImage(
            image_id=record.image_id,
            original_path=record.original_path,
            display_name=record.display_name,
            content_sha256=record.content_sha256,
            file_size_bytes=record.file_size_bytes,
            width_px=record.width_px,
            height_px=record.height_px,
            image_format=record.image_format,
            registered_at=ConversionUtils._text_to_datetime(record.registered_at),
        )

    @staticmethod
    def _job_to_record(job: SegmentationJob) -> SegmentationJobRecord:
        return SegmentationJobRecord(
            job_id=job.job_id,
            image_id=job.image_id,
            strategy_name=job.strategy_name,
            status=job.status.value,
            created_at=ConversionUtils._datetime_to_text(job.created_at),
            started_at=ConversionUtils._datetime_to_text(job.started_at),
            completed_at=ConversionUtils._datetime_to_text(job.completed_at),
            error_message=job.error_message,
            settings_json=json.dumps(job.settings or {}, sort_keys=True),
            visualization_path=job.visualization_path,
        )

    @staticmethod
    def _record_to_job(record: SegmentationJobRecord) -> SegmentationJob:
        return SegmentationJob(
            job_id=record.job_id,
            image_id=record.image_id,
            strategy_name=record.strategy_name,
            status=SegmentationJobStatus(record.status),
            created_at=ConversionUtils._text_to_datetime(record.created_at),
            started_at=ConversionUtils._text_to_datetime(record.started_at),
            completed_at=ConversionUtils._text_to_datetime(record.completed_at),
            error_message=record.error_message,
            settings=json.loads(record.settings_json),
            visualization_path=record.visualization_path,
        )

    @staticmethod
    def _candidate_to_record(candidate: SegmentationCandidate) -> SegmentationCandidateRecord:
        return SegmentationCandidateRecord(
            candidate_id=candidate.candidate_id,
            job_id=candidate.job_id,
            contour_json=json.dumps(candidate.contour_points),
            confidence=candidate.confidence,
            source=candidate.source,
            area_px=candidate.area_px,
            created_at=ConversionUtils._datetime_to_text(candidate.created_at),
        )

    @staticmethod
    def _record_to_candidate(record: SegmentationCandidateRecord) -> SegmentationCandidate:
        return SegmentationCandidate(
            candidate_id=record.candidate_id,
            job_id=record.job_id,
            contour_points=tuple((int(x), int(y)) for x, y in json.loads(record.contour_json)),
            confidence=record.confidence,
            source=record.source,
            area_px=record.area_px,
            created_at=ConversionUtils._text_to_datetime(record.created_at),
        )
    
    @staticmethod
    def _datetime_to_text(value: datetime | None) -> str | None:
        if value is None:
            return None
        return value.isoformat()

    @staticmethod
    def _text_to_datetime(value: str | None) -> datetime | None:
        if value is None:
            return None
        return datetime.fromisoformat(value)
