from __future__ import annotations

import json
from dataclasses import asdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from orba.domain.alignment import AlignmentCollection, CandidateAlignment, ReferenceSnapshot
from orba.domain.images import utc_now
from orba.infrastructure.orm_models import AlignmentCollectionRecord, CandidateAlignmentRecord


class SqlAlchemyAlignmentRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, job_id: str) -> AlignmentCollection | None:
        record = self.session.get(AlignmentCollectionRecord, job_id)
        if record is None:
            return None
        reference = json.loads(record.reference_json)
        reference["contour"] = tuple(tuple(p) for p in reference["contour"])
        reference["center"] = tuple(reference["center"])
        reference["excluded_contours"] = tuple(tuple(tuple(p) for p in c) for c in reference["excluded_contours"])
        if reference["roi"] is not None:
            reference["roi"] = tuple(reference["roi"])
        rows = self.session.scalars(select(CandidateAlignmentRecord).where(
            CandidateAlignmentRecord.job_id == job_id).order_by(CandidateAlignmentRecord.candidate_id)).all()
        return AlignmentCollection(record.job_id, record.source_sha256, record.generation,
                                   record.algorithm_version, json.loads(record.settings_json),
                                   ReferenceSnapshot(**reference), record.reference_mode, record.canvas_size,
                                   tuple(self._alignment(row) for row in rows))

    @staticmethod
    def _alignment(record: CandidateAlignmentRecord) -> CandidateAlignment:
        diagnostic = json.loads(record.diagnostics_json)
        diagnostic["reasons"] = tuple(diagnostic["reasons"])
        return CandidateAlignment(record.candidate_id, record.job_id, (record.center_x, record.center_y),
                                  record.automatic_angle, (record.translation_x, record.translation_y),
                                  record.manual_correction, record.manual_override, record.quality,
                                  automatic_reflected=record.automatic_reflected,
                                  manual_reflection_override=record.manual_reflection_override,
                                  revision=record.revision, **diagnostic)

    def save_collection(self, collection: AlignmentCollection) -> None:
        record = self.session.get(AlignmentCollectionRecord, collection.job_id)
        now = utc_now().isoformat()
        if record is None:
            record = AlignmentCollectionRecord(job_id=collection.job_id, created_at=now)
            self.session.add(record)
        record.source_sha256 = collection.source_sha256
        record.generation = collection.generation
        record.algorithm_version = collection.algorithm_version
        record.settings_json = json.dumps(collection.settings, sort_keys=True, allow_nan=False)
        record.reference_json = json.dumps(asdict(collection.reference), allow_nan=False)
        record.reference_mode = collection.reference_mode
        record.canvas_size = collection.canvas_size
        record.updated_at = now
        # The collection FK must exist before individual transforms are flushed.
        self.session.flush()

    def save_alignment(self, alignment: CandidateAlignment) -> None:
        record = self.session.get(CandidateAlignmentRecord, alignment.candidate_id)
        now = utc_now().isoformat()
        if record is None:
            record = CandidateAlignmentRecord(candidate_id=alignment.candidate_id, job_id=alignment.job_id, created_at=now)
            self.session.add(record)
        record.center_x, record.center_y = alignment.center
        record.automatic_angle = alignment.automatic_angle
        record.translation_x, record.translation_y = alignment.translation
        record.manual_correction = alignment.manual_correction
        record.manual_override = alignment.manual_override
        record.automatic_reflected = alignment.automatic_reflected
        record.manual_reflection_override = alignment.manual_reflection_override
        record.quality = alignment.quality.value
        fields = ("geometry_score", "texture_score", "bright_score", "score", "overlap", "anisotropy",
                  "alternative_angle", "margin", "reasons", "alternative_reflected", "reflection_margin")
        record.diagnostics_json = json.dumps({name: getattr(alignment, name) for name in fields}, allow_nan=False)
        record.revision = alignment.revision
        record.updated_at = now
