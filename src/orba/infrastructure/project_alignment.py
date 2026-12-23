"""Worker-owned, existing-only project access with short atomic publication."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from collections import OrderedDict

from sqlalchemy import text

from orba.application.alignment_ports import AlignmentInput, CancellationToken, StaleAlignmentError
from orba.domain.alignment import AlignmentCollection, RigidTransform, wrap_angle
from orba.domain.segmentation import SegmentationJobStatus
from orba.infrastructure.database import create_session_factory, session_scope
from orba.infrastructure.project_database import (
    _validate_path, _validate_project_database, _create_existing_sqlite_engine, _create_existing_writable_sqlite_engine,
)
from orba.infrastructure.sqlalchemy_alignment_repository import SqlAlchemyAlignmentRepository
from orba.infrastructure.sqlalchemy_repositories import (
    SqlAlchemyImageRepository, SqlAlchemySegmentationJobRepository, SqlAlchemySegmentationCandidateRepository,
)


class ProjectAlignmentStore:
    def __init__(self, database_path: Path | str) -> None:
        self.path = Path(database_path).expanduser().resolve()

    @contextmanager
    def _session(self, *, write=False):
        _validate_path(self.path)
        engine = (_create_existing_writable_sqlite_engine if write else _create_existing_sqlite_engine)(self.path)
        try:
            _validate_project_database(engine, self.path)
            with session_scope(create_session_factory(engine)) as session:
                if write:
                    session.execute(text("BEGIN IMMEDIATE"))
                yield session
        finally:
            engine.dispose()

    def _snapshot(self, session, image_id, job_id):
        image = SqlAlchemyImageRepository(session).get(image_id)
        job = SqlAlchemySegmentationJobRepository(session).get(job_id)
        if image is None or job is None or job.image_id != image_id or job.status is not SegmentationJobStatus.COMPLETED:
            raise ValueError("Select a completed segmentation result for the current image")
        candidates = tuple(SqlAlchemySegmentationCandidateRepository(session).list_for_job(job_id))
        roi_metadata = job.settings.get("preprocessing_result", {}).get("roi")
        roi = tuple(int(roi_metadata[k]) for k in ("x", "y", "width", "height")) if roi_metadata else None
        fingerprint = sha256(json.dumps((image.content_sha256, roi,
            sorted((c.candidate_id, c.contour_points, c.source) for c in candidates)), sort_keys=True).encode()).hexdigest()
        collection = SqlAlchemyAlignmentRepository(session).get(job_id)
        return AlignmentInput(image, job_id, candidates, roi, collection, fingerprint)

    def snapshot(self, image_id, job_id) -> AlignmentInput:
        with self._session() as session:
            return self._snapshot(session, image_id, job_id)

    def publish(self, snapshot: AlignmentInput, collection: AlignmentCollection, cancel: CancellationToken,
                *, mode: str, frame: RigidTransform) -> AlignmentCollection:
        cancel.check()
        active_ids = {candidate.candidate_id for candidate in snapshot.candidates}
        if (collection.job_id != snapshot.job_id or collection.source_sha256 != snapshot.image.content_sha256
                or any(row.candidate_id not in active_ids for row in collection.alignments)):
            raise ValueError("Alignment estimates do not belong to the captured source and candidate collection")
        with self._session(write=True) as session:
            current = self._snapshot(session, snapshot.image.image_id, snapshot.job_id)
            old_generation = snapshot.collection.generation if snapshot.collection else 0
            generation = current.collection.generation if current.collection else 0
            if current.fingerprint != snapshot.fingerprint or generation != old_generation:
                raise StaleAlignmentError("Candidate collection or reference changed; alignment was not published")
            old = {a.candidate_id: a for a in current.collection.alignments} if current.collection else {}
            if mode == "reference":
                bridge = old.get(collection.reference.candidate_id)
                captured = next((a for a in snapshot.collection.alignments if a.candidate_id == collection.reference.candidate_id), None)
                if bridge is None or captured is None or bridge.revision != captured.revision:
                    raise StaleAlignmentError("Replacement reference was edited while processing; retry the change")
            repository = SqlAlchemyAlignmentRepository(session)
            repository.save_collection(collection)
            for alignment in collection.alignments:
                previous = old.get(alignment.candidate_id)
                if mode == "missing" and previous:
                    continue
                if previous:
                    target_frame = frame
                    if mode == "reference" and alignment.candidate_id == collection.reference.candidate_id:
                        # The anchor is already at its requested orientation. Applying
                        # the common delta here would rotate its manual target twice.
                        desired = RigidTransform(collection.reference.angle, reflected=collection.reference.reflected)
                        target_frame = desired.compose(RigidTransform(previous.final_angle,
                                                       reflected=previous.final_reflected).inverse())
                    alignment = alignment.preserve_orientation(previous, target_frame)
                repository.save_alignment(alignment)
            cancel.check()
            session.flush()
            result = repository.get(collection.job_id)
        return result

    def set_correction(self, image_id: str, job_id: str, candidate_id: str, correction: float,
                       *, revision: int, generation: int, reset=False, reflected: bool | None = None) -> AlignmentCollection:
        with self._session(write=True) as session:
            snapshot = self._snapshot(session, image_id, job_id)
            collection = snapshot.collection
            alignment = next((a for a in collection.alignments if a.candidate_id == candidate_id), None) if collection else None
            if alignment is None or alignment.quality == "unalignable":
                raise ValueError("Select a valid saved alignment")
            if alignment.revision != revision or collection.generation != generation:
                raise StaleAlignmentError("Alignment changed before the correction was saved; refresh and retry")
            repository = SqlAlchemyAlignmentRepository(session)
            repository.save_alignment(alignment.corrected(correction, reset=reset, reflected=reflected))
            session.flush()
            return repository.get(job_id)

    def rotate_frame(self, image_id: str, job_id: str, angle: float, *, generation: int) -> AlignmentCollection:
        frame = RigidTransform(angle)
        with self._session(write=True) as session:
            snapshot = self._snapshot(session, image_id, job_id)
            collection = snapshot.collection
            if collection is None or collection.generation != generation:
                raise StaleAlignmentError("Reference frame changed; refresh and retry")
            collection = replace(collection, generation=generation + 1,
                                 reference=replace(collection.reference, angle=wrap_angle(collection.reference.angle + frame.angle)),
                                 alignments=tuple(a.reframe(frame) for a in collection.alignments))
            repository = SqlAlchemyAlignmentRepository(session)
            repository.save_collection(collection)
            for alignment in collection.alignments:
                repository.save_alignment(alignment)
            return collection


class ProjectAlignmentService:
    """Desktop composition adapter. One decoded source and a bounded native-crop cache."""

    def __init__(self, database_path):
        from orba.infrastructure.rigid_alignment import RigidAlignmentProcessor
        self.store = ProjectAlignmentStore(database_path)
        self.processor = RigidAlignmentProcessor()
        self._crops = OrderedDict()
        self._crop_bytes = 0

    def load(self, image_id, job_id):
        from orba.application.alignment_queries import GetAlignmentCollection
        return GetAlignmentCollection(self.store).handle(image_id, job_id)

    def run(self, image_id, job_id, *, cancel, progress, **options):
        from orba.application.manage_alignment import RunAlignment
        RunAlignment(self.store, self.processor).handle(image_id, job_id, cancel=cancel, progress=progress, **options)
        return self.load(image_id, job_id)

    def correction(self, image_id, job_id, candidate_id, correction, **options):
        from orba.application.manage_alignment import SetAlignmentCorrection
        SetAlignmentCorrection(self.store).handle(image_id, job_id, candidate_id, correction, **options)
        return self.load(image_id, job_id)

    def rotate_frame(self, image_id, job_id, angle, **options):
        from orba.application.manage_alignment import RotateAlignmentFrame
        RotateAlignmentFrame(self.store).handle(image_id, job_id, angle, **options)
        return self.load(image_id, job_id)

    def _crop(self, snapshot, candidate, source):
        from orba.application.alignment_ports import AlignmentSettings
        from orba.infrastructure.candidate_crops import prepare_crop
        key = (snapshot.fingerprint, candidate.candidate_id)
        if key in self._crops:
            self._crops.move_to_end(key)
            return self._crops[key][0]
        settings = AlignmentSettings(**snapshot.collection.settings)
        crop = prepare_crop(source, candidate.candidate_id, candidate.contour_points,
                            tuple(c.contour_points for c in snapshot.candidates if c != candidate), snapshot.roi, settings)
        size = sum(a.nbytes for a in (crop.mask, crop.valid, crop.texture, crop.texture_support, crop.bright, crop.display))
        while self._crops and self._crop_bytes + size > 16 * 1024 * 1024:
            _, (old_crop, old_size) = self._crops.popitem(last=False)
            self._crop_bytes -= old_size
        if size <= 16 * 1024 * 1024:
            self._crops[key] = (crop, size)
            self._crop_bytes += size
        return crop

    def render(self, snapshot, ids, cancel, update, *, selected_id=None):
        from orba.infrastructure.candidate_crops import load_source
        from orba.infrastructure.rigid_alignment import render_thumbnail
        if snapshot.collection is None:
            return
        identity = (snapshot.image.image_id, snapshot.image.content_sha256)
        cached = self.processor.source if self.processor.source_identity == identity else None
        source = load_source(snapshot.image, cancel, cached)
        self.processor.decode_count += int(cached is None)
        self.processor.source, self.processor.source_identity = source, identity
        alignments = {a.candidate_id: a for a in snapshot.collection.alignments}
        for candidate in snapshot.candidates:
            if candidate.candidate_id not in ids or candidate.candidate_id not in alignments:
                continue
            cancel.check()
            row = alignments[candidate.candidate_id]
            if row.quality == "unalignable":
                continue
            crop = self._crop(snapshot, candidate, source)
            thumbnail = render_thumbnail(crop, row, snapshot.collection.canvas_size)
            original = render_thumbnail(crop, row, snapshot.collection.canvas_size, original=True) if candidate.candidate_id == selected_id else None
            if candidate.candidate_id == selected_id:
                # One immutable, untransformed display tile; never a chain of edits.
                base_row = replace(row, automatic_angle=0, manual_correction=0, translation=(0, 0),
                                   automatic_reflected=False, manual_reflection_override=None)
                base = render_thumbnail(crop, base_row, snapshot.collection.canvas_size, size=384)
                update(("base", candidate.candidate_id, row.revision, snapshot.collection.canvas_size, base))
            update(("image", candidate.candidate_id, row.revision, thumbnail, original))
