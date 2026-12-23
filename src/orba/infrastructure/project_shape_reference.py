"""Existing-project access with short, revision-checked shape/map publication."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import logging
from pathlib import Path
import os

from sqlalchemy import delete, select

from orba.application.alignment_ports import AlignmentInput, CancellationToken
from orba.application.average_shape_ports import ShapeComputation, StaleShapeReferenceError
from orba.application.manage_average_shape import GenerateAverageShape, exact_quarter_turn, reference_suggestion
from orba.application.manage_binding_sites import validate_sites
from orba.application.shape_reference_queries import fingerprint, source_manifest
from orba.domain.average_shape import AverageShapeSettings
from orba.domain.binding_sites import BindingSiteMap
from orba.domain.images import utc_now
from orba.infrastructure.mask_shape_averaging import MaskOccupancyShapeProcessor, rotate_computation
from orba.infrastructure.orm_models import AverageShapeRecord, BindingSiteMapRecord, RegisteredImageRecord, SegmentationJobRecord
from orba.infrastructure.project_alignment import ProjectAlignmentStore
from orba.infrastructure.candidate_crops import _source_signature
from orba.infrastructure.reference_image_overlay import ReferenceOverlayPreparer
from orba.infrastructure.shape_reference_artifacts import cleanup_artifact, read_artifact, write_artifact
from orba.infrastructure.sqlalchemy_shape_reference_repository import SqlAlchemyShapeReferenceRepository

logger = logging.getLogger(__name__)


def verify_source(image, cancel=None, *, cached_signature=None):
    cancel = cancel or CancellationToken()
    try:
        digest = sha256()
        with Path(image.original_path).open("rb") as stream:
            captured = _source_signature(os.fstat(stream.fileno()))
            if captured == cached_signature:
                if captured != _source_signature(os.stat(image.original_path)):
                    raise ValueError("Source changed during verification; saved reference retained")
                cancel.check()
                return captured
            while chunk := stream.read(1024 * 1024):
                cancel.check()
                digest.update(chunk)
            if captured != _source_signature(os.stat(image.original_path)) or captured != _source_signature(os.fstat(stream.fileno())):
                raise ValueError("Source changed during verification; saved reference retained")
        if digest.hexdigest() != image.content_sha256:
            raise ValueError("Source image changed since registration; saved reference retained")
        return captured
    except OSError as error:
        raise ValueError("Source image is missing or unreadable; saved reference retained") from error


@dataclass(frozen=True)
class ShapeReferenceState:
    snapshot: AlignmentInput
    definition: BindingSiteMap
    computation: ShapeComputation | None
    manifest: dict
    outdated: bool
    artifact_error: str | None = None
    source_error: str | None = None
    cleanup_warnings: tuple[str, ...] = ()


class ProjectShapeReferenceStore(ProjectAlignmentStore):
    def __init__(self, database_path, artifact_root):
        super().__init__(database_path)
        self.artifact_root = Path(artifact_root).expanduser().resolve()
        self.cleanup_warnings = []
        self._verified_source = None
        self._source_revision = 0

    def invalidate_source(self):
        self._source_revision += 1
        self._verified_source = None

    def load(self, image_id, job_id, *, reuse_source=False):
        with self._session() as session:
            snapshot = self._snapshot(session, image_id, job_id)
            repository = SqlAlchemyShapeReferenceRepository(session)
            definition = repository.get_map(job_id) or BindingSiteMap.empty(job_id)
            stored = repository.get_shape(definition.shape_id) if definition.shape_id else None
        manifest = source_manifest(snapshot, definition)
        computation, artifact_error, source_error = None, None, None
        if stored:
            shape, path, digest = stored
            try:
                computation = ShapeComputation(shape, read_artifact(self.artifact_root, shape, path, digest))
            except ValueError as error:
                artifact_error = str(error)
        try:
            identity = (snapshot.image.original_path, snapshot.image.content_sha256)
            revision = self._source_revision
            cached = self._verified_source
            signature = verify_source(snapshot.image, cached_signature=(cached[1] if reuse_source and cached
                                      and cached[0] == identity else None))
            if reuse_source and revision == self._source_revision:
                self._verified_source = (identity, signature)
        except ValueError as error:
            self._verified_source = None
            source_error = str(error)
        outdated = bool(stored and stored[0].geometry_fingerprint != fingerprint(manifest["geometry"]))
        return ShapeReferenceState(snapshot, definition, computation, manifest, outdated, artifact_error, source_error,
                                   tuple(self.cleanup_warnings))

    def saved_references(self, image_id):
        with self._session() as session:
            return tuple(session.execute(select(BindingSiteMapRecord.job_id, BindingSiteMapRecord.updated_at)
                .join(SegmentationJobRecord, SegmentationJobRecord.job_id == BindingSiteMapRecord.job_id)
                .where(SegmentationJobRecord.image_id == image_id).order_by(BindingSiteMapRecord.updated_at.desc())).all())

    def protected_export_paths(self):
        with self._session() as session:
            sources = tuple(session.scalars(select(RegisteredImageRecord.original_path)).all())
        return (str(self.path), *sources)

    def save(self, image_id, definition, *, expected_revision, computation=None, cancel=None):
        cancel = cancel or CancellationToken()
        AverageShapeSettings(definition.threshold)
        new_artifact = None
        old_shape = None
        committed = False
        try:
            if computation:
                if computation.shape.job_id != definition.job_id or definition.shape_id != computation.shape.shape_id:
                    raise ValueError("Shape/map ownership differs")
                if computation.shape.geometry_fingerprint != fingerprint(computation.shape.manifest["geometry"]):
                    raise ValueError("Shape geometry fingerprint is inconsistent")
                validate_sites(definition, computation.raster)
                cancel.check()
                new_artifact = write_artifact(self.artifact_root, computation)
                verify_source(self.snapshot(image_id, definition.job_id).image, cancel)
            with self._session(write=True) as session:
                snapshot = self._snapshot(session, image_id, definition.job_id)
                repository = SqlAlchemyShapeReferenceRepository(session)
                previous = repository.get_map(definition.job_id)
                actual_revision = previous.revision if previous else 0
                if actual_revision != expected_revision or (previous and previous.map_id != definition.map_id):
                    raise StaleShapeReferenceError("Saved site map changed; reload before saving")
                if computation:
                    current = source_manifest(snapshot, definition)
                    if fingerprint(current["geometry"]) != computation.shape.geometry_fingerprint:
                        raise StaleShapeReferenceError("Shape inputs changed during generation/review; recalculate before adopting")
                    if previous and previous.shape_id and not definition.review.get("reviewed"):
                        raise ValueError("Explicit site-position review is required before replacing the reference")
                    if previous and previous.shape_id:
                        old_shape = repository.get_shape(previous.shape_id)[0]
                    repository.add_shape(computation.shape, *new_artifact)
                elif definition.shape_id:
                    if previous is None or previous.shape_id != definition.shape_id:
                        raise StaleShapeReferenceError("Accepted reference changed; reload before saving")
                    shape, path, digest = repository.get_shape(definition.shape_id)
                    validate_sites(definition, read_artifact(self.artifact_root, shape, path, digest))
                elif previous and previous.shape_id:
                    raise ValueError("A saved reference cannot be silently removed")
                result = replace(definition, revision=actual_revision+1, updated_at=utc_now().isoformat())
                repository.save_map(result)
                if old_shape:
                    session.execute(delete(AverageShapeRecord).where(AverageShapeRecord.shape_id == old_shape.shape_id))
                cancel.check()
            committed = True
        finally:
            if new_artifact and not committed:
                self._cleanup(computation.shape)
        if old_shape:
            self._cleanup(old_shape)
        return result

    def _cleanup(self, shape):
        try:
            cleanup_artifact(self.artifact_root, shape.job_id, shape.shape_id)
        except (OSError, ValueError):
            self.cleanup_warnings.append(f"Unreferenced shape artifact could not be removed: {shape.shape_id}")
            logger.warning("Unreferenced shape artifact could not be removed: %s", shape.shape_id, exc_info=True)


class ProjectShapeReferenceService:
    def __init__(self, database_path, artifact_root):
        self.store = ProjectShapeReferenceStore(database_path, artifact_root)
        self.processor = MaskOccupancyShapeProcessor()
        self.overlay_preparer = ReferenceOverlayPreparer()

    def load(self, image_id, job_id):
        return self.store.load(image_id, job_id)

    def load_display(self, image_id, job_id):
        """Watcher-backed desktop refresh; scientific save/export checks remain fresh."""
        return self.store.load(image_id, job_id, reuse_source=True)

    def invalidate_source(self):
        self.store.invalidate_source()
        self.overlay_preparer.invalidate()

    def generate(self, image_id, definition, cancel, progress):
        return GenerateAverageShape(self.store, self.processor).handle(image_id, definition, cancel=cancel, progress=progress)

    def save(self, image_id, definition, **options):
        committed = self.store.save(image_id, definition, **options)
        state = self.load(image_id, definition.job_id)
        def ordered(definition):
            return replace(definition, sites=tuple(sorted(definition.sites, key=lambda site: site.site_id)))
        if ordered(state.definition) != ordered(committed):
            raise StaleShapeReferenceError("Changes were saved, but the map changed again before acknowledgement; reload before recalculating")
        return state

    def rotation(self, state):
        if not state.computation:
            return None
        return exact_quarter_turn(state.computation.shape.manifest, state.manifest)

    def rotate(self, state, turns):
        return rotate_computation(state.computation, turns, state.manifest)

    def suggestion(self, state, computation):
        suggestion = reference_suggestion(state.computation.shape.manifest, computation.shape.manifest) if state.computation else None
        if suggestion and any(abs(value) > 1e-8 for value in (
                suggestion[0].angle, suggestion[0].x, suggestion[0].y, suggestion[0].reflected)):
            return suggestion
        return None
