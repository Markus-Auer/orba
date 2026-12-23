"""Short worker-owned transactions, immutable runs, and independent reviews."""
from dataclasses import dataclass
import logging
import json

from sqlalchemy import select, text

from orba.application.alignment_ports import CancellationToken
from orba.application.manage_protein_analysis import RunProteinAnalysis, set_manual_presence
from orba.application.protein_analysis_ports import ProteinAnalysisInput, StaleProteinAnalysisError
from orba.application.protein_analysis_queries import frame_identity, protein_manifest, resolve_run_source
from orba.application.alignment_serialization import frozen_frame
from orba.application.shape_reference_queries import fingerprint, source_manifest
from orba.domain.images import utc_now
from orba.domain.protein_analysis import supported_recipe, ManualParticleMatrix, ManualAssessment, ProteinAnalysisRun, ProteinAnalysisSettings
from orba.infrastructure.project_alignment import ProjectAlignmentStore
from orba.infrastructure.candidate_crops import SourceRepresentation, inspect_source
from orba.infrastructure.sqlalchemy_repositories import SqlAlchemyImageRepository
from orba.infrastructure.project_shape_reference import verify_source
from orba.infrastructure.protein_analysis_artifacts import write_reference, read_reference, cleanup_reference
from orba.infrastructure.protein_detection import NativeProteinAnalysisProcessor
from orba.infrastructure.sqlalchemy_protein_analysis_repository import SqlAlchemyProteinAnalysisRepository
from orba.infrastructure.sqlalchemy_shape_reference_repository import SqlAlchemyShapeReferenceRepository
from orba.infrastructure.shape_reference_artifacts import read_artifact
from orba.infrastructure.orm_models import (
    ProteinAnalysisRunRecord, ProteinSiteAssessmentRecord, ProteinOrientationReviewRecord, RegisteredImageRecord,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProteinAnalysisState:
    runs: tuple
    run: ProteinAnalysisRun | None
    currentness: str
    source_error: str | None
    reference_error: str | None
    prerequisite_error: str | None
    reference_outdated: bool = False
    source_info: SourceRepresentation | None = None
    source_path: str | None = None
    manual_matrix: ManualParticleMatrix | None = None


class ProjectProteinAnalysisStore(ProjectAlignmentStore):
    def __init__(self, database_path, artifact_root):
        super().__init__(database_path)
        from pathlib import Path
        self.artifact_root = Path(artifact_root).expanduser().resolve()
        self._source_info = None
        self._source_revision = 0

    def invalidate_source(self):
        # Called by the desktop file watcher; an in-flight load cannot restore
        # a cache entry invalidated after it began.
        self._source_revision += 1
        self._source_info = None

    def _geometry_inputs(self, session, image_id, job_id):
        alignment = self._snapshot(session, image_id, job_id)
        repo = SqlAlchemyShapeReferenceRepository(session)
        definition = repo.get_map(job_id)
        if definition is None or not definition.shape_id or not definition.sites:
            raise ValueError("Save an accepted shape and at least one binding site for this segmentation job")
        shape, path, digest = repo.get_shape(definition.shape_id)
        if alignment.collection is None or alignment.collection.source_sha256 != alignment.image.content_sha256:
            raise ValueError("Save alignments matching the registered source first")
        if not any(a.quality != "unalignable" for a in alignment.collection.alignments):
            raise ValueError("No usable saved alignments")
        frozen = shape.manifest["provenance"]["collection"]
        old_reference = frozen["reference"] if frozen else None
        old_frame = frozen_frame(frozen["source_sha256"], old_reference) if frozen else None
        if fingerprint(frame_identity(alignment.collection)) != fingerprint(old_frame):
            raise ValueError("Alignment frame changed; reconcile and save Shape & Binding Sites before analysis")
        if (shape.manifest["geometry"]["source_sha256"] != alignment.image.content_sha256
                or shape.manifest["geometry"]["roi"] != (list(alignment.roi) if alignment.roi else None)):
            raise ValueError("Accepted reference source or ROI differs")
        outdated = shape.geometry_fingerprint != fingerprint(source_manifest(alignment, definition)["geometry"])
        return alignment, definition, shape, path, digest, outdated

    def _inputs(self, session, image_id, job_id, settings):
        alignment, definition, shape, path, digest, outdated = self._geometry_inputs(session, image_id, job_id)
        manifest = protein_manifest(alignment, definition, shape, digest, settings)
        return alignment, definition, shape, path, digest, manifest, outdated

    def capture(self, image_id, job_id, settings, *, acknowledge_outdated=False, cancel=None,
                rendered_luminance_acknowledged=None):
        cancel = cancel or CancellationToken()
        cancel.check()
        with self._session() as session:
            session.execute(text("BEGIN"))
            alignment, definition, shape, path, digest, manifest, outdated = self._inputs(session, image_id, job_id, settings)
            raster = read_artifact(self.artifact_root, shape, path, digest)
            rows = SqlAlchemyProteinAnalysisRepository(session).list_for_job(job_id)
        if outdated and not acknowledge_outdated:
            raise ValueError("Accepted reference is outdated in an unchanged frame; explicit acknowledgement required")
        verify_source(alignment.image, cancel)
        manifest["reference_outdated_at_run"] = outdated
        manifest["outdated_reference_acknowledged"] = bool(outdated and acknowledge_outdated)
        if rendered_luminance_acknowledged is not None:
            manifest["desktop_rendered_luminance_acknowledged"] = bool(rendered_luminance_acknowledged)
        return ProteinAnalysisInput(alignment, definition, raster, manifest, manifest["input_fingerprint"],
                                    rows[0][0] if rows else None)

    def publish(self, snapshot, run, cancel):
        cancel.check()
        if (run.input_fingerprint != snapshot.input_fingerprint or run.job_id != snapshot.alignment.job_id
                or run.image_id != snapshot.alignment.image.image_id or fingerprint(run.manifest) != fingerprint(snapshot.manifest)):
            raise ValueError("Protein results do not belong to the captured input")
        expected_candidates = {c.candidate_id for c in snapshot.alignment.candidates}
        expected_sites = {s.site_id for s in snapshot.definition.sites}
        if (len(run.candidates) != len(expected_candidates)
                or {c.candidate_id for c in run.candidates} != expected_candidates
                or any(len(c.measurements) != len(expected_sites) or {m.site_id for m in c.measurements} != expected_sites
                       for c in run.candidates)):
            raise ValueError("Incomplete candidate/site result matrix")
        digest = write_reference(self.artifact_root, run.job_id, run.analysis_id, snapshot.raster)
        committed = False
        try:
            verify_source(snapshot.alignment.image, cancel)
            with self._session(write=True) as session:
                *_, manifest, _ = self._inputs(session, run.image_id, run.job_id, run.settings)
                repository = SqlAlchemyProteinAnalysisRepository(session)
                latest = repository.list_for_job(run.job_id)
                if (manifest["input_fingerprint"] != snapshot.input_fingerprint
                        or (latest[0][0] if latest else None) != snapshot.latest_analysis_id):
                    raise StaleProteinAnalysisError("Protein inputs or latest run changed during processing; saved analyses retained")
                cancel.check()
                repository.add(run, digest)
                session.flush()
                cancel.check()
            committed = True
        finally:
            if not committed:
                try:
                    cleanup_reference(self.artifact_root, run.job_id, run.analysis_id)
                except (OSError, ValueError):
                    logger.warning("Unpublished protein artifact cleanup failed: %s", run.analysis_id, exc_info=True)
        return self.get(run.analysis_id)

    def get(self, analysis_id):
        with self._session() as session:
            session.execute(text("BEGIN"))
            return SqlAlchemyProteinAnalysisRepository(session).get(analysis_id)

    def load(self, image_id, job_id=None, analysis_id=None, *, cancel=None, reuse_source_info=False):
        cancel = cancel or CancellationToken()
        cancel.check()
        with self._session() as session:
            session.execute(text("BEGIN"))
            image = SqlAlchemyImageRepository(session).get(image_id)
            if image is None:
                raise ValueError("The selected registered image no longer exists")
            all_rows = tuple(session.execute(select(ProteinAnalysisRunRecord.analysis_id,
                ProteinAnalysisRunRecord.created_at, ProteinAnalysisRunRecord.job_id, ProteinAnalysisRunRecord.manifest_json)
                .where(ProteinAnalysisRunRecord.image_id == image_id)
                .order_by(ProteinAnalysisRunRecord.created_at.desc(), ProteinAnalysisRunRecord.analysis_id.desc())).all())
            all_rows = tuple(row[:3] for row in all_rows if supported_recipe(json.loads(row[3])))
            if analysis_id is None:
                analysis_id = next((r[0] for r in all_rows if r[2] == job_id), None)
            run = SqlAlchemyProteinAnalysisRepository(session).get(analysis_id) if analysis_id else None
            if run and run.image_id != image_id:
                raise ValueError("Analysis belongs to a different image")
            prerequisite, outdated, currentness = None, False, "no_saved_run"
            try:
                if job_id is None:
                    raise ValueError("Select an image with a completed segmentation result before analysis")
                alignment, _, _, _, _, manifest, outdated = self._inputs(session, image_id, job_id,
                    run.settings if run else ProteinAnalysisSettings())
                currentness = ("current" if run and run.job_id == job_id and manifest["input_fingerprint"] == run.input_fingerprint
                               else "outdated" if run else "no_saved_run")
            except ValueError as error:
                prerequisite = str(error)
                currentness = "outdated" if run else "no_saved_run"
            digest = session.get(ProteinAnalysisRunRecord, analysis_id).artifact_sha256 if run else None
            matrix = SqlAlchemyProteinAnalysisRepository(session).manual_matrix(analysis_id, run.manifest) if run else None
        source_error = reference_error = None
        source_info = None
        try:
            source_revision = self._source_revision
            source_info = inspect_source(image, cancel, self._source_info if reuse_source_info else None)
            if source_revision == self._source_revision:
                self._source_info = source_info
            if run:
                historical = resolve_run_source(run, image)
                if historical != image:
                    verify_source(historical, cancel)
        except ValueError as error:
            self._source_info = None
            source_error = str(error)
            currentness = "source_unverifiable" if run else currentness
        if run:
            try:
                read_reference(self.artifact_root, run, digest)
            except (OSError, ValueError, KeyError) as error:
                reference_error = str(error)
        return ProteinAnalysisState(all_rows, run, currentness, source_error, reference_error, prerequisite, outdated, source_info, image.original_path, matrix)

    def read_manual_matrix(self, image_id, analysis_id):
        with self._session() as session:
            session.execute(text("BEGIN"))
            record = session.get(ProteinAnalysisRunRecord, analysis_id)
            if record is None or record.image_id != image_id:
                raise ValueError("Select a saved analysis for this image")
            manifest = json.loads(record.manifest_json)
            if not supported_recipe(manifest):
                raise ValueError("Select a saved Otsu analysis")
            return SqlAlchemyProteinAnalysisRepository(session).manual_matrix(analysis_id, manifest)

    def resolve_source(self, run):
        with self._session() as session:
            image = SqlAlchemyImageRepository(session).get(run.image_id)
        return resolve_run_source(run, image)

    def set_presence(self, run, candidate_id, site_id, present, cancel):
        image = self.resolve_source(run)
        cached = self._source_info
        signature = cached.signature if cached and cached.source_sha256 == image.content_sha256 else None
        verified = verify_source(image, cancel, cached_signature=signature)
        with self._session(write=True) as session:
            SqlAlchemyProteinAnalysisRepository(session).set_presence(run, candidate_id, site_id, present)
            session.flush()
            verify_source(image, cancel, cached_signature=verified)
            cancel.check()

    def save_reviews(self, analysis_id, *, expected_revision, assessments=(), orientations=()):
        run = self.get(analysis_id)
        if any(o["acknowledged"] for o in orientations) or any(a.get("assessment") in {"present", "absent"} for a in assessments):
            verify_source(self.resolve_source(run))
        candidates = {c.candidate_id: c for c in run.candidates}
        sites = {s["site_id"] for s in run.manifest["sites"]}
        with self._session(write=True) as session:
            record = session.get(ProteinAnalysisRunRecord, analysis_id)
            if record is None or record.review_revision != expected_revision:
                raise StaleProteinAnalysisError("Reviews changed; reload before saving")
            now = utc_now().isoformat()
            for value in assessments:
                cid, sid = value["candidate_id"], value["site_id"]
                if cid not in candidates or sid not in sites:
                    raise ValueError("Assessment does not belong to this run")
                previous = session.get(ProteinSiteAssessmentRecord, (analysis_id, cid, sid))
                if previous:
                    session.delete(previous)
                    session.flush()
                if value.get("assessment"):
                    session.add(ProteinSiteAssessmentRecord(analysis_id=analysis_id, candidate_id=cid, site_id=sid,
                        assessment=ManualAssessment(value["assessment"]).value, note=str(value.get("note", "")),
                        unblinded=bool(value.get("unblinded", True)), updated_at=now))
            for value in orientations:
                cid = value["candidate_id"]
                if cid not in candidates:
                    raise ValueError("Orientation review does not belong to this run")
                pose = next(c for c in run.manifest["candidates"] if c["candidate_id"] == cid)
                session.merge(ProteinOrientationReviewRecord(analysis_id=analysis_id, candidate_id=cid,
                    acknowledged=bool(value["acknowledged"]),
                    pose_fingerprint=fingerprint({"pose": pose, "frame": run.manifest["dependencies"]["frame"],
                                                  "source": run.manifest["dependencies"]["source_sha256"]}), updated_at=now))
            record.review_revision += 1
        return self.get(analysis_id)

    def protected_export_paths(self):
        with self._session() as session:
            return (str(self.path), *session.scalars(select(RegisteredImageRecord.original_path)).all())


class ProjectProteinAnalysisService:
    def __init__(self, database_path, artifact_root):
        self.store = ProjectProteinAnalysisStore(database_path, artifact_root)
        self.processor = NativeProteinAnalysisProcessor()

    def load(self, image_id, job_id=None, analysis_id=None, *, cancel=None, reuse_source_info=False):
        return self.store.load(image_id, job_id, analysis_id, cancel=cancel, reuse_source_info=reuse_source_info)

    def run(self, image_id, job_id, settings, *, cancel=None, progress=lambda *_: None, **options):
        return RunProteinAnalysis(self.store, self.processor).handle(image_id, job_id, settings,
            cancel=cancel, progress=progress, **options)

    def save_reviews(self, *args, **kwargs):
        return self.store.save_reviews(*args, **kwargs)

    def set_manual_presence(self, run, candidate_id, site_id, present, *, cancel=None):
        set_manual_presence(self.store, run, candidate_id, site_id, present, cancel or CancellationToken())
