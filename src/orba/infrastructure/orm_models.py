from __future__ import annotations

from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class RegisteredImageRecord(Base):
    __tablename__ = "registered_images"

    image_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    original_path: Mapped[str] = mapped_column(Text, nullable=False)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    width_px: Mapped[int] = mapped_column(Integer, nullable=False)
    height_px: Mapped[int] = mapped_column(Integer, nullable=False)
    image_format: Mapped[str] = mapped_column(String(8), nullable=False)
    registered_at: Mapped[str] = mapped_column(String(32), nullable=False)

    jobs: Mapped[list[SegmentationJobRecord]] = relationship(back_populates="image", cascade="all, delete-orphan",)


class SegmentationJobRecord(Base):
    __tablename__ = "segmentation_jobs"

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    image_id: Mapped[str] = mapped_column(ForeignKey("registered_images.image_id"), nullable=False, index=True)
    strategy_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    started_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    completed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    settings_json: Mapped[str] = mapped_column(Text, nullable=False)
    visualization_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    image: Mapped[RegisteredImageRecord] = relationship(back_populates="jobs")
    candidates: Mapped[list[SegmentationCandidateRecord]] = relationship(back_populates="job", cascade="all, delete-orphan",)


class SegmentationCandidateRecord(Base):
    __tablename__ = "segmentation_candidates"
    __table_args__ = (Index("uq_candidate_job_alignment", "candidate_id", "job_id", unique=True),)

    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("segmentation_jobs.job_id"), nullable=False, index=True)
    contour_json: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    area_px: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)

    job: Mapped[SegmentationJobRecord] = relationship(back_populates="candidates")


class AlignmentCollectionRecord(Base):
    __tablename__ = "alignment_collections"

    job_id: Mapped[str] = mapped_column(ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), primary_key=True)
    source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    generation: Mapped[int] = mapped_column(Integer, nullable=False)
    algorithm_version: Mapped[str] = mapped_column(String(64), nullable=False)
    settings_json: Mapped[str] = mapped_column(Text, nullable=False)
    reference_json: Mapped[str] = mapped_column(Text, nullable=False)
    reference_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    canvas_size: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)


class CandidateAlignmentRecord(Base):
    __tablename__ = "candidate_alignments"
    __table_args__ = (
        ForeignKeyConstraint(["candidate_id", "job_id"],
                             ["segmentation_candidates.candidate_id", "segmentation_candidates.job_id"], ondelete="CASCADE"),
    )
    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("alignment_collections.job_id", ondelete="CASCADE"), nullable=False, index=True)
    center_x: Mapped[float] = mapped_column(Float, nullable=False)
    center_y: Mapped[float] = mapped_column(Float, nullable=False)
    automatic_angle: Mapped[float] = mapped_column(Float, nullable=False)
    translation_x: Mapped[float] = mapped_column(Float, nullable=False)
    translation_y: Mapped[float] = mapped_column(Float, nullable=False)
    manual_correction: Mapped[float] = mapped_column(Float, nullable=False)
    manual_override: Mapped[bool] = mapped_column(Boolean, nullable=False)
    automatic_reflected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    manual_reflection_override: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    quality: Mapped[str] = mapped_column(String(32), nullable=False)
    diagnostics_json: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)


class AverageShapeRecord(Base):
    __tablename__ = "average_shapes"
    __table_args__ = (Index("uq_average_shape_job", "shape_id", "job_id", unique=True),)
    shape_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), nullable=False, index=True)
    geometry_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    provenance_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)


class BindingSiteMapRecord(Base):
    __tablename__ = "binding_site_maps"
    __table_args__ = (ForeignKeyConstraint(["shape_id", "job_id"], ["average_shapes.shape_id", "average_shapes.job_id"]),)
    map_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), nullable=False, unique=True)
    shape_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    grid_json: Mapped[str] = mapped_column(Text, nullable=False)
    preferences_json: Mapped[str] = mapped_column(Text, nullable=False)
    review_json: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)


class BindingSiteRecord(Base):
    __tablename__ = "binding_sites"
    __table_args__ = (Index("uq_binding_site_number", "map_id", "number", unique=True),
                      CheckConstraint("number >= 1 AND number <= 2147483647", name="ck_binding_site_number"),
                      CheckConstraint("radius >= 1", name="ck_binding_site_radius"))
    site_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    map_id: Mapped[str] = mapped_column(ForeignKey("binding_site_maps.map_id", ondelete="CASCADE"), nullable=False, index=True)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    radius: Mapped[float] = mapped_column(Float, nullable=False, server_default="5.0")
    creation_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    positioning_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)


class AutomaticOccupancyRecord(Base):
    __tablename__ = "automatic_occupancy_results"
    job_id: Mapped[str] = mapped_column(ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), primary_key=True)
    image_id: Mapped[str] = mapped_column(String(36), nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    input_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_json: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)


class ProteinAnalysisRunRecord(Base):
    __tablename__ = "protein_analysis_runs"
    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), nullable=False, index=True)
    image_id: Mapped[str] = mapped_column(String(36), nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    input_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    settings_json: Mapped[str] = mapped_column(Text, nullable=False)
    manifest_json: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    review_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class ProteinCandidateResultRecord(Base):
    __tablename__ = "protein_candidate_results"
    analysis_id: Mapped[str] = mapped_column(ForeignKey("protein_analysis_runs.analysis_id", ondelete="CASCADE"), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    candidate_number: Mapped[int] = mapped_column(Integer, nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)


class ProteinSiteMeasurementRecord(Base):
    __tablename__ = "protein_site_measurements"
    __table_args__ = (
        ForeignKeyConstraint(["analysis_id", "candidate_id"],
            ["protein_candidate_results.analysis_id", "protein_candidate_results.candidate_id"], ondelete="CASCADE"),
        CheckConstraint("score IS NULL OR (score >= 0 AND score <= 1)", name="ck_protein_score"),
    )
    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    site_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)


class ProteinManualPresenceRecord(Base):
    __tablename__ = "protein_manual_particle_presence"
    __table_args__ = (ForeignKeyConstraint(["analysis_id", "candidate_id", "site_id"],
        ["protein_site_measurements.analysis_id", "protein_site_measurements.candidate_id", "protein_site_measurements.site_id"],
        ondelete="CASCADE"),)
    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    site_id: Mapped[str] = mapped_column(String(36), primary_key=True)


class ProteinSiteAssessmentRecord(Base):
    __tablename__ = "protein_site_assessments"
    __table_args__ = (ForeignKeyConstraint(["analysis_id", "candidate_id", "site_id"],
        ["protein_site_measurements.analysis_id", "protein_site_measurements.candidate_id", "protein_site_measurements.site_id"],
        ondelete="CASCADE"),)
    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    site_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    assessment: Mapped[str] = mapped_column(String(20), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    unblinded: Mapped[bool] = mapped_column(Boolean, nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)


class ProteinOrientationReviewRecord(Base):
    __tablename__ = "protein_orientation_reviews"
    __table_args__ = (ForeignKeyConstraint(["analysis_id", "candidate_id"],
        ["protein_candidate_results.analysis_id", "protein_candidate_results.candidate_id"], ondelete="CASCADE"),)
    analysis_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False)
    pose_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)
