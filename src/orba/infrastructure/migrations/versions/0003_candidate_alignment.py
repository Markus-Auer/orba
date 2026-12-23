"""Dedicated rigid alignment collections and candidate transforms."""
from alembic import op
import sqlalchemy as sa

revision = "0003_candidate_alignment"
down_revision = "0002_sam_segmentation_artifacts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("uq_candidate_job_alignment", "segmentation_candidates", ["candidate_id", "job_id"], unique=True)
    op.create_table(
        "alignment_collections",
        sa.Column("job_id", sa.String(36), sa.ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("source_sha256", sa.String(64), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("algorithm_version", sa.String(64), nullable=False),
        sa.Column("settings_json", sa.Text(), nullable=False),
        sa.Column("reference_json", sa.Text(), nullable=False),
        sa.Column("reference_mode", sa.String(16), nullable=False),
        sa.Column("canvas_size", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(40), nullable=False),
        sa.Column("updated_at", sa.String(40), nullable=False),
    )
    op.create_table(
        "candidate_alignments",
        sa.Column("candidate_id", sa.String(36), primary_key=True),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("alignment_collections.job_id", ondelete="CASCADE"), nullable=False),
        sa.Column("center_x", sa.Float(), nullable=False),
        sa.Column("center_y", sa.Float(), nullable=False),
        sa.Column("automatic_angle", sa.Float(), nullable=False),
        sa.Column("translation_x", sa.Float(), nullable=False),
        sa.Column("translation_y", sa.Float(), nullable=False),
        sa.Column("manual_correction", sa.Float(), nullable=False),
        sa.Column("manual_override", sa.Boolean(), nullable=False),
        sa.Column("quality", sa.String(32), nullable=False),
        sa.Column("diagnostics_json", sa.Text(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(40), nullable=False),
        sa.Column("updated_at", sa.String(40), nullable=False),
        sa.ForeignKeyConstraint(["candidate_id", "job_id"],
                                ["segmentation_candidates.candidate_id", "segmentation_candidates.job_id"], ondelete="CASCADE"),
    )
    op.create_index("ix_candidate_alignments_job_id", "candidate_alignments", ["job_id"])


def downgrade() -> None:
    op.drop_table("candidate_alignments")
    op.drop_table("alignment_collections")
    op.drop_index("uq_candidate_job_alignment", table_name="segmentation_candidates")
