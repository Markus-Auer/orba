"""Immutable automatic protein evidence and independent run-specific reviews."""
from alembic import op
import sqlalchemy as sa

revision = "0005_protein_analysis"
down_revision = "0004_shape_binding_reference"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("protein_analysis_runs",
        sa.Column("analysis_id", sa.String(36), primary_key=True),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), nullable=False),
        sa.Column("image_id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.String(40), nullable=False),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("settings_json", sa.Text(), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("artifact_sha256", sa.String(64), nullable=False),
        sa.Column("review_revision", sa.Integer(), nullable=False))
    op.create_index("ix_protein_analysis_runs_job_id", "protein_analysis_runs", ["job_id"])
    op.create_table("protein_candidate_results",
        sa.Column("analysis_id", sa.String(36), sa.ForeignKey("protein_analysis_runs.analysis_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("candidate_id", sa.String(36), primary_key=True),
        sa.Column("candidate_number", sa.Integer(), nullable=False),
        sa.Column("result_json", sa.Text(), nullable=False))
    op.create_table("protein_site_measurements",
        sa.Column("analysis_id", sa.String(36), primary_key=True),
        sa.Column("candidate_id", sa.String(36), primary_key=True),
        sa.Column("site_id", sa.String(36), primary_key=True),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("result_json", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id", "candidate_id"],
            ["protein_candidate_results.analysis_id", "protein_candidate_results.candidate_id"], ondelete="CASCADE"),
        sa.CheckConstraint("score IS NULL OR (score >= 0 AND score <= 1)", name="ck_protein_score"))
    op.create_table("protein_site_assessments",
        sa.Column("analysis_id", sa.String(36), primary_key=True),
        sa.Column("candidate_id", sa.String(36), primary_key=True),
        sa.Column("site_id", sa.String(36), primary_key=True),
        sa.Column("assessment", sa.String(20), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("unblinded", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.String(40), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id", "candidate_id", "site_id"],
            ["protein_site_measurements.analysis_id", "protein_site_measurements.candidate_id", "protein_site_measurements.site_id"], ondelete="CASCADE"))
    op.create_table("protein_orientation_reviews",
        sa.Column("analysis_id", sa.String(36), primary_key=True),
        sa.Column("candidate_id", sa.String(36), primary_key=True),
        sa.Column("acknowledged", sa.Boolean(), nullable=False),
        sa.Column("pose_fingerprint", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(40), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id", "candidate_id"],
            ["protein_candidate_results.analysis_id", "protein_candidate_results.candidate_id"], ondelete="CASCADE"))


def downgrade():
    for table in ("protein_orientation_reviews", "protein_site_assessments", "protein_site_measurements",
                  "protein_candidate_results", "protein_analysis_runs"):
        op.drop_table(table)
