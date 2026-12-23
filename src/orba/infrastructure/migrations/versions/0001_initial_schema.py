"""Create initial Milestone 1 schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-04-30
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "registered_images",
        sa.Column("image_id", sa.String(length=36), primary_key=True),
        sa.Column("original_path", sa.Text(), nullable=False),
        sa.Column("display_name", sa.String(length=255), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("width_px", sa.Integer(), nullable=False),
        sa.Column("height_px", sa.Integer(), nullable=False),
        sa.Column("image_format", sa.String(length=8), nullable=False),
        sa.Column("registered_at", sa.String(length=32), nullable=False),
    )
    op.create_table(
        "segmentation_jobs",
        sa.Column("job_id", sa.String(length=36), primary_key=True),
        sa.Column("image_id", sa.String(length=36), sa.ForeignKey("registered_images.image_id"), nullable=False),
        sa.Column("strategy_name", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.String(length=32), nullable=True),
        sa.Column("completed_at", sa.String(length=32), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("settings_json", sa.Text(), nullable=False),
    )
    op.create_index("ix_segmentation_jobs_image_id", "segmentation_jobs", ["image_id"])
    op.create_table(
        "segmentation_candidates",
        sa.Column("candidate_id", sa.String(length=36), primary_key=True),
        sa.Column("job_id", sa.String(length=36), sa.ForeignKey("segmentation_jobs.job_id"), nullable=False),
        sa.Column("contour_json", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("area_px", sa.Float(), nullable=False),
        sa.Column("created_at", sa.String(length=32), nullable=False),
    )
    op.create_index("ix_segmentation_candidates_job_id", "segmentation_candidates", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_segmentation_candidates_job_id", table_name="segmentation_candidates")
    op.drop_table("segmentation_candidates")
    op.drop_index("ix_segmentation_jobs_image_id", table_name="segmentation_jobs")
    op.drop_table("segmentation_jobs")
    op.drop_table("registered_images")
