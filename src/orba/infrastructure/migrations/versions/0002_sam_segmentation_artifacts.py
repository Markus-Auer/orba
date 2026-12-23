"""Add segmentation visualization path.

Revision ID: 0002_sam_segmentation_artifacts
Revises: 0001_initial_schema
Create Date: 2026-05-06
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0002_sam_segmentation_artifacts"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("segmentation_jobs", sa.Column("visualization_path", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("segmentation_jobs", "visualization_path")
