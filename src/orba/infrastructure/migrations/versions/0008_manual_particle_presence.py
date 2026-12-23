"""Sparse binary particle assessments for saved measurements."""
from alembic import op
import sqlalchemy as sa

revision = "0008_manual_particle_presence"
down_revision = "0007_binding_site_regions"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "protein_manual_particle_presence",
        sa.Column("analysis_id", sa.String(36), primary_key=True),
        sa.Column("candidate_id", sa.String(36), primary_key=True),
        sa.Column("site_id", sa.String(36), primary_key=True),
        sa.ForeignKeyConstraint(
            ["analysis_id", "candidate_id", "site_id"],
            ["protein_site_measurements.analysis_id", "protein_site_measurements.candidate_id",
             "protein_site_measurements.site_id"], ondelete="CASCADE"),
    )


def downgrade():
    op.drop_table("protein_manual_particle_presence")
