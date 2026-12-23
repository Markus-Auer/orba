"""Latest protein-to-site assignment per segmentation job."""
from alembic import op
import sqlalchemy as sa

revision = "0009_automatic_occupancy"
down_revision = "0008_manual_particle_presence"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "automatic_occupancy_results",
        sa.Column("job_id", sa.String(36), sa.ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("image_id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.String(40), nullable=False),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("result_json", sa.Text(), nullable=False),
    )


def downgrade():
    op.drop_table("automatic_occupancy_results")
