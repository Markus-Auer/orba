"""Consensus artifacts and researcher-defined point references."""
from alembic import op
import sqlalchemy as sa

revision = "0004_shape_binding_reference"
down_revision = "0003_candidate_alignment"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("average_shapes",
        sa.Column("shape_id", sa.String(36), primary_key=True),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), nullable=False),
        sa.Column("geometry_fingerprint", sa.String(64), nullable=False),
        sa.Column("provenance_fingerprint", sa.String(64), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("artifact_sha256", sa.String(64), nullable=False))
    op.create_index("ix_average_shapes_job_id", "average_shapes", ["job_id"])
    op.create_index("uq_average_shape_job", "average_shapes", ["shape_id", "job_id"], unique=True)
    op.create_table("binding_site_maps",
        sa.Column("map_id", sa.String(36), primary_key=True),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("segmentation_jobs.job_id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("shape_id", sa.String(36), nullable=True),
        sa.Column("grid_json", sa.Text(), nullable=False),
        sa.Column("preferences_json", sa.Text(), nullable=False),
        sa.Column("review_json", sa.Text(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(40), nullable=False),
        sa.Column("updated_at", sa.String(40), nullable=False),
        sa.ForeignKeyConstraint(["shape_id", "job_id"], ["average_shapes.shape_id", "average_shapes.job_id"]))
    op.create_table("binding_sites",
        sa.Column("site_id", sa.String(36), primary_key=True),
        sa.Column("map_id", sa.String(36), sa.ForeignKey("binding_site_maps.map_id", ondelete="CASCADE"), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("x", sa.Float(), nullable=False), sa.Column("y", sa.Float(), nullable=False),
        sa.Column("creation_mode", sa.String(16), nullable=False),
        sa.Column("positioning_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(40), nullable=False),
        sa.Column("updated_at", sa.String(40), nullable=False),
        sa.CheckConstraint("number >= 1 AND number <= 2147483647", name="ck_binding_site_number"))
    op.create_index("ix_binding_sites_map_id", "binding_sites", ["map_id"])
    op.create_index("uq_binding_site_number", "binding_sites", ["map_id", "number"], unique=True)


def downgrade():
    op.drop_table("binding_sites")
    op.drop_table("binding_site_maps")
    op.drop_table("average_shapes")
