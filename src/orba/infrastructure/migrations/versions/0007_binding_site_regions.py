"""Expected apparent particle radii; existing definitions start at five pixels."""
from alembic import op
import sqlalchemy as sa

revision = "0007_binding_site_regions"
down_revision = "0006_alignment_reflection"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("binding_sites", sa.Column("radius", sa.Float(),
        sa.CheckConstraint("radius >= 1", name="ck_binding_site_radius"),
        nullable=False, server_default="5.0"))


def downgrade():
    with op.batch_alter_table("binding_sites") as batch:
        batch.drop_constraint("ck_binding_site_radius", type_="check")
        batch.drop_column("radius")
