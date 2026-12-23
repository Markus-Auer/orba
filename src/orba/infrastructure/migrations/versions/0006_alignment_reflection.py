"""Reflection-aware alignment, preserving historical rotation-only poses."""
from alembic import op
import sqlalchemy as sa

revision = "0006_alignment_reflection"
down_revision = "0005_protein_analysis"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("candidate_alignments", sa.Column("automatic_reflected", sa.Boolean(),
                                                  nullable=False, server_default=sa.false()))
    op.add_column("candidate_alignments", sa.Column("manual_reflection_override", sa.Boolean(), nullable=True))
    op.execute("UPDATE candidate_alignments SET manual_reflection_override = 0 WHERE manual_override = 1")


def downgrade() -> None:
    with op.batch_alter_table("candidate_alignments") as batch:
        batch.drop_column("manual_reflection_override")
        batch.drop_column("automatic_reflected")
