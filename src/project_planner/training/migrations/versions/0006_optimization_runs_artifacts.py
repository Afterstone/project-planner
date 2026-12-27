"""Add optimization Run results and serialized Triager program storage.

Revision ID: 0006_optimization_runs_artifacts
Revises: 0005_selection_runs_experiments
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_optimization_runs_artifacts"
down_revision: str | None = "0005_selection_runs_experiments"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("triager_program", sa.JSON(), nullable=True))
    op.create_table(
        "optimization_results",
        sa.Column("run_id", sa.Integer(), primary_key=True),
        sa.Column("experiment_id", sa.Integer(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("artifact_metadata", sa.JSON(), nullable=False),
        sa.Column("triager_artifact", sa.String(), nullable=False),
        sa.Column("triager_program", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.id"]),
    )
    op.create_index("ix_optimization_results_experiment_id", "optimization_results", ["experiment_id"])


def downgrade() -> None:
    op.drop_index("ix_optimization_results_experiment_id", table_name="optimization_results")
    op.drop_table("optimization_results")
    with op.batch_alter_table("experiments") as batch_op:
        batch_op.drop_column("triager_program")
