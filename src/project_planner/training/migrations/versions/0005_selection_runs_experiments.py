"""Create selection run and Experiment persistence tables.

Revision ID: 0005_selection_runs_experiments
Revises: 0004_grading_results
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_selection_runs_experiments"
down_revision: str | None = "0004_grading_results"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "selection_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("strategy", sa.String(), nullable=False),
        sa.Column("criteria", sa.JSON(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("considered_item_ids", sa.JSON(), nullable=False),
        sa.Column("selected_item_ids", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=True),
        sa.Column("selection_run_id", sa.Integer(), nullable=True),
        sa.Column("selection_criteria", sa.JSON(), nullable=False),
        sa.Column("split_criteria", sa.JSON(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("optimizer_settings", sa.JSON(), nullable=False),
        sa.Column("train_item_ids", sa.JSON(), nullable=False),
        sa.Column("validation_item_ids", sa.JSON(), nullable=False),
        sa.Column("test_item_ids", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("triager_artifact", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["selection_run_id"], ["selection_runs.id"]),
    )
    op.create_index("ix_experiments_selection_run_id", "experiments", ["selection_run_id"])


def downgrade() -> None:
    op.drop_index("ix_experiments_selection_run_id", table_name="experiments")
    op.drop_table("experiments")
    op.drop_table("selection_runs")
