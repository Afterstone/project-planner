"""Create Grading result persistence tables.

Revision ID: 0004_grading_results
Revises: 0003_generation_runs
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_grading_results"
down_revision: str | None = "0003_generation_runs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Clean up a batch-mode temp table left by a previously failed upgrade.
    op.execute("DROP TABLE IF EXISTS _alembic_tmp_runs")

    with op.batch_alter_table("runs") as batch_op:
        batch_op.alter_column("rubric_version_id", existing_type=sa.Integer(), nullable=True)

    op.create_table(
        "grading_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("item_id", sa.Integer(), nullable=False),
        sa.Column("rubric_version_id", sa.Integer(), nullable=False),
        sa.Column("grading_run_id", sa.Integer(), nullable=True),
        sa.Column("format_adherence", sa.Boolean(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["item_id"], ["project_board_items.id"]),
        sa.ForeignKeyConstraint(["rubric_version_id"], ["rubric_versions.id"]),
        sa.ForeignKeyConstraint(["grading_run_id"], ["runs.id"]),
        sa.UniqueConstraint("item_id", name="uq_grading_results_item_id"),
    )
    op.create_index("ix_grading_results_item_id", "grading_results", ["item_id"])
    op.create_index("ix_grading_results_rubric_version_id", "grading_results", ["rubric_version_id"])
    op.create_index("ix_grading_results_grading_run_id", "grading_results", ["grading_run_id"])

    op.create_table(
        "grading_dimension_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("grading_result_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=False),
        sa.Column("feedback", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["grading_result_id"], ["grading_results.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("grading_result_id", "position", name="uq_grading_dimension_results_result_position"),
        sa.UniqueConstraint("grading_result_id", "name", name="uq_grading_dimension_results_result_name"),
        sa.CheckConstraint("position >= 0", name="ck_grading_dimension_results_non_negative_position"),
        sa.CheckConstraint("score >= 1 AND score <= 10", name="ck_grading_dimension_results_score_range"),
    )
    op.create_index("ix_grading_dimension_results_grading_result_id", "grading_dimension_results", ["grading_result_id"])


def downgrade() -> None:
    op.execute("DELETE FROM runs WHERE kind = 'grading' AND rubric_version_id IS NULL")
    op.drop_index("ix_grading_dimension_results_grading_result_id", table_name="grading_dimension_results")
    op.drop_table("grading_dimension_results")

    op.drop_index("ix_grading_results_grading_run_id", table_name="grading_results")
    op.drop_index("ix_grading_results_rubric_version_id", table_name="grading_results")
    op.drop_index("ix_grading_results_item_id", table_name="grading_results")
    op.drop_table("grading_results")

    with op.batch_alter_table("runs") as batch_op:
        batch_op.alter_column("rubric_version_id", existing_type=sa.Integer(), nullable=False)
