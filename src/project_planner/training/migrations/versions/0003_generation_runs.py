"""Create generation Runs and Synthetic Project Board Item target metadata.

Revision ID: 0003_generation_runs
Revises: 0002_triage_results
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from project_planner.training.models import GENERATION_RUN_KIND, RunStatus

revision: str = "0003_generation_runs"
down_revision: str | None = "0002_triage_results"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.String(), nullable=False, server_default=GENERATION_RUN_KIND),
        sa.Column(
            "status",
            sa.Enum(
                RunStatus,
                name="ck_runs_status",
                native_enum=False,
                create_constraint=True,
                values_callable=lambda enum_class: [member.value for member in enum_class],
            ),
            nullable=False,
        ),
        sa.Column("total", sa.Integer(), nullable=False),
        sa.Column("completed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error", sa.String(), nullable=True),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("rubric_version_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["rubric_version_id"], ["rubric_versions.id"]),
        sa.CheckConstraint("total >= 0", name="ck_runs_non_negative_total"),
        sa.CheckConstraint("completed >= 0 AND completed <= total", name="ck_runs_completed_within_total"),
    )
    op.create_index("ix_runs_kind", "runs", ["kind"])
    op.create_index("ix_runs_status", "runs", ["status"])
    op.create_index("ix_runs_rubric_version_id", "runs", ["rubric_version_id"])

    with op.batch_alter_table("project_board_items") as batch_op:
        batch_op.add_column(sa.Column("target_scores", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("target_aggregate_score", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("generation_run_id", sa.Integer(), nullable=True))
        batch_op.create_foreign_key(
            "fk_project_board_items_generation_run_id_runs",
            "runs",
            ["generation_run_id"],
            ["id"],
        )
        batch_op.create_index("ix_project_board_items_generation_run_id", ["generation_run_id"])


def downgrade() -> None:
    op.drop_index("ix_project_board_items_generation_run_id", table_name="project_board_items")
    with op.batch_alter_table("project_board_items") as batch_op:
        batch_op.drop_column("generation_run_id")
        batch_op.drop_column("target_aggregate_score")
        batch_op.drop_column("target_scores")

    op.drop_index("ix_runs_rubric_version_id", table_name="runs")
    op.drop_index("ix_runs_status", table_name="runs")
    op.drop_index("ix_runs_kind", table_name="runs")
    op.drop_table("runs")
