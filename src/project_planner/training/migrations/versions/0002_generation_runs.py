"""Add generation Runs and target metadata for generated items.

Revision ID: 0002_generation_runs
Revises: 0001_training_skeleton
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from project_planner.training.models import RunStatus

revision: str = "0002_generation_runs"
down_revision: str | None = "0001_training_skeleton"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.String(), nullable=False, server_default="generation"),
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
        sa.Column("total", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error", sa.String(), nullable=True),
        sa.Column("rubric_version_id", sa.Integer(), nullable=False),
        sa.Column("sampling_config", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["rubric_version_id"], ["rubric_versions.id"]),
        sa.CheckConstraint("total >= 0", name="ck_runs_non_negative_total"),
        sa.CheckConstraint("completed >= 0", name="ck_runs_non_negative_completed"),
        sa.CheckConstraint("completed <= total", name="ck_runs_completed_within_total"),
    )
    op.create_index("ix_runs_kind", "runs", ["kind"])
    op.create_index("ix_runs_status", "runs", ["status"])
    op.create_index("ix_runs_rubric_version_id", "runs", ["rubric_version_id"])

    with op.batch_alter_table("project_board_items", recreate="always") as batch:
        batch.add_column(sa.Column("run_id", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("target_scores", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("target_aggregate", sa.Float(), nullable=True))
        batch.create_foreign_key("fk_project_board_items_run_id_runs", "runs", ["run_id"], ["id"])
        batch.create_index("ix_project_board_items_run_id", ["run_id"])


def downgrade() -> None:
    with op.batch_alter_table("project_board_items", recreate="always") as batch:
        batch.drop_index("ix_project_board_items_run_id")
        batch.drop_constraint("fk_project_board_items_run_id_runs", type_="foreignkey")
        batch.drop_column("target_aggregate")
        batch.drop_column("target_scores")
        batch.drop_column("run_id")

    op.drop_index("ix_runs_rubric_version_id", table_name="runs")
    op.drop_index("ix_runs_status", table_name="runs")
    op.drop_index("ix_runs_kind", table_name="runs")
    op.drop_table("runs")
