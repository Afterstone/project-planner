"""Create Triage workbench persistence tables.

Revision ID: 0002_triage_results
Revises: 0001_training_skeleton
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_triage_results"
down_revision: str | None = "0001_training_skeleton"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "triage_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.Column("item_type", sa.String(), nullable=False),
        sa.Column("rubric_version_id", sa.Integer(), nullable=False),
        sa.Column("artifact_ref", sa.String(), nullable=False),
        sa.Column("format_adherence", sa.Boolean(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["rubric_version_id"], ["rubric_versions.id"]),
    )
    op.create_index("ix_triage_results_rubric_version_id", "triage_results", ["rubric_version_id"])

    op.create_table(
        "triage_dimension_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("triage_result_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=False),
        sa.Column("feedback", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["triage_result_id"], ["triage_results.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("triage_result_id", "position", name="uq_triage_dimension_results_result_position"),
        sa.UniqueConstraint("triage_result_id", "name", name="uq_triage_dimension_results_result_name"),
        sa.CheckConstraint("position >= 0", name="ck_triage_dimension_results_non_negative_position"),
        sa.CheckConstraint("score >= 1 AND score <= 10", name="ck_triage_dimension_results_score_range"),
    )
    op.create_index("ix_triage_dimension_results_triage_result_id", "triage_dimension_results", ["triage_result_id"])


def downgrade() -> None:
    op.drop_index("ix_triage_dimension_results_triage_result_id", table_name="triage_dimension_results")
    op.drop_table("triage_dimension_results")

    op.drop_index("ix_triage_results_rubric_version_id", table_name="triage_results")
    op.drop_table("triage_results")
