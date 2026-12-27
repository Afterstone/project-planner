"""Create initial training vertical schema.

Revision ID: 0001_training_skeleton
Revises:
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from project_planner.training.models import Provenance

revision: str = "0001_training_skeleton"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "rubric_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version_number > 0", name="ck_rubric_versions_positive_number"),
    )
    op.create_index("ix_rubric_versions_version_number", "rubric_versions", ["version_number"], unique=True)
    op.create_index("ix_rubric_versions_is_active", "rubric_versions", ["is_active"])
    op.create_index(
        "uq_rubric_versions_single_active",
        "rubric_versions",
        ["is_active"],
        unique=True,
        sqlite_where=sa.text("is_active = 1"),
    )

    op.create_table(
        "rubric_dimensions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("rubric_version_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("descriptor", sa.String(), nullable=False),
        sa.Column("anchors", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["rubric_version_id"], ["rubric_versions.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("rubric_version_id", "position", name="uq_rubric_dimensions_version_position"),
        sa.UniqueConstraint("rubric_version_id", "name", name="uq_rubric_dimensions_version_name"),
        sa.CheckConstraint("position >= 0", name="ck_rubric_dimensions_non_negative_position"),
    )
    op.create_index("ix_rubric_dimensions_rubric_version_id", "rubric_dimensions", ["rubric_version_id"])

    op.create_table(
        "project_board_items",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("item_type", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=False, server_default=""),
        sa.Column(
            "provenance",
            sa.Enum(
                Provenance,
                name="ck_project_board_items_provenance",
                native_enum=False,
                create_constraint=True,
                values_callable=lambda enum_class: [member.value for member in enum_class],
            ),
            nullable=False,
        ),
        sa.Column("provenance_metadata", sa.JSON(), nullable=False),
        sa.Column("rubric_version_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["rubric_version_id"], ["rubric_versions.id"]),
    )
    op.create_index("ix_project_board_items_provenance", "project_board_items", ["provenance"])
    op.create_index("ix_project_board_items_rubric_version_id", "project_board_items", ["rubric_version_id"])


def downgrade() -> None:
    op.drop_index("ix_project_board_items_rubric_version_id", table_name="project_board_items")
    op.drop_index("ix_project_board_items_provenance", table_name="project_board_items")
    op.drop_table("project_board_items")

    op.drop_index("ix_rubric_dimensions_rubric_version_id", table_name="rubric_dimensions")
    op.drop_table("rubric_dimensions")

    op.drop_index("ix_rubric_versions_is_active", table_name="rubric_versions")
    op.drop_index("uq_rubric_versions_single_active", table_name="rubric_versions")
    op.drop_index("ix_rubric_versions_version_number", table_name="rubric_versions")
    op.drop_table("rubric_versions")
