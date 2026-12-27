"""Store Item Type and Run kind as constrained enums.

Revision ID: 0004_enum_item_type_and_run_kind
Revises: 0003_generation_runs
Create Date: 2026-12-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from project_planner.training.models import ItemType, RunKind

revision: str = "0004_enum_item_type_and_run_kind"
down_revision: str | None = "0003_generation_runs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _item_type_enum() -> sa.Enum:
    return sa.Enum(
        ItemType,
        name="ck_project_board_items_item_type",
        native_enum=False,
        create_constraint=True,
        values_callable=lambda enum_class: [member.value for member in enum_class],
    )


def _run_kind_enum() -> sa.Enum:
    return sa.Enum(
        RunKind,
        name="ck_runs_kind",
        native_enum=False,
        create_constraint=True,
        values_callable=lambda enum_class: [member.value for member in enum_class],
    )


def upgrade() -> None:
    with op.batch_alter_table("project_board_items", recreate="always") as batch:
        batch.alter_column(
            "item_type",
            existing_type=sa.String(),
            type_=_item_type_enum(),
            existing_nullable=False,
        )
    with op.batch_alter_table("runs", recreate="always") as batch:
        batch.alter_column(
            "kind",
            existing_type=sa.String(),
            type_=_run_kind_enum(),
            existing_nullable=False,
            existing_server_default="generation",
            server_default="generation",
        )


def downgrade() -> None:
    with op.batch_alter_table("runs", recreate="always") as batch:
        batch.alter_column(
            "kind",
            existing_type=_run_kind_enum(),
            type_=sa.String(),
            existing_nullable=False,
            existing_server_default="generation",
            server_default="generation",
        )
    with op.batch_alter_table("project_board_items", recreate="always") as batch:
        batch.alter_column(
            "item_type",
            existing_type=_item_type_enum(),
            type_=sa.String(),
            existing_nullable=False,
        )
