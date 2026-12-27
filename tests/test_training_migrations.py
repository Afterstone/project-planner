"""Tests for the training vertical's Alembic migration path and schema."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Enum, inspect, select, text
from sqlalchemy.exc import IntegrityError

from project_planner.training import Provenance, TrainingDatabase, upgrade_database
from project_planner.training.db import ProjectBoardItemRow, RubricDimensionRow, RubricVersionRow, alembic_config


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'training.db'}"


def test_upgrade_database_initializes_empty_sqlite_database_to_head(tmp_path: Path) -> None:
    url = _url(tmp_path)
    database_file = tmp_path / "training.db"
    assert not database_file.exists()

    upgrade_database(url)

    assert database_file.exists()
    with TrainingDatabase(url, migrate=False) as database:
        inspector = inspect(database.engine)
        assert {"rubric_versions", "rubric_dimensions", "project_board_items", "alembic_version"} <= database.table_names()

        version_columns = {column["name"] for column in inspector.get_columns("rubric_versions")}
        assert {"id", "version_number", "is_active", "created_at"} <= version_columns
        dimension_columns = {column["name"] for column in inspector.get_columns("rubric_dimensions")}
        assert {"id", "rubric_version_id", "position", "name", "descriptor", "anchors"} <= dimension_columns
        item_columns = {column["name"] for column in inspector.get_columns("project_board_items")}
        assert {"id", "item_type", "title", "description", "provenance", "provenance_metadata", "rubric_version_id", "created_at"} <= item_columns

        foreign_keys = inspector.get_foreign_keys("rubric_dimensions")
        assert any(key["referred_table"] == "rubric_versions" for key in foreign_keys)

        with database.engine.connect() as connection:
            context = MigrationContext.configure(connection)
            head = ScriptDirectory.from_config(alembic_config(url)).get_current_head()
            assert context.get_current_revision() == head


def test_provenance_column_type_uses_provenance_enum_values_and_check_constraint() -> None:
    column_type = ProjectBoardItemRow.__table__.c.provenance.type

    assert isinstance(column_type, Enum)
    assert column_type.enum_class is Provenance
    assert column_type.enums == ["real", "synthetic"]
    assert column_type.name == "ck_project_board_items_provenance"
    assert column_type.native_enum is False
    assert column_type.create_constraint is True


def test_project_board_items_schema_supports_real_and_synthetic_provenance(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        rubric_version = RubricVersionRow(version_number=1, is_active=True)
        session.add(rubric_version)
        session.flush()
        session.add(
            RubricDimensionRow(
                rubric_version_id=rubric_version.id,
                position=0,
                name="Clarity",
                descriptor="The item is understandable.",
                anchors=[f"Anchor {score}" for score in range(1, 11)],
            )
        )
        session.add_all(
            [
                ProjectBoardItemRow(
                    item_type="issue",
                    title="Real item",
                    description="From GitHub.",
                    provenance=Provenance.REAL,
                    provenance_metadata={"repository": "Afterstone/project-planner"},
                ),
                ProjectBoardItemRow(
                    item_type="user_story",
                    title="Synthetic item",
                    description="Generated.",
                    provenance=Provenance.SYNTHETIC,
                    provenance_metadata={"generator_model": "strong-model"},
                    rubric_version_id=rubric_version.id,
                ),
            ]
        )
        session.commit()

        items = session.scalars(select(ProjectBoardItemRow).order_by(ProjectBoardItemRow.provenance)).all()
        assert [item.provenance for item in items] == [Provenance.REAL, Provenance.SYNTHETIC]
        assert [item.provenance.value for item in items] == ["real", "synthetic"]
        assert items[1].provenance_metadata == {"generator_model": "strong-model"}
        assert items[1].rubric_version_id == rubric_version.id

        session.add(ProjectBoardItemRow(item_type="issue", title="Bad", description="", provenance="other", provenance_metadata={}))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_provenance_persists_stored_enum_values_and_enforces_check_constraint(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        session.add(
            ProjectBoardItemRow(
                item_type="issue",
                title="Real item",
                description="",
                provenance=Provenance.REAL,
                provenance_metadata={},
            )
        )
        session.commit()

        with database.engine.connect() as connection:
            stored_values = connection.execute(text("SELECT provenance FROM project_board_items")).scalars().all()
            table_sql = connection.execute(
                text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'project_board_items'")
            ).scalar_one()
        assert stored_values == ["real"]
        assert "CHECK (provenance IN ('real', 'synthetic'))" in table_sql


def test_create_engine_enforces_sqlite_foreign_keys_at_runtime(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        with database.engine.connect() as connection:
            assert connection.execute(text("PRAGMA foreign_keys")).scalar_one() == 1

        session.add(
            ProjectBoardItemRow(
                item_type="issue",
                title="Orphaned item",
                description="",
                provenance=Provenance.REAL,
                provenance_metadata={},
                rubric_version_id=999,
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_schema_allows_at_most_one_active_rubric_version(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        session.add_all([RubricVersionRow(version_number=1, is_active=True), RubricVersionRow(version_number=2, is_active=True)])
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_upgrade_database_is_idempotent(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    upgrade_database(url)

    with TrainingDatabase(url, migrate=False) as database:
        assert {"rubric_versions", "rubric_dimensions", "project_board_items"} <= database.table_names()
