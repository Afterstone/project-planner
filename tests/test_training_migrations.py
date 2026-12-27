"""Tests for the training vertical's Alembic migration path and schema."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Enum, inspect, select, text
from sqlalchemy.exc import IntegrityError

from project_planner.training import Provenance, RunStatus, TrainingDatabase, upgrade_database
from project_planner.training.db import (
    ProjectBoardItemRow,
    RubricDimensionRow,
    RubricVersionRow,
    RunRow,
    TriageDimensionResultRow,
    TriageResultRow,
    alembic_config,
)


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
        assert {
            "rubric_versions",
            "rubric_dimensions",
            "project_board_items",
            "runs",
            "triage_results",
            "triage_dimension_results",
            "alembic_version",
        } <= database.table_names()

        version_columns = {column["name"] for column in inspector.get_columns("rubric_versions")}
        assert {"id", "version_number", "is_active", "created_at"} <= version_columns
        dimension_columns = {column["name"] for column in inspector.get_columns("rubric_dimensions")}
        assert {"id", "rubric_version_id", "position", "name", "descriptor", "anchors"} <= dimension_columns
        item_columns = {column["name"] for column in inspector.get_columns("project_board_items")}
        assert {
            "id",
            "item_type",
            "title",
            "description",
            "provenance",
            "provenance_metadata",
            "rubric_version_id",
            "target_scores",
            "target_aggregate_score",
            "generation_run_id",
            "created_at",
        } <= item_columns
        run_columns = {column["name"] for column in inspector.get_columns("runs")}
        assert {
            "id",
            "kind",
            "status",
            "total",
            "completed",
            "error",
            "config",
            "rubric_version_id",
            "created_at",
            "started_at",
            "finished_at",
        } <= run_columns
        triage_columns = {column["name"] for column in inspector.get_columns("triage_results")}
        assert {"id", "title", "description", "item_type", "rubric_version_id", "artifact_ref", "format_adherence", "created_at"} <= triage_columns
        triage_dimension_columns = {column["name"] for column in inspector.get_columns("triage_dimension_results")}
        assert {"id", "triage_result_id", "position", "name", "score", "feedback"} <= triage_dimension_columns

        foreign_keys = inspector.get_foreign_keys("rubric_dimensions")
        assert any(key["referred_table"] == "rubric_versions" for key in foreign_keys)
        assert any(key["referred_table"] == "rubric_versions" for key in inspector.get_foreign_keys("triage_results"))
        assert any(key["referred_table"] == "triage_results" for key in inspector.get_foreign_keys("triage_dimension_results"))
        assert any(key["referred_table"] == "rubric_versions" for key in inspector.get_foreign_keys("runs"))
        assert any(key["referred_table"] == "runs" for key in inspector.get_foreign_keys("project_board_items"))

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
            table_sql = connection.execute(text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'project_board_items'")).scalar_one()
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
        assert {"rubric_versions", "rubric_dimensions", "project_board_items", "runs", "triage_results", "triage_dimension_results"} <= database.table_names()


def test_generation_run_and_synthetic_item_target_metadata_schema(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        rubric_version = RubricVersionRow(version_number=1, is_active=True)
        session.add(rubric_version)
        session.flush()
        run = RunRow(
            kind="generation",
            status=RunStatus.RUNNING,
            total=2,
            completed=1,
            config={"count": 2, "items": []},
            rubric_version_id=rubric_version.id,
        )
        session.add(run)
        session.flush()
        item = ProjectBoardItemRow(
            item_type="user_story",
            title="Synthetic item",
            description="Generated.",
            provenance=Provenance.SYNTHETIC,
            provenance_metadata={"generator_model": "strong-model", "sampling_context": {"strategy": "stratified"}},
            rubric_version_id=rubric_version.id,
            target_scores={"Clarity": 8, "Scope": 4},
            target_aggregate_score=6.0,
            generation_run_id=run.id,
        )
        session.add(item)
        session.commit()

        assert item.generation_run_id == run.id
        assert item.target_scores == {"Clarity": 8, "Scope": 4}
        assert item.target_aggregate_score == 6.0
        assert run.status is RunStatus.RUNNING

        session.add(
            ProjectBoardItemRow(
                item_type="issue",
                title="Orphaned synthetic item",
                description="Generated.",
                provenance=Provenance.SYNTHETIC,
                provenance_metadata={},
                generation_run_id=999,
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        session.add(
            RunRow(
                kind="generation",
                status=RunStatus.RUNNING,
                total=1,
                completed=2,
                config={},
                rubric_version_id=rubric_version.id,
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_triage_tables_enforce_rubric_reference_score_range_and_cascade_dimensions(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        rubric_version = RubricVersionRow(version_number=1, is_active=True)
        session.add(rubric_version)
        session.commit()
        triage = TriageResultRow(
            title="Item",
            description="Description",
            item_type="issue",
            rubric_version_id=rubric_version.id,
            artifact_ref="baseline",
            format_adherence=None,
        )
        session.add(triage)
        session.flush()
        session.add(
            TriageDimensionResultRow(
                triage_result_id=triage.id,
                position=0,
                name="Clarity",
                score=11,
                feedback="Out of range.",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        session.add_all(
            [
                TriageResultRow(
                    title="Orphan",
                    description="Description",
                    item_type="issue",
                    rubric_version_id=999,
                    artifact_ref="baseline",
                    format_adherence=None,
                )
            ]
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        valid_triage = TriageResultRow(
            title="Valid item",
            description="Description",
            item_type="user_story",
            rubric_version_id=rubric_version.id,
            artifact_ref="baseline",
            format_adherence=True,
        )
        session.add(valid_triage)
        session.flush()
        dimension_result = TriageDimensionResultRow(
            triage_result_id=valid_triage.id,
            position=0,
            name="Clarity",
            score=8,
            feedback="Clear.",
        )
        session.add(dimension_result)
        session.commit()
        dimension_id = dimension_result.id
        session.delete(session.get(TriageResultRow, valid_triage.id))
        session.commit()
        assert session.get(TriageDimensionResultRow, dimension_id) is None
