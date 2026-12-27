"""Schema and migration tests for Grading results."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from project_planner.training import GRADING_RUN_KIND, Provenance, RunStatus, TrainingDatabase, upgrade_database
from project_planner.training.db import (
    GradingDimensionResultRow,
    GradingResultRow,
    ProjectBoardItemRow,
    RubricVersionRow,
    RunRow,
)


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'training.db'}"


def _seed_gradeable(session: object) -> tuple[ProjectBoardItemRow, RubricVersionRow]:
    rubric_version = RubricVersionRow(version_number=1, is_active=True)
    session.add(rubric_version)  # type: ignore[attr-defined]
    session.flush()  # type: ignore[attr-defined]
    item = ProjectBoardItemRow(
        item_type="issue",
        title="Add login",
        description="Users need to log in.",
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={},
        rubric_version_id=rubric_version.id,
    )
    session.add(item)  # type: ignore[attr-defined]
    session.flush()  # type: ignore[attr-defined]
    return item, rubric_version


def test_upgrade_database_creates_grading_tables_with_constraints(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database:
        inspector = inspect(database.engine)
        assert {"grading_results", "grading_dimension_results"} <= database.table_names()
        result_columns = {column["name"] for column in inspector.get_columns("grading_results")}
        assert {"id", "item_id", "rubric_version_id", "grading_run_id", "format_adherence", "created_at"} <= result_columns
        dimension_columns = {column["name"] for column in inspector.get_columns("grading_dimension_results")}
        assert {"id", "grading_result_id", "position", "name", "score", "feedback"} <= dimension_columns
        assert any(key["referred_table"] == "project_board_items" for key in inspector.get_foreign_keys("grading_results"))
        assert any(key["referred_table"] == "rubric_versions" for key in inspector.get_foreign_keys("grading_results"))
        assert any(key["referred_table"] == "runs" for key in inspector.get_foreign_keys("grading_results"))
        runs_rubric_column = next(column for column in inspector.get_columns("runs") if column["name"] == "rubric_version_id")
        assert runs_rubric_column["nullable"] is True
        assert any(key["referred_table"] == "grading_results" for key in inspector.get_foreign_keys("grading_dimension_results"))


def test_upgrade_from_0003_preserves_items_referencing_runs_and_cleans_stale_temp_table(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url, "0003_generation_runs")
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        item, rubric_version = _seed_gradeable(session)
        run = RunRow(kind=GRADING_RUN_KIND, status=RunStatus.RUNNING, total=1, config={}, rubric_version_id=rubric_version.id)
        session.add(run)
        session.flush()
        item.generation_run_id = run.id
        session.commit()
        item_id = item.id
        run_id = run.id
        with database.engine.connect() as connection:
            connection.execute(text("CREATE TABLE _alembic_tmp_runs (id INTEGER)"))
            connection.commit()

    upgrade_database(url)

    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        assert "_alembic_tmp_runs" not in database.table_names()
        stored_item = session.get(ProjectBoardItemRow, item_id)
        assert stored_item is not None
        assert stored_item.generation_run_id == run_id
        stored_run = session.get(RunRow, run_id)
        assert stored_run is not None
        assert stored_run.rubric_version_id is not None


def test_grading_schema_rejects_duplicate_item_grade_and_out_of_range_scores(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        item, rubric_version = _seed_gradeable(session)
        run = RunRow(kind=GRADING_RUN_KIND, status=RunStatus.RUNNING, total=1, config={}, rubric_version_id=rubric_version.id)
        session.add(run)
        session.flush()
        grading = GradingResultRow(
            item_id=item.id,
            rubric_version_id=rubric_version.id,
            grading_run_id=run.id,
            format_adherence=None,
        )
        session.add(grading)
        session.flush()
        session.add(
            GradingDimensionResultRow(
                grading_result_id=grading.id,
                position=0,
                name="Clarity",
                score=11,
                feedback="Out of range.",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        item, rubric_version = _seed_gradeable(session)
        grading = GradingResultRow(item_id=item.id, rubric_version_id=rubric_version.id, grading_run_id=None, format_adherence=None)
        session.add(grading)
        session.commit()
        session.add(GradingResultRow(item_id=item.id, rubric_version_id=rubric_version.id, grading_run_id=None, format_adherence=None))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_deleting_grading_result_cascades_dimension_results(tmp_path: Path) -> None:
    url = _url(tmp_path)
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database, database.session() as session:
        item, rubric_version = _seed_gradeable(session)
        grading = GradingResultRow(item_id=item.id, rubric_version_id=rubric_version.id, grading_run_id=None, format_adherence=None)
        session.add(grading)
        session.flush()
        dimension_row = GradingDimensionResultRow(
            grading_result_id=grading.id,
            position=0,
            name="Clarity",
            score=8,
            feedback="Clear.",
        )
        session.add(dimension_row)
        session.commit()
        dimension_id = dimension_row.id
        session.delete(session.get(GradingResultRow, grading.id))
        session.commit()
        assert session.get(GradingDimensionResultRow, dimension_id) is None
