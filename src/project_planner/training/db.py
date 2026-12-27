"""SQLModel tables, SQLite engine setup, and Alembic migration entry point."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from alembic import command
from alembic.config import Config
from sqlalchemy import JSON, CheckConstraint, Column, DateTime, Engine, Enum, Index, UniqueConstraint, create_engine, event, inspect, text
from sqlalchemy.orm import Mapped, relationship, sessionmaker
from sqlalchemy.pool import NullPool
from sqlmodel import Field, Relationship, Session, SQLModel

from project_planner.training.models import GENERATION_RUN_KIND, Provenance, RunStatus, utc_now

__all__ = [
    "MIGRATIONS_DIR",
    "ExperimentRow",
    "GradingDimensionResultRow",
    "GradingResultRow",
    "OptimizationResultRow",
    "ProjectBoardItemRow",
    "RubricDimensionRow",
    "RubricVersionRow",
    "RunRow",
    "SelectionRunRow",
    "TrainingDatabase",
    "TriageDimensionResultRow",
    "TriageResultRow",
    "alembic_config",
    "upgrade_database",
]

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_SQLITE_DATABASE_PREFIX = "sqlite"


class _Cursor(Protocol):
    def execute(self, statement: str) -> object: ...

    def close(self) -> None: ...


class _DbapiConnection(Protocol):
    def cursor(self) -> _Cursor: ...


class RubricVersionRow(SQLModel, table=True):
    """Persisted immutable **Rubric Version** row."""

    __tablename__ = "rubric_versions"
    __table_args__ = (
        CheckConstraint("version_number > 0", name="ck_rubric_versions_positive_number"),
        Index("uq_rubric_versions_single_active", "is_active", unique=True, sqlite_where=text("is_active = 1")),
    )

    id: int | None = Field(default=None, primary_key=True)
    version_number: int = Field(index=True, unique=True)
    is_active: bool = Field(default=False, index=True)
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))
    dimensions: Mapped[list[RubricDimensionRow]] = Relationship(
        sa_relationship=relationship(
            "RubricDimensionRow",
            back_populates="rubric_version",
            cascade="all, delete-orphan",
            order_by="RubricDimensionRow.position",
        )
    )


class RubricDimensionRow(SQLModel, table=True):
    """Persisted quality dimension belonging to one **Rubric Version**."""

    __tablename__ = "rubric_dimensions"
    __table_args__ = (
        UniqueConstraint("rubric_version_id", "position", name="uq_rubric_dimensions_version_position"),
        UniqueConstraint("rubric_version_id", "name", name="uq_rubric_dimensions_version_name"),
        CheckConstraint("position >= 0", name="ck_rubric_dimensions_non_negative_position"),
    )

    id: int | None = Field(default=None, primary_key=True)
    rubric_version_id: int = Field(foreign_key="rubric_versions.id", index=True, ondelete="CASCADE")
    position: int = Field(default=0)
    name: str
    descriptor: str
    anchors: list[str] = Field(sa_column=Column(JSON, nullable=False))
    rubric_version: Mapped[RubricVersionRow | None] = Relationship(sa_relationship=relationship("RubricVersionRow", back_populates="dimensions"))


def _enum_column_type(enum_class: type[StrEnum], *, name: str) -> Enum:
    return Enum(
        enum_class,
        name=name,
        native_enum=False,
        create_constraint=True,
        values_callable=lambda enum: [member.value for member in enum],
    )


class ProjectBoardItemRow(SQLModel, table=True):
    """Persisted **Project Board Item** with a real/synthetic **Provenance** discriminator."""

    __tablename__ = "project_board_items"

    id: int | None = Field(default=None, primary_key=True)
    item_type: str
    title: str
    description: str = Field(default="")
    provenance: Provenance = Field(sa_column=Column(_enum_column_type(Provenance, name="ck_project_board_items_provenance"), nullable=False, index=True))
    provenance_metadata: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    rubric_version_id: int | None = Field(default=None, foreign_key="rubric_versions.id", index=True)
    target_scores: dict[str, int] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    target_aggregate_score: float | None = Field(default=None)
    generation_run_id: int | None = Field(default=None, foreign_key="runs.id", index=True)
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))


class RunRow(SQLModel, table=True):
    """Persisted background **Run** with status, progress, timestamps, and errors."""

    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint("total >= 0", name="ck_runs_non_negative_total"),
        CheckConstraint("completed >= 0 AND completed <= total", name="ck_runs_completed_within_total"),
    )

    id: int | None = Field(default=None, primary_key=True)
    kind: str = Field(default=GENERATION_RUN_KIND, index=True)
    status: RunStatus = Field(sa_column=Column(_enum_column_type(RunStatus, name="ck_runs_status"), nullable=False, index=True))
    total: int
    completed: int = 0
    error: str | None = Field(default=None)
    config: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    rubric_version_id: int | None = Field(default=None, foreign_key="rubric_versions.id", index=True)
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))
    started_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True), nullable=True))
    finished_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True), nullable=True))


class TriageResultRow(SQLModel, table=True):
    """Persisted **Triage** result referencing its **Rubric Version** and artifact."""

    __tablename__ = "triage_results"

    id: int | None = Field(default=None, primary_key=True)
    title: str
    description: str
    item_type: str
    rubric_version_id: int = Field(foreign_key="rubric_versions.id", index=True)
    artifact_ref: str
    format_adherence: bool | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))
    dimensions: Mapped[list[TriageDimensionResultRow]] = Relationship(
        sa_relationship=relationship(
            "TriageDimensionResultRow",
            back_populates="triage_result",
            cascade="all, delete-orphan",
            order_by="TriageDimensionResultRow.position",
        )
    )


class TriageDimensionResultRow(SQLModel, table=True):
    """Persisted per-dimension score and feedback for one **Triage** result."""

    __tablename__ = "triage_dimension_results"
    __table_args__ = (
        UniqueConstraint("triage_result_id", "position", name="uq_triage_dimension_results_result_position"),
        UniqueConstraint("triage_result_id", "name", name="uq_triage_dimension_results_result_name"),
        CheckConstraint("position >= 0", name="ck_triage_dimension_results_non_negative_position"),
        CheckConstraint("score >= 1 AND score <= 10", name="ck_triage_dimension_results_score_range"),
    )

    id: int | None = Field(default=None, primary_key=True)
    triage_result_id: int = Field(foreign_key="triage_results.id", index=True, ondelete="CASCADE")
    position: int = Field(default=0)
    name: str
    score: int
    feedback: str
    triage_result: Mapped[TriageResultRow | None] = Relationship(sa_relationship=relationship("TriageResultRow", back_populates="dimensions"))


class GradingResultRow(SQLModel, table=True):
    """Persisted independent **Grading** result for one **Project Board Item**."""

    __tablename__ = "grading_results"
    __table_args__ = (UniqueConstraint("item_id", name="uq_grading_results_item_id"),)

    id: int | None = Field(default=None, primary_key=True)
    item_id: int = Field(foreign_key="project_board_items.id", index=True)
    rubric_version_id: int = Field(foreign_key="rubric_versions.id", index=True)
    grading_run_id: int | None = Field(default=None, foreign_key="runs.id", index=True)
    format_adherence: bool | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))
    dimensions: Mapped[list[GradingDimensionResultRow]] = Relationship(
        sa_relationship=relationship(
            "GradingDimensionResultRow",
            back_populates="grading_result",
            cascade="all, delete-orphan",
            order_by="GradingDimensionResultRow.position",
        )
    )


class GradingDimensionResultRow(SQLModel, table=True):
    """Persisted per-dimension score and feedback for one **Grading** result."""

    __tablename__ = "grading_dimension_results"
    __table_args__ = (
        UniqueConstraint("grading_result_id", "position", name="uq_grading_dimension_results_result_position"),
        UniqueConstraint("grading_result_id", "name", name="uq_grading_dimension_results_result_name"),
        CheckConstraint("position >= 0", name="ck_grading_dimension_results_non_negative_position"),
        CheckConstraint("score >= 1 AND score <= 10", name="ck_grading_dimension_results_score_range"),
    )

    id: int | None = Field(default=None, primary_key=True)
    grading_result_id: int = Field(foreign_key="grading_results.id", index=True, ondelete="CASCADE")
    position: int = Field(default=0)
    name: str
    score: int
    feedback: str
    grading_result: Mapped[GradingResultRow | None] = Relationship(sa_relationship=relationship("GradingResultRow", back_populates="dimensions"))


class SelectionRunRow(SQLModel, table=True):
    """Persisted **Selection Strategy** run with considered and chosen item IDs."""

    __tablename__ = "selection_runs"

    id: int | None = Field(default=None, primary_key=True)
    strategy: str
    criteria: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    seed: int = 0
    considered_item_ids: list[int] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    selected_item_ids: list[int] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))


class ExperimentRow(SQLModel, table=True):
    """Immutable **Experiment** row with resolved split membership and configuration.

    Optimization results are persisted append-only in :class:`OptimizationResultRow` so this
    row's selection, split, configuration, and initial metadata are never rewritten.
    """

    __tablename__ = "experiments"

    id: int | None = Field(default=None, primary_key=True)
    name: str | None = Field(default=None, nullable=True)
    selection_run_id: int | None = Field(default=None, foreign_key="selection_runs.id", index=True)
    selection_criteria: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    split_criteria: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    seed: int = 0
    optimizer_settings: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    train_item_ids: list[int] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    validation_item_ids: list[int] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    test_item_ids: list[int] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    metrics: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    triager_artifact: str | None = Field(default=None, nullable=True)
    triager_program: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))


class OptimizationResultRow(SQLModel, table=True):
    """Persisted metrics, artifact metadata, and serialized program for one optimization **Run**."""

    __tablename__ = "optimization_results"

    run_id: int = Field(foreign_key="runs.id", primary_key=True, ondelete="CASCADE")
    experiment_id: int = Field(foreign_key="experiments.id", index=True)
    metrics: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    artifact_metadata: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    triager_artifact: str = Field(default="", nullable=False)
    triager_program: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=utc_now, sa_column=Column(DateTime(timezone=True), nullable=False))


def _enable_sqlite_foreign_keys(dbapi_connection: _DbapiConnection, _connection_record: object) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def create_engine_for_url(database_url: str) -> Engine:
    """Create a SQLAlchemy engine for the vertical's SQLite database URL."""
    if not database_url.strip():
        raise ValueError("A training database URL is required.")
    is_sqlite = database_url.startswith(_SQLITE_DATABASE_PREFIX)
    connect_args: dict[str, Any] = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(database_url, connect_args=connect_args, poolclass=NullPool, future=True)
    if is_sqlite:
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def alembic_config(database_url: str) -> Config:
    """Build an Alembic config pointing at the vertical's migration scripts."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def upgrade_database(database_url: str, revision: str = "head") -> None:
    """Initialize or upgrade a SQLite database to the requested Alembic revision."""
    command.upgrade(alembic_config(database_url), revision)


class TrainingDatabase:
    """Owns the engine and session factory for one training SQLite database."""

    def __init__(self, database_url: str, *, migrate: bool = True) -> None:
        if migrate:
            upgrade_database(database_url)
        self.database_url = database_url
        self.engine = create_engine_for_url(database_url)
        self._session_factory = sessionmaker(bind=self.engine, class_=Session, expire_on_commit=False)

    def session(self) -> Session:
        """Return a new SQLAlchemy/SQLModel session."""
        return self._session_factory()

    def table_names(self) -> set[str]:
        """Return the tables currently present in the database."""
        return set(inspect(self.engine).get_table_names())

    def dispose(self) -> None:
        """Close pooled connections."""
        self.engine.dispose()

    def __enter__(self) -> TrainingDatabase:
        return self

    def __exit__(self, *args: object) -> None:
        self.dispose()
