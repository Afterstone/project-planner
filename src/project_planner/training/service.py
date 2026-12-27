"""Application service facade for the synthetic training vertical."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from sqlalchemy import select
from sqlalchemy.orm import selectinload
from sqlmodel import Session

from project_planner.judge_rules import JudgeRuleSet, load_rule_set
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training.db import (
    RubricDimensionRow,
    RubricVersionRow,
    TrainingDatabase,
    TriageDimensionResultRow,
    TriageResultRow,
)
from project_planner.training.errors import (
    NoActiveRubricVersionError,
    RubricValidationError,
    RubricVersionNotFoundError,
    TriageResultNotFoundError,
)
from project_planner.training.models import (
    BASELINE_TRIAGER_ARTIFACT,
    RubricDimension,
    RubricVersion,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    TriageResult,
    expected_writing_form,
    utc_now,
    validate_dimensions,
)
from project_planner.training.rubric_model import RubricDeriver
from project_planner.training.triager import Triager

__all__ = ["TrainingService"]

_VERSION_ID = cast(Any, RubricVersionRow.id)
_VERSION_NUMBER = cast(Any, RubricVersionRow.version_number)
_VERSION_ACTIVE = cast(Any, RubricVersionRow.is_active)
_VERSION_DIMENSIONS = cast(Any, RubricVersionRow.dimensions)
_TRIAGE_ID = cast(Any, TriageResultRow.id)
_TRIAGE_DIMENSIONS = cast(Any, TriageResultRow.dimensions)


def _persisted_id(row_id: int | None, *, label: str) -> int:
    if row_id is None:  # pragma: no cover - persisted rows always have an id
        raise RuntimeError(f"Persisted {label} is missing its id.")
    return row_id


def _version_from_row(row: RubricVersionRow) -> RubricVersion:
    dimensions = tuple(
        RubricDimension(name=dimension.name, descriptor=dimension.descriptor, anchors=tuple(dimension.anchors))
        for dimension in sorted(row.dimensions, key=lambda item: item.position)
    )
    return RubricVersion(
        id=_persisted_id(row.id, label="Rubric Version"),
        version_number=row.version_number,
        dimensions=dimensions,
        is_active=row.is_active,
        created_at=row.created_at,
    )


def _triage_from_row(row: TriageResultRow) -> TriageResult:
    dimensions = tuple(
        TriageDimensionResult(name=dimension.name, score=dimension.score, feedback=dimension.feedback)
        for dimension in sorted(row.dimensions, key=lambda item: item.position)
    )
    return TriageResult(
        id=_persisted_id(row.id, label="Triage result"),
        title=row.title,
        description=row.description,
        item_type=row.item_type,
        rubric_version_id=row.rubric_version_id,
        artifact_ref=row.artifact_ref,
        dimensions=dimensions,
        format_adherence=row.format_adherence,
        created_at=row.created_at,
    )


class _UnconfiguredTriager:
    """Triager used when a direct service caller does not inject the configured role."""

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        raise LLMConfigError(
            "Triager LLM role: LLM_TRIAGER_MODEL is not set. Build the training service through TrainingAssembly with the Triager role configured."
        )


class TrainingService:
    """Single application service facade for the synthetic training vertical.

    The web sub-app (and a future CLI) call this service instead of touching SQLite or the
    strong model directly. **Rubric Versions** are immutable: deriving, editing, or activating
    a version creates or changes only the requested records, and a failed model/configuration
    call never alters the active **Rubric Version**.
    """

    def __init__(
        self,
        *,
        database_url: str,
        rubric_deriver: RubricDeriver,
        rules_loader: Callable[[], JudgeRuleSet] = load_rule_set,
        triager: Triager | None = None,
    ) -> None:
        self._database = TrainingDatabase(database_url)
        self._rubric_deriver = rubric_deriver
        self._rules_loader = rules_loader
        self._triager: Triager = triager or _UnconfiguredTriager()

    def close(self) -> None:
        """Release database connections held by the service."""
        self._database.dispose()

    def list_rubric_versions(self) -> tuple[RubricVersion, ...]:
        """Return every **Rubric Version** ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(RubricVersionRow).options(selectinload(_VERSION_DIMENSIONS)).order_by(_VERSION_NUMBER)).all()
            return tuple(_version_from_row(row) for row in rows)

    def get_rubric_version(self, version_id: int) -> RubricVersion:
        """Return one **Rubric Version** by id, raising when it does not exist."""
        with self._database.session() as session:
            row = self._require_version(session, version_id)
            return _version_from_row(row)

    def get_active_rubric_version(self) -> RubricVersion | None:
        """Return the active **Rubric Version**, or ``None`` when none is active yet."""
        with self._database.session() as session:
            row = session.scalars(
                select(RubricVersionRow).where(_VERSION_ACTIVE.is_(True)).options(selectinload(_VERSION_DIMENSIONS)).order_by(_VERSION_NUMBER.desc()).limit(1)
            ).first()
            return None if row is None else _version_from_row(row)

    def derive_rubric(self) -> RubricVersion:
        """Derive a new active **Rubric Version** from the current judge rules.

        The rules are loaded and the strong model is called before any database write, so a
        rules, configuration, or model failure leaves existing versions and the active
        selection untouched.
        """
        rules = self._rules_loader()
        try:
            dimensions = validate_dimensions(self._rubric_deriver.derive(rules))
        except RubricValidationError as exc:
            raise LLMResponseError(f"The strong model returned an invalid rubric: {exc}") from exc
        return self._store_version(dimensions, active=True)

    def create_rubric_version(self, dimensions: Sequence[RubricDimension]) -> RubricVersion:
        """Save edited quality dimensions as a new immutable, inactive **Rubric Version**."""
        normalized = validate_dimensions(dimensions)
        return self._store_version(normalized, active=False)

    def activate_rubric_version(self, version_id: int) -> RubricVersion:
        """Make one **Rubric Version** active without changing any version's contents."""
        with self._database.session() as session:
            target = self._require_version(session, version_id)
            self._deactivate_versions(session)
            target.is_active = True
            session.flush()
            session.commit()
        return self.get_rubric_version(version_id)

    def triage_item(self, item: TriageItem) -> TriageResult:
        """Evaluate ``item`` against the active **Rubric Version** and persist the **Triage**."""
        rubric_version = self.get_active_rubric_version()
        if rubric_version is None:
            raise NoActiveRubricVersionError("No active Rubric Version is available for Triage.")
        evaluation = self._triager.evaluate(item, rubric_version)
        validated = self._validated_evaluation(item, rubric_version, evaluation)
        return self._persist_triage(item, rubric_version.id, validated)

    def triage(self, *, title: str, description: str, item_type: str) -> TriageResult:
        """Convenience wrapper that triages a **Project Board Item** from raw fields."""
        return self.triage_item(TriageItem(title=title, description=description, item_type=item_type))

    def get_triage_result(self, triage_id: int) -> TriageResult:
        """Return one persisted **Triage** result by id."""
        with self._database.session() as session:
            row = session.scalars(select(TriageResultRow).where(_TRIAGE_ID == triage_id).options(selectinload(_TRIAGE_DIMENSIONS))).first()
            if row is None:
                raise TriageResultNotFoundError(f"Triage result {triage_id} does not exist.")
            return _triage_from_row(row)

    def list_triage_results(self) -> tuple[TriageResult, ...]:
        """Return every persisted **Triage** result ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(TriageResultRow).options(selectinload(_TRIAGE_DIMENSIONS)).order_by(_TRIAGE_ID)).all()
            return tuple(_triage_from_row(row) for row in rows)

    @staticmethod
    def _validated_evaluation(item: TriageItem, rubric_version: RubricVersion, evaluation: TriageEvaluation) -> TriageEvaluation:
        expected_names = tuple(dimension.name for dimension in rubric_version.dimensions)
        by_name = {result.name: result for result in evaluation.dimensions}
        if len(by_name) != len(evaluation.dimensions) or set(by_name) != set(expected_names):
            raise LLMResponseError("The Triager must return one result for each active Rubric Version dimension.")
        has_expected_form = expected_writing_form(item.item_type) is not None
        if has_expected_form and evaluation.format_adherence is None:
            raise LLMResponseError(f"The Triager did not return a Format Adherence diagnostic for Item Type {item.item_type!r}.")
        if not has_expected_form and evaluation.format_adherence is not None:
            raise LLMResponseError(f"The Triager returned a Format Adherence diagnostic for Item Type {item.item_type!r}, which has no expected writing form.")
        return TriageEvaluation(
            dimensions=tuple(by_name[name] for name in expected_names),
            format_adherence=evaluation.format_adherence,
        )

    def _persist_triage(self, item: TriageItem, rubric_version_id: int, evaluation: TriageEvaluation) -> TriageResult:
        with self._database.session() as session:
            row = TriageResultRow(
                title=item.title,
                description=item.description,
                item_type=item.item_type,
                rubric_version_id=rubric_version_id,
                artifact_ref=BASELINE_TRIAGER_ARTIFACT,
                format_adherence=evaluation.format_adherence,
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            row_id = _persisted_id(row.id, label="Triage result")
            for position, dimension in enumerate(evaluation.dimensions):
                session.add(
                    TriageDimensionResultRow(
                        triage_result_id=row_id,
                        position=position,
                        name=dimension.name,
                        score=dimension.score,
                        feedback=dimension.feedback,
                    )
                )
            session.commit()
        return self.get_triage_result(row_id)

    def _store_version(self, dimensions: Sequence[RubricDimension], *, active: bool) -> RubricVersion:
        with self._database.session() as session:
            version_number = self._next_version_number(session)
            if active:
                self._deactivate_versions(session)
            row = RubricVersionRow(version_number=version_number, is_active=active, created_at=utc_now())
            session.add(row)
            session.flush()
            row_id = _persisted_id(row.id, label="Rubric Version")
            self._add_dimensions(session, row_id, dimensions)
            session.commit()
        return self.get_rubric_version(row_id)

    @staticmethod
    def _deactivate_versions(session: Session) -> None:
        for existing in session.scalars(select(RubricVersionRow)).all():
            existing.is_active = False
        session.flush()

    @staticmethod
    def _add_dimensions(session: Session, version_id: int, dimensions: Sequence[RubricDimension]) -> None:
        for position, dimension in enumerate(dimensions):
            session.add(
                RubricDimensionRow(
                    rubric_version_id=version_id,
                    position=position,
                    name=dimension.name,
                    descriptor=dimension.descriptor,
                    anchors=list(dimension.anchors),
                )
            )

    @staticmethod
    def _next_version_number(session: Session) -> int:
        latest = session.scalars(select(_VERSION_NUMBER).order_by(_VERSION_NUMBER.desc()).limit(1)).first()
        return 1 if latest is None else latest + 1

    @staticmethod
    def _require_version(session: Session, version_id: int) -> RubricVersionRow:
        row = session.scalars(select(RubricVersionRow).where(_VERSION_ID == version_id).options(selectinload(_VERSION_DIMENSIONS))).first()
        if row is None:
            raise RubricVersionNotFoundError(f"Rubric Version {version_id} does not exist.")
        return row
