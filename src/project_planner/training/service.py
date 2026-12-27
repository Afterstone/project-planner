"""Application service facade for the synthetic training vertical."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from sqlalchemy import select
from sqlalchemy.orm import selectinload
from sqlmodel import Session

from project_planner.judge_rules import JudgeRuleSet, load_rule_set
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training.db import (
    ProjectBoardItemRow,
    RubricDimensionRow,
    RubricVersionRow,
    RunRow,
    TrainingDatabase,
    TriageDimensionResultRow,
    TriageResultRow,
)
from project_planner.training.errors import (
    GenerationValidationError,
    NoActiveRubricVersionError,
    RubricValidationError,
    RubricVersionNotFoundError,
    RunNotFoundError,
    TriageResultNotFoundError,
)
from project_planner.training.generation_model import GeneratedItemDraft, ItemWriter
from project_planner.training.models import (
    BASELINE_TRIAGER_ARTIFACT,
    TERMINAL_RUN_STATUSES,
    GenerationTarget,
    ItemType,
    Provenance,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    Run,
    RunKind,
    RunStatus,
    SyntheticProjectBoardItem,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    TriageResult,
    utc_now,
    validate_dimensions,
    validate_evaluation_against_rubric,
)
from project_planner.training.rubric_model import RubricDeriver
from project_planner.training.sampling import SamplingConfig, SamplingStrategy, StratifiedSamplingStrategy
from project_planner.training.triager import Triager

__all__ = ["TrainingService"]

_LOGGER = logging.getLogger(__name__)
_VERSION_ID = cast(Any, RubricVersionRow.id)
_VERSION_NUMBER = cast(Any, RubricVersionRow.version_number)
_VERSION_ACTIVE = cast(Any, RubricVersionRow.is_active)
_VERSION_DIMENSIONS = cast(Any, RubricVersionRow.dimensions)
_RUN_ID = cast(Any, RunRow.id)
_ITEM_ID = cast(Any, ProjectBoardItemRow.id)
_ITEM_PROVENANCE = cast(Any, ProjectBoardItemRow.provenance)
_ITEM_RUN_ID = cast(Any, ProjectBoardItemRow.run_id)
_TRIAGE_ID = cast(Any, TriageResultRow.id)
_TRIAGE_DIMENSIONS = cast(Any, TriageResultRow.dimensions)
_RUN_WAIT_POLL_SECONDS = 0.1


@dataclass(frozen=True, slots=True)
class _SamplingContext:
    """Typed provenance metadata describing how one generation target was sampled."""

    strategy: str
    run_id: int
    rubric_version_id: int
    item_type: ItemType
    topic: str
    target_scores: dict[str, int]
    aggregate_target: float

    def to_metadata(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "run_id": self.run_id,
            "rubric_version_id": self.rubric_version_id,
            "item_type": self.item_type.value,
            "topic": self.topic,
            "target_scores": dict(self.target_scores),
            "aggregate_target": self.aggregate_target,
        }


def _persisted_id(row_id: int | None, *, label: str) -> int:
    if row_id is None:  # pragma: no cover - persisted rows always have an id
        raise RuntimeError(f"Persisted {label} is missing its id.")
    return row_id


def _run_from_row(row: RunRow) -> Run:
    return Run(
        id=_persisted_id(row.id, label="Run"),
        kind=row.kind,
        status=row.status,
        total=row.total,
        completed=row.completed,
        error=row.error,
        rubric_version_id=row.rubric_version_id,
        sampling_config=dict(row.sampling_config),
        created_at=row.created_at,
        started_at=row.started_at,
        completed_at=row.completed_at,
    )


def _item_from_row(row: ProjectBoardItemRow) -> SyntheticProjectBoardItem:
    if row.target_scores is None:
        raise GenerationValidationError("Synthetic Project Board Item is missing its target Quality Profile.")
    if row.rubric_version_id is None:
        raise GenerationValidationError("Synthetic Project Board Item is missing its Rubric Version.")
    return SyntheticProjectBoardItem(
        id=_persisted_id(row.id, label="Synthetic Project Board Item"),
        item_type=row.item_type,
        title=row.title,
        description=row.description,
        rubric_version_id=row.rubric_version_id,
        target_profile=QualityProfile.from_mapping(row.target_scores),
        provenance=row.provenance,
        provenance_metadata=dict(row.provenance_metadata),
        run_id=row.run_id,
        created_at=row.created_at,
    )


def _readable_error(exc: Exception) -> str:
    message = str(exc).strip()
    return message or type(exc).__name__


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

    def __init__(  # noqa: PLR0913
        self,
        *,
        database_url: str,
        rubric_deriver: RubricDeriver,
        item_writer: ItemWriter | None = None,
        sampling_strategy: SamplingStrategy | None = None,
        rules_loader: Callable[[], JudgeRuleSet] = load_rule_set,
        triager: Triager | None = None,
    ) -> None:
        self._database = TrainingDatabase(database_url)
        self._rubric_deriver = rubric_deriver
        self._item_writer = item_writer
        self._sampling_strategy = sampling_strategy or StratifiedSamplingStrategy()
        self._rules_loader = rules_loader
        self._triager: Triager = triager or _UnconfiguredTriager()
        self._run_condition = threading.Condition()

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

    def start_generation_run(self, config: SamplingConfig) -> Run:
        """Persist a generation **Run** and execute it in-process in the background."""
        rubric = self.get_active_rubric_version()
        if rubric is None:
            raise GenerationValidationError("No active Rubric Version. Derive or activate one before starting a generation Run.")
        writer = self._item_writer
        if writer is None:
            raise GenerationValidationError("Generation requires a configured strong Item Writer.")
        targets = self._sampling_strategy.sample(rubric=rubric, config=config)
        if not targets:
            raise GenerationValidationError("The Sampling Strategy returned no generation targets.")
        self._validate_targets(targets, rubric)
        with self._database.session() as session:
            row = RunRow(
                kind=RunKind.GENERATION,
                status=RunStatus.PENDING,
                total=len(targets),
                completed=0,
                error=None,
                rubric_version_id=rubric.id,
                sampling_config=config.to_metadata(),
                created_at=utc_now(),
            )
            session.add(row)
            session.commit()
            run = _run_from_row(row)
        worker = threading.Thread(
            target=self._execute_generation,
            args=(run.id, rubric, targets, writer),
            name=f"training-generation-run-{run.id}",
            daemon=True,
        )
        worker.start()
        return run

    def get_run(self, run_id: int) -> Run:
        """Return one persisted **Run** by id, raising when it does not exist."""
        with self._database.session() as session:
            return _run_from_row(self._require_run(session, run_id))

    def list_runs(self) -> tuple[Run, ...]:
        """Return every persisted **Run**, newest first."""
        with self._database.session() as session:
            rows = session.scalars(select(RunRow).order_by(_RUN_ID.desc())).all()
            return tuple(_run_from_row(row) for row in rows)

    def list_generated_items(self, *, run_id: int | None = None) -> tuple[SyntheticProjectBoardItem, ...]:
        """Return generated **Synthetic Project Board Items**, optionally filtered by **Run**."""
        with self._database.session() as session:
            statement = select(ProjectBoardItemRow).where(_ITEM_PROVENANCE == Provenance.SYNTHETIC)
            if run_id is not None:
                statement = statement.where(_ITEM_RUN_ID == run_id)
            rows = session.scalars(statement.order_by(_ITEM_ID)).all()
            return tuple(_item_from_row(row) for row in rows)

    def wait_for_run(self, run_id: int, *, timeout: float = 30.0) -> Run:
        """Block until a **Run** reaches a terminal status or ``timeout`` elapses."""
        deadline = time.monotonic() + timeout
        while True:
            run = self.get_run(run_id)
            if run.status in TERMINAL_RUN_STATUSES:
                return run
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for Run {run_id} to finish.")
            self._wait_for_run_update(timeout=min(remaining, _RUN_WAIT_POLL_SECONDS))

    def iter_run_events(self, run_id: int) -> Iterator[Run]:
        """Yield persisted **Run** snapshots as progress changes until it is terminal."""
        self.get_run(run_id)
        last: Run | None = None
        while True:
            run = self.get_run(run_id)
            if last is None or run != last:
                yield run
                last = run
            if run.status in TERMINAL_RUN_STATUSES:
                return
            self._wait_for_run_update(timeout=_RUN_WAIT_POLL_SECONDS)

    def triage_item(self, item: TriageItem) -> TriageResult:
        """Evaluate ``item`` against the active **Rubric Version** and persist the **Triage**."""
        rubric_version = self.get_active_rubric_version()
        if rubric_version is None:
            raise NoActiveRubricVersionError("No active Rubric Version is available for Triage.")
        evaluation = self._triager.evaluate(item, rubric_version)
        validated = validate_evaluation_against_rubric(evaluation, item=item, rubric_version=rubric_version)
        return self._persist_triage(item, rubric_version.id, validated)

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

    def _execute_generation(
        self,
        run_id: int,
        rubric: RubricVersion,
        targets: Sequence[GenerationTarget],
        writer: ItemWriter,
    ) -> None:
        try:
            self._update_run(run_id, status=RunStatus.RUNNING, started_at=utc_now())
            self._notify_run_change()
            for target in targets:
                draft = writer.write(target=target, rubric=rubric)
                self._persist_generated_item(run_id, rubric, target, draft)
                self._notify_run_change()
            self._update_run(run_id, status=RunStatus.COMPLETED, completed_at=utc_now())
        except Exception as exc:
            _LOGGER.warning("Generation Run %s failed: %s", run_id, exc)
            try:
                self._update_run(run_id, status=RunStatus.FAILED, error=_readable_error(exc), completed_at=utc_now())
            except Exception:
                _LOGGER.exception("Could not persist failure for generation Run %s", run_id)
        finally:
            self._notify_run_change()

    def _persist_generated_item(
        self,
        run_id: int,
        rubric: RubricVersion,
        target: GenerationTarget,
        draft: GeneratedItemDraft,
    ) -> None:
        profile = target.quality_profile
        sampling_context = _SamplingContext(
            strategy=self._sampling_strategy.name,
            run_id=run_id,
            rubric_version_id=rubric.id,
            item_type=target.item_type,
            topic=target.topic,
            target_scores=profile.target_scores,
            aggregate_target=profile.aggregate_target,
        ).to_metadata()
        with self._database.session() as session:
            run_row = self._require_run(session, run_id)
            session.add(
                ProjectBoardItemRow(
                    item_type=target.item_type,
                    title=draft.title,
                    description=draft.description,
                    provenance=Provenance.SYNTHETIC,
                    provenance_metadata={
                        "generator_model": draft.generator_model,
                        "sampling_context": sampling_context,
                    },
                    rubric_version_id=rubric.id,
                    run_id=run_id,
                    target_scores=profile.target_scores,
                    target_aggregate=profile.aggregate_target,
                    created_at=utc_now(),
                )
            )
            run_row.completed += 1
            session.commit()

    def _update_run(
        self,
        run_id: int,
        *,
        status: RunStatus,
        error: str | None = None,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
    ) -> None:
        with self._database.session() as session:
            row = self._require_run(session, run_id)
            row.status = status
            if status is RunStatus.FAILED:
                row.error = error
            if started_at is not None:
                row.started_at = started_at
            if completed_at is not None:
                row.completed_at = completed_at
            session.commit()

    def _wait_for_run_update(self, *, timeout: float) -> None:
        with self._run_condition:
            self._run_condition.wait(timeout=timeout)

    def _notify_run_change(self) -> None:
        with self._run_condition:
            self._run_condition.notify_all()

    @staticmethod
    def _validate_targets(targets: Sequence[GenerationTarget], rubric: RubricVersion) -> None:
        rubric_dimensions = {dimension.name for dimension in rubric.dimensions}
        for index, target in enumerate(targets, start=1):
            profile_dimensions = set(target.quality_profile.target_scores)
            if profile_dimensions != rubric_dimensions:
                raise GenerationValidationError(
                    f"Sampling target #{index} Quality Profile dimensions {sorted(profile_dimensions)} "
                    f"must match the active Rubric Version dimensions {sorted(rubric_dimensions)}."
                )

    @staticmethod
    def _require_run(session: Session, run_id: int) -> RunRow:
        row = session.scalars(select(RunRow).where(_RUN_ID == run_id)).first()
        if row is None:
            raise RunNotFoundError(f"Run {run_id} does not exist.")
        return row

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
