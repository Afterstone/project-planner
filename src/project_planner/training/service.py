"""Application service facade for the synthetic training vertical."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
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
from project_planner.training.generator import GeneratedItemContent, GenerationRequest, SyntheticItemGenerator
from project_planner.training.models import (
    BASELINE_TRIAGER_ARTIFACT,
    ProjectBoardItem,
    Provenance,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    Run,
    RunStatus,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    TriageResult,
    utc_now,
    validate_dimensions,
    validate_evaluation_against_rubric,
)
from project_planner.training.rubric_model import RubricDeriver
from project_planner.training.sampling import GenerationTarget, SamplingConfig, SamplingStrategy, StratifiedSamplingStrategy
from project_planner.training.triager import Triager

__all__ = ["TrainingService"]

_RUN_POLL_INTERVAL = 0.02
_VERSION_ID = cast(Any, RubricVersionRow.id)
_VERSION_NUMBER = cast(Any, RubricVersionRow.version_number)
_VERSION_ACTIVE = cast(Any, RubricVersionRow.is_active)
_VERSION_DIMENSIONS = cast(Any, RubricVersionRow.dimensions)
_TRIAGE_ID = cast(Any, TriageResultRow.id)
_TRIAGE_DIMENSIONS = cast(Any, TriageResultRow.dimensions)
_RUN_ID = cast(Any, RunRow.id)
_ITEM_ID = cast(Any, ProjectBoardItemRow.id)
_ITEM_RUN_ID = cast(Any, ProjectBoardItemRow.generation_run_id)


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


def _run_from_row(row: RunRow) -> Run:
    return Run(
        id=_persisted_id(row.id, label="Run"),
        kind=row.kind,
        status=RunStatus(row.status),
        completed=row.completed,
        total=row.total,
        error=row.error,
        config=dict(row.config),
        rubric_version_id=row.rubric_version_id,
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
    )


def _item_from_row(row: ProjectBoardItemRow) -> ProjectBoardItem:
    profile = None if row.target_scores is None else QualityProfile(targets=row.target_scores)
    return ProjectBoardItem(
        id=_persisted_id(row.id, label="Project Board Item"),
        item_type=row.item_type,
        title=row.title,
        description=row.description,
        provenance=Provenance(row.provenance),
        provenance_metadata=dict(row.provenance_metadata),
        rubric_version_id=row.rubric_version_id,
        target_quality_profile=profile,
        generation_run_id=row.generation_run_id,
        created_at=row.created_at,
    )


def _readable_run_error(exc: Exception) -> str:
    message = str(exc).strip()
    return message or f"{type(exc).__name__}: generation failed."


class _UnconfiguredTriager:
    """Triager used when a direct service caller does not inject the configured role."""

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        raise LLMConfigError(
            "Triager LLM role: LLM_TRIAGER_MODEL is not set. Build the training service through TrainingAssembly with the Triager role configured."
        )


class _UnconfiguredGenerator:
    """Strong generation collaborator used when a direct service caller omitted one."""

    model_name = "<unset>"

    def generate(self, request: GenerationRequest) -> GeneratedItemContent:
        raise LLMConfigError(
            "Strong LLM role: LLM_STRONG_MODEL is not set. Build the training service through TrainingAssembly with the strong role configured."
        )


class TrainingService:
    """Single application service facade for the synthetic training vertical.

    The web sub-app (and a future CLI) call this service instead of touching SQLite or the
    strong model directly. **Rubric Versions** are immutable: deriving, editing, or activating
    a version creates or changes only the requested records, and a failed model/configuration
    call never alters the active **Rubric Version**.
    """

    def __init__(  # noqa: PLR0913 - constructor collects the vertical's collaborators
        self,
        *,
        database_url: str,
        rubric_deriver: RubricDeriver,
        rules_loader: Callable[[], JudgeRuleSet] = load_rule_set,
        triager: Triager | None = None,
        generator: SyntheticItemGenerator | None = None,
        sampling_strategy: SamplingStrategy | None = None,
    ) -> None:
        self._database = TrainingDatabase(database_url)
        self._rubric_deriver = rubric_deriver
        self._rules_loader = rules_loader
        self._triager: Triager = triager or _UnconfiguredTriager()
        self._generator: SyntheticItemGenerator = generator or _UnconfiguredGenerator()
        self._sampling_strategy: SamplingStrategy = sampling_strategy or StratifiedSamplingStrategy()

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

    def start_generation(self, config: SamplingConfig) -> Run:
        """Persist a generation **Run**, start it in-process, and return its initial snapshot."""
        rubric_version = self.get_active_rubric_version()
        if rubric_version is None:
            raise NoActiveRubricVersionError("No active Rubric Version is available for generation.")
        config.validate_against(rubric_version)
        targets = tuple(self._sampling_strategy.sample(rubric_version, config))
        if len(targets) != config.count:
            raise GenerationValidationError(f"Sampling Strategy returned {len(targets)} targets for a requested count of {config.count}.")
        with self._database.session() as session:
            row = RunRow(
                kind="generation",
                status=RunStatus.PENDING,
                total=len(targets),
                completed=0,
                config=config.to_dict(),
                rubric_version_id=rubric_version.id,
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            run_id = _persisted_id(row.id, label="Run")
            session.commit()
            run = _run_from_row(row)
        worker = threading.Thread(
            target=self._execute_generation_run,
            args=(run_id, rubric_version, targets, config),
            name=f"project-planner-generation-{run_id}",
            daemon=True,
        )
        worker.start()
        return run

    def get_generation_run(self, run_id: int) -> Run:
        """Return one persisted **Run** by id."""
        with self._database.session() as session:
            row = session.scalars(select(RunRow).where(_RUN_ID == run_id)).first()
            if row is None:
                raise RunNotFoundError(f"Run {run_id} does not exist.")
            return _run_from_row(row)

    def list_generation_runs(self) -> tuple[Run, ...]:
        """Return every persisted **Run** ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(RunRow).order_by(_RUN_ID)).all()
            return tuple(_run_from_row(row) for row in rows)

    def list_project_board_items(self, *, run_id: int | None = None) -> tuple[ProjectBoardItem, ...]:
        """Return persisted **Project Board Items**, optionally filtered to one **Run**."""
        with self._database.session() as session:
            statement = select(ProjectBoardItemRow).order_by(_ITEM_ID)
            if run_id is not None:
                statement = statement.where(_ITEM_RUN_ID == run_id)
            rows = session.scalars(statement).all()
            return tuple(_item_from_row(row) for row in rows)

    def stream_generation_run(self, run_id: int) -> Iterator[Run]:
        """Yield **Run** snapshots from the current persisted state until it is terminal."""
        initial = self.get_generation_run(run_id)

        def _stream() -> Iterator[Run]:
            current = initial
            yield current
            while not current.is_terminal:
                time.sleep(_RUN_POLL_INTERVAL)
                updated = self.get_generation_run(run_id)
                if updated != current:
                    current = updated
                    yield current

        return _stream()

    def wait_for_generation_run(self, run_id: int, *, timeout: float = 10.0) -> Run:
        """Wait for a **Run** to reach a terminal status, returning its final snapshot."""
        deadline = time.monotonic() + timeout
        current = self.get_generation_run(run_id)
        while not current.is_terminal:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Run {run_id} did not finish within {timeout} seconds.")
            time.sleep(_RUN_POLL_INTERVAL)
            current = self.get_generation_run(run_id)
        return current

    def _execute_generation_run(
        self,
        run_id: int,
        rubric_version: RubricVersion,
        targets: Sequence[GenerationTarget],
        config: SamplingConfig,
    ) -> None:
        try:
            self._mark_run_running(run_id)
            for target in targets:
                request = GenerationRequest(rubric_version=rubric_version, target=target)
                content = self._validated_generated_content(self._generator.generate(request))
                self._persist_generated_item(
                    run_id=run_id,
                    rubric_version_id=rubric_version.id,
                    target=target,
                    content=content,
                    config=config,
                )
        except Exception as exc:
            self._fail_run(run_id, _readable_run_error(exc))
        else:
            self._complete_run(run_id)

    @staticmethod
    def _validated_generated_content(content: object) -> GeneratedItemContent:
        if not isinstance(content, GeneratedItemContent):
            raise LLMResponseError(f"The strong generation model returned an invalid item: {type(content).__name__}.")
        return content

    def _mark_run_running(self, run_id: int) -> None:
        with self._database.session() as session:
            row = session.scalars(select(RunRow).where(_RUN_ID == run_id)).first()
            if row is None:
                raise RunNotFoundError(f"Run {run_id} does not exist.")
            row.status = RunStatus.RUNNING
            row.started_at = utc_now()
            session.commit()

    def _complete_run(self, run_id: int) -> None:
        with self._database.session() as session:
            row = session.scalars(select(RunRow).where(_RUN_ID == run_id)).first()
            if row is None:
                raise RunNotFoundError(f"Run {run_id} does not exist.")
            row.status = RunStatus.COMPLETED
            row.completed = row.total
            row.error = None
            row.finished_at = utc_now()
            session.commit()

    def _fail_run(self, run_id: int, error: str) -> None:
        with self._database.session() as session:
            row = session.scalars(select(RunRow).where(_RUN_ID == run_id)).first()
            if row is None:
                return
            row.status = RunStatus.FAILED
            row.error = error
            row.finished_at = utc_now()
            session.commit()

    def _persist_generated_item(
        self,
        *,
        run_id: int,
        rubric_version_id: int,
        target: GenerationTarget,
        content: GeneratedItemContent,
        config: SamplingConfig,
    ) -> None:
        strategy_name = getattr(self._sampling_strategy, "name", type(self._sampling_strategy).__name__)
        sampling_context: dict[str, Any] = {
            "strategy": strategy_name,
            "run_id": run_id,
            "config": config.to_dict(),
            "target": {
                "item_type": target.item_type,
                "topic": target.topic,
                "quality_profile": {
                    "targets": dict(target.quality_profile.targets),
                    "aggregate_target": target.quality_profile.aggregate_target,
                },
            },
        }
        metadata: dict[str, Any] = {
            "generator_model": self._generator.model_name,
            "sampling_context": sampling_context,
        }
        with self._database.session() as session:
            run_row = session.scalars(select(RunRow).where(_RUN_ID == run_id)).first()
            if run_row is None:
                raise RunNotFoundError(f"Run {run_id} does not exist.")
            session.add(
                ProjectBoardItemRow(
                    item_type=target.item_type,
                    title=content.title,
                    description=content.description,
                    provenance=Provenance.SYNTHETIC,
                    provenance_metadata=metadata,
                    rubric_version_id=rubric_version_id,
                    target_scores=dict(target.quality_profile.targets),
                    target_aggregate_score=target.quality_profile.aggregate_target,
                    generation_run_id=run_id,
                    created_at=utc_now(),
                )
            )
            run_row.completed += 1
            session.commit()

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
