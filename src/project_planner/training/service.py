"""Application service facade for the synthetic training vertical."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

import dspy
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from sqlmodel import Session

from project_planner.judge_rules import JudgeRuleSet, load_rule_set
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training.containers import to_jsonable
from project_planner.training.db import (
    ExperimentRow,
    GradingDimensionResultRow,
    GradingResultRow,
    OptimizationResultRow,
    ProjectBoardItemRow,
    RubricDimensionRow,
    RubricVersionRow,
    RunRow,
    SelectionRunRow,
    TrainingDatabase,
    TriageDimensionResultRow,
    TriageResultRow,
)
from project_planner.training.errors import (
    ExperimentNotFoundError,
    ExperimentValidationError,
    GenerationValidationError,
    GradingValidationError,
    NoActiveRubricVersionError,
    OptimizationValidationError,
    RubricValidationError,
    RubricVersionNotFoundError,
    RunNotFoundError,
    SelectionRunNotFoundError,
    SelectionValidationError,
    TriagerArtifactMismatchError,
    TriagerArtifactNotFoundError,
    TriagerArtifactValidationError,
    TriageResultNotFoundError,
)
from project_planner.training.experiment import (
    DEFAULT_SPLIT_SEED,
    ExperimentConfig,
    SplitConfig,
    resolve_split,
)
from project_planner.training.generator import GenerationRequest, SyntheticItemContent, SyntheticItemGenerator
from project_planner.training.grading import Grader
from project_planner.training.models import (
    BASELINE_TRIAGER_ARTIFACT,
    DEFAULT_TARGET_GRADE_TOLERANCE,
    GENERATION_RUN_KIND,
    GRADING_RUN_KIND,
    OPTIMIZATION_RUN_KIND,
    Experiment,
    GradingDimensionResult,
    GradingEvaluation,
    GradingResult,
    ProjectBoardItem,
    Provenance,
    QualityBand,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    Run,
    RunStatus,
    SelectionRun,
    SplitMembership,
    TrainingExample,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    TriageResult,
    normalize_item_type,
    utc_now,
    validate_dimensions,
    validate_evaluation_against_rubric,
    validate_grading_evaluation_against_rubric,
)
from project_planner.training.optimization import (
    DEFAULT_OPTIMIZER,
    OptimizationRequest,
    OptimizationResult,
    Optimizer,
    TriagerArtifact,
    TriagerArtifactKind,
    TriagerArtifactOption,
    evaluate_triager_split,
    experiment_triager_artifact_ref,
    normalize_optimizer_name,
    parse_experiment_triager_artifact_ref,
    resolve_builtin_optimizer,
    supported_optimizer_names,
    triager_artifact_metadata,
)
from project_planner.training.rubric_model import RubricDeriver
from project_planner.training.sampling import GenerationTarget, SamplingConfig, SamplingStrategy, StratifiedSamplingStrategy
from project_planner.training.selection import (
    RandomCappedSelectionStrategy,
    SelectionConfig,
    SelectionResult,
    SelectionStrategy,
    StratifiedSelectionStrategy,
)
from project_planner.training.triager import Triager

__all__ = ["TrainingService"]

_RUN_POLL_INTERVAL = 0.02
_VERSION_ID = cast(Any, RubricVersionRow.id)
_VERSION_NUMBER = cast(Any, RubricVersionRow.version_number)
_VERSION_ACTIVE = cast(Any, RubricVersionRow.is_active)
_VERSION_DIMENSIONS = cast(Any, RubricVersionRow.dimensions)
_TRIAGE_ID = cast(Any, TriageResultRow.id)
_TRIAGE_DIMENSIONS = cast(Any, TriageResultRow.dimensions)
_GRADING_ID = cast(Any, GradingResultRow.id)
_GRADING_ITEM_ID = cast(Any, GradingResultRow.item_id)
_GRADING_RUN_ID = cast(Any, GradingResultRow.grading_run_id)
_GRADING_DIMENSIONS = cast(Any, GradingResultRow.dimensions)
_RUN_ID = cast(Any, RunRow.id)
_RUN_KIND = cast(Any, RunRow.kind)
_SELECTION_RUN_ID = cast(Any, SelectionRunRow.id)
_EXPERIMENT_ID = cast(Any, ExperimentRow.id)
_OPTIMIZATION_RUN_ID = cast(Any, OptimizationResultRow.run_id)
_OPTIMIZATION_EXPERIMENT_ID = cast(Any, OptimizationResultRow.experiment_id)
_ITEM_ID = cast(Any, ProjectBoardItemRow.id)
_ITEM_TYPE = cast(Any, ProjectBoardItemRow.item_type)
_ITEM_RUN_ID = cast(Any, ProjectBoardItemRow.generation_run_id)
_ITEM_RUBRIC_VERSION_ID = cast(Any, ProjectBoardItemRow.rubric_version_id)
_ITEM_PROVENANCE = cast(Any, ProjectBoardItemRow.provenance)
_BUILTIN_SELECTION_STRATEGIES: dict[str, type[StratifiedSelectionStrategy] | type[RandomCappedSelectionStrategy]] = {
    "stratified": StratifiedSelectionStrategy,
    "random_capped": RandomCappedSelectionStrategy,
}


def _persisted_id(row_id: int | None, *, label: str) -> int:
    if row_id is None:  # pragma: no cover - persisted rows always have an id
        raise RuntimeError(f"Persisted {label} is missing its id.")
    return row_id


def _json_object(value: Mapping[str, Any]) -> dict[str, Any]:
    converted = to_jsonable(value)
    if not isinstance(converted, dict):
        raise RuntimeError("Expected a mapping when converting to a JSON object.")  # pragma: no cover
    return converted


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


def _grading_from_row(row: GradingResultRow) -> GradingResult:
    dimensions = tuple(
        GradingDimensionResult(name=dimension.name, score=dimension.score, feedback=dimension.feedback)
        for dimension in sorted(row.dimensions, key=lambda item: item.position)
    )
    return GradingResult(
        id=_persisted_id(row.id, label="Grading result"),
        item_id=row.item_id,
        rubric_version_id=row.rubric_version_id,
        grading_run_id=row.grading_run_id,
        dimensions=dimensions,
        format_adherence=row.format_adherence,
        created_at=row.created_at,
    )


def _selection_run_from_row(row: SelectionRunRow) -> SelectionRun:
    return SelectionRun(
        id=_persisted_id(row.id, label="selection run"),
        strategy=row.strategy,
        criteria=dict(row.criteria),
        seed=row.seed,
        considered_item_ids=tuple(row.considered_item_ids),
        selected_item_ids=tuple(row.selected_item_ids),
        created_at=row.created_at,
    )


def _experiment_from_row(row: ExperimentRow, optimization_result: OptimizationResultRow | None = None) -> Experiment:
    metrics = dict(row.metrics) if optimization_result is None else dict(optimization_result.metrics)
    triager_artifact = row.triager_artifact if optimization_result is None else optimization_result.triager_artifact or None
    if optimization_result is not None:
        triager_program = dict(optimization_result.triager_program)
    else:
        triager_program = None if row.triager_program is None else dict(row.triager_program)
    return Experiment(
        id=_persisted_id(row.id, label="Experiment"),
        name=row.name,
        selection_run_id=row.selection_run_id,
        selection_criteria=dict(row.selection_criteria),
        split_criteria=dict(row.split_criteria),
        seed=row.seed,
        optimizer_settings=dict(row.optimizer_settings),
        split=SplitMembership(
            train_item_ids=tuple(row.train_item_ids),
            validation_item_ids=tuple(row.validation_item_ids),
            test_item_ids=tuple(row.test_item_ids),
        ),
        metrics=metrics,
        triager_artifact=triager_artifact,
        created_at=row.created_at,
        triager_program=triager_program,
    )


def _latest_optimization_result(session: Session, experiment_id: int) -> OptimizationResultRow | None:
    return session.scalars(
        select(OptimizationResultRow).where(_OPTIMIZATION_EXPERIMENT_ID == experiment_id).order_by(_OPTIMIZATION_RUN_ID.desc()).limit(1)
    ).first()


def _artifact_trained_at(artifact: TriagerArtifact, *, fallback: datetime) -> datetime:
    raw = artifact.metadata.get("trained_at")
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return fallback
        if parsed.tzinfo is not None:
            return parsed
    return fallback


def _optimization_result_from_row(row: OptimizationResultRow) -> dict[str, Any]:
    return {
        "experiment_id": row.experiment_id,
        "metrics": dict(row.metrics),
        "artifact": dict(row.artifact_metadata),
    }


def _run_from_row(row: RunRow, *, result: Mapping[str, Any] | None = None) -> Run:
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
        result=None if result is None else dict(result),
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


def _readable_run_error(exc: Exception, *, fallback: str = "Run failed.") -> str:
    message = str(exc).strip()
    return message or f"{type(exc).__name__}: {fallback}"


def _require_run(session: Session, run_id: int, *, kind: str | None = None) -> RunRow:
    statement = select(RunRow).where(_RUN_ID == run_id)
    if kind is not None:
        statement = statement.where(_RUN_KIND == kind)
    row = session.scalars(statement).first()
    if row is None:
        raise RunNotFoundError(f"Run {run_id} does not exist.")
    return row


def _ungraded_synthetic_filters() -> tuple[Any, ...]:
    graded_item_ids = select(_GRADING_ITEM_ID)
    return (_ITEM_PROVENANCE == Provenance.SYNTHETIC, _ITEM_ID.not_in(graded_item_ids))


_TRIAGER_LM_UNSET_MESSAGE = (
    "Triager LLM role: LLM_TRIAGER_MODEL is not set. Build the training service through TrainingAssembly with the Triager role configured."
)


class _UnconfiguredTriager:
    """Triager used when a direct service caller does not inject the configured role."""

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        raise LLMConfigError(_TRIAGER_LM_UNSET_MESSAGE)


def _raise_triager_lm_config() -> dspy.LM:
    raise LLMConfigError(_TRIAGER_LM_UNSET_MESSAGE)


class _UnconfiguredGenerator:
    """Strong generation collaborator used when a direct service caller omitted one."""

    model_name = "<unset>"

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        raise LLMConfigError(
            "Strong LLM role: LLM_STRONG_MODEL is not set. Build the training service through TrainingAssembly with the strong role configured."
        )


class _UnconfiguredGrader:
    """Strong grading collaborator used when a direct service caller omitted one."""

    def evaluate(self, item: ProjectBoardItem, rubric_version: RubricVersion) -> GradingEvaluation:
        raise LLMConfigError(
            "Strong LLM role: LLM_STRONG_MODEL is not set. Build the training service through TrainingAssembly with the strong role configured."
        )


@dataclass(frozen=True, slots=True)
class _OptimizationCompletion:
    experiment_id: int
    metrics: Mapping[str, Any]
    artifact: TriagerArtifact
    artifact_ref: str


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
        grader: Grader | None = None,
        sampling_strategy: SamplingStrategy | None = None,
        selection_strategy: SelectionStrategy | None = None,
        optimizer: Optimizer | None = None,
        artifact_triager_factory: Callable[[TriagerArtifact], Triager] | None = None,
        triager_lm_factory: Callable[[], dspy.LM] | None = None,
    ) -> None:
        self._database = TrainingDatabase(database_url)
        self._rubric_deriver = rubric_deriver
        self._rules_loader = rules_loader
        self._triager: Triager = triager or _UnconfiguredTriager()
        self._generator: SyntheticItemGenerator = generator or _UnconfiguredGenerator()
        self._grader: Grader = grader or _UnconfiguredGrader()
        self._sampling_strategy: SamplingStrategy = sampling_strategy or StratifiedSamplingStrategy()
        self._selection_strategy: SelectionStrategy = selection_strategy or StratifiedSelectionStrategy()
        self._optimizer = optimizer
        self._artifact_triager_factory = artifact_triager_factory
        self._triager_lm_factory: Callable[[], dspy.LM] = triager_lm_factory or _raise_triager_lm_config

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

    def triage_item(self, item: TriageItem, *, artifact_ref: str = BASELINE_TRIAGER_ARTIFACT) -> TriageResult:
        """Evaluate ``item`` against the active **Rubric Version** and persist the **Triage**."""
        rubric_version = self.get_active_rubric_version()
        if rubric_version is None:
            raise NoActiveRubricVersionError("No active Rubric Version is available for Triage.")
        resolved_ref = self._resolve_triage_artifact_ref(artifact_ref)
        if resolved_ref == BASELINE_TRIAGER_ARTIFACT:
            triager: Triager = self._triager
        else:
            experiment_id = parse_experiment_triager_artifact_ref(resolved_ref)
            if experiment_id is None:
                raise TriagerArtifactValidationError(f"Unknown Triager artifact {resolved_ref!r}.")
            resolved_ref = experiment_triager_artifact_ref(experiment_id)
            experiment = self.get_experiment(experiment_id)
            if experiment.triager_program is None:
                raise TriagerArtifactNotFoundError(f"Experiment {experiment_id} has no optimized Triager artifact.")
            artifact = TriagerArtifact.from_dict(experiment.triager_program)
            if artifact.rubric_version_id != rubric_version.id:
                raise TriagerArtifactMismatchError(
                    f"Optimized Triager artifact {resolved_ref} was trained for Rubric Version {artifact.rubric_version_id}, "
                    f"not active Rubric Version {rubric_version.id}."
                )
            triager = self._build_artifact_triager(artifact)
        evaluation = triager.evaluate(item, rubric_version)
        validated = validate_evaluation_against_rubric(evaluation, item=item, rubric_version=rubric_version)
        return self._persist_triage(item, rubric_version.id, validated, artifact_ref=resolved_ref)

    @staticmethod
    def _resolve_triage_artifact_ref(artifact_ref: str | None) -> str:
        if artifact_ref is None:
            return BASELINE_TRIAGER_ARTIFACT
        if not isinstance(artifact_ref, str):
            raise TriagerArtifactValidationError("Triage artifact reference must be a string.")
        resolved = artifact_ref.strip()
        if not resolved:
            raise TriagerArtifactValidationError("Triage artifact reference must not be empty.")
        return resolved

    def _build_artifact_triager(self, artifact: TriagerArtifact) -> Triager:
        if self._artifact_triager_factory is not None:
            return self._artifact_triager_factory(artifact)
        return artifact.build_triager(lm_factory=self._triager_lm_factory)

    def list_triager_artifacts(self) -> tuple[TriagerArtifactOption, ...]:
        """Return the baseline **Triager** program and optimized artifacts compatible with the active **Rubric Version**."""
        active_version = self.get_active_rubric_version()
        options = [
            TriagerArtifactOption(
                ref=BASELINE_TRIAGER_ARTIFACT,
                kind=TriagerArtifactKind.BASELINE,
                label="Baseline Triager",
                experiment_id=None,
                rubric_version_id=None,
                optimizer=None,
                created_at=None,
            )
        ]
        if active_version is None:
            return tuple(options)
        for experiment in self.list_experiments():
            if experiment.triager_program is None:
                continue
            artifact = TriagerArtifact.from_dict(experiment.triager_program)
            if artifact.rubric_version_id != active_version.id:
                continue
            ref = experiment.triager_artifact or experiment_triager_artifact_ref(experiment.id)
            if parse_experiment_triager_artifact_ref(ref) != experiment.id:
                ref = experiment_triager_artifact_ref(experiment.id)
            label = experiment.name or f"Experiment #{experiment.id}"
            options.append(
                TriagerArtifactOption(
                    ref=ref,
                    kind=TriagerArtifactKind.OPTIMIZED,
                    label=f"{label} · {artifact.optimizer}",
                    experiment_id=experiment.id,
                    rubric_version_id=artifact.rubric_version_id,
                    optimizer=artifact.optimizer,
                    created_at=_artifact_trained_at(artifact, fallback=experiment.created_at),
                )
            )
        return tuple(options)

    def get_experiment_artifact(self, experiment_id: int) -> TriagerArtifact:
        """Return the deserialized optimized **Triager** artifact stored on an **Experiment**."""
        experiment = self.get_experiment(experiment_id)
        if experiment.triager_program is None:
            raise TriagerArtifactNotFoundError(f"Experiment {experiment_id} has no optimized Triager artifact.")
        return TriagerArtifact.from_dict(experiment.triager_program)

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
                kind=GENERATION_RUN_KIND,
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
        """Return one persisted generation **Run** by id."""
        with self._database.session() as session:
            return _run_from_row(_require_run(session, run_id, kind=GENERATION_RUN_KIND))

    def list_generation_runs(self) -> tuple[Run, ...]:
        """Return every persisted generation **Run** ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(RunRow).where(_RUN_KIND == GENERATION_RUN_KIND).order_by(_RUN_ID)).all()
            return tuple(_run_from_row(row) for row in rows)

    def list_project_board_items(
        self,
        *,
        run_id: int | None = None,
        provenance: Provenance | None = None,
    ) -> tuple[ProjectBoardItem, ...]:
        """Return persisted **Project Board Items**, optionally filtered by **Run** or **Provenance**."""
        with self._database.session() as session:
            statement = select(ProjectBoardItemRow).order_by(_ITEM_ID)
            if run_id is not None:
                statement = statement.where(_ITEM_RUN_ID == run_id)
            if provenance is not None:
                statement = statement.where(_ITEM_PROVENANCE == provenance)
            rows = session.scalars(statement).all()
            return tuple(_item_from_row(row) for row in rows)

    def stream_generation_run(self, run_id: int) -> Iterator[Run]:
        """Yield generation **Run** snapshots from the current persisted state until terminal."""
        return self._stream_run(self.get_generation_run, run_id)

    def wait_for_generation_run(self, run_id: int, *, timeout: float = 10.0) -> Run:
        """Wait for a generation **Run** to reach a terminal status, returning its final snapshot."""
        return self._wait_for_run(self.get_generation_run, run_id, timeout=timeout)

    def stream_grading_run(self, run_id: int) -> Iterator[Run]:
        """Yield grading **Run** snapshots from the current persisted state until terminal."""
        return self._stream_run(self.get_grading_run, run_id)

    def wait_for_grading_run(self, run_id: int, *, timeout: float = 10.0) -> Run:
        """Wait for a grading **Run** to reach a terminal status, returning its final snapshot."""
        return self._wait_for_run(self.get_grading_run, run_id, timeout=timeout)

    def _stream_run(self, getter: Callable[[int], Run], run_id: int) -> Iterator[Run]:
        initial = getter(run_id)

        def _stream() -> Iterator[Run]:
            current = initial
            yield current
            while not current.is_terminal:
                time.sleep(_RUN_POLL_INTERVAL)
                updated = getter(run_id)
                if updated != current:
                    current = updated
                    yield current

        return _stream()

    def _wait_for_run(self, getter: Callable[[int], Run], run_id: int, *, timeout: float) -> Run:
        deadline = time.monotonic() + timeout
        current = getter(run_id)
        while not current.is_terminal:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Run {run_id} did not finish within {timeout} seconds.")
            time.sleep(_RUN_POLL_INTERVAL)
            current = getter(run_id)
        return current

    def start_grading(self) -> Run:
        """Persist a grading **Run** over ungraded synthetic items and start it in-process."""
        with self._database.session() as session:
            item_rows = session.scalars(select(ProjectBoardItemRow).where(*_ungraded_synthetic_filters()).order_by(_ITEM_ID)).all()
            if not item_rows and session.scalars(select(_VERSION_ID).limit(1)).first() is None:
                raise NoActiveRubricVersionError("No active Rubric Version is available for Grading.")
            item_ids = tuple(_persisted_id(item.id, label="Project Board Item") for item in item_rows)
            rubric_ids = {item.rubric_version_id for item in item_rows if item.rubric_version_id is not None}
            run_rubric_version_id = next(iter(rubric_ids)) if len(rubric_ids) == 1 else None
            row = RunRow(
                kind=GRADING_RUN_KIND,
                status=RunStatus.PENDING,
                total=len(item_ids),
                completed=0,
                config={"item_ids": list(item_ids)},
                rubric_version_id=run_rubric_version_id,
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            run_id = _persisted_id(row.id, label="Run")
            session.commit()
            run = _run_from_row(row)
        worker = threading.Thread(
            target=self._execute_grading_run,
            args=(run_id, item_ids),
            name=f"project-planner-grading-{run_id}",
            daemon=True,
        )
        worker.start()
        return run

    def get_grading_run(self, run_id: int) -> Run:
        """Return one persisted grading **Run** by id."""
        with self._database.session() as session:
            return _run_from_row(_require_run(session, run_id, kind=GRADING_RUN_KIND))

    def list_grading_runs(self) -> tuple[Run, ...]:
        """Return every persisted grading **Run** ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(RunRow).where(_RUN_KIND == GRADING_RUN_KIND).order_by(_RUN_ID)).all()
            return tuple(_run_from_row(row) for row in rows)

    def list_grading_results(self, *, run_id: int | None = None) -> tuple[GradingResult, ...]:
        """Return persisted **Grading** results, optionally filtered to one **Run**."""
        with self._database.session() as session:
            statement = select(GradingResultRow).options(selectinload(_GRADING_DIMENSIONS)).order_by(_GRADING_ID)
            if run_id is not None:
                statement = statement.where(_GRADING_RUN_ID == run_id)
            rows = session.scalars(statement).all()
            return tuple(_grading_from_row(row) for row in rows)

    def list_ungraded_synthetic_items(self) -> tuple[ProjectBoardItem, ...]:
        """Return synthetic **Project Board Items** that have no **Grading** result yet."""
        with self._database.session() as session:
            rows = session.scalars(select(ProjectBoardItemRow).where(*_ungraded_synthetic_filters()).order_by(_ITEM_ID)).all()
            return tuple(_item_from_row(row) for row in rows)

    def list_dataset(
        self,
        *,
        item_type: str | None = None,
        rubric_version_id: int | None = None,
        quality_band: QualityBand | str | None = None,
        disagreement: bool | None = None,
        tolerance: float = DEFAULT_TARGET_GRADE_TOLERANCE,
    ) -> tuple[TrainingExample, ...]:
        """Return graded synthetic **Project Board Items** from the shared **Dataset**, with filters."""
        if not math.isfinite(tolerance) or tolerance < 0:
            raise GradingValidationError("Target-grade disagreement tolerance must be a finite number of 0 or greater.")
        band = self._normalize_quality_band(quality_band)
        normalized_item_type: str | None = None
        if item_type is not None:
            try:
                normalized_item_type = normalize_item_type(item_type)
            except Exception as exc:
                raise GradingValidationError(f"Unknown Item Type filter {item_type!r}.") from exc
        with self._database.session() as session:
            statement = (
                select(GradingResultRow)
                .join(ProjectBoardItemRow, _GRADING_ITEM_ID == _ITEM_ID)
                .where(_ITEM_PROVENANCE == Provenance.SYNTHETIC)
                .options(selectinload(_GRADING_DIMENSIONS))
                .order_by(_GRADING_ITEM_ID)
            )
            if normalized_item_type is not None:
                statement = statement.where(_ITEM_TYPE == normalized_item_type)
            if rubric_version_id is not None:
                statement = statement.where(_ITEM_RUBRIC_VERSION_ID == rubric_version_id)
            grading_by_item_id = {row.item_id: _grading_from_row(row) for row in session.scalars(statement).all()}
            if not grading_by_item_id:
                return ()
            item_rows = session.scalars(select(ProjectBoardItemRow).where(_ITEM_ID.in_(grading_by_item_id)).order_by(_ITEM_ID)).all()
            item_and_grading = tuple((_item_from_row(row), grading_by_item_id[_persisted_id(row.id, label="Project Board Item")]) for row in item_rows)
        examples: list[TrainingExample] = []
        for item, grading in item_and_grading:
            example = TrainingExample(item=item, grading=grading)
            if band is not None and example.quality_band is not band:
                continue
            if disagreement is not None and example.has_target_grade_disagreement(tolerance=tolerance) is not disagreement:
                continue
            examples.append(example)
        return tuple(examples)

    @staticmethod
    def _normalize_quality_band(quality_band: QualityBand | str | None) -> QualityBand | None:
        if quality_band is None:
            return None
        if isinstance(quality_band, QualityBand):
            return quality_band
        try:
            return QualityBand(str(quality_band).strip().casefold())
        except ValueError as exc:
            expected = ", ".join(band.value for band in QualityBand)
            raise GradingValidationError(f"Unknown quality band {quality_band!r}. Expected one of: {expected}.") from exc

    def run_selection(self, config: SelectionConfig | None = None) -> SelectionRun:
        """Run the configured **Selection Strategy** over the shared **Dataset** and persist it."""
        resolved = SelectionConfig() if config is None else config
        if not isinstance(resolved, SelectionConfig):
            raise SelectionValidationError("Selection criteria must be a SelectionConfig.")
        examples = self.list_dataset(tolerance=resolved.tolerance)
        _, selection_run = self._execute_selection(resolved, examples)
        return selection_run

    def get_selection_run(self, selection_run_id: int) -> SelectionRun:
        """Return one persisted selection run by id."""
        with self._database.session() as session:
            row = session.scalars(select(SelectionRunRow).where(_SELECTION_RUN_ID == selection_run_id)).first()
            if row is None:
                raise SelectionRunNotFoundError(f"Selection run {selection_run_id} does not exist.")
            return _selection_run_from_row(row)

    def list_selection_runs(self) -> tuple[SelectionRun, ...]:
        """Return every persisted selection run ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(SelectionRunRow).order_by(_SELECTION_RUN_ID)).all()
            return tuple(_selection_run_from_row(row) for row in rows)

    def list_selection_run_examples(self, selection_run_id: int) -> tuple[TrainingExample, ...]:
        """Return the selected **Training Examples** for one persisted selection run."""
        selection_run = self.get_selection_run(selection_run_id)
        selected_ids = set(selection_run.selected_item_ids)
        return tuple(example for example in self.list_dataset() if example.item_id in selected_ids)

    def create_experiment(  # noqa: PLR0913 - supports config object or explicit criteria overrides
        self,
        config: ExperimentConfig | None = None,
        *,
        name: str | None = None,
        selection: SelectionConfig | None = None,
        split: SplitConfig | None = None,
        seed: int | None = None,
        optimizer_settings: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        triager_artifact: str | None = None,
    ) -> Experiment:
        """Dynamically select from the **Dataset**, resolve a split, and persist an **Experiment**."""
        overrides_given = any(value is not None for value in (name, selection, split, seed, optimizer_settings, metrics, triager_artifact))
        if config is not None:
            if overrides_given:
                raise ExperimentValidationError("Pass either an ExperimentConfig or explicit Experiment settings, not both.")
            resolved = config
        else:
            resolved = ExperimentConfig(
                name=name,
                selection=SelectionConfig() if selection is None else selection,
                split=SplitConfig() if split is None else split,
                seed=DEFAULT_SPLIT_SEED if seed is None else seed,
                optimizer_settings={} if optimizer_settings is None else optimizer_settings,
                metrics={} if metrics is None else metrics,
                triager_artifact=triager_artifact,
            )
        if not isinstance(resolved, ExperimentConfig):
            raise ExperimentValidationError("Experiment settings must be an ExperimentConfig.")
        examples = self.list_dataset(tolerance=resolved.selection.tolerance)
        result, selection_run = self._execute_selection(resolved.selection, examples)
        by_id = {example.item_id: example for example in examples}
        selected_examples = tuple(by_id[item_id] for item_id in result.selected_item_ids if item_id in by_id)
        resolved_split = resolve_split(selected_examples, resolved.split, resolved.seed)
        with self._database.session() as session:
            row = ExperimentRow(
                name=resolved.name,
                selection_run_id=selection_run.id,
                selection_criteria=dict(selection_run.criteria),
                split_criteria=resolved.split.to_dict(),
                seed=resolved.seed,
                optimizer_settings=dict(resolved.optimizer_settings),
                train_item_ids=list(resolved_split.train_item_ids),
                validation_item_ids=list(resolved_split.validation_item_ids),
                test_item_ids=list(resolved_split.test_item_ids),
                metrics=dict(resolved.metrics),
                triager_artifact=resolved.triager_artifact,
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            experiment_id = _persisted_id(row.id, label="Experiment")
            session.commit()
        return self.get_experiment(experiment_id)

    def get_experiment(self, experiment_id: int) -> Experiment:
        """Return one persisted **Experiment** by id with its latest optimization result overlaid."""
        with self._database.session() as session:
            row = session.scalars(select(ExperimentRow).where(_EXPERIMENT_ID == experiment_id)).first()
            if row is None:
                raise ExperimentNotFoundError(f"Experiment {experiment_id} does not exist.")
            return _experiment_from_row(row, _latest_optimization_result(session, experiment_id))

    def list_experiments(self) -> tuple[Experiment, ...]:
        """Return every persisted **Experiment** ordered from oldest to newest."""
        with self._database.session() as session:
            rows = session.scalars(select(ExperimentRow).order_by(_EXPERIMENT_ID)).all()
            latest_results: dict[int, OptimizationResultRow] = {}
            for result_row in session.scalars(select(OptimizationResultRow).order_by(_OPTIMIZATION_RUN_ID)).all():
                latest_results[result_row.experiment_id] = result_row
            return tuple(_experiment_from_row(row, latest_results.get(_persisted_id(row.id, label="Experiment"))) for row in rows)

    def list_experiment_examples(self, experiment_id: int) -> tuple[TrainingExample, ...]:
        """Return the selected **Training Examples** used by one **Experiment**."""
        experiment = self.get_experiment(experiment_id)
        selected_ids = set(experiment.all_item_ids)
        return tuple(example for example in self.list_dataset() if example.item_id in selected_ids)

    def start_optimization(self, experiment_id: int) -> Run:
        """Persist an optimization **Run** for an **Experiment** and start it in-process."""
        experiment = self.get_experiment(experiment_id)
        settings = dict(experiment.optimizer_settings)
        optimizer = self._resolve_optimizer(settings)
        examples_by_id = {example.item_id: example for example in self.list_dataset()}
        train_examples = self._split_examples(examples_by_id, experiment.train_item_ids, split_name="train", experiment_id=experiment_id)
        validation_examples = self._split_examples(
            examples_by_id,
            experiment.validation_item_ids,
            split_name="validation",
            experiment_id=experiment_id,
        )
        test_examples = self._split_examples(examples_by_id, experiment.test_item_ids, split_name="test", experiment_id=experiment_id)
        if not train_examples:
            raise OptimizationValidationError(f"Experiment {experiment_id} has no train Training Examples to optimize on.")
        rubric_version = self._optimization_rubric_version(experiment_id, (*train_examples, *validation_examples, *test_examples))
        total = len(train_examples) + len(validation_examples) + len(test_examples)
        config = {
            "experiment_id": experiment_id,
            "optimizer": optimizer.name,
            "optimizer_settings": settings,
            "rubric_version_id": rubric_version.id,
            "train_item_ids": list(experiment.train_item_ids),
            "validation_item_ids": list(experiment.validation_item_ids),
            "test_item_ids": list(experiment.test_item_ids),
        }
        with self._database.session() as session:
            row = RunRow(
                kind=OPTIMIZATION_RUN_KIND,
                status=RunStatus.PENDING,
                total=total,
                completed=0,
                config=config,
                rubric_version_id=rubric_version.id,
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            run_id = _persisted_id(row.id, label="Run")
            session.commit()
            run = _run_from_row(row)
        worker = threading.Thread(
            target=self._execute_optimization_run,
            args=(
                run_id,
                experiment_id,
                rubric_version,
                train_examples,
                validation_examples,
                test_examples,
                settings,
                experiment.seed,
                optimizer,
            ),
            name=f"project-planner-optimization-{run_id}",
            daemon=True,
        )
        worker.start()
        return run

    def get_optimization_run(self, run_id: int) -> Run:
        """Return one persisted optimization **Run** by id."""
        with self._database.session() as session:
            row = _require_run(session, run_id, kind=OPTIMIZATION_RUN_KIND)
            result_row = session.get(OptimizationResultRow, run_id)
            result = None if result_row is None else _optimization_result_from_row(result_row)
            return _run_from_row(row, result=result)

    def list_optimization_runs(self, *, experiment_id: int | None = None) -> tuple[Run, ...]:
        """Return persisted optimization **Runs**, optionally filtered to one **Experiment**."""
        with self._database.session() as session:
            rows = session.scalars(select(RunRow).where(_RUN_KIND == OPTIMIZATION_RUN_KIND).order_by(_RUN_ID)).all()
            result_rows = session.scalars(select(OptimizationResultRow)).all()
            results_by_run = {result_row.run_id: _optimization_result_from_row(result_row) for result_row in result_rows}
            runs = tuple(_run_from_row(row, result=results_by_run.get(_persisted_id(row.id, label="Run"))) for row in rows)
        if experiment_id is None:
            return runs
        return tuple(run for run in runs if run.config.get("experiment_id") == experiment_id)

    def stream_optimization_run(self, run_id: int) -> Iterator[Run]:
        """Yield optimization **Run** snapshots from the current persisted state until terminal."""
        return self._stream_run(self.get_optimization_run, run_id)

    def wait_for_optimization_run(self, run_id: int, *, timeout: float = 10.0) -> Run:
        """Wait for an optimization **Run** to reach a terminal status, returning its final snapshot."""
        return self._wait_for_run(self.get_optimization_run, run_id, timeout=timeout)

    def _resolve_optimizer(self, settings: Mapping[str, Any]) -> Optimizer:
        requested = settings.get("optimizer", DEFAULT_OPTIMIZER)
        if requested is None:
            requested = DEFAULT_OPTIMIZER
        normalized = normalize_optimizer_name(requested)
        if self._optimizer is not None and normalize_optimizer_name(self._optimizer.name) == normalized:
            return self._optimizer
        try:
            return resolve_builtin_optimizer(normalized, lm_factory=self._triager_lm_factory)
        except OptimizationValidationError as exc:
            if self._optimizer is not None:
                expected = ", ".join(dict.fromkeys((*supported_optimizer_names(), self._optimizer.name)))
                raise OptimizationValidationError(f"Unknown Optimizer {requested!r}. Expected one of: {expected}.") from exc
            raise

    @staticmethod
    def _split_examples(
        examples_by_id: Mapping[int, TrainingExample],
        item_ids: Sequence[int],
        *,
        split_name: str,
        experiment_id: int,
    ) -> tuple[TrainingExample, ...]:
        resolved: list[TrainingExample] = []
        for item_id in item_ids:
            example = examples_by_id.get(item_id)
            if example is None:
                raise OptimizationValidationError(
                    f"Experiment {experiment_id} {split_name} split item {item_id} is not a graded Training Example in the Dataset."
                )
            resolved.append(example)
        return tuple(resolved)

    def _optimization_rubric_version(self, experiment_id: int, examples: Sequence[TrainingExample]) -> RubricVersion:
        rubric_ids = {example.grading.rubric_version_id for example in examples}
        if len(rubric_ids) != 1:
            joined = ", ".join(str(rubric_id) for rubric_id in sorted(rubric_ids)) or "none"
            raise OptimizationValidationError(
                f"Experiment {experiment_id} mixed Rubric Versions ({joined}); "
                "optimization requires one Rubric Version across the train, validation, and test splits."
            )
        rubric_version_id = next(iter(rubric_ids))
        try:
            return self.get_rubric_version(rubric_version_id)
        except RubricVersionNotFoundError as exc:
            raise OptimizationValidationError(f"Experiment {experiment_id} references missing Rubric Version {rubric_version_id}.") from exc

    def _execute_optimization_run(  # noqa: PLR0913, PLR0917 - background worker receives the resolved split and settings
        self,
        run_id: int,
        experiment_id: int,
        rubric_version: RubricVersion,
        train_examples: Sequence[TrainingExample],
        validation_examples: Sequence[TrainingExample],
        test_examples: Sequence[TrainingExample],
        settings: Mapping[str, Any],
        seed: int,
        optimizer: Optimizer,
    ) -> None:
        try:
            self._mark_run_running(run_id)
            train_total = len(train_examples)
            reported_train = 0

            def report_training_progress(completed_steps: int, total_steps: int) -> None:
                nonlocal reported_train
                if total_steps <= 0:
                    return
                target = min(train_total, (train_total * completed_steps) // total_steps)
                delta = target - reported_train
                if delta > 0:
                    reported_train = target
                    self._increment_run(run_id, delta)

            request = OptimizationRequest(
                rubric_version=rubric_version,
                train_examples=tuple(train_examples),
                validation_examples=tuple(validation_examples),
                test_examples=tuple(test_examples),
                optimizer_settings=settings,
                seed=seed,
                on_progress=report_training_progress,
            )
            result = optimizer.optimize(request)
            if not isinstance(result, OptimizationResult):
                raise OptimizationValidationError(f"Optimizer returned an invalid result: {type(result).__name__}.")
            artifact = self._validated_optimization_artifact(result.artifact, rubric_version)
            self._increment_run(run_id, train_total - reported_train)
            triager = self._build_artifact_triager(artifact)
            validation_metrics = evaluate_triager_split(
                triager=triager,
                examples=validation_examples,
                rubric_version=rubric_version,
                on_example=lambda: self._increment_run(run_id),
            )
            test_metrics = evaluate_triager_split(
                triager=triager,
                examples=test_examples,
                rubric_version=rubric_version,
                on_example=lambda: self._increment_run(run_id),
            )
            metrics: dict[str, Any] = {
                "primary_metric": "per_dimension_mae",
                "optimizer": artifact.optimizer,
                "validation": validation_metrics,
                "test": test_metrics,
            }
            if result.diagnostics:
                metrics["optimizer_diagnostics"] = _json_object(result.diagnostics)
            trained_at = utc_now()
            artifact = artifact.with_metadata(
                {
                    "experiment_id": experiment_id,
                    "trained_at": trained_at.isoformat(),
                    "train_example_count": len(train_examples),
                    "validation_example_count": len(validation_examples),
                    "test_example_count": len(test_examples),
                    "optimizer_settings": dict(settings),
                }
            )
            artifact_ref = experiment_triager_artifact_ref(experiment_id)
            self._complete_optimization_run(
                run_id,
                _OptimizationCompletion(experiment_id=experiment_id, metrics=metrics, artifact=artifact, artifact_ref=artifact_ref),
            )
        except Exception as exc:
            self._fail_run(run_id, _readable_run_error(exc, fallback="optimization failed."))

    @staticmethod
    def _validated_optimization_artifact(artifact: TriagerArtifact, rubric_version: RubricVersion) -> TriagerArtifact:
        if not isinstance(artifact, TriagerArtifact):
            raise OptimizationValidationError("Optimizer must return a TriagerArtifact.")
        if artifact.rubric_version_id != rubric_version.id:
            raise OptimizationValidationError(f"Optimizer returned an artifact for Rubric Version {artifact.rubric_version_id}, expected {rubric_version.id}.")
        expected_names = tuple(dimension.name for dimension in rubric_version.dimensions)
        if tuple(artifact.dimensions.keys()) != expected_names:
            raise OptimizationValidationError("Optimized Triager artifact dimensions do not match the Experiment Rubric Version.")
        return artifact

    def _increment_run(self, run_id: int, amount: int = 1) -> None:
        if amount <= 0:
            return
        with self._database.session() as session:
            row = _require_run(session, run_id)
            row.completed = min(row.total, row.completed + amount)
            session.commit()

    def _resolve_selection_strategy(self, config: SelectionConfig) -> SelectionStrategy:
        if config.strategy is None:
            return self._selection_strategy
        injected_name = getattr(self._selection_strategy, "name", None)
        if injected_name == config.strategy:
            return self._selection_strategy
        strategy_type = _BUILTIN_SELECTION_STRATEGIES.get(config.strategy)
        if strategy_type is None:
            expected = ", ".join(sorted(_BUILTIN_SELECTION_STRATEGIES))
            raise SelectionValidationError(f"Unknown Selection Strategy {config.strategy!r}. Expected one of: {expected}.")
        return strategy_type()

    def _execute_selection(
        self,
        config: SelectionConfig,
        examples: Sequence[TrainingExample],
    ) -> tuple[SelectionResult, SelectionRun]:
        strategy = self._resolve_selection_strategy(config)
        strategy_name = getattr(strategy, "name", type(strategy).__name__)
        raw_result = strategy.select(examples, config)
        if not isinstance(raw_result, SelectionResult):
            raise SelectionValidationError(f"Selection Strategy returned an invalid result: {type(raw_result).__name__}.")
        result = raw_result
        criteria: dict[str, Any] = {**config.to_dict(), "strategy": strategy_name}
        with self._database.session() as session:
            row = SelectionRunRow(
                strategy=strategy_name,
                criteria=criteria,
                seed=config.seed,
                considered_item_ids=list(result.considered_item_ids),
                selected_item_ids=list(result.selected_item_ids),
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            run_id = _persisted_id(row.id, label="selection run")
            session.commit()
        return result, self.get_selection_run(run_id)

    def _execute_grading_run(self, run_id: int, item_ids: Sequence[int]) -> None:
        try:
            self._mark_run_running(run_id)
            for item_id in item_ids:
                item, rubric_version = self._load_grading_target(item_id)
                evaluation = self._grader.evaluate(item, rubric_version)
                if not isinstance(evaluation, GradingEvaluation):
                    raise LLMResponseError(f"The strong Grading model returned an invalid Grading result: {type(evaluation).__name__}.")
                validated = validate_grading_evaluation_against_rubric(
                    evaluation,
                    item_type=item.item_type,
                    rubric_version=rubric_version,
                )
                self._persist_grading_result(
                    run_id=run_id,
                    item_id=item.id,
                    rubric_version_id=rubric_version.id,
                    evaluation=validated,
                )
        except Exception as exc:
            self._fail_run(run_id, _readable_run_error(exc, fallback="grading failed."))
        else:
            self._complete_run(run_id)

    def _load_grading_target(self, item_id: int) -> tuple[ProjectBoardItem, RubricVersion]:
        with self._database.session() as session:
            item_row = session.scalars(select(ProjectBoardItemRow).where(_ITEM_ID == item_id)).first()
            if item_row is None:
                raise RunNotFoundError(f"Project Board Item {item_id} does not exist.")
            if item_row.rubric_version_id is None:
                raise GradingValidationError(f"Synthetic Project Board Item {item_id} has no Rubric Version to grade against.")
            rubric_row = self._require_version(session, item_row.rubric_version_id)
            return _item_from_row(item_row), _version_from_row(rubric_row)

    def _persist_grading_result(
        self,
        *,
        run_id: int,
        item_id: int,
        rubric_version_id: int,
        evaluation: GradingEvaluation,
    ) -> None:
        with self._database.session() as session:
            row = GradingResultRow(
                item_id=item_id,
                rubric_version_id=rubric_version_id,
                grading_run_id=run_id,
                format_adherence=evaluation.format_adherence,
                created_at=utc_now(),
            )
            session.add(row)
            session.flush()
            row_id = _persisted_id(row.id, label="Grading result")
            for position, dimension in enumerate(evaluation.dimensions):
                session.add(
                    GradingDimensionResultRow(
                        grading_result_id=row_id,
                        position=position,
                        name=dimension.name,
                        score=dimension.score,
                        feedback=dimension.feedback,
                    )
                )
            run_row = _require_run(session, run_id)
            run_row.completed += 1
            session.commit()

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
                content = self._validated_synthetic_content(self._generator.generate(request))
                self._persist_synthetic_item(run_id=run_id, request=request, content=content, config=config)
        except Exception as exc:
            self._fail_run(run_id, _readable_run_error(exc, fallback="generation failed."))
        else:
            self._complete_run(run_id)

    @staticmethod
    def _validated_synthetic_content(content: object) -> SyntheticItemContent:
        if not isinstance(content, SyntheticItemContent):
            raise LLMResponseError(f"The strong generation model returned an invalid Synthetic Project Board Item: {type(content).__name__}.")
        return content

    def _mark_run_running(self, run_id: int) -> None:
        with self._database.session() as session:
            row = _require_run(session, run_id)
            row.status = RunStatus.RUNNING
            row.started_at = utc_now()
            session.commit()

    def _complete_run(self, run_id: int) -> None:
        with self._database.session() as session:
            row = _require_run(session, run_id)
            row.status = RunStatus.COMPLETED
            row.completed = row.total
            row.error = None
            row.finished_at = utc_now()
            session.commit()

    def _complete_optimization_run(self, run_id: int, completion: _OptimizationCompletion) -> None:
        artifact_metadata = triager_artifact_metadata(completion.artifact, ref=completion.artifact_ref)
        with self._database.session() as session:
            row = _require_run(session, run_id, kind=OPTIMIZATION_RUN_KIND)
            row.status = RunStatus.COMPLETED
            row.completed = row.total
            row.error = None
            row.finished_at = utc_now()
            session.add(
                OptimizationResultRow(
                    run_id=run_id,
                    experiment_id=completion.experiment_id,
                    metrics=_json_object(completion.metrics),
                    artifact_metadata=_json_object(artifact_metadata),
                    triager_artifact=completion.artifact_ref,
                    triager_program=_json_object(completion.artifact.to_dict()),
                    created_at=utc_now(),
                )
            )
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

    def _persist_synthetic_item(
        self,
        *,
        run_id: int,
        request: GenerationRequest,
        content: SyntheticItemContent,
        config: SamplingConfig,
    ) -> None:
        target = request.target
        strategy_name = getattr(self._sampling_strategy, "name", type(self._sampling_strategy).__name__)
        sampling_context: dict[str, Any] = {
            "strategy": strategy_name,
            "run_id": run_id,
            "config": config.to_dict(),
            "target": {
                "item_type": target.item_type,
                "topic": target.topic,
                "quality_profile": target.quality_profile.to_dict(),
            },
        }
        metadata: dict[str, Any] = {
            "generator_model": self._generator.model_name,
            "sampling_context": sampling_context,
        }
        with self._database.session() as session:
            run_row = _require_run(session, run_id)
            session.add(
                ProjectBoardItemRow(
                    item_type=target.item_type,
                    title=content.title,
                    description=content.description,
                    provenance=Provenance.SYNTHETIC,
                    provenance_metadata=metadata,
                    rubric_version_id=request.rubric_version.id,
                    target_scores=dict(target.quality_profile.targets),
                    target_aggregate_score=target.quality_profile.aggregate_target,
                    generation_run_id=run_id,
                    created_at=utc_now(),
                )
            )
            run_row.completed += 1
            session.commit()

    def _persist_triage(
        self,
        item: TriageItem,
        rubric_version_id: int,
        evaluation: TriageEvaluation,
        *,
        artifact_ref: str = BASELINE_TRIAGER_ARTIFACT,
    ) -> TriageResult:
        with self._database.session() as session:
            row = TriageResultRow(
                title=item.title,
                description=item.description,
                item_type=item.item_type,
                rubric_version_id=rubric_version_id,
                artifact_ref=artifact_ref,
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
