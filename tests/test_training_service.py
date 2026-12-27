"""Service-level tests for Rubric Version management with a temporary SQLite database."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from rubric_dimension_helpers import anchors, dimension

from project_planner.judge_rules import DEFAULT_RULE_SET, JudgeRuleSet, RuleFileError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    RubricDimension,
    RubricValidationError,
    RubricVersion,
    RubricVersionNotFoundError,
    TrainingService,
)
from project_planner.training.models import validate_dimensions


class _FakeRubricDeriver:
    def __init__(self, dimensions: tuple[RubricDimension, ...] | None = None, error: Exception | None = None) -> None:
        self.dimensions = dimensions or (dimension("Clarity"), dimension("Actionability"))
        self.error = error
        self.calls: list[JudgeRuleSet] = []

    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        self.calls.append(rules)
        if self.error is not None:
            raise self.error
        return self.dimensions


class _RulesLoader:
    def __init__(self, rules: JudgeRuleSet = DEFAULT_RULE_SET, error: Exception | None = None) -> None:
        self.rules = rules
        self.error = error
        self.calls = 0

    def __call__(self) -> JudgeRuleSet:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.rules


def _service(
    tmp_path: Path,
    *,
    deriver: _FakeRubricDeriver | None = None,
    rules_loader: _RulesLoader | None = None,
) -> tuple[TrainingService, _FakeRubricDeriver, _RulesLoader]:
    fake_deriver = deriver or _FakeRubricDeriver()
    loader = rules_loader or _RulesLoader()
    service = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=fake_deriver,
        rules_loader=loader,
    )
    return service, fake_deriver, loader


def test_service_initializes_database_and_starts_with_no_active_rubric_version(tmp_path: Path) -> None:
    service, _, _ = _service(tmp_path)

    assert service.get_active_rubric_version() is None
    assert service.list_rubric_versions() == ()
    assert (tmp_path / "training.db").exists()


def test_derive_rubric_uses_current_rules_and_persists_active_rubric_version(tmp_path: Path) -> None:
    service, deriver, loader = _service(tmp_path)

    version = service.derive_rubric()

    assert loader.calls == 1
    assert deriver.calls == [DEFAULT_RULE_SET]
    assert version.version_number == 1
    assert version.is_active is True
    assert version.dimensions == (dimension("Clarity"), dimension("Actionability"))
    assert service.get_active_rubric_version() == version
    assert service.list_rubric_versions() == (version,)

    reopened = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_FakeRubricDeriver(),
        rules_loader=_RulesLoader(),
    )
    assert reopened.get_active_rubric_version() == version


def test_service_returns_real_created_at_matching_persisted_timestamp(tmp_path: Path) -> None:
    service, _, _ = _service(tmp_path)
    before = datetime.now(UTC)
    version = service.derive_rubric()
    after = datetime.now(UTC)

    created_at = version.created_at
    assert isinstance(created_at, datetime)
    assert created_at.isoformat()
    persisted_timestamp = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=UTC)
    assert before <= persisted_timestamp <= after
    assert service.get_rubric_version(version.id).created_at == created_at
    assert service.get_active_rubric_version().created_at == created_at
    assert service.list_rubric_versions()[0].created_at == created_at

    reopened = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_FakeRubricDeriver(),
        rules_loader=_RulesLoader(),
    )
    assert reopened.get_rubric_version(version.id).created_at == created_at
    assert reopened.get_active_rubric_version().created_at == created_at
    assert reopened.list_rubric_versions()[0].created_at == created_at


def test_create_rubric_version_is_immutable_and_activation_switches_active(tmp_path: Path) -> None:
    service, _, _ = _service(tmp_path)
    original = service.derive_rubric()
    original_snapshot = service.get_rubric_version(original.id)

    edited_dimensions = (
        dimension("Clarity", descriptor="Updated clarity descriptor", prefix="Edited"),
        dimension("Scope", descriptor="Scope descriptor"),
    )
    created = service.create_rubric_version(edited_dimensions)

    assert created.id != original.id
    assert created.version_number == 2
    assert created.is_active is False
    assert created.dimensions == edited_dimensions
    assert service.get_active_rubric_version() == original
    assert service.get_rubric_version(original.id) == original_snapshot

    activated = service.activate_rubric_version(created.id)

    assert activated.is_active is True
    assert activated.dimensions == edited_dimensions
    assert service.get_active_rubric_version().id == created.id
    unchanged_original = service.get_rubric_version(original.id)
    assert unchanged_original.is_active is False
    assert unchanged_original.id == original_snapshot.id
    assert unchanged_original.version_number == original_snapshot.version_number
    assert unchanged_original.created_at == original_snapshot.created_at
    assert unchanged_original.dimensions == original_snapshot.dimensions

    versions = service.list_rubric_versions()
    assert [version.version_number for version in versions] == [1, 2]
    assert [version.is_active for version in versions] == [False, True]


def test_derive_rubric_creates_next_version_and_activates_it(tmp_path: Path) -> None:
    service, deriver, _ = _service(tmp_path)
    first = service.derive_rubric()
    edited = service.create_rubric_version((dimension("Scope"),))
    service.activate_rubric_version(edited.id)
    deriver.dimensions = (dimension("Specificity"), dimension("Verification"))

    derived = service.derive_rubric()

    assert derived.version_number == 3
    assert derived.is_active is True
    assert derived.dimensions == (dimension("Specificity"), dimension("Verification"))
    assert [version.is_active for version in service.list_rubric_versions()] == [False, False, True]
    assert service.get_rubric_version(first.id).dimensions == first.dimensions


def test_get_and_activate_unknown_version_raise_readable_error_and_keep_active(tmp_path: Path) -> None:
    service, _, _ = _service(tmp_path)
    active = service.derive_rubric()

    with pytest.raises(RubricVersionNotFoundError, match=r"Rubric Version 999 does not exist\."):
        service.get_rubric_version(999)
    with pytest.raises(RubricVersionNotFoundError, match=r"Rubric Version 999 does not exist\."):
        service.activate_rubric_version(999)

    assert service.get_active_rubric_version().id == active.id


@pytest.mark.parametrize(
    "dimensions",
    [
        (),
        (dimension(), dimension(name="Clarity")),
    ],
)
def test_create_rubric_version_rejects_invalid_dimensions_without_persisting(tmp_path: Path, dimensions: tuple[RubricDimension, ...]) -> None:
    service, _, _ = _service(tmp_path)
    active = service.derive_rubric()

    with pytest.raises(RubricValidationError):
        service.create_rubric_version(dimensions)

    assert service.list_rubric_versions() == (active,)
    assert service.get_active_rubric_version() == active


def test_create_rubric_version_rejects_non_dimension_entries(tmp_path: Path) -> None:
    service, _, _ = _service(tmp_path)
    active = service.derive_rubric()

    with pytest.raises(RubricValidationError, match="RubricDimension instances"):
        service.create_rubric_version(("not a dimension",))  # type: ignore[list-item]

    assert service.list_rubric_versions() == (active,)


@pytest.mark.parametrize(
    "expected_error",
    [
        RuntimeError("provider unavailable"),
        LLMResponseError("The strong model returned invalid rubric JSON: bad payload."),
        LLMConfigError("Strong LLM role: LLM_STRONG_MODEL is not set. Set it to the model id for the selected provider."),
    ],
    ids=["model", "response", "config"],
)
def test_failed_model_call_surfaces_error_and_does_not_corrupt_active_rubric_version(
    tmp_path: Path,
    expected_error: Exception,
) -> None:
    deriver = _FakeRubricDeriver()
    service, deriver, _ = _service(tmp_path, deriver=deriver)
    first = service.derive_rubric()
    second = service.create_rubric_version((dimension("Scope"),))
    active_before = service.activate_rubric_version(first.id)
    versions_before = service.list_rubric_versions()
    deriver.error = expected_error

    with pytest.raises(type(expected_error)) as exc_info:
        service.derive_rubric()

    assert str(exc_info.value) == str(expected_error)
    assert service.get_active_rubric_version() == active_before
    assert service.list_rubric_versions() == versions_before
    assert service.get_rubric_version(second.id).is_active is False


def test_failed_rules_load_surfaces_error_without_calling_model_or_writing(tmp_path: Path) -> None:
    rules_loader = _RulesLoader()
    service, deriver, rules_loader = _service(tmp_path, rules_loader=rules_loader)
    active = service.derive_rubric()
    versions_before = service.list_rubric_versions()
    rules_loader.error = RuleFileError("Could not read judge rules file: missing.yaml")
    calls_before = len(deriver.calls)

    with pytest.raises(RuleFileError, match=r"Could not read judge rules file: missing\.yaml"):
        service.derive_rubric()

    assert len(deriver.calls) == calls_before
    assert service.get_active_rubric_version() == active
    assert service.list_rubric_versions() == versions_before


def test_rubric_deriver_failure_on_first_derive_leaves_no_versions(tmp_path: Path) -> None:
    deriver = _FakeRubricDeriver(error=RuntimeError("strong model down"))
    service, _, _ = _service(tmp_path, deriver=deriver)

    with pytest.raises(RuntimeError, match="strong model down"):
        service.derive_rubric()

    assert service.get_active_rubric_version() is None
    assert service.list_rubric_versions() == ()


def test_invalid_rubric_from_deriver_is_reported_as_model_response_error(tmp_path: Path) -> None:
    class _InvalidDeriver:
        def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
            return ("not a dimension",)  # type: ignore[return-value]

    service = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_InvalidDeriver(),
        rules_loader=_RulesLoader(),
    )

    with pytest.raises(LLMResponseError, match=r"The strong model returned an invalid rubric: Rubric dimensions must be RubricDimension instances\."):
        service.derive_rubric()

    assert service.get_active_rubric_version() is None
    assert service.list_rubric_versions() == ()


def test_dimension_validation_normalizes_and_requires_ten_anchors() -> None:
    dimension = RubricDimension(name="  Clarity ", descriptor="  Clear writing  ", anchors=tuple(f" level {score} " for score in range(1, 11)))

    assert dimension.name == "Clarity"
    assert dimension.descriptor == "Clear writing"
    assert dimension.anchors == tuple(f"level {score}" for score in range(1, 11))

    with pytest.raises(RubricValidationError, match="exactly 10 anchors"):
        RubricDimension(name="Clarity", descriptor="Clear", anchors=("1", "2"))
    with pytest.raises(RubricValidationError, match="must not be empty"):
        RubricDimension(name=" ", descriptor="Clear", anchors=anchors("Clarity"))
    with pytest.raises(RubricValidationError, match="anchor 4 must not be empty"):
        RubricDimension(name="Clarity", descriptor="Clear", anchors=(*(f"{i}" for i in range(3)), " ", *(f"{i}" for i in range(5, 11))))


def test_rubric_version_requires_unique_non_empty_dimensions() -> None:
    with pytest.raises(RubricValidationError, match="at least one quality dimension"):
        RubricVersion(id=1, version_number=1, dimensions=(), is_active=True, created_at=datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(RubricValidationError, match="duplicates"):
        validate_dimensions((dimension("Clarity"), dimension("clarity")))
