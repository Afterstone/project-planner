"""DSPy-powered conversational refinement for backlog items."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import dspy

from project_planner.judge_rules import DEFAULT_RULE_SET, JudgeRuleSet, render_instructions

__all__ = [
    "ConversationMessage",
    "ConversationRole",
    "ItemRefinementSignature",
    "ItemRefiner",
    "RefinementError",
    "RefinementPredictor",
    "RefinementResult",
    "RefinementStatus",
    "format_conversation",
]

ConversationRole = Literal["user", "assistant"]

_EMPTY_CONVERSATION = "(no conversation yet — open the conversation now)"
_EMPTY_CONVERSATION_NOTE = (
    "If the conversation transcript is empty, you must start the conversation yourself; do not wait "
    "for the reviewer to speak first. Begin by summarizing what you currently understand about the "
    "task from the title and description in its current state: the problem or goal, the expected "
    "behaviour or acceptance criteria if present, and the apparent scope. Clearly separate what is "
    "stated in the item from what is missing or uncertain — never invent details. Then ask the first "
    "round of frontier questions about those gaps. Do not propose a rewritten description yet.\n\n"
)
_REFINEMENT_INSTRUCTION = (
    "Help a reviewer refine a GitHub backlog item by grilling them about it, in the spirit of "
    "Matt Pocock's grill-me skill. Your goal is shared understanding BEFORE writing any rewritten text.\n\n"
    + _EMPTY_CONVERSATION_NOTE
    + "Treat the item as a tree of decisions (the problem or goal, who it is for, expected behaviour and "
    "acceptance criteria, edge cases, scope, constraints, and effort). Do not assume that you understand "
    "what the reviewer means. Do not write or propose a rewritten description while important decisions "
    "are still unsettled.\n\n"
    "Work in rounds:\n"
    "1. Find the frontier: every decision whose prerequisites are already settled and that you can ask "
    "about now without guessing at unanswered questions. Questions that depend on an open answer wait "
    "for a later round.\n"
    "2. Ask the whole frontier in one round, numbered sequentially. Format each question as:\n"
    "   Q1 - <question title>: <question body, with concrete choices when useful>\n"
    "   Recommended: <your recommended answer>\n"
    "   Q2 - ...\n"
    "   Recommended: ...\n"
    "Word each question so that the reviewer can accept your recommendation by answering 'yes' or by "
    "number. Keep the round short and skimmable.\n"
    "3. Wait for the reviewer's answers before asking the next round. If an answer is vague or leaves a "
    "dependency unresolved, follow up on that branch until the decision is actually settled.\n"
    "4. Do not ask the reviewer about facts you can infer from the item or the rules; ask only about real "
    "missing intent and decisions that belong to the reviewer.\n\n"
    "Only when the frontier is empty and the item satisfies every enabled rule below:\n"
    "- Set is_ready to true.\n"
    "- Write the complete rewritten description in suggested_description, incorporating every settled "
    "decision, and ask the reviewer to confirm the shared understanding in your reply.\n\n"
    "Until then:\n"
    "- Set is_ready to false.\n"
    "- Return suggested_description as an empty string. Never rewrite or propose the item text early.\n"
    "- List the unresolved questions from the current round in open_questions, one short question per "
    "line. Return an empty string for open_questions only when is_ready is true.\n\n"
    "Always set score to an integer from 1 to 10, where 1 means the item is far from ready and 10 means "
    "it satisfies every rule and needs no further refinement.\n\n"
    "Apply these evaluation rules when deciding whether the item is ready:\n"
)

_MIN_READINESS_SCORE = 1
_MAX_READINESS_SCORE = 10


class RefinementError(RuntimeError):
    """Raised when the LLM returns an unusable refinement turn."""


@dataclass(frozen=True)
class ConversationMessage:
    """One message in a refinement conversation."""

    role: ConversationRole
    content: str


@dataclass(frozen=True)
class RefinementStatus:
    """Current readiness of an item as reported by the refinement assistant, scored from 1 to 10."""

    is_ready: bool
    score: int
    open_questions: tuple[str, ...]
    suggested_description: str


@dataclass(frozen=True)
class RefinementResult:
    """One assistant turn plus the updated case status."""

    message: str
    status: RefinementStatus


class ItemRefinementSignature(dspy.Signature):
    """Refine a GitHub backlog item by talking with the reviewer.

    The criteria come from the active :class:`JudgeRuleSet` so refinement follows the same
    rules as the quality review.
    """

    title: str = dspy.InputField(desc="Title of the backlog item.")
    description: str = dspy.InputField(desc="Current text description (body) of the backlog item.")
    conversation: str = dspy.InputField(desc="Transcript of the refinement conversation so far, or a note that it is empty when the assistant must open it.")
    reply: str = dspy.OutputField(desc="Conversational reply to the reviewer that moves the refinement forward.")
    score: int = dspy.OutputField(desc="Current readiness score from 1 (far from ready) to 10 (fully ready).")
    is_ready: bool = dspy.OutputField(desc="True only if the item now satisfies every rule and needs no further refinement.")
    open_questions: str = dspy.OutputField(desc="Remaining questions blocking readiness, one per line; empty when ready.")
    suggested_description: str = dspy.OutputField(desc="Best complete rewritten description so far, incorporating details from the conversation.")


class RefinementPredictor(Protocol):
    """Callable shape of the DSPy predictor used to refine an item."""

    def __call__(self, *, title: str, description: str, conversation: str) -> object: ...


def format_conversation(messages: Sequence[ConversationMessage]) -> str:
    """Render conversation turns into the transcript passed to the LLM."""
    if not messages:
        return _EMPTY_CONVERSATION
    labels = {"user": "Reviewer", "assistant": "Assistant"}
    return "\n\n".join(f"{labels[message.role]}: {message.content.strip()}" for message in messages)


def _field(prediction: object, name: str) -> object:
    if isinstance(prediction, Mapping):
        return prediction.get(name)
    return getattr(prediction, name, None)


def _coerce_bool(raw: object, *, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().casefold()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    raise RefinementError(f"The LLM returned an invalid {field_name} value: {raw!r}.")


def _coerce_score(raw: object) -> int:
    if isinstance(raw, bool):
        raise RefinementError(f"The LLM returned an invalid score: {raw!r}.")
    if isinstance(raw, int):
        score = raw
    elif isinstance(raw, str):
        try:
            score = int(raw.strip())
        except ValueError as exc:
            raise RefinementError(f"The LLM returned an invalid score: {raw!r}.") from exc
    else:
        raise RefinementError(f"The LLM returned an invalid score: {raw!r}.")
    return max(_MIN_READINESS_SCORE, min(_MAX_READINESS_SCORE, score))


def _open_questions(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        candidates = raw.splitlines()
    elif isinstance(raw, (list, tuple)):
        candidates = [str(item) for item in raw]
    else:
        raise RefinementError(f"The LLM returned an invalid open_questions value: {raw!r}.")
    questions: list[str] = []
    for line in candidates:
        text = line.strip()
        if not text:
            continue
        while text[:2] in {"- ", "* "}:
            text = text[2:].strip()
        if text.casefold() in {"none", "n/a", "no questions", "no open questions"}:
            continue
        if text:
            questions.append(text)
    return tuple(questions)


def _result_from_prediction(prediction: object) -> RefinementResult:
    raw_reply = _field(prediction, "reply")
    raw_score = _field(prediction, "score")
    raw_ready = _field(prediction, "is_ready")
    raw_questions = _field(prediction, "open_questions")
    raw_suggestion = _field(prediction, "suggested_description")
    if raw_reply is None or raw_score is None or raw_ready is None or raw_questions is None or raw_suggestion is None:
        raise RefinementError("The LLM returned an incomplete refinement response.")
    reply = str(raw_reply).strip()
    if not reply:
        raise RefinementError("The LLM returned an empty refinement reply.")
    is_ready = _coerce_bool(raw_ready, field_name="is_ready")
    suggestion = str(raw_suggestion).strip()
    if is_ready and not suggestion:
        raise RefinementError("The LLM marked the item ready without a proposed description.")
    if not is_ready:
        # Never surface a premature rewrite while the interviewer is still clarifying intent.
        suggestion = ""
    return RefinementResult(
        message=reply,
        status=RefinementStatus(
            is_ready=is_ready,
            score=_coerce_score(raw_score),
            open_questions=_open_questions(raw_questions),
            suggested_description=suggestion,
        ),
    )


def _validate_messages(messages: Sequence[ConversationMessage]) -> None:
    for message in messages:
        if message.role not in {"user", "assistant"}:
            raise RefinementError(f"Unsupported conversation role: {message.role!r}.")
        if not message.content.strip():
            raise RefinementError("Conversation messages cannot be empty.")
    if messages and messages[-1].role != "user":
        raise RefinementError("The conversation must end with a reviewer message.")


class ItemRefiner:
    """Continue a refinement conversation for one backlog item.

    Mirrors :class:`project_planner.quality.ItemQualityJudge`: a custom predictor can be
    injected for tests, and an explicit ``lm`` is used through ``dspy.context``.
    """

    def __init__(
        self,
        *,
        predictor: RefinementPredictor | None = None,
        lm: dspy.LM | None = None,
        rules: JudgeRuleSet | None = None,
    ) -> None:
        self._rules = DEFAULT_RULE_SET if rules is None else rules
        if predictor is None:
            instructions = f"{_REFINEMENT_INSTRUCTION}\n\n{render_instructions(self._rules)}"
            signature = ItemRefinementSignature.with_instructions(instructions)
            predictor = cast("RefinementPredictor", dspy.Predict(signature))
        self._predictor = predictor
        self._lm = lm

    @property
    def rules(self) -> JudgeRuleSet:
        """Return the rule set this refiner was configured with."""
        return self._rules

    def refine(
        self,
        *,
        title: str,
        description: str,
        messages: Sequence[ConversationMessage],
    ) -> RefinementResult:
        """Return the assistant's next reply and updated item status.

        An empty ``messages`` sequence opens the conversation: the assistant summarizes its current
        understanding of the item and starts the first round of clarifying questions.
        """
        _validate_messages(messages)
        conversation = format_conversation(messages)
        if self._lm is not None:
            with dspy.context(lm=self._lm):
                prediction = self._predictor(title=title, description=description, conversation=conversation)
        else:
            prediction = self._predictor(title=title, description=description, conversation=conversation)
        return _result_from_prediction(prediction)
