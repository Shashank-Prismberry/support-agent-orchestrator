"""Strict domain contracts for proposing and validating Deep request plans."""

import math
import re
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from support_agent_orchestrator.domain.state import AgentState

if TYPE_CHECKING:
    from support_agent_orchestrator.domain.aggregation import AggregatedExecutionOutcome
    from support_agent_orchestrator.domain.execution import DagExecutionState, TaskResult

    _DagExecutionField = DagExecutionState | None
    _AggregatedOutcomeField = AggregatedExecutionOutcome | None
    _TaskResultField = TaskResult | None
else:
    _DagExecutionField = object | None
    _AggregatedOutcomeField = object | None
    _TaskResultField = object | None

PlanningDisposition = Literal["ready", "clarification_required", "unsupported"]
WorkflowDisposition = Literal[
    "conversational",
    "quick",
    "context",
    "ready",
    "clarification_required",
    "unsupported",
    "domain_refused",
    "waiting_for_approval",
]
SpecialistName = Literal["triage", "knowledge", "billing"]

TASK_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def _validate_task_id(value: str) -> str:
    if TASK_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("Task ID does not match the required syntax")
    return value


TaskId = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=64),
    AfterValidator(_validate_task_id),
]
TaskObjective = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500),
]
ExpectedOutput = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=300),
]
ClarificationQuestion = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500),
]
ConditionKind = Literal[
    "non_empty_output",
    "empty_output",
    "field_equals",
    "field_not_equals",
    "refund_eligible",
]
ConditionFieldName = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=64),
]
ConditionScalar = bool | int | float | str


class _PlanningModel(BaseModel):
    """Common strict and immutable configuration for planning contracts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
    )


class TaskCondition(_PlanningModel):
    """Bounded, deterministic execution condition evaluated against a declared dependency."""

    source_task_id: TaskId
    kind: ConditionKind
    field_name: ConditionFieldName | None = None
    expected_value: ConditionScalar | None = None

    @model_validator(mode="after")
    def validate_condition_fields(self) -> "TaskCondition":
        if self.kind in ("field_equals", "field_not_equals"):
            if self.field_name is None:
                raise ValueError(f"Condition kind '{self.kind}' requires 'field_name'")
            if self.expected_value is None:
                raise ValueError(f"Condition kind '{self.kind}' requires 'expected_value'")
            if isinstance(self.expected_value, float) and (
                math.isnan(self.expected_value) or math.isinf(self.expected_value)
            ):
                raise ValueError("expected_value must be finite")
        else:
            if self.field_name is not None or self.expected_value is not None:
                raise ValueError(
                    f"Condition kind '{self.kind}' does not accept field_name or expected_value"
                )
        return self


class PlannedTask(_PlanningModel):
    """A bounded objective assigned to one known specialist."""

    task_id: TaskId
    specialist: SpecialistName
    objective: TaskObjective
    expected_outputs: tuple[ExpectedOutput, ...] = Field(min_length=1, max_length=10)
    depends_on: tuple[TaskId, ...] = Field(default=(), max_length=10)
    condition: TaskCondition | None = None

    @model_validator(mode="after")
    def validate_condition_dependency(self) -> "PlannedTask":
        if self.condition is not None and self.condition.source_task_id not in self.depends_on:
            raise ValueError(
                f"Task '{self.task_id}' condition references '{self.condition.source_task_id}' "
                "which is not in depends_on"
            )
        return self


class PlanProposal(_PlanningModel):
    """Untrusted structured proposal returned by a future Planner implementation."""

    disposition: PlanningDisposition
    tasks: tuple[PlannedTask, ...] = Field(default=(), max_length=10)
    clarification_question: ClarificationQuestion | None = None

    @model_validator(mode="after")
    def validate_disposition_fields(self) -> "PlanProposal":
        _require_unique_task_ids(self.tasks)
        if self.disposition == "ready":
            if not self.tasks:
                raise ValueError("A ready proposal must contain tasks")
            if self.clarification_question is not None:
                raise ValueError("A ready proposal cannot contain a clarification question")
        elif self.disposition == "clarification_required":
            if self.tasks:
                raise ValueError("A clarification proposal cannot contain tasks")
            if self.clarification_question is None:
                raise ValueError("A clarification proposal requires a question")
        elif self.disposition == "unsupported":
            if self.tasks:
                raise ValueError("An unsupported proposal cannot contain tasks")
            if self.clarification_question is not None:
                raise ValueError("An unsupported proposal cannot contain a question")
        return self


class ValidatedPlan(_PlanningModel):
    """A structurally bounded plan accepted by later deterministic validation."""

    tasks: tuple[PlannedTask, ...] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def validate_unique_task_ids(self) -> "ValidatedPlan":
        _require_unique_task_ids(self.tasks)
        return self


class WorkflowResult(_PlanningModel):
    """Public workflow outcome without extending the conversation AgentState."""

    state: AgentState
    disposition: WorkflowDisposition
    plan: ValidatedPlan | None = None
    clarification_question: ClarificationQuestion | None = None
    dag_execution: _DagExecutionField = None
    aggregated_outcome: _AggregatedOutcomeField = None
    last_task_result: _TaskResultField = None
    interrupt_payload: dict[str, object] | None = None
    structured_result: dict[str, Any] | None = None

    @field_validator("dag_execution")
    @classmethod
    def _validate_dag_execution_type(cls, value: object) -> object:
        if value is not None:
            from support_agent_orchestrator.domain.execution import DagExecutionState

            if not isinstance(value, DagExecutionState):
                raise ValueError(
                    f"dag_execution must be a DagExecutionState instance, "
                    f"got {type(value).__name__}"
                )
        return value

    @field_validator("aggregated_outcome")
    @classmethod
    def _validate_aggregated_outcome_type(cls, value: object) -> object:
        if value is not None:
            from support_agent_orchestrator.domain.aggregation import AggregatedExecutionOutcome

            if not isinstance(value, AggregatedExecutionOutcome):
                raise ValueError(
                    f"aggregated_outcome must be an AggregatedExecutionOutcome instance, "
                    f"got {type(value).__name__}"
                )
        return value

    @field_validator("last_task_result")
    @classmethod
    def _validate_last_task_result_type(cls, value: object) -> object:
        if value is not None:
            from support_agent_orchestrator.domain.execution import TaskResult

            if not isinstance(value, TaskResult):
                raise ValueError(
                    f"last_task_result must be a TaskResult instance, got {type(value).__name__}"
                )
        return value

    @model_validator(mode="after")
    def validate_disposition_fields(self) -> "WorkflowResult":
        if self.disposition in {"conversational", "quick", "context"}:
            if self.plan is not None or self.clarification_question is not None:
                raise ValueError("A conversational/support result cannot contain planning data")
            if self.dag_execution is not None:
                raise ValueError("A conversational/support result cannot contain execution data")
            if self.aggregated_outcome is not None:
                raise ValueError("A conversational/support result cannot contain aggregation data")
        elif self.disposition == "ready":
            if self.plan is None:
                raise ValueError("A ready workflow result requires a plan")
            if self.clarification_question is not None:
                raise ValueError("A ready workflow result cannot contain a question")
            if self.dag_execution is None:
                raise ValueError("A ready workflow result requires a dag_execution state")
            from support_agent_orchestrator.domain.execution import DagExecutionState

            if not isinstance(self.dag_execution, DagExecutionState):
                raise ValueError(
                    f"dag_execution must be a DagExecutionState instance, "
                    f"got {type(self.dag_execution).__name__}"
                )
            if self.dag_execution.plan != self.plan:
                raise ValueError("DagExecutionState plan must match WorkflowResult plan")
            if not self.dag_execution.is_terminal:
                raise ValueError("WorkflowResult requires a terminal DagExecutionState")
        elif self.disposition == "clarification_required":
            if self.plan is not None:
                raise ValueError("A clarification workflow result cannot contain a plan")
            if self.clarification_question is None:
                raise ValueError("A clarification workflow result requires a question")
            if self.dag_execution is not None:
                raise ValueError("A clarification workflow result cannot contain execution data")
            if self.aggregated_outcome is not None:
                raise ValueError("A clarification workflow result cannot contain aggregation data")
        elif self.disposition in {"unsupported", "domain_refused"}:
            if self.plan is not None:
                raise ValueError("An unsupported workflow result cannot contain a plan")
            if self.clarification_question is not None:
                raise ValueError("An unsupported workflow result cannot contain a question")
            if self.dag_execution is not None:
                raise ValueError("An unsupported workflow result cannot contain execution data")
            if self.aggregated_outcome is not None:
                raise ValueError("An unsupported workflow result cannot contain aggregation data")
        return self


def _require_unique_task_ids(tasks: tuple[PlannedTask, ...]) -> None:
    task_ids = tuple(task.task_id for task in tasks)
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Task IDs must be unique within a plan")
