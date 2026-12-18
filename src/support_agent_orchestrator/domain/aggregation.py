"""Domain contracts for aggregating Deep DAG workflow execution outcomes."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from support_agent_orchestrator.domain.context import ConversationChannel
from support_agent_orchestrator.domain.execution import (
    EvidenceRef,
    SafeErrorCode,
    TaskResult,
    TaskSummary,
    TerminalTaskStatus,
)
from support_agent_orchestrator.domain.planning import SpecialistName, TaskId

ExecutionDisposition = Literal["completed", "partial_failure", "failed", "cancelled"]
EXECUTION_DISPOSITIONS: frozenset[ExecutionDisposition] = frozenset(
    {"completed", "partial_failure", "failed", "cancelled"}
)

AggregationFailureReason = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500),
]


class _AggregationModel(BaseModel):
    """Common strict and immutable configuration for aggregation domain contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class TaskOutcomeSummary(_AggregationModel):
    """Immutable representation of an individual task's terminal outcome in an aggregated result."""

    task_id: TaskId
    status: TerminalTaskStatus
    specialist: SpecialistName | None = None
    summary: TaskSummary = ""
    is_empty_result: bool = False
    safe_error_code: SafeErrorCode | None = None
    blocked_by: tuple[TaskId, ...] = Field(default=(), max_length=10)

    @classmethod
    def from_task_result(
        cls,
        result: TaskResult,
        *,
        specialist: SpecialistName | None = None,
    ) -> "TaskOutcomeSummary":
        """Construct a TaskOutcomeSummary from an existing TaskResult."""
        if not isinstance(result, TaskResult):
            raise TypeError(
                f"from_task_result requires a TaskResult instance, got {type(result).__name__}"
            )
        return cls(
            task_id=result.task_id,
            status=result.status,
            specialist=specialist,
            summary=result.summary,
            is_empty_result=result.is_empty_result,
            safe_error_code=result.safe_error_code,
            blocked_by=result.blocked_by,
        )

    @model_validator(mode="after")
    def validate_task_outcome_consistency(self) -> "TaskOutcomeSummary":
        if len(set(self.blocked_by)) != len(self.blocked_by):
            raise ValueError("blocked_by contains duplicate task IDs")

        if self.status == "succeeded":
            if self.safe_error_code is not None:
                raise ValueError("A successful task outcome cannot contain an error code")
            if self.blocked_by:
                raise ValueError("A successful task outcome cannot specify blocked_by dependencies")
        elif self.status == "blocked":
            if not self.blocked_by:
                raise ValueError(
                    "A blocked task outcome must specify at least one blocking dependency"
                )
            if self.task_id in self.blocked_by:
                raise ValueError("A task cannot be blocked by itself")
            if self.safe_error_code is not None:
                raise ValueError("A blocked task outcome cannot specify a failure error code")
        elif self.status == "failed":
            if self.blocked_by:
                raise ValueError("A failed task outcome cannot specify blocked_by dependencies")
        elif self.status == "cancelled":
            if self.blocked_by:
                raise ValueError("A cancelled task outcome cannot specify blocked_by dependencies")
        elif self.status == "skipped":
            if self.safe_error_code is not None:
                raise ValueError("A skipped task outcome cannot contain an error code")
            if self.blocked_by:
                raise ValueError("A skipped task outcome cannot specify blocked_by dependencies")
            if self.is_empty_result:
                raise ValueError("A skipped task outcome cannot be marked as is_empty_result")

        return self


class AggregatedEvidence(_AggregationModel):
    """Immutable representation of evidence preserving task provenance."""

    task_id: TaskId
    evidence: EvidenceRef

    @property
    def source_type(self) -> str:
        return self.evidence.source_type

    @property
    def identifier(self) -> str:
        return self.evidence.identifier

    @property
    def summary(self) -> str:
        return self.evidence.summary


class AggregatedExecutionOutcome(_AggregationModel):
    """Immutable aggregate outcome for completed or terminal DAG execution."""

    disposition: ExecutionDisposition
    conversation_channel: ConversationChannel = "customer"
    task_outcomes: tuple[TaskOutcomeSummary, ...] = Field(default=(), max_length=50)
    evidence: tuple[AggregatedEvidence, ...] = Field(default=(), max_length=100)
    failure_reason: AggregationFailureReason | None = None

    @model_validator(mode="after")
    def validate_outcome_consistency(self) -> "AggregatedExecutionOutcome":
        task_ids = [outcome.task_id for outcome in self.task_outcomes]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("task_outcomes contains duplicate task IDs")

        if not self.task_outcomes:
            raise ValueError("AggregatedExecutionOutcome requires at least one task outcome")

        known_task_ids = set(task_ids)
        for ev in self.evidence:
            if ev.task_id not in known_task_ids:
                raise ValueError(f"AggregatedEvidence references unknown task_id '{ev.task_id}'")

        # Check deterministic ordering of evidence: (task_id, source_type, identifier)
        ev_sort_keys = [
            (ev.task_id, ev.evidence.source_type, ev.evidence.identifier) for ev in self.evidence
        ]
        if ev_sort_keys != sorted(ev_sort_keys):
            raise ValueError(
                "AggregatedEvidence must be deterministically sorted by "
                "(task_id, source_type, identifier)"
            )

        # Validate disposition invariants
        succeeded_count = sum(1 for o in self.task_outcomes if o.status == "succeeded")
        skipped_count = sum(1 for o in self.task_outcomes if o.status == "skipped")
        failed_count = sum(1 for o in self.task_outcomes if o.status == "failed")
        blocked_count = sum(1 for o in self.task_outcomes if o.status == "blocked")
        cancelled_count = sum(1 for o in self.task_outcomes if o.status == "cancelled")
        total_tasks = len(self.task_outcomes)

        if self.disposition == "completed":
            if succeeded_count + skipped_count != total_tasks:
                raise ValueError(
                    "A completed disposition requires all tasks to succeed or be skipped, "
                    f"got {succeeded_count} succeeded and {skipped_count} skipped "
                    f"out of {total_tasks}"
                )
            if self.failure_reason is not None:
                raise ValueError("A completed disposition cannot have a failure_reason")
        elif self.disposition == "partial_failure":
            if succeeded_count == 0:
                raise ValueError(
                    "A partial_failure disposition requires at least one succeeded task"
                )
            if succeeded_count == total_tasks:
                raise ValueError("A partial_failure disposition cannot have all tasks succeeded")
            if failed_count == 0 and blocked_count == 0 and cancelled_count == 0:
                raise ValueError(
                    "A partial_failure disposition requires at least one failed, "
                    "blocked, or cancelled task"
                )
        elif self.disposition == "failed":
            if succeeded_count > 0:
                raise ValueError(
                    "A failed disposition cannot have succeeded tasks (must be partial_failure)"
                )
            if cancelled_count == total_tasks:
                raise ValueError(
                    "An execution where all tasks were cancelled must have disposition 'cancelled'"
                )
        elif self.disposition == "cancelled":
            if cancelled_count == 0:
                raise ValueError("A cancelled disposition requires at least one cancelled task")
            if succeeded_count > 0:
                raise ValueError(
                    "A cancelled execution with succeeded tasks must have "
                    "disposition 'partial_failure'"
                )

        return self
