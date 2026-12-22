"""Domain contracts and state machine for Deep DAG workflow execution."""

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_serializer,
    field_validator,
    model_validator,
)

from support_agent_orchestrator.domain.planning import SpecialistName, TaskId, ValidatedPlan

NonterminalTaskStatus = Literal["pending", "ready", "running", "waiting_for_approval"]
TerminalTaskStatus = Literal["succeeded", "failed", "blocked", "cancelled", "skipped"]
TaskExecutionStatus = Literal[
    "pending",
    "ready",
    "running",
    "waiting_for_approval",
    "succeeded",
    "failed",
    "blocked",
    "cancelled",
    "skipped",
]

NONTERMINAL_STATUSES: frozenset[TaskExecutionStatus] = frozenset(
    {"pending", "ready", "running", "waiting_for_approval"}
)
TERMINAL_STATUSES: frozenset[TaskExecutionStatus] = frozenset(
    {"succeeded", "failed", "blocked", "cancelled", "skipped"}
)

ALLOWED_TRANSITIONS: frozenset[tuple[TaskExecutionStatus, TaskExecutionStatus]] = frozenset(
    {
        ("pending", "ready"),
        ("pending", "blocked"),
        ("pending", "cancelled"),
        ("pending", "skipped"),
        ("ready", "running"),
        ("ready", "blocked"),
        ("ready", "cancelled"),
        ("ready", "skipped"),
        ("running", "succeeded"),
        ("running", "failed"),
        ("running", "cancelled"),
        ("running", "waiting_for_approval"),
        ("waiting_for_approval", "running"),
        ("waiting_for_approval", "failed"),
        ("waiting_for_approval", "cancelled"),
    }
)

EvidenceSourceType = Literal["ticket", "kb_passage", "invoice", "system"]
EvidenceIdentifier = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=200),
]
EvidenceSummary = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500),
]

TaskSummary = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, max_length=1000),
]
SafeErrorCode = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=100),
]


class InvalidTaskTransitionError(ValueError):
    """Raised when an invalid task status transition is attempted."""


class _ExecutionModel(BaseModel):
    """Common strict and immutable configuration for execution domain contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class EvidenceRef(_ExecutionModel):
    """Immutable reference to verified evidence gathered during task execution."""

    source_type: EvidenceSourceType
    identifier: EvidenceIdentifier
    summary: EvidenceSummary


MAX_STRUCTURED_OUTPUT_ITEMS = 50
MAX_STRUCTURED_OUTPUT_CHARACTERS = 32768
_FORBIDDEN_STRUCTURED_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "approval_token",
        "auth_token",
        "authorization",
        "cursor",
        "internal_service_key",
        "jwt",
        "jwt_token",
        "next_cursor",
        "password",
        "previous_cursor",
        "secret",
        "session_token",
        "x_internal_service_key",
    }
)


def _coerce_structured_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(
        f"Structured output values must be JSON scalars (str, int, float, bool, null), "
        f"got {type(value).__name__}"
    )


def _sanitize_structured_records(value: object) -> tuple[dict[str, Any], ...]:
    if value is None:
        return ()
    if isinstance(value, list):
        items = tuple(value)
    elif isinstance(value, tuple):
        items = value
    else:
        raise ValueError("structured_outputs must be a sequence of mappings")

    if len(items) > MAX_STRUCTURED_OUTPUT_ITEMS:
        raise ValueError(
            f"structured_outputs cannot exceed {MAX_STRUCTURED_OUTPUT_ITEMS} items"
        )

    cleaned: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("Each structured_outputs entry must be a mapping")
        record: dict[str, Any] = {}
        for raw_key, raw_val in item.items():
            key = str(raw_key).strip()
            if not key:
                raise ValueError("Structured output keys must be non-empty strings")
            if key.lower() in _FORBIDDEN_STRUCTURED_OUTPUT_KEYS:
                raise ValueError(f"Sensitive key '{key}' is not allowed in structured_outputs")
            record[key] = _coerce_structured_value(raw_val)
        cleaned.append(record)

    serialized_len = len(json.dumps(cleaned, separators=(",", ":"), sort_keys=True))
    if serialized_len > MAX_STRUCTURED_OUTPUT_CHARACTERS:
        raise ValueError(
            f"structured_outputs serialized size ({serialized_len}) exceeds "
            f"maximum {MAX_STRUCTURED_OUTPUT_CHARACTERS} characters"
        )
    return tuple(cleaned)


class PendingApprovalOperation(_ExecutionModel):
    """Serializable, secret-free metadata for a paused approval-required DAG operation."""

    task_id: TaskId
    specialist: SpecialistName
    tool_name: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=64),
    ]
    arguments: dict[str, Any]
    invoice_id: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=64),
    ]
    amount: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=32),
    ]
    reason: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500),
    ]
    idempotency_key: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=200),
    ]

    @field_validator("arguments", mode="before")
    @classmethod
    def _sanitize_arguments(cls, value: object) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("arguments must be a mapping")
        cleaned: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key).strip()
            if not key:
                raise ValueError("Argument keys must be non-empty strings")
            if key.lower() in _FORBIDDEN_STRUCTURED_OUTPUT_KEYS:
                raise ValueError(
                    f"Sensitive key '{key}' is not allowed in pending approval arguments"
                )
            cleaned[key] = _coerce_structured_value(raw_val)
        return cleaned


class TaskResult(_ExecutionModel):
    """Immutable outcome produced by executing one planned task."""

    task_id: TaskId
    status: TerminalTaskStatus
    summary: TaskSummary = ""
    evidence: tuple[EvidenceRef, ...] = Field(
        default=(), max_length=MAX_STRUCTURED_OUTPUT_ITEMS
    )
    structured_outputs: tuple[dict[str, Any], ...] = Field(
        default=(), max_length=MAX_STRUCTURED_OUTPUT_ITEMS
    )
    is_empty_result: bool = False
    safe_error_code: SafeErrorCode | None = None
    blocked_by: tuple[TaskId, ...] = Field(default=(), max_length=10)
    pending_approval: PendingApprovalOperation | None = None
    ui_result: dict[str, Any] | None = None

    @field_validator("structured_outputs", mode="before")
    @classmethod
    def _validate_structured_outputs(cls, value: object) -> tuple[dict[str, Any], ...]:
        return _sanitize_structured_records(value)

    @model_validator(mode="after")
    def validate_status_consistency(self) -> "TaskResult":
        if self.status not in TERMINAL_STATUSES:
            raise ValueError(f"TaskResult status must be terminal, got '{self.status}'")

        if len(set(self.blocked_by)) != len(self.blocked_by):
            raise ValueError("blocked_by contains duplicate task IDs")

        if self.status == "succeeded":
            if self.safe_error_code is not None:
                raise ValueError("A successful task result cannot contain an error code")
            if self.blocked_by:
                raise ValueError("A successful task result cannot specify blocked_by dependencies")
        elif self.status == "blocked":
            if not self.blocked_by:
                raise ValueError(
                    "A blocked task result must specify at least one blocking dependency"
                )
            if self.task_id in self.blocked_by:
                raise ValueError("A task cannot be blocked by itself")
            if self.safe_error_code is not None:
                raise ValueError("A blocked task result cannot specify a failure error code")
        elif self.status == "failed":
            if self.blocked_by:
                raise ValueError("A failed task result cannot specify blocked_by dependencies")
        elif self.status == "cancelled":
            if self.blocked_by:
                raise ValueError("A cancelled task result cannot specify blocked_by dependencies")
        elif self.status == "skipped":
            if self.safe_error_code is not None:
                raise ValueError("A skipped task result cannot contain an error code")
            if self.blocked_by:
                raise ValueError("A skipped task result cannot specify blocked_by dependencies")
            if self.structured_outputs:
                raise ValueError("A skipped task result cannot contain structured_outputs")
            if self.is_empty_result:
                raise ValueError("A skipped task result cannot be marked as is_empty_result")

        if self.pending_approval is not None:
            if self.status != "failed" or self.safe_error_code != "REQUIRES_APPROVAL":
                raise ValueError(
                    "pending_approval metadata is only valid on a REQUIRES_APPROVAL task result"
                )
            if self.pending_approval.task_id != self.task_id:
                raise ValueError("pending_approval.task_id must match TaskResult.task_id")

        return self


class DagExecutionState(_ExecutionModel):
    """Immutable domain tracking of a validated plan and its task execution state."""

    plan: ValidatedPlan
    task_statuses: MappingProxyType[TaskId, TaskExecutionStatus]
    task_results: MappingProxyType[TaskId, TaskResult]
    pending_approval: PendingApprovalOperation | None = None

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
    )

    @field_validator("task_statuses", mode="before")
    @classmethod
    def _wrap_statuses(cls, value: object) -> object:
        if isinstance(value, Mapping) and not isinstance(value, MappingProxyType):
            return MappingProxyType(dict(value))
        return value

    @field_validator("task_results", mode="before")
    @classmethod
    def _wrap_results(cls, value: object) -> object:
        if isinstance(value, Mapping) and not isinstance(value, MappingProxyType):
            coerced = {
                k: (
                    v
                    if isinstance(v, TaskResult)
                    else TaskResult.model_validate_json(json.dumps(dict(v)))
                )
                for k, v in value.items()
            }
            return MappingProxyType(coerced)
        return value

    @field_serializer("task_statuses", "task_results")
    @classmethod
    def _serialize_mapping_proxy(cls, value: MappingProxyType[Any, Any]) -> dict[str, Any]:
        return dict(value)

    @model_validator(mode="after")
    def validate_plan_and_state_consistency(self) -> "DagExecutionState":
        plan_task_ids = {task.task_id for task in self.plan.tasks}
        plan_tasks_by_id = {task.task_id: task for task in self.plan.tasks}
        status_task_ids = set(self.task_statuses.keys())

        if status_task_ids != plan_task_ids:
            missing = plan_task_ids - status_task_ids
            extra = status_task_ids - plan_task_ids
            if missing:
                raise ValueError(
                    f"Execution state missing statuses for plan tasks: {sorted(missing)}"
                )
            if extra:
                raise ValueError(f"Execution state contains unknown task IDs: {sorted(extra)}")

        for mapping_key, result in self.task_results.items():
            if mapping_key != result.task_id:
                raise ValueError(
                    f"task_results mapping key '{mapping_key}' "
                    f"must equal TaskResult.task_id '{result.task_id}'"
                )

        result_task_ids = set(self.task_results.keys())
        extra_results = result_task_ids - plan_task_ids
        if extra_results:
            raise ValueError(
                f"Execution state contains results for unknown tasks: {sorted(extra_results)}"
            )

        for task_id, status in self.task_statuses.items():
            if status in TERMINAL_STATUSES:
                if task_id not in self.task_results:
                    raise ValueError(
                        f"Terminal task '{task_id}' with status '{status}' has no TaskResult"
                    )
                result = self.task_results[task_id]
                if result.status != status:
                    raise ValueError(
                        f"TaskResult status '{result.status}' contradicts task status "
                        f"'{status}' for task '{task_id}'"
                    )
                if status == "blocked":
                    planned_task = plan_tasks_by_id[task_id]
                    direct_dependencies = set(planned_task.depends_on)
                    for blocker_id in result.blocked_by:
                        if blocker_id not in direct_dependencies:
                            raise ValueError(
                                f"Blocked task '{task_id}' references '{blocker_id}' in "
                                f"blocked_by, which is not a direct dependency in "
                                f"depends_on: {planned_task.depends_on}"
                            )
            else:
                if task_id in self.task_results:
                    raise ValueError(
                        f"Nonterminal task '{task_id}' with status '{status}' "
                        "must not have a TaskResult"
                    )

        if self.pending_approval is not None:
            if self.pending_approval.task_id not in plan_task_ids:
                raise ValueError(
                    f"pending_approval references unknown task '{self.pending_approval.task_id}'"
                )
            if self.task_statuses[self.pending_approval.task_id] != "waiting_for_approval":
                raise ValueError(
                    f"pending_approval task '{self.pending_approval.task_id}' must have "
                    "status 'waiting_for_approval'"
                )

        return self

    @property
    def is_terminal(self) -> bool:
        """Return True if all planned tasks are in a terminal state."""
        return all(status in TERMINAL_STATUSES for status in self.task_statuses.values())

    @property
    def ready_task_ids(self) -> tuple[TaskId, ...]:
        """Return task IDs of all tasks currently in ready status."""
        return tuple(task_id for task_id, status in self.task_statuses.items() if status == "ready")

    @property
    def pending_task_ids(self) -> tuple[TaskId, ...]:
        """Return task IDs of all tasks currently in pending status."""
        return tuple(
            task_id for task_id, status in self.task_statuses.items() if status == "pending"
        )

    @property
    def running_task_ids(self) -> tuple[TaskId, ...]:
        """Return task IDs of all tasks currently in running status."""
        return tuple(
            task_id for task_id, status in self.task_statuses.items() if status == "running"
        )

    @property
    def terminal_task_ids(self) -> tuple[TaskId, ...]:
        """Return task IDs of all tasks in any terminal status."""
        return tuple(
            task_id for task_id, status in self.task_statuses.items() if status in TERMINAL_STATUSES
        )

    def get_status(self, task_id: TaskId) -> TaskExecutionStatus:
        """Return execution status for the given task_id."""
        try:
            return self.task_statuses[task_id]
        except KeyError:
            raise KeyError(f"Task '{task_id}' not found in execution plan") from None

    def get_result(self, task_id: TaskId) -> TaskResult | None:
        """Return TaskResult for the given task_id if terminal, else None."""
        if task_id not in self.task_statuses:
            raise KeyError(f"Task '{task_id}' not found in execution plan")
        return self.task_results.get(task_id)

    def transition(
        self,
        task_id: TaskId,
        new_status: TaskExecutionStatus,
        *,
        result: TaskResult | None = None,
        blocked_by: tuple[TaskId, ...] = (),
        safe_error_code: str | None = None,
        summary: str = "",
        evidence: tuple[EvidenceRef, ...] = (),
        pending_approval: PendingApprovalOperation | None = None,
    ) -> "DagExecutionState":
        """Return a new DagExecutionState with the specified task transitioned."""
        return transition_task(
            self,
            task_id,
            new_status,
            result=result,
            blocked_by=blocked_by,
            safe_error_code=safe_error_code,
            summary=summary,
            evidence=evidence,
            pending_approval=pending_approval,
        )


def create_initial_execution_state(plan: ValidatedPlan) -> DagExecutionState:
    """Construct an immutable initial execution state from a validated plan.

    Tasks without dependencies are initialized to 'ready'.
    Tasks with dependencies are initialized to 'pending'.
    No tasks have results initially.
    """
    if not isinstance(plan, ValidatedPlan):
        raise TypeError("Initial execution state requires a ValidatedPlan")

    statuses = {
        task.task_id: ("ready" if len(task.depends_on) == 0 else "pending") for task in plan.tasks
    }
    return DagExecutionState(
        plan=plan,
        task_statuses=statuses,
        task_results={},
    )


def transition_task(
    state: DagExecutionState,
    task_id: TaskId,
    new_status: TaskExecutionStatus,
    *,
    result: TaskResult | None = None,
    blocked_by: tuple[TaskId, ...] = (),
    safe_error_code: str | None = None,
    summary: str = "",
    evidence: tuple[EvidenceRef, ...] = (),
    pending_approval: PendingApprovalOperation | None = None,
) -> DagExecutionState:
    """Transition a task to a new status and return a new DagExecutionState.

    Enforces unidirectional lifecycle rules:
    - Terminal states cannot be transitioned away from.
    - Transitions must belong to ALLOWED_TRANSITIONS.
    - Terminal states require consistent TaskResult objects.
    - Nonterminal states cannot have TaskResult objects.
    """
    if not isinstance(state, DagExecutionState):
        raise TypeError("transition_task requires a DagExecutionState")

    current_status = state.get_status(task_id)

    if current_status in TERMINAL_STATUSES:
        raise InvalidTaskTransitionError(
            f"Cannot transition task '{task_id}' from terminal status "
            f"'{current_status}' to '{new_status}'"
        )

    if (current_status, new_status) not in ALLOWED_TRANSITIONS:
        raise InvalidTaskTransitionError(
            f"Invalid task transition from '{current_status}' to '{new_status}' "
            f"for task '{task_id}'"
        )

    new_statuses = dict(state.task_statuses)
    new_statuses[task_id] = new_status

    new_results = dict(state.task_results)
    if new_status in TERMINAL_STATUSES:
        if result is None:
            result = TaskResult(
                task_id=task_id,
                status=new_status,
                summary=summary,
                evidence=evidence,
                safe_error_code=safe_error_code,
                blocked_by=blocked_by,
            )
        else:
            if result.task_id != task_id:
                raise ValueError(
                    f"Supplied TaskResult task_id '{result.task_id}' "
                    f"does not match task_id '{task_id}'"
                )
            if result.status != new_status:
                raise ValueError(
                    f"Supplied TaskResult status '{result.status}' "
                    f"does not match new_status '{new_status}'"
                )
        new_results[task_id] = result
    else:
        if result is not None:
            raise ValueError(f"Nonterminal status '{new_status}' cannot have a TaskResult")

    new_pending_approval = state.pending_approval
    if new_status == "waiting_for_approval":
        if pending_approval is not None:
            if pending_approval.task_id != task_id:
                raise ValueError(
                    f"pending_approval.task_id '{pending_approval.task_id}' "
                    f"must match '{task_id}'"
                )
            new_pending_approval = pending_approval
    elif state.pending_approval is not None and state.pending_approval.task_id == task_id:
        new_pending_approval = None

    return DagExecutionState(
        plan=state.plan,
        task_statuses=new_statuses,
        task_results=new_results,
        pending_approval=new_pending_approval,
    )
