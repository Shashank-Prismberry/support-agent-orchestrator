"""Deterministic, provider-independent DAG scheduler for Deep workflow execution.

Enforces dependency resolution, bounded concurrency, task timeouts,
workflow deadlines, and cooperative cancellation without LangGraph integration.
"""

import asyncio
import json
import logging
from decimal import Decimal, InvalidOperation
from typing import Final, Literal

from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    TERMINAL_STATUSES,
    DagExecutionState,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.planning import PlannedTask, TaskId, ValidatedPlan
from support_agent_orchestrator.ports.execution import (
    MAX_DEPENDENCY_STRUCTURED_CHARACTERS,
    MAX_DEPENDENCY_STRUCTURED_ITEMS,
    MAX_DEPENDENCY_SUMMARIES,
    MAX_DEPENDENCY_SUMMARY_CHARACTERS,
    MAX_TOTAL_DEPENDENCY_CHARACTERS,
    DependencyStructuredOutput,
    SpecialistTaskExecutor,
    SpecialistTaskRequest,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENCY: Final[int] = int(Settings.model_fields["max_concurrency"].default)
DEFAULT_TASK_TIMEOUT_SECONDS: Final[float] = float(
    Settings.model_fields["task_timeout_seconds"].default
)
DEFAULT_WORKFLOW_DEADLINE_SECONDS: Final[float] = float(
    Settings.model_fields["workflow_deadline_seconds"].default
)

TASK_TIMEOUT_CODE: Final[str] = "TASK_TIMEOUT"
INVALID_EXECUTOR_RESULT_CODE: Final[str] = "INVALID_EXECUTOR_RESULT"
INTERNAL_FAILURE_CODE: Final[str] = "INTERNAL_FAILURE"
CONDITION_EVALUATION_ERROR_CODE: Final[str] = "CONDITION_EVALUATION_ERROR"


def _types_compatible(actual: object, expected: object) -> bool:
    """Strict type compatibility check treating bool as distinct from int/float."""
    if isinstance(expected, bool):
        return isinstance(actual, bool)
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool)
    if isinstance(expected, str):
        return isinstance(actual, str)
    return False


def _evaluate_task_condition(
    task: PlannedTask,
    state: DagExecutionState,
) -> tuple[Literal["satisfied", "not_satisfied", "error"], str | None]:
    """Evaluate a task's bounded, deterministic execution condition against dependency outputs."""
    cond = task.condition
    if cond is None:
        return "satisfied", None

    if cond.source_task_id not in task.depends_on:
        return "error", f"Condition references undeclared dependency '{cond.source_task_id}'."

    dep_result = state.get_result(cond.source_task_id)
    if dep_result is None:
        return "error", f"Missing dependency result for '{cond.source_task_id}'."
    if dep_result.status != "succeeded":
        return (
            "not_satisfied",
            f"Skipped because dependency '{cond.source_task_id}' did not succeed.",
        )

    has_output = bool(dep_result.structured_outputs or dep_result.evidence)
    if cond.kind == "non_empty_output":
        if dep_result.is_empty_result or not has_output:
            return (
                "not_satisfied",
                f"Skipped because '{cond.source_task_id}' returned no matching records.",
            )
        return "satisfied", None

    if cond.kind == "empty_output":
        if dep_result.is_empty_result or not has_output:
            return "satisfied", None
        return (
            "not_satisfied",
            f"Skipped because '{cond.source_task_id}' already found matching records.",
        )

    if cond.kind in ("field_equals", "field_not_equals"):
        if dep_result.is_empty_result or not dep_result.structured_outputs:
            return (
                "not_satisfied",
                f"Skipped because '{cond.source_task_id}' returned no matching records.",
            )
        record = dep_result.structured_outputs[0]
        assert cond.field_name is not None
        if cond.field_name not in record:
            return (
                "error",
                f"Condition field '{cond.field_name}' is missing from "
                f"'{cond.source_task_id}' output.",
            )
        actual = record[cond.field_name]
        if not _types_compatible(actual, cond.expected_value):
            return (
                "error",
                f"Condition field '{cond.field_name}' in '{cond.source_task_id}' "
                "has incompatible type.",
            )
        if cond.kind == "field_equals":
            if actual == cond.expected_value:
                return "satisfied", None
            return (
                "not_satisfied",
                f"Skipped because '{cond.field_name}' did not match required value.",
            )
        if actual != cond.expected_value:
            return "satisfied", None
        return (
            "not_satisfied",
            f"Skipped because '{cond.field_name}' matched excluded value.",
        )

    if cond.kind == "refund_eligible":
        if dep_result.is_empty_result or not dep_result.structured_outputs:
            return (
                "not_satisfied",
                f"Skipped because '{cond.source_task_id}' returned no invoice details.",
            )
        record = dep_result.structured_outputs[0]
        status_val = record.get("status")
        if status_val is not None:
            if not isinstance(status_val, str):
                return (
                    "error",
                    f"Invoice status in '{cond.source_task_id}' has invalid type.",
                )
            if status_val.strip().lower() == "refunded":
                return (
                    "not_satisfied",
                    "Skipped because this invoice has already been refunded (status: refunded).",
                )
        remaining_val = record.get("remaining_balance")
        if remaining_val is not None:
            if isinstance(remaining_val, bool) or not isinstance(remaining_val, (int, float, str)):
                return (
                    "error",
                    f"Invoice remaining_balance in '{cond.source_task_id}' has invalid type.",
                )
            try:
                remaining_dec = Decimal(str(remaining_val))
            except InvalidOperation:
                return (
                    "error",
                    f"Invoice remaining_balance in '{cond.source_task_id}' is not numeric.",
                )
            if not remaining_dec.is_finite():
                return (
                    "error",
                    f"Invoice remaining_balance in '{cond.source_task_id}' is not finite.",
                )
            if remaining_dec <= Decimal("0"):
                return (
                    "not_satisfied",
                    "Skipped because this invoice has no remaining refundable balance "
                    "(already refunded).",
                )
        if "refund_eligible" not in record:
            return (
                "error",
                f"Condition field 'refund_eligible' is missing from "
                f"'{cond.source_task_id}' output.",
            )
        eligible = record["refund_eligible"]
        if not isinstance(eligible, bool):
            return (
                "error",
                f"Condition field 'refund_eligible' in '{cond.source_task_id}' has invalid type.",
            )
        if not eligible:
            return (
                "not_satisfied",
                "Skipped because the invoice is not eligible for a refund.",
            )
        return "satisfied", None

    return "error", f"Unsupported condition kind '{cond.kind}'."


def resolve_task_dependencies(state: DagExecutionState) -> DagExecutionState:
    """Evaluate pending tasks and transition them to ready, blocked, skipped, or failed.

    Rules:
    - If any direct dependency is in ('failed', 'blocked', 'cancelled'), task becomes 'blocked'.
    - Wait until all direct dependencies reach terminal status before evaluating skip/ready.
    - If any direct dependency has status 'skipped', task becomes 'skipped' (skip propagation).
    - If all direct dependencies have status 'succeeded':
      - Verify dependency TaskResults exist (missing result fails safely).
      - Evaluate task.condition (if present):
        - satisfied -> 'ready'
        - not_satisfied -> 'skipped'
        - evaluation error (missing field / type mismatch) -> 'failed'
    - Evaluates cascading downstream dependencies until no further transitions can occur.
    """
    changed = True
    while changed:
        changed = False
        for task in state.plan.tasks:
            current_status = state.get_status(task.task_id)
            if current_status != "pending":
                continue

            blocking_deps = tuple(
                dep_id
                for dep_id in task.depends_on
                if state.get_status(dep_id) in ("failed", "blocked", "cancelled")
            )
            if blocking_deps:
                state = transition_task(
                    state,
                    task.task_id,
                    "blocked",
                    blocked_by=blocking_deps,
                )
                changed = True
                continue

            if not all(state.get_status(dep_id) in TERMINAL_STATUSES for dep_id in task.depends_on):
                continue

            skipped_deps = tuple(
                dep_id
                for dep_id in task.depends_on
                if state.get_status(dep_id) == "skipped"
            )
            if skipped_deps:
                state = transition_task(
                    state,
                    task.task_id,
                    "skipped",
                    summary=(
                        f"Skipped because prerequisite task(s) "
                        f"{', '.join(skipped_deps)} were skipped."
                    ),
                )
                changed = True
                continue

            missing_results = tuple(
                dep_id
                for dep_id in task.depends_on
                if state.get_result(dep_id) is None
            )
            if missing_results:
                state = transition_task(state, task.task_id, "ready")
                state = transition_task(state, task.task_id, "running")
                state = transition_task(
                    state,
                    task.task_id,
                    "failed",
                    safe_error_code=INTERNAL_FAILURE_CODE,
                    summary=(
                        f"Missing dependency result for completed task(s) "
                        f"{', '.join(missing_results)}."
                    ),
                )
                changed = True
                continue

            outcome, reason = _evaluate_task_condition(task, state)
            if outcome == "satisfied":
                state = transition_task(state, task.task_id, "ready")
            elif outcome == "not_satisfied":
                state = transition_task(
                    state,
                    task.task_id,
                    "skipped",
                    summary=reason
                    or f"Task '{task.task_id}' skipped because condition was not satisfied.",
                )
            else:
                state = transition_task(state, task.task_id, "ready")
                state = transition_task(state, task.task_id, "running")
                state = transition_task(
                    state,
                    task.task_id,
                    "failed",
                    safe_error_code=CONDITION_EVALUATION_ERROR_CODE,
                    summary=reason
                    or f"Task '{task.task_id}' failed condition evaluation.",
                )
            changed = True

    return state


class DagScheduler:
    """Deterministic provider-independent DAG scheduler.

    Coordinates concurrent execution of independent tasks across a ValidatedPlan,
    respecting bounded concurrency, per-task timeouts, overall workflow deadlines,
    and cooperative cancellation. Note: asyncio cancellation is cooperative,
    not hard process preemption.
    """

    def __init__(
        self,
        executor: SpecialistTaskExecutor,
        settings: Settings | None = None,
        *,
        max_concurrency: int | None = None,
        task_timeout_seconds: float | None = None,
        workflow_deadline_seconds: float | None = None,
    ) -> None:
        if not isinstance(executor, SpecialistTaskExecutor):
            raise TypeError("DagScheduler requires a SpecialistTaskExecutor")

        self._executor = executor

        # Resolve base configuration
        if settings is not None:
            self._max_concurrency = settings.max_concurrency
            self._task_timeout_seconds = settings.task_timeout_seconds
            self._workflow_deadline_seconds = settings.workflow_deadline_seconds
        else:
            self._max_concurrency = DEFAULT_MAX_CONCURRENCY
            self._task_timeout_seconds = DEFAULT_TASK_TIMEOUT_SECONDS
            self._workflow_deadline_seconds = DEFAULT_WORKFLOW_DEADLINE_SECONDS

        # Explicit overrides
        if max_concurrency is not None:
            if not (1 <= max_concurrency <= 10):
                raise ValueError("max_concurrency must be between 1 and 10")
            self._max_concurrency = max_concurrency

        if task_timeout_seconds is not None:
            if task_timeout_seconds <= 0.0:
                raise ValueError("task_timeout_seconds must be positive")
            self._task_timeout_seconds = task_timeout_seconds

        if workflow_deadline_seconds is not None:
            if workflow_deadline_seconds <= 0.0:
                raise ValueError("workflow_deadline_seconds must be positive")
            self._workflow_deadline_seconds = workflow_deadline_seconds

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    @property
    def task_timeout_seconds(self) -> float:
        return self._task_timeout_seconds

    @property
    def workflow_deadline_seconds(self) -> float:
        return self._workflow_deadline_seconds

    async def execute_dag(
        self,
        plan: ValidatedPlan,
        user_context: TrustedUserContext | None = None,
        *,
        pause_on_approval: bool = True,
        active_ticket_id: str | None = None,
    ) -> DagExecutionState:
        """Execute a validated DAG plan to completion or HITL pause."""
        if not isinstance(plan, ValidatedPlan):
            raise TypeError(f"execute_dag requires a ValidatedPlan, got {type(plan).__name__}")

        state = create_initial_execution_state(plan)
        state = resolve_task_dependencies(state)
        if state.is_terminal:
            return state
        return await self._run_execution_loop(
            state,
            user_context=user_context,
            pause_on_approval=pause_on_approval,
            active_ticket_id=active_ticket_id,
        )

    async def continue_dag(
        self,
        state: DagExecutionState,
        user_context: TrustedUserContext | None = None,
        *,
        pause_on_approval: bool = True,
        active_ticket_id: str | None = None,
    ) -> DagExecutionState:
        """Continue executing a non-terminal DagExecutionState without rerunning completed tasks."""
        if not isinstance(state, DagExecutionState):
            raise TypeError(
                f"continue_dag requires a DagExecutionState, got {type(state).__name__}"
            )
        state = resolve_task_dependencies(state)
        if state.is_terminal or state.pending_approval is not None:
            return state
        return await self._run_execution_loop(
            state,
            user_context=user_context,
            pause_on_approval=pause_on_approval,
            active_ticket_id=active_ticket_id,
        )

    async def resume_pending_approval(
        self,
        state: DagExecutionState,
        *,
        decision: Literal["approved", "rejected"],
        user_context: TrustedUserContext | None = None,
        failure_code: str = "APPROVAL_REJECTED",
        failure_summary: str | None = None,
        active_ticket_id: str | None = None,
    ) -> DagExecutionState:
        """Resolve a paused pending-approval task and continue remaining DAG tasks."""
        if not isinstance(state, DagExecutionState):
            raise TypeError("resume_pending_approval requires a DagExecutionState")
        if state.pending_approval is None:
            raise ValueError("DagExecutionState has no pending_approval to resume")

        pending = state.pending_approval
        if state.get_status(pending.task_id) != "waiting_for_approval":
            raise ValueError(
                f"Pending approval task '{pending.task_id}' is not in 'waiting_for_approval'"
            )

        planned_task = next(
            (t for t in state.plan.tasks if t.task_id == pending.task_id),
            None,
        )
        if planned_task is None:
            raise ValueError(f"Pending approval task '{pending.task_id}' not found in plan")

        if decision == "rejected":
            state = transition_task(
                state,
                pending.task_id,
                "failed",
                safe_error_code=failure_code,
                summary=failure_summary
                or "The refund request was rejected and will not be processed.",
                evidence=(),
            )
        else:
            state = transition_task(state, pending.task_id, "running")
            task_request = self._build_task_request(
                planned_task,
                state,
                user_context,
                active_ticket_id=active_ticket_id,
            )
            exec_approved = getattr(self._executor, "execute_approved_operation", None)
            exec_tool = getattr(self._executor, "execute_tool_decision", None)
            try:
                if callable(exec_approved):
                    raw_result = await asyncio.wait_for(
                        exec_approved(task_request, pending),
                        timeout=self._task_timeout_seconds,
                    )
                elif callable(exec_tool):
                    args = dict(pending.arguments)
                    args["idempotency_key"] = pending.idempotency_key
                    raw_result = await asyncio.wait_for(
                        exec_tool(
                            task_request,
                            pending.tool_name,
                            args,
                            operation_id=f"{pending.task_id}:{pending.tool_name}",
                        ),
                        timeout=self._task_timeout_seconds,
                    )
                else:
                    raw_result = await asyncio.wait_for(
                        self._executor.execute(task_request),
                        timeout=self._task_timeout_seconds,
                    )
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                raw_result = TaskResult(
                    task_id=planned_task.task_id,
                    status="failed",
                    summary=(
                        f"Task '{planned_task.task_id}' exceeded timeout limit of "
                        f"{self._task_timeout_seconds} seconds"
                    ),
                    safe_error_code=TASK_TIMEOUT_CODE,
                    evidence=(),
                )
            except Exception:
                raw_result = TaskResult(
                    task_id=planned_task.task_id,
                    status="failed",
                    summary=(
                        f"Worker encountered an unexpected error for task '{planned_task.task_id}'"
                    ),
                    safe_error_code=INTERNAL_FAILURE_CODE,
                    evidence=(),
                )

            validated_result = self._validate_worker_result(planned_task.task_id, raw_result)
            state = transition_task(
                state,
                planned_task.task_id,
                validated_result.status,
                result=validated_result,
            )

        state = resolve_task_dependencies(state)
        if not state.is_terminal and state.pending_approval is None:
            state = await self.continue_dag(
                state,
                user_context=user_context,
                active_ticket_id=active_ticket_id,
            )
        return state

    async def _run_execution_loop(
        self,
        state: DagExecutionState,
        *,
        user_context: TrustedUserContext | None,
        pause_on_approval: bool,
        active_ticket_id: str | None = None,
    ) -> DagExecutionState:
        """Run ready tasks until terminal state, HITL pause, or deadline expiration."""
        running_tasks: dict[TaskId, asyncio.Task[TaskResult]] = {}
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._workflow_deadline_seconds

        try:
            while not state.is_terminal and state.pending_approval is None:
                now = loop.time()
                remaining_deadline = deadline - now
                if remaining_deadline <= 0:
                    break

                # Dispatch ready tasks up to available concurrency slots
                slots_available = self._max_concurrency - len(running_tasks)
                if slots_available > 0:
                    for planned_task in state.plan.tasks:
                        if slots_available <= 0:
                            break
                        if (
                            state.get_status(planned_task.task_id) == "ready"
                            and planned_task.task_id not in running_tasks
                        ):
                            state = transition_task(state, planned_task.task_id, "running")
                            worker_coro = self._execute_task_worker(
                                planned_task=planned_task,
                                state=state,
                                user_context=user_context,
                                active_ticket_id=active_ticket_id,
                            )
                            worker_task = asyncio.create_task(
                                worker_coro,
                                name=f"dag-worker-{planned_task.task_id}",
                            )
                            running_tasks[planned_task.task_id] = worker_task
                            slots_available -= 1

                if not running_tasks:
                    # No tasks running and none can be dispatched
                    break

                # Await at least one running worker or workflow deadline
                now = loop.time()
                wait_timeout = max(0.0, deadline - now)
                done, _ = await asyncio.wait(
                    running_tasks.values(),
                    timeout=wait_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if not done:
                    # Workflow deadline reached while awaiting workers
                    break

                state, pause_requested = self._apply_completed_tasks(
                    state,
                    running_tasks,
                    done,
                    pause_on_approval=pause_on_approval,
                )

                if pause_requested:
                    # Drain any remaining in-flight independent tasks cleanly before yielding
                    if running_tasks:
                        drain_timeout = max(0.0, deadline - loop.time())
                        drained, _ = await asyncio.wait(
                            running_tasks.values(),
                            timeout=drain_timeout,
                            return_when=asyncio.ALL_COMPLETED,
                        )
                        if drained:
                            state, _ = self._apply_completed_tasks(
                                state,
                                running_tasks,
                                drained,
                                pause_on_approval=False,
                            )
                        if running_tasks:
                            for t in running_tasks.values():
                                t.cancel()
                            await asyncio.gather(*running_tasks.values(), return_exceptions=True)
                            for tid in list(running_tasks.keys()):
                                running_tasks.pop(tid, None)
                                state = transition_task(
                                    state,
                                    tid,
                                    "cancelled",
                                    summary="Task cancelled while pausing for approval.",
                                )
                    return state

                # Propagate dependency resolution downstream
                state = resolve_task_dependencies(state)

            # If loop exited before state is fully terminal, handle deadline expiration
            if not state.is_terminal and state.pending_approval is None:
                state = await self._handle_deadline_expiration(state, running_tasks)

            return state

        except asyncio.CancelledError:
            # External cancellation received: clean up running workers and re-raise
            for t in running_tasks.values():
                t.cancel()
            if running_tasks:
                await asyncio.gather(*running_tasks.values(), return_exceptions=True)
            raise

    @staticmethod
    def _apply_completed_tasks(
        state: DagExecutionState,
        running_tasks: dict[TaskId, asyncio.Task[TaskResult]],
        done: set[asyncio.Task[TaskResult]],
        *,
        pause_on_approval: bool,
    ) -> tuple[DagExecutionState, bool]:
        """Apply completed asyncio worker results deterministically in plan order."""
        completed_by_task_id = {tid: t for tid, t in running_tasks.items() if t in done}
        pause_requested = False

        for planned_task in state.plan.tasks:
            task_id = planned_task.task_id
            if task_id not in completed_by_task_id:
                continue

            completed_task = running_tasks.pop(task_id)
            try:
                task_result = completed_task.result()
            except asyncio.CancelledError:
                task_result = TaskResult(
                    task_id=task_id,
                    status="cancelled",
                    summary=f"Task '{task_id}' was cancelled",
                    evidence=(),
                )
            except Exception:
                task_result = TaskResult(
                    task_id=task_id,
                    status="failed",
                    summary=f"Worker task '{task_id}' raised an unhandled exception",
                    safe_error_code=INTERNAL_FAILURE_CODE,
                    evidence=(),
                )

            if (
                pause_on_approval
                and state.pending_approval is None
                and task_result.status == "failed"
                and task_result.safe_error_code == "REQUIRES_APPROVAL"
                and task_result.pending_approval is not None
            ):
                state = transition_task(
                    state,
                    task_id,
                    "waiting_for_approval",
                    pending_approval=task_result.pending_approval,
                )
                pause_requested = True
            else:
                state = transition_task(
                    state,
                    task_id,
                    task_result.status,
                    result=task_result,
                )

        return state, pause_requested

    async def __call__(
        self,
        plan: ValidatedPlan,
        user_context: TrustedUserContext | None = None,
    ) -> DagExecutionState:
        """Allow calling scheduler instance directly."""
        return await self.execute_dag(plan, user_context=user_context)

    def _build_task_request(
        self,
        planned_task: PlannedTask,
        state: DagExecutionState,
        user_context: TrustedUserContext | None,
        active_ticket_id: str | None = None,
    ) -> SpecialistTaskRequest:
        """Build dependency summaries and structured outputs for a planned task."""
        dep_summaries: list[str] = []
        dep_structured: list[DependencyStructuredOutput] = []
        remaining_budget = MAX_TOTAL_DEPENDENCY_CHARACTERS
        structured_payload_so_far: list[dict[str, object]] = []

        for dep_id in planned_task.depends_on:
            dep_res = state.get_result(dep_id)
            if dep_res is None or dep_res.status != "succeeded":
                continue

            if (
                dep_res.summary
                and len(dep_summaries) < MAX_DEPENDENCY_SUMMARIES
                and remaining_budget > 0
            ):
                prefix = f"[{dep_id}] "
                prefix_len = len(prefix)
                if remaining_budget > prefix_len:
                    max_item_len = min(MAX_DEPENDENCY_SUMMARY_CHARACTERS, remaining_budget)
                    max_content_len = max_item_len - prefix_len
                    if max_content_len > 0:
                        content = dep_res.summary[:max_content_len]
                        item = f"{prefix}{content}"
                        dep_summaries.append(item)
                        remaining_budget -= len(item)

            if (
                dep_res.structured_outputs
                and len(dep_structured) < MAX_DEPENDENCY_SUMMARIES
            ):
                accepted_records: list[dict[str, object]] = []
                for raw_rec in dep_res.structured_outputs[:MAX_DEPENDENCY_STRUCTURED_ITEMS]:
                    candidate_records = [*accepted_records, dict(raw_rec)]
                    candidate_payload = [
                        *structured_payload_so_far,
                        {"task_id": dep_id, "records": candidate_records},
                    ]
                    serialized_len = len(
                        json.dumps(candidate_payload, separators=(",", ":"), sort_keys=True)
                    )
                    if serialized_len > MAX_DEPENDENCY_STRUCTURED_CHARACTERS:
                        break
                    accepted_records = candidate_records
                if accepted_records:
                    structured_payload_so_far.append(
                        {"task_id": dep_id, "records": accepted_records}
                    )
                    dep_structured.append(
                        DependencyStructuredOutput(
                            task_id=dep_id,
                            records=tuple(accepted_records),
                        )
                    )

        return SpecialistTaskRequest(
            task_id=planned_task.task_id,
            specialist=planned_task.specialist,
            objective=planned_task.objective,
            expected_outputs=planned_task.expected_outputs,
            dependency_summaries=tuple(dep_summaries),
            dependency_structured_outputs=tuple(dep_structured),
            user_context=user_context,
            active_ticket_id=(
                active_ticket_id.strip()
                if isinstance(active_ticket_id, str) and active_ticket_id.strip()
                else None
            ),
        )

    @staticmethod
    def _validate_worker_result(task_id: TaskId, raw_result: object) -> TaskResult:
        """Validate that an executor output is a well-formed TaskResult for task_id."""
        if not isinstance(raw_result, TaskResult):
            return TaskResult(
                task_id=task_id,
                status="failed",
                summary=f"Executor returned invalid non-TaskResult output for task '{task_id}'",
                safe_error_code=INVALID_EXECUTOR_RESULT_CODE,
                evidence=(),
            )
        if raw_result.task_id != task_id:
            return TaskResult(
                task_id=task_id,
                status="failed",
                summary=(
                    f"Executor returned result with mismatched task_id '{raw_result.task_id}' "
                    f"instead of expected '{task_id}'"
                ),
                safe_error_code=INVALID_EXECUTOR_RESULT_CODE,
                evidence=(),
            )
        if raw_result.status not in ("succeeded", "failed", "cancelled"):
            return TaskResult(
                task_id=task_id,
                status="failed",
                summary=(
                    f"Executor returned invalid execution status '{raw_result.status}' "
                    f"for task '{task_id}'"
                ),
                safe_error_code=INVALID_EXECUTOR_RESULT_CODE,
                evidence=(),
            )
        return raw_result

    async def _execute_task_worker(
        self,
        planned_task: PlannedTask,
        state: DagExecutionState,
        user_context: TrustedUserContext | None,
        active_ticket_id: str | None = None,
    ) -> TaskResult:
        """Execute one planned task within a bounded worker."""
        task_request = self._build_task_request(
            planned_task,
            state,
            user_context,
            active_ticket_id=active_ticket_id,
        )

        try:
            raw_result = await asyncio.wait_for(
                self._executor.execute(task_request),
                timeout=self._task_timeout_seconds,
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            return TaskResult(
                task_id=planned_task.task_id,
                status="failed",
                summary=(
                    f"Task '{planned_task.task_id}' exceeded timeout limit of "
                    f"{self._task_timeout_seconds} seconds"
                ),
                safe_error_code=TASK_TIMEOUT_CODE,
                evidence=(),
            )
        except Exception:
            return TaskResult(
                task_id=planned_task.task_id,
                status="failed",
                summary=(
                    f"Worker encountered an unexpected error for task '{planned_task.task_id}'"
                ),
                safe_error_code=INTERNAL_FAILURE_CODE,
                evidence=(),
            )

        return self._validate_worker_result(planned_task.task_id, raw_result)

    async def _handle_deadline_expiration(
        self,
        state: DagExecutionState,
        running_tasks: dict[TaskId, asyncio.Task[TaskResult]],
    ) -> DagExecutionState:
        """Cooperatively terminate workflow when deadline expires.

        Cancels running workers, awaits their cleanup, preserves completed results,
        and marks running, ready, and pending tasks as cancelled.
        """
        # Cancel all currently running workers
        for t in running_tasks.values():
            t.cancel()
        if running_tasks:
            await asyncio.gather(*running_tasks.values(), return_exceptions=True)

        # Cancel running, ready, and pending tasks to achieve full terminal state
        for planned_task in state.plan.tasks:
            current_status = state.get_status(planned_task.task_id)
            if current_status not in TERMINAL_STATUSES:
                cancel_result = TaskResult(
                    task_id=planned_task.task_id,
                    status="cancelled",
                    summary="Task cancelled due to workflow deadline expiration",
                    evidence=(),
                )
                state = transition_task(
                    state,
                    planned_task.task_id,
                    "cancelled",
                    result=cancel_result,
                )

        return state


async def execute_dag(
    plan: ValidatedPlan,
    executor: SpecialistTaskExecutor,
    settings: Settings | None = None,
    user_context: TrustedUserContext | None = None,
) -> DagExecutionState:
    """Asynchronous entry point for executing a validated DAG plan."""
    scheduler = DagScheduler(executor, settings=settings)
    return await scheduler.execute_dag(plan, user_context=user_context)
