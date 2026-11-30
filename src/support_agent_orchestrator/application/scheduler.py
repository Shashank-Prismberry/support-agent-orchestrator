"""Deterministic, provider-independent DAG scheduler for Deep workflow execution.

Enforces dependency resolution, bounded concurrency, task timeouts,
workflow deadlines, and cooperative cancellation without LangGraph integration.
"""

import asyncio
import logging
from typing import Final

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
    MAX_DEPENDENCY_SUMMARIES,
    MAX_DEPENDENCY_SUMMARY_CHARACTERS,
    MAX_TOTAL_DEPENDENCY_CHARACTERS,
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


def resolve_task_dependencies(state: DagExecutionState) -> DagExecutionState:
    """Evaluate pending tasks and transition them to ready or blocked as dependencies resolve.

    Rules:
    - If all direct dependencies have status 'succeeded', task becomes 'ready'.
    - If any direct dependency is in ('failed', 'blocked', 'cancelled'), task becomes 'blocked'.
    - 'blocked_by' contains only direct dependencies that prevented execution.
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

            all_succeeded = all(
                state.get_status(dep_id) == "succeeded" for dep_id in task.depends_on
            )
            if all_succeeded:
                state = transition_task(state, task.task_id, "ready")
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
    ) -> DagExecutionState:
        """Execute a validated DAG plan to completion and return the final DagExecutionState.

        Handles ready-task dispatch, bounded concurrency, worker execution,
        failure propagation, individual task timeouts, and workflow deadlines.
        Propagates external cancellation cooperatively.
        """
        if not isinstance(plan, ValidatedPlan):
            raise TypeError(f"execute_dag requires a ValidatedPlan, got {type(plan).__name__}")

        state = create_initial_execution_state(plan)
        state = resolve_task_dependencies(state)
        if state.is_terminal:
            return state

        running_tasks: dict[TaskId, asyncio.Task[TaskResult]] = {}
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._workflow_deadline_seconds

        try:
            while not state.is_terminal:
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

                # Map completed worker tasks to their planned task IDs
                completed_by_task_id = {tid: t for tid, t in running_tasks.items() if t in done}

                # Deterministically apply completed results in original ValidatedPlan.tasks order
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

                    state = transition_task(
                        state,
                        task_id,
                        task_result.status,
                        result=task_result,
                    )

                # Propagate dependency resolution downstream
                state = resolve_task_dependencies(state)

            # If loop exited before state is fully terminal, handle deadline expiration
            if not state.is_terminal:
                state = await self._handle_deadline_expiration(state, running_tasks)

            return state

        except asyncio.CancelledError:
            # External cancellation received: clean up running workers and re-raise
            for t in running_tasks.values():
                t.cancel()
            if running_tasks:
                await asyncio.gather(*running_tasks.values(), return_exceptions=True)
            raise

    async def __call__(
        self,
        plan: ValidatedPlan,
        user_context: TrustedUserContext | None = None,
    ) -> DagExecutionState:
        """Allow calling scheduler instance directly."""
        return await self.execute_dag(plan, user_context=user_context)

    async def _execute_task_worker(
        self,
        planned_task: PlannedTask,
        state: DagExecutionState,
        user_context: TrustedUserContext | None,
    ) -> TaskResult:
        """Execute one planned task within a bounded worker."""
        # Build dependency summaries only from successful direct dependencies,
        # respecting individual bounds, aggregate limit, and maximum count.
        dep_summaries: list[str] = []
        remaining_budget = MAX_TOTAL_DEPENDENCY_CHARACTERS

        for dep_id in planned_task.depends_on:
            if len(dep_summaries) >= MAX_DEPENDENCY_SUMMARIES:
                break
            if remaining_budget <= 0:
                break

            dep_res = state.get_result(dep_id)
            if dep_res is None or dep_res.status != "succeeded" or not dep_res.summary:
                continue

            prefix = f"[{dep_id}] "
            prefix_len = len(prefix)
            if remaining_budget <= prefix_len:
                break

            max_item_len = min(MAX_DEPENDENCY_SUMMARY_CHARACTERS, remaining_budget)
            max_content_len = max_item_len - prefix_len
            if max_content_len <= 0:
                break

            content = dep_res.summary[:max_content_len]
            item = f"{prefix}{content}"
            dep_summaries.append(item)
            remaining_budget -= len(item)

        task_request = SpecialistTaskRequest(
            task_id=planned_task.task_id,
            specialist=planned_task.specialist,
            objective=planned_task.objective,
            expected_outputs=planned_task.expected_outputs,
            dependency_summaries=tuple(dep_summaries),
            user_context=user_context,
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

        # Validate raw_result
        if not isinstance(raw_result, TaskResult):
            return TaskResult(
                task_id=planned_task.task_id,
                status="failed",
                summary=(
                    f"Executor returned invalid non-TaskResult output for task "
                    f"'{planned_task.task_id}'"
                ),
                safe_error_code=INVALID_EXECUTOR_RESULT_CODE,
                evidence=(),
            )

        if raw_result.task_id != planned_task.task_id:
            return TaskResult(
                task_id=planned_task.task_id,
                status="failed",
                summary=(
                    f"Executor returned result with mismatched task_id '{raw_result.task_id}' "
                    f"instead of expected '{planned_task.task_id}'"
                ),
                safe_error_code=INVALID_EXECUTOR_RESULT_CODE,
                evidence=(),
            )

        if raw_result.status not in ("succeeded", "failed", "cancelled"):
            return TaskResult(
                task_id=planned_task.task_id,
                status="failed",
                summary=(
                    f"Executor returned invalid execution status '{raw_result.status}' "
                    f"for task '{planned_task.task_id}'"
                ),
                safe_error_code=INVALID_EXECUTOR_RESULT_CODE,
                evidence=(),
            )

        return raw_result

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
