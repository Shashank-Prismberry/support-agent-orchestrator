"""Comprehensive unit tests for DagScheduler and deterministic DAG execution."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

import pytest

from support_agent_orchestrator.application.scheduler import (
    INTERNAL_FAILURE_CODE,
    INVALID_EXECUTOR_RESULT_CODE,
    TASK_TIMEOUT_CODE,
    DagScheduler,
    execute_dag,
    resolve_task_dependencies,
)
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.planning import PlannedTask, ValidatedPlan
from support_agent_orchestrator.ports.execution import (
    MAX_TOTAL_DEPENDENCY_CHARACTERS,
    SpecialistTaskExecutor,
    SpecialistTaskRequest,
)


class FakeExecutor(SpecialistTaskExecutor):
    """Deterministic mock executor recording calls, tracking concurrency, and injecting results."""

    def __init__(
        self,
        handler: Callable[[SpecialistTaskRequest], Awaitable[TaskResult]] | None = None,
        default_status: str = "succeeded",
    ) -> None:
        self.handler = handler
        self.default_status = default_status
        self.calls: list[SpecialistTaskRequest] = []
        self.executed_task_ids: list[str] = []
        self.active_count = 0
        self.max_observed_active = 0

    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        self.calls.append(request)
        self.executed_task_ids.append(request.task_id)
        self.active_count += 1
        if self.active_count > self.max_observed_active:
            self.max_observed_active = self.active_count

        try:
            if self.handler:
                return await self.handler(request)
            return TaskResult(
                task_id=request.task_id,
                status=self.default_status,  # type: ignore[arg-type]
                summary=f"Result for {request.task_id}",
            )
        finally:
            self.active_count -= 1


@pytest.fixture
def sample_user_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=UUID("aaaaaaa1-1111-1111-1111-111111111111"),
        email="alice@orga.com",
        full_name="Alice Admin",
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Org_Admin",
        permissions=["*"],
        authorized_kb_tiers=["public", "internal_staff", "admin_only"],
    )


def make_single_task_plan() -> ValidatedPlan:
    return ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="triage",
                objective="Single task objective",
                expected_outputs=("Output 1",),
            ),
        )
    )


def make_linear_plan() -> ValidatedPlan:
    # A (task-1) -> B (task-2) -> C (task-3)
    return ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="triage",
                objective="Task 1 objective",
                expected_outputs=("Output 1",),
            ),
            PlannedTask(
                task_id="task-2",
                specialist="knowledge",
                objective="Task 2 objective",
                expected_outputs=("Output 2",),
                depends_on=("task-1",),
            ),
            PlannedTask(
                task_id="task-3",
                specialist="billing",
                objective="Task 3 objective",
                expected_outputs=("Output 3",),
                depends_on=("task-2",),
            ),
        )
    )


def make_diamond_plan() -> ValidatedPlan:
    # A (task-1) -> B (task-2), C (task-3) -> D (task-4)
    return ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="triage",
                objective="Root objective",
                expected_outputs=("Root output",),
            ),
            PlannedTask(
                task_id="task-2",
                specialist="knowledge",
                objective="Branch B objective",
                expected_outputs=("Branch B output",),
                depends_on=("task-1",),
            ),
            PlannedTask(
                task_id="task-3",
                specialist="knowledge",
                objective="Branch C objective",
                expected_outputs=("Branch C output",),
                depends_on=("task-1",),
            ),
            PlannedTask(
                task_id="task-4",
                specialist="billing",
                objective="Join D objective",
                expected_outputs=("Join D output",),
                depends_on=("task-2", "task-3"),
            ),
        )
    )


def make_two_roots_plan() -> ValidatedPlan:
    # Root A (task-1), Root B (task-2) -> Join C (task-3)
    return ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="triage",
                objective="Root A objective",
                expected_outputs=("Root A output",),
            ),
            PlannedTask(
                task_id="task-2",
                specialist="knowledge",
                objective="Root B objective",
                expected_outputs=("Root B output",),
            ),
            PlannedTask(
                task_id="task-3",
                specialist="billing",
                objective="Join C objective",
                expected_outputs=("Join C output",),
                depends_on=("task-1", "task-2"),
            ),
        )
    )


# --- 1. Dependency Behavior ---


@pytest.mark.asyncio
async def test_scheduler_single_task_success() -> None:
    plan = make_single_task_plan()
    executor = FakeExecutor()
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_result("task-1") is not None
    assert state.get_result("task-1").summary == "Result for task-1"  # type: ignore[union-attr]
    assert executor.executed_task_ids == ["task-1"]


@pytest.mark.asyncio
async def test_scheduler_linear_dag_execution_order_and_dependency_summaries() -> None:
    plan = make_linear_plan()
    executor = FakeExecutor()
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert executor.executed_task_ids == ["task-1", "task-2", "task-3"]

    # Verify task-2 received summary from task-1
    task_2_req = next(r for r in executor.calls if r.task_id == "task-2")
    assert task_2_req.dependency_summaries == ("[task-1] Result for task-1",)

    # Verify task-3 received summary from task-2
    task_3_req = next(r for r in executor.calls if r.task_id == "task-3")
    assert task_3_req.dependency_summaries == ("[task-2] Result for task-2",)


@pytest.mark.asyncio
async def test_scheduler_diamond_dag_execution() -> None:
    plan = make_diamond_plan()
    executor = FakeExecutor()
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_status("task-2") == "succeeded"
    assert state.get_status("task-3") == "succeeded"
    assert state.get_status("task-4") == "succeeded"

    # task-1 was executed first
    assert executor.executed_task_ids[0] == "task-1"
    # task-4 was executed last
    assert executor.executed_task_ids[-1] == "task-4"

    # task-4 received summaries from both task-2 and task-3
    task_4_req = next(r for r in executor.calls if r.task_id == "task-4")
    assert len(task_4_req.dependency_summaries) == 2
    assert "[task-2] Result for task-2" in task_4_req.dependency_summaries
    assert "[task-3] Result for task-3" in task_4_req.dependency_summaries


@pytest.mark.asyncio
async def test_scheduler_two_independent_roots() -> None:
    plan = make_two_roots_plan()
    barrier = asyncio.Barrier(2)

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id in ("task-1", "task-2"):
            await barrier.wait()
        return TaskResult(task_id=req.task_id, status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_status("task-2") == "succeeded"
    assert state.get_status("task-3") == "succeeded"
    assert executor.max_observed_active == 2


@pytest.mark.asyncio
async def test_scheduler_rejects_invalid_plan_type() -> None:
    executor = FakeExecutor()
    scheduler = DagScheduler(executor)

    with pytest.raises(TypeError, match="requires a ValidatedPlan"):
        await scheduler.execute_dag("not-a-plan")  # type: ignore[arg-type]


# --- 2. Failure Propagation and Independent Branch Continuation ---


@pytest.mark.asyncio
async def test_scheduler_failed_root_blocks_dependents_and_propagates() -> None:
    plan = make_linear_plan()

    # task-1 fails
    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-1":
            return TaskResult(
                task_id=req.task_id,
                status="failed",
                summary="Root failed",
                safe_error_code="PROVIDER_FAILURE",
            )
        return TaskResult(task_id=req.task_id, status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "failed"
    assert state.get_status("task-2") == "blocked"
    assert state.get_status("task-3") == "blocked"

    # Direct blocker invariants
    assert state.get_result("task-2").blocked_by == ("task-1",)  # type: ignore[union-attr]
    assert state.get_result("task-3").blocked_by == ("task-2",)  # type: ignore[union-attr]

    # Blocked tasks must NEVER have executed
    assert executor.executed_task_ids == ["task-1"]


@pytest.mark.asyncio
async def test_scheduler_partial_dag_failure_independent_branches_continue() -> None:
    # A (task-1) -> B (task-2, fails) -> D (task-4, blocked)
    #            -> C (task-3, succeeds) -> E (task-5, succeeds)
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1", specialist="triage", objective="Root", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-2",
                specialist="knowledge",
                objective="B",
                expected_outputs=("O",),
                depends_on=("task-1",),
            ),
            PlannedTask(
                task_id="task-3",
                specialist="knowledge",
                objective="C",
                expected_outputs=("O",),
                depends_on=("task-1",),
            ),
            PlannedTask(
                task_id="task-4",
                specialist="billing",
                objective="D",
                expected_outputs=("O",),
                depends_on=("task-2",),
            ),
            PlannedTask(
                task_id="task-5",
                specialist="billing",
                objective="E",
                expected_outputs=("O",),
                depends_on=("task-3",),
            ),
        )
    )

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-2":
            return TaskResult(
                task_id=req.task_id,
                status="failed",
                summary="Branch B failed",
                safe_error_code="PROVIDER_FAILURE",
            )
        return TaskResult(task_id=req.task_id, status="succeeded", summary=f"Done {req.task_id}")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_status("task-2") == "failed"
    assert state.get_status("task-4") == "blocked"
    assert state.get_result("task-4").blocked_by == ("task-2",)  # type: ignore[union-attr]

    # Independent branch C -> E must have succeeded!
    assert state.get_status("task-3") == "succeeded"
    assert state.get_status("task-5") == "succeeded"

    # task-4 was never dispatched
    assert "task-4" not in executor.executed_task_ids
    assert "task-5" in executor.executed_task_ids


# --- 3. Concurrency and Ordering ---


@pytest.mark.asyncio
async def test_scheduler_enforces_bounded_concurrency() -> None:
    # 4 independent root tasks with max_concurrency=2
    plan = ValidatedPlan(
        tasks=tuple(
            PlannedTask(
                task_id=f"task-{i}",
                specialist="triage",
                objective=f"Objective {i}",
                expected_outputs=("O",),
            )
            for i in range(1, 5)
        )
    )

    barrier = asyncio.Barrier(2)

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        # First 2 tasks wait at barrier to ensure they overlap
        if req.task_id in ("task-1", "task-2"):
            await barrier.wait()
        await asyncio.sleep(0.01)
        return TaskResult(task_id=req.task_id, status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert executor.max_observed_active == 2
    assert len(executor.executed_task_ids) == 4


@pytest.mark.asyncio
async def test_scheduler_deterministic_dispatch_ordering() -> None:
    # 3 independent tasks: order of dispatch must match plan.tasks
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-c", specialist="triage", objective="C", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-a", specialist="triage", objective="A", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-b", specialist="triage", objective="B", expected_outputs=("O",)
            ),
        )
    )

    executor = FakeExecutor()
    scheduler = DagScheduler(executor, max_concurrency=1)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert executor.executed_task_ids == ["task-c", "task-a", "task-b"]


# --- 4. Timeouts ---


@pytest.mark.asyncio
async def test_scheduler_individual_task_timeout_fails_task_and_continues_independent() -> None:
    # task-1 (slow, times out) -> task-3 (blocked)
    # task-2 (fast, succeeds)
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1", specialist="triage", objective="Slow", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-2", specialist="knowledge", objective="Fast", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-3",
                specialist="billing",
                objective="Dep on 1",
                expected_outputs=("O",),
                depends_on=("task-1",),
            ),
        )
    )

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-1":
            await asyncio.sleep(0.5)  # Will exceed task_timeout_seconds=0.05
        return TaskResult(task_id=req.task_id, status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(
        executor,
        max_concurrency=2,
        task_timeout_seconds=0.05,
        workflow_deadline_seconds=5.0,
    )

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "failed"
    assert state.get_result("task-1").safe_error_code == TASK_TIMEOUT_CODE  # type: ignore[union-attr]
    assert state.get_status("task-3") == "blocked"
    assert state.get_result("task-3").blocked_by == ("task-1",)  # type: ignore[union-attr]

    # Independent task-2 must have succeeded
    assert state.get_status("task-2") == "succeeded"


@pytest.mark.asyncio
async def test_scheduler_workflow_deadline_cancels_running_and_pending_tasks() -> None:
    # task-1 (fast, succeeds)
    # task-2 (hangs)
    # task-3 (depends on task-2, pending)
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1", specialist="triage", objective="Fast", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-2", specialist="knowledge", objective="Hang", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-3",
                specialist="billing",
                objective="Pending",
                expected_outputs=("O",),
                depends_on=("task-2",),
            ),
        )
    )

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-1":
            return TaskResult(task_id=req.task_id, status="succeeded", summary="Task 1 done")
        # task-2 sleeps indefinitely until cancelled
        await asyncio.sleep(10.0)
        return TaskResult(task_id=req.task_id, status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(
        executor,
        max_concurrency=2,
        task_timeout_seconds=5.0,
        workflow_deadline_seconds=0.05,  # Deadline triggers quickly
    )

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    # Completed task is preserved!
    assert state.get_status("task-1") == "succeeded"
    assert state.get_result("task-1").summary == "Task 1 done"  # type: ignore[union-attr]

    # Running task-2 was cancelled
    assert state.get_status("task-2") == "cancelled"
    assert state.get_result("task-2").status == "cancelled"  # type: ignore[union-attr]

    # Pending task-3 was cancelled
    assert state.get_status("task-3") == "cancelled"
    assert state.get_result("task-3").status == "cancelled"  # type: ignore[union-attr]


# --- 5. Cancellation ---


@pytest.mark.asyncio
async def test_scheduler_external_cancellation_propagates_and_cleans_up() -> None:
    plan = make_linear_plan()
    task_started = asyncio.Event()

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        task_started.set()
        await asyncio.sleep(10.0)
        return TaskResult(task_id=req.task_id, status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    # Launch scheduler in background task
    sched_task = asyncio.create_task(scheduler.execute_dag(plan))
    await task_started.wait()

    # Cancel externally
    sched_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await sched_task

    # Verify no tasks were left running
    assert executor.active_count == 0


# --- 6. Contract Integrity and Edge Cases ---


@pytest.mark.asyncio
async def test_scheduler_rejects_executor_mismatched_task_id() -> None:
    plan = make_single_task_plan()

    # Executor returns a TaskResult with wrong task_id
    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        return TaskResult(task_id="alien-id", status="succeeded")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "failed"
    res = state.get_result("task-1")
    assert res is not None
    assert res.safe_error_code == INVALID_EXECUTOR_RESULT_CODE
    assert "mismatched task_id" in res.summary


@pytest.mark.asyncio
async def test_scheduler_rejects_non_task_result_output() -> None:
    plan = make_single_task_plan()

    # Executor returns string instead of TaskResult
    async def handler(req: SpecialistTaskRequest) -> Any:
        return "not-a-task-result"

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "failed"
    res = state.get_result("task-1")
    assert res is not None
    assert res.safe_error_code == INVALID_EXECUTOR_RESULT_CODE
    assert "invalid non-TaskResult" in res.summary


@pytest.mark.asyncio
async def test_scheduler_rejects_invalid_execution_status() -> None:
    plan = make_single_task_plan()

    # Executor returns a status that is not allowed for running task completion
    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        # Construct TaskResult with blocked status
        return TaskResult(task_id="task-1", status="blocked", blocked_by=("task-1-fake",))

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "failed"
    res = state.get_result("task-1")
    assert res is not None
    assert res.safe_error_code == INVALID_EXECUTOR_RESULT_CODE


@pytest.mark.asyncio
async def test_scheduler_maps_unexpected_worker_exception() -> None:
    plan = make_single_task_plan()

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        raise RuntimeError("Unexpected executor failure")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "failed"
    res = state.get_result("task-1")
    assert res is not None
    assert res.safe_error_code == INTERNAL_FAILURE_CODE
    assert "Unexpected executor failure" not in res.summary


@pytest.mark.asyncio
async def test_scheduler_passes_user_context_safely(
    sample_user_context: TrustedUserContext,
) -> None:
    plan = make_single_task_plan()
    executor = FakeExecutor()
    scheduler = DagScheduler(executor)

    state = await scheduler.execute_dag(plan, user_context=sample_user_context)

    assert state.is_terminal
    assert len(executor.calls) == 1
    assert executor.calls[0].user_context == sample_user_context


# --- 7. Configuration and Settings ---


def test_scheduler_settings_resolution() -> None:
    executor = FakeExecutor()

    # Defaults
    s1 = DagScheduler(executor)
    assert s1.max_concurrency == 3
    assert s1.task_timeout_seconds == 30.0
    assert s1.workflow_deadline_seconds == 120.0

    # Overrides
    s2 = DagScheduler(
        executor,
        max_concurrency=5,
        task_timeout_seconds=10.0,
        workflow_deadline_seconds=60.0,
    )
    assert s2.max_concurrency == 5
    assert s2.task_timeout_seconds == 10.0
    assert s2.workflow_deadline_seconds == 60.0

    # Invalid values
    with pytest.raises(ValueError, match="between 1 and 10"):
        DagScheduler(executor, max_concurrency=0)

    with pytest.raises(ValueError, match="between 1 and 10"):
        DagScheduler(executor, max_concurrency=11)

    with pytest.raises(ValueError, match="task_timeout_seconds must be positive"):
        DagScheduler(executor, task_timeout_seconds=0.0)

    with pytest.raises(ValueError, match="workflow_deadline_seconds must be positive"):
        DagScheduler(executor, workflow_deadline_seconds=-5.0)


def test_scheduler_rejects_invalid_executor() -> None:
    with pytest.raises(TypeError, match="requires a SpecialistTaskExecutor"):
        DagScheduler("not-an-executor")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_module_level_execute_dag_helper() -> None:
    plan = make_single_task_plan()
    executor = FakeExecutor()

    state = await execute_dag(plan, executor)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"


def test_scheduler_with_explicit_settings_instance() -> None:
    executor = FakeExecutor()
    settings = Settings(
        database_url="postgresql+asyncpg://support_agent:agent_pass@localhost:5433/orchestrator_db",  # type: ignore[arg-type]
        max_concurrency=4,
        task_timeout_seconds=15.0,
        workflow_deadline_seconds=90.0,
    )
    scheduler = DagScheduler(executor, settings=settings)
    assert scheduler.max_concurrency == 4
    assert scheduler.task_timeout_seconds == 15.0
    assert scheduler.workflow_deadline_seconds == 90.0


def test_resolve_task_dependencies_direct() -> None:
    plan = make_linear_plan()
    state: DagExecutionState = create_initial_execution_state(plan)
    assert state.get_status("task-1") == "ready"
    assert state.get_status("task-2") == "pending"
    assert state.get_status("task-3") == "pending"

    resolved = resolve_task_dependencies(state)
    assert resolved.get_status("task-1") == "ready"
    assert resolved.get_status("task-2") == "pending"


@pytest.mark.asyncio
async def test_scheduler_deterministic_completion_processing_and_dependent_dispatch() -> None:
    # 2 independent roots that complete in the same wait cycle, unblocking their dependents
    # Plan order: root-b, root-a, dep-b, dep-a
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-root-b",
                specialist="triage",
                objective="Root B",
                expected_outputs=("O",),
            ),
            PlannedTask(
                task_id="task-root-a",
                specialist="triage",
                objective="Root A",
                expected_outputs=("O",),
            ),
            PlannedTask(
                task_id="task-dep-b",
                specialist="knowledge",
                objective="Dep B",
                expected_outputs=("O",),
                depends_on=("task-root-b",),
            ),
            PlannedTask(
                task_id="task-dep-a",
                specialist="knowledge",
                objective="Dep A",
                expected_outputs=("O",),
                depends_on=("task-root-a",),
            ),
        )
    )

    barrier = asyncio.Barrier(2)
    processed_order: list[str] = []

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id.startswith("task-root"):
            await barrier.wait()
        processed_order.append(req.task_id)
        return TaskResult(
            task_id=req.task_id,
            status="succeeded",
            summary=f"Result for {req.task_id}",
        )

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-root-b") == "succeeded"
    assert state.get_status("task-root-a") == "succeeded"
    assert state.get_status("task-dep-b") == "succeeded"
    assert state.get_status("task-dep-a") == "succeeded"

    # Verify roots were dispatched in plan order
    assert executor.executed_task_ids[:2] == ["task-root-b", "task-root-a"]

    # Verify newly unblocked dependents were dispatched in canonical plan order
    assert executor.executed_task_ids[2:] == ["task-dep-b", "task-dep-a"]


@pytest.mark.asyncio
async def test_scheduler_enforces_aggregate_dependency_summary_limits() -> None:
    # 8 dependencies, each producing a 900-char summary
    # (8 * 900 = 7200 > MAX_TOTAL_DEPENDENCY_CHARACTERS of 5000)
    dep_tasks = tuple(
        PlannedTask(
            task_id=f"dep-{i}",
            specialist="triage",
            objective=f"Dep {i}",
            expected_outputs=("O",),
        )
        for i in range(1, 9)
    )
    final_task = PlannedTask(
        task_id="task-final",
        specialist="billing",
        objective="Final aggregation",
        expected_outputs=("Final output",),
        depends_on=tuple(f"dep-{i}" for i in range(1, 9)),
    )
    plan = ValidatedPlan(tasks=(*dep_tasks, final_task))

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id.startswith("dep-"):
            return TaskResult(
                task_id=req.task_id,
                status="succeeded",
                summary="X" * 900,
            )
        return TaskResult(
            task_id=req.task_id,
            status="succeeded",
            summary="Done final",
        )

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=8)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-final") == "succeeded"

    # Inspect the request that was sent to task-final
    final_call = next(c for c in executor.calls if c.task_id == "task-final")
    assert len(final_call.dependency_summaries) > 0

    # Must strictly satisfy aggregate bound
    total_chars = sum(len(s) for s in final_call.dependency_summaries)
    assert total_chars <= MAX_TOTAL_DEPENDENCY_CHARACTERS

    # Every included summary must preserve its [dep-i] prefix
    for summary in final_call.dependency_summaries:
        assert summary.startswith("[dep-")
        assert len(summary) <= 1000


def test_scheduler_uses_settings_class_defaults_without_duplication() -> None:
    executor = FakeExecutor()
    scheduler = DagScheduler(executor)

    # Defaults must match Settings.model_fields authority
    assert scheduler.max_concurrency == Settings.model_fields["max_concurrency"].default
    assert scheduler.task_timeout_seconds == Settings.model_fields["task_timeout_seconds"].default
    assert (
        scheduler.workflow_deadline_seconds
        == Settings.model_fields["workflow_deadline_seconds"].default
    )


# --- 7. Diamond DAG Failure Combinations (ORCH-P3.5.1 Test A) ---


@pytest.mark.asyncio
async def test_scheduler_diamond_dag_partial_failure() -> None:
    # A (task-1) -> B (task-2, fails), C (task-3, succeeds) -> D (task-4, blocked)
    plan = make_diamond_plan()

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-1":
            return TaskResult(task_id="task-1", status="succeeded", summary="Root A succeeded")
        if req.task_id == "task-2":
            return TaskResult(
                task_id="task-2",
                status="failed",
                summary="Branch B failed",
                safe_error_code="PROVIDER_FAILURE",
            )
        if req.task_id == "task-3":
            return TaskResult(task_id="task-3", status="succeeded", summary="Branch C succeeded")
        raise AssertionError(f"Task {req.task_id} must not be executed")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_status("task-2") == "failed"
    assert state.get_status("task-3") == "succeeded"
    assert state.get_status("task-4") == "blocked"

    # D blocked by B only
    task_4_result = state.get_result("task-4")
    assert task_4_result is not None
    assert task_4_result.status == "blocked"
    assert task_4_result.blocked_by == ("task-2",)

    # D must never have been dispatched
    assert "task-4" not in executor.executed_task_ids
    assert executor.executed_task_ids == ["task-1", "task-2", "task-3"]


@pytest.mark.asyncio
async def test_scheduler_diamond_dag_simultaneous_failures() -> None:
    # A (task-1) -> B (task-2, fails) & C (task-3, fails in same cycle)
    # -> D (task-4, blocked by both)
    plan = make_diamond_plan()
    barrier = asyncio.Barrier(2)

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-1":
            return TaskResult(task_id="task-1", status="succeeded", summary="Root A succeeded")
        if req.task_id in ("task-2", "task-3"):
            await barrier.wait()
            return TaskResult(
                task_id=req.task_id,
                status="failed",
                summary=f"{req.task_id} failed simultaneously",
                safe_error_code="PROVIDER_FAILURE",
            )
        raise AssertionError(f"Task {req.task_id} must not be executed")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_status("task-2") == "failed"
    assert state.get_status("task-3") == "failed"
    assert state.get_status("task-4") == "blocked"

    # D blocked by both B and C in canonical plan order
    task_4_result = state.get_result("task-4")
    assert task_4_result is not None
    assert task_4_result.status == "blocked"
    assert task_4_result.blocked_by == ("task-2", "task-3")

    # D must never have been dispatched
    assert "task-4" not in executor.executed_task_ids
    assert set(executor.executed_task_ids) == {"task-1", "task-2", "task-3"}


@pytest.mark.asyncio
async def test_scheduler_diamond_dag_sequential_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # B fails before C completes; D blocked by B; C subsequently fails;
    # D blocker info is not retroactively modified
    plan = make_diamond_plan()
    d_blocked_event = asyncio.Event()

    import support_agent_orchestrator.application.scheduler as scheduler_module

    original_resolve = scheduler_module.resolve_task_dependencies

    def wrapped_resolve(state: DagExecutionState) -> DagExecutionState:
        new_state = original_resolve(state)
        if new_state.get_status("task-4") == "blocked":
            d_blocked_event.set()
        return new_state

    monkeypatch.setattr(scheduler_module, "resolve_task_dependencies", wrapped_resolve)

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-1":
            return TaskResult(task_id="task-1", status="succeeded", summary="Root A succeeded")
        if req.task_id == "task-2":
            # B fails immediately
            return TaskResult(
                task_id="task-2",
                status="failed",
                summary="Branch B failed first",
                safe_error_code="PROVIDER_FAILURE",
            )
        if req.task_id == "task-3":
            # Wait for scheduler to process B's failure and transition D to blocked
            await d_blocked_event.wait()
            return TaskResult(
                task_id="task-3",
                status="failed",
                summary="Branch C failed second",
                safe_error_code="PROVIDER_FAILURE",
            )
        raise AssertionError(f"Task {req.task_id} must not be executed")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-1") == "succeeded"
    assert state.get_status("task-2") == "failed"
    assert state.get_status("task-3") == "failed"
    assert state.get_status("task-4") == "blocked"

    # D was blocked by B first; subsequent C failure must not retroactively alter D's blocker
    task_4_result = state.get_result("task-4")
    assert task_4_result is not None
    assert task_4_result.status == "blocked"
    assert task_4_result.blocked_by == ("task-2",)

    # D was never dispatched
    assert "task-4" not in executor.executed_task_ids


# --- 8. Undispatched Ready Task at Workflow Deadline (ORCH-P3.5.1 Test B) ---


@pytest.mark.asyncio
async def test_scheduler_workflow_deadline_cancels_undispatched_ready_tasks() -> None:
    # Two independent root tasks under max_concurrency=1.
    # root-1 runs and hangs; root-2 remains ready and undispatched.
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-root-1",
                specialist="triage",
                objective="Root 1",
                expected_outputs=("O",),
            ),
            PlannedTask(
                task_id="task-root-2",
                specialist="knowledge",
                objective="Root 2",
                expected_outputs=("O",),
            ),
        )
    )

    root_1_started = asyncio.Event()

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-root-1":
            root_1_started.set()
            # Block until cancellation
            await asyncio.sleep(100.0)
            return TaskResult(task_id=req.task_id, status="succeeded")
        raise AssertionError(f"Task {req.task_id} must not be dispatched under max_concurrency=1")

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(
        executor,
        max_concurrency=1,
        task_timeout_seconds=5.0,
        workflow_deadline_seconds=0.05,
    )

    state = await scheduler.execute_dag(plan)

    assert state.is_terminal
    assert state.get_status("task-root-1") == "cancelled"
    assert state.get_status("task-root-2") == "cancelled"

    result_1 = state.get_result("task-root-1")
    assert result_1 is not None
    assert result_1.status == "cancelled"

    result_2 = state.get_result("task-root-2")
    assert result_2 is not None
    assert result_2.status == "cancelled"

    # No task remains nonterminal
    for planned_task in plan.tasks:
        assert state.get_status(planned_task.task_id) == "cancelled"

    # Only root-1 was ever dispatched
    assert executor.executed_task_ids == ["task-root-1"]


# --- 9. Direct Dependency Resolution (ORCH-P3.5.1 Test C) ---


def test_resolve_task_dependencies_multilevel_cascading_failure() -> None:
    # A fails -> B (depends on A) blocked -> C (depends on B) blocked
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-a", specialist="triage", objective="A", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-b",
                specialist="knowledge",
                objective="B",
                expected_outputs=("O",),
                depends_on=("task-a",),
            ),
            PlannedTask(
                task_id="task-c",
                specialist="billing",
                objective="C",
                expected_outputs=("O",),
                depends_on=("task-b",),
            ),
        )
    )

    initial_state = create_initial_execution_state(plan)
    assert initial_state.get_status("task-a") == "ready"
    assert initial_state.get_status("task-b") == "pending"
    assert initial_state.get_status("task-c") == "pending"

    # Task A fails
    running_state = transition_task(initial_state, "task-a", "running")
    failed_state = transition_task(
        running_state,
        "task-a",
        "failed",
        safe_error_code="PROVIDER_FAILURE",
        summary="A failed",
    )

    resolved = resolve_task_dependencies(failed_state)

    # All tasks are now terminal
    assert resolved.is_terminal is True
    assert resolved.get_status("task-a") == "failed"
    assert resolved.get_status("task-b") == "blocked"
    assert resolved.get_status("task-c") == "blocked"

    # Each task must record only its direct blocker, not transitive blocker
    result_b = resolved.get_result("task-b")
    assert result_b is not None
    assert result_b.status == "blocked"
    assert result_b.blocked_by == ("task-a",)

    result_c = resolved.get_result("task-c")
    assert result_c is not None
    assert result_c.status == "blocked"
    assert result_c.blocked_by == ("task-b",)

    # Immutability check: initial and failed states must remain unchanged
    assert initial_state.get_status("task-b") == "pending"
    assert initial_state.get_status("task-c") == "pending"
    assert failed_state.get_status("task-b") == "pending"
    assert failed_state.get_status("task-c") == "pending"


def test_resolve_task_dependencies_multiparent_success() -> None:
    # A and B succeed -> C (depends on A, B) becomes ready only after BOTH succeed
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-a", specialist="triage", objective="A", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-b", specialist="knowledge", objective="B", expected_outputs=("O",)
            ),
            PlannedTask(
                task_id="task-c",
                specialist="billing",
                objective="C",
                expected_outputs=("O",),
                depends_on=("task-a", "task-b"),
            ),
        )
    )

    s0 = create_initial_execution_state(plan)
    assert s0.get_status("task-a") == "ready"
    assert s0.get_status("task-b") == "ready"
    assert s0.get_status("task-c") == "pending"

    # Only A succeeds
    s1 = transition_task(s0, "task-a", "running")
    s1 = transition_task(s1, "task-a", "succeeded", summary="A done")
    r1 = resolve_task_dependencies(s1)

    # C must remain pending because B has not succeeded yet
    assert r1.get_status("task-c") == "pending"
    assert r1.get_result("task-c") is None

    # Now B succeeds
    s2 = transition_task(r1, "task-b", "running")
    s2 = transition_task(s2, "task-b", "succeeded", summary="B done")
    r2 = resolve_task_dependencies(s2)

    # C must now be ready
    assert r2.get_status("task-c") == "ready"
    assert r2.get_result("task-c") is None

    # Immutability: intermediate states s0, s1, r1, s2 are not modified
    assert s0.get_status("task-c") == "pending"
    assert r1.get_status("task-c") == "pending"


# --- 10. Individual Worker Cancellation (ORCH-P3.5.2) ---


@pytest.mark.asyncio
async def test_scheduler_individual_worker_cancellation_preserves_independent_branches() -> None:
    # DAG:
    # root-1 (cancelled by worker) -> dep-1 (blocked by root-1)
    # root-2 (independent, succeeds) -> dep-2 (independent, succeeds)
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-root-1",
                specialist="triage",
                objective="Root 1 (to be cancelled)",
                expected_outputs=("O",),
            ),
            PlannedTask(
                task_id="task-root-2",
                specialist="knowledge",
                objective="Root 2 (independent)",
                expected_outputs=("O",),
            ),
            PlannedTask(
                task_id="task-dep-1",
                specialist="billing",
                objective="Dep 1 (dependent on root 1)",
                expected_outputs=("O",),
                depends_on=("task-root-1",),
            ),
            PlannedTask(
                task_id="task-dep-2",
                specialist="billing",
                objective="Dep 2 (dependent on root 2)",
                expected_outputs=("O",),
                depends_on=("task-root-2",),
            ),
        )
    )

    async def handler(req: SpecialistTaskRequest) -> TaskResult:
        if req.task_id == "task-root-1":
            raise asyncio.CancelledError("Worker task-root-1 was cancelled")
        return TaskResult(
            task_id=req.task_id,
            status="succeeded",
            summary=f"Result for {req.task_id}",
        )

    executor = FakeExecutor(handler=handler)
    scheduler = DagScheduler(executor, max_concurrency=2)

    # Must return terminal execution state normally without propagating CancelledError
    state = await scheduler.execute_dag(plan)

    assert state.is_terminal is True

    # Cancelled task reaches CANCELLED status
    assert state.get_status("task-root-1") == "cancelled"
    result_1 = state.get_result("task-root-1")
    assert result_1 is not None
    assert result_1.status == "cancelled"
    assert "cancelled" in result_1.summary

    # Independent tasks succeed
    assert state.get_status("task-root-2") == "succeeded"
    assert state.get_status("task-dep-2") == "succeeded"

    # Dependent task of cancelled task becomes blocked
    assert state.get_status("task-dep-1") == "blocked"
    result_dep_1 = state.get_result("task-dep-1")
    assert result_dep_1 is not None
    assert result_dep_1.status == "blocked"
    assert result_dep_1.blocked_by == ("task-root-1",)

    # Dependent task is never dispatched
    assert "task-dep-1" not in executor.executed_task_ids
    assert set(executor.executed_task_ids) == {"task-root-1", "task-root-2", "task-dep-2"}
