"""Unit tests for the aggregation port and application service."""

import pytest

from support_agent_orchestrator.application.aggregation import (
    AggregationError,
    AggregationService,
)
from support_agent_orchestrator.domain.aggregation import AggregatedExecutionOutcome
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    EvidenceRef,
    TaskResult,
)
from support_agent_orchestrator.domain.planning import PlannedTask, ValidatedPlan
from support_agent_orchestrator.ports.aggregation import AggregatorInput, ResultAggregator


def _make_plan(tasks: list[dict[str, object]]) -> ValidatedPlan:
    planned_tasks = [
        PlannedTask(
            task_id=t["task_id"],  # type: ignore[arg-type]
            specialist=t.get("specialist", "knowledge"),  # type: ignore[arg-type]
            objective=t.get("objective", "Sample task objective"),  # type: ignore[arg-type]
            expected_outputs=t.get("expected_outputs", ("output-1",)),  # type: ignore[arg-type]
            depends_on=t.get("depends_on", ()),  # type: ignore[arg-type]
        )
        for t in tasks
    ]
    return ValidatedPlan(tasks=tuple(planned_tasks))


def _make_evidence(
    source_type: str = "kb_passage",
    identifier: str = "doc-1",
    summary: str = "Policy details",
) -> EvidenceRef:
    return EvidenceRef(
        source_type=source_type,  # type: ignore[arg-type]
        identifier=identifier,
        summary=summary,
    )


class TestAggregationService:
    @pytest.mark.asyncio
    async def test_implements_result_aggregator_protocol(self) -> None:
        service = AggregationService()
        assert isinstance(service, ResultAggregator)

    @pytest.mark.asyncio
    async def test_all_tasks_succeed(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing"},
            ]
        )
        ev1 = _make_evidence(source_type="kb_passage", identifier="doc-1")
        ev2 = _make_evidence(source_type="ticket", identifier="tck-100")

        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "succeeded"},
            task_results={
                "task-1": TaskResult(
                    task_id="task-1",
                    status="succeeded",
                    summary="Found doc",
                    evidence=(ev1,),
                ),
                "task-2": TaskResult(
                    task_id="task-2",
                    status="succeeded",
                    summary="Issued refund",
                    evidence=(ev2,),
                ),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        assert isinstance(outcome, AggregatedExecutionOutcome)
        assert outcome.disposition == "completed"
        assert outcome.failure_reason is None
        assert len(outcome.task_outcomes) == 2
        assert outcome.task_outcomes[0].task_id == "task-1"
        assert outcome.task_outcomes[0].specialist == "knowledge"
        assert outcome.task_outcomes[0].status == "succeeded"
        assert outcome.task_outcomes[1].task_id == "task-2"
        assert outcome.task_outcomes[1].specialist == "billing"
        assert outcome.task_outcomes[1].status == "succeeded"

        # Check evidence preservation and deterministic sorting
        assert len(outcome.evidence) == 2
        assert outcome.evidence[0].task_id == "task-1"
        assert outcome.evidence[0].identifier == "doc-1"
        assert outcome.evidence[1].task_id == "task-2"
        assert outcome.evidence[1].identifier == "tck-100"

    @pytest.mark.asyncio
    async def test_one_task_fails_independent_succeeds(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing"},
            ]
        )
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "failed"},
            task_results={
                "task-1": TaskResult(
                    task_id="task-1",
                    status="succeeded",
                    summary="Knowledge found",
                ),
                "task-2": TaskResult(
                    task_id="task-2",
                    status="failed",
                    summary="Billing provider down",
                    safe_error_code="PROVIDER_FAILURE",
                ),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        assert outcome.disposition == "partial_failure"
        assert "1 task(s) failed" in (outcome.failure_reason or "")
        assert outcome.task_outcomes[0].status == "succeeded"
        assert outcome.task_outcomes[1].status == "failed"
        assert outcome.task_outcomes[1].safe_error_code == "PROVIDER_FAILURE"

    @pytest.mark.asyncio
    async def test_dependent_task_blocked_by_failure(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing", "depends_on": ("task-1",)},
            ]
        )
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "failed", "task-2": "blocked"},
            task_results={
                "task-1": TaskResult(
                    task_id="task-1",
                    status="failed",
                    summary="Root failed",
                    safe_error_code="PROVIDER_FAILURE",
                ),
                "task-2": TaskResult(
                    task_id="task-2",
                    status="blocked",
                    summary="Blocked by task-1",
                    blocked_by=("task-1",),
                ),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        assert outcome.disposition == "failed"
        assert "1 task(s) failed" in (outcome.failure_reason or "")
        assert "1 task(s) blocked" in (outcome.failure_reason or "")
        assert outcome.task_outcomes[1].blocked_by == ("task-1",)

    @pytest.mark.asyncio
    async def test_all_tasks_cancelled(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing"},
            ]
        )
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "cancelled", "task-2": "cancelled"},
            task_results={
                "task-1": TaskResult(
                    task_id="task-1",
                    status="cancelled",
                    summary="Cancelled",
                ),
                "task-2": TaskResult(
                    task_id="task-2",
                    status="cancelled",
                    summary="Cancelled",
                ),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        assert outcome.disposition == "cancelled"
        assert outcome.failure_reason == "All planned tasks were cancelled"

    @pytest.mark.asyncio
    async def test_partial_failure_with_cancellation(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing"},
            ]
        )
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "cancelled"},
            task_results={
                "task-1": TaskResult(
                    task_id="task-1",
                    status="succeeded",
                    summary="Completed before deadline",
                ),
                "task-2": TaskResult(
                    task_id="task-2",
                    status="cancelled",
                    summary="Timed out",
                ),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        assert outcome.disposition == "partial_failure"
        assert "1 task(s) cancelled" in (outcome.failure_reason or "")

    @pytest.mark.asyncio
    async def test_evidence_provenance_and_duplicate_references(self) -> None:
        # Two tasks referencing the same evidence document
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing"},
            ]
        )
        ev = _make_evidence(source_type="kb_passage", identifier="policy-101")
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "succeeded"},
            task_results={
                "task-1": TaskResult(
                    task_id="task-1",
                    status="succeeded",
                    summary="Summary 1",
                    evidence=(ev,),
                ),
                "task-2": TaskResult(
                    task_id="task-2",
                    status="succeeded",
                    summary="Summary 2",
                    evidence=(ev,),
                ),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        assert len(outcome.evidence) == 2
        # Provenance is preserved distinct for both tasks
        assert outcome.evidence[0].task_id == "task-1"
        assert outcome.evidence[0].identifier == "policy-101"
        assert outcome.evidence[1].task_id == "task-2"
        assert outcome.evidence[1].identifier == "policy-101"

    @pytest.mark.asyncio
    async def test_deterministic_plan_order_preservation(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "z-task", "specialist": "knowledge"},
                {"task_id": "a-task", "specialist": "triage"},
                {"task_id": "m-task", "specialist": "billing"},
            ]
        )
        state = DagExecutionState(
            plan=plan,
            task_statuses={"z-task": "succeeded", "a-task": "succeeded", "m-task": "succeeded"},
            task_results={
                "z-task": TaskResult(task_id="z-task", status="succeeded", summary="Z"),
                "a-task": TaskResult(task_id="a-task", status="succeeded", summary="A"),
                "m-task": TaskResult(task_id="m-task", status="succeeded", summary="M"),
            },
        )

        service = AggregationService()
        outcome = await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

        # Must follow plan definition order, NOT alphabetical order
        assert [o.task_id for o in outcome.task_outcomes] == ["z-task", "a-task", "m-task"]

    @pytest.mark.asyncio
    async def test_non_terminal_execution_state_rejected(self) -> None:
        plan = _make_plan([{"task_id": "task-1"}])
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "running"},
            task_results={},
        )

        service = AggregationService()
        with pytest.raises(AggregationError, match="Cannot aggregate non-terminal"):
            await service.aggregate(AggregatorInput(plan=plan, execution_state=state))

    @pytest.mark.asyncio
    async def test_plan_and_execution_state_mismatch_rejected(self) -> None:
        plan1 = _make_plan([{"task_id": "task-1"}])
        plan2 = _make_plan([{"task_id": "task-2"}])
        state = DagExecutionState(
            plan=plan2,
            task_statuses={"task-2": "succeeded"},
            task_results={"task-2": TaskResult(task_id="task-2", status="succeeded")},
        )

        service = AggregationService()
        with pytest.raises(AggregationError, match="Execution state tasks do not match"):
            await service.aggregate(AggregatorInput(plan=plan1, execution_state=state))

    @pytest.mark.asyncio
    async def test_invalid_input_type_rejected(self) -> None:
        service = AggregationService()
        with pytest.raises(TypeError, match="requires AggregatorInput"):
            await service.aggregate("not-an-aggregator-input")  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_missing_task_result_rejected(self) -> None:
        plan = _make_plan([{"task_id": "task-1"}])
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded"},
            task_results={"task-1": TaskResult(task_id="task-1", status="succeeded")},
        )
        inp = AggregatorInput(plan=plan, execution_state=state)
        # Corrupt state on the AggregatorInput directly to test AggregationService defensive branch
        object.__setattr__(inp.execution_state, "task_results", {})

        service = AggregationService()
        with pytest.raises(AggregationError, match="has no corresponding TaskResult"):
            await service.aggregate(inp)

    @pytest.mark.asyncio
    async def test_repeated_calls_are_deterministic(self) -> None:
        plan = _make_plan(
            [
                {"task_id": "task-1", "specialist": "knowledge"},
                {"task_id": "task-2", "specialist": "billing"},
            ]
        )
        ev = _make_evidence(source_type="kb_passage", identifier="doc-1")
        state = DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "succeeded"},
            task_results={
                "task-1": TaskResult(task_id="task-1", status="succeeded", evidence=(ev,)),
                "task-2": TaskResult(task_id="task-2", status="succeeded"),
            },
        )
        service = AggregationService()
        inp = AggregatorInput(plan=plan, execution_state=state)

        outcome1 = await service.aggregate(inp)
        outcome2 = await service.aggregate(inp)

        assert outcome1 == outcome2
