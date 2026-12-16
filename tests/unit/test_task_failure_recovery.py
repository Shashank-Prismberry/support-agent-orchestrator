"""Focused unit tests for DAG task failure recovery and partial-result preservation."""

from __future__ import annotations

from uuid import uuid4

import pytest

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.response_synthesis import ResponseSynthesisService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    EvidenceRef,
    TaskResult,
)
from support_agent_orchestrator.domain.planning import PlannedTask, ValidatedPlan
from support_agent_orchestrator.ports.aggregation import AggregatorInput
from support_agent_orchestrator.ports.execution import SpecialistTaskExecutor, SpecialistTaskRequest


class _FailingSynthesisGen:
    async def generate(self, request: object) -> str:
        raise RuntimeError("Force deterministic fallback")


class _ScriptedExecutor(SpecialistTaskExecutor):
    def __init__(self, outcomes: dict[str, list[TaskResult]]) -> None:
        self._outcomes = {k: list(v) for k, v in outcomes.items()}
        self.calls: list[str] = []

    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        self.calls.append(request.task_id)
        return self._outcomes[request.task_id].pop(0)


@pytest.mark.asyncio
async def test_triage_succeeds_billing_fails_retains_triage_and_aggregates_partial() -> None:
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Retrieve tickets",
                expected_outputs=("tickets",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="billing",
                objective="Check invoice",
                expected_outputs=("invoice",),
            ),
        )
    )
    executor = _ScriptedExecutor(
        {
            "task_1": [
                TaskResult(
                    task_id="task_1",
                    status="succeeded",
                    summary="Found ticket TCK-101.",
                    evidence=(
                        EvidenceRef(source_type="ticket", identifier="TCK-101", summary="Open"),
                    ),
                )
            ],
            "task_2": [
                TaskResult(
                    task_id="task_2",
                    status="failed",
                    summary="Billing service unavailable.",
                    safe_error_code="SERVICE_UNAVAILABLE",
                )
            ],
        }
    )
    state = await DagScheduler(executor).execute_dag(plan)
    assert state.get_status("task_1") == "succeeded"
    assert state.get_status("task_2") == "failed"

    outcome = await AggregationService().aggregate(
        AggregatorInput(plan=plan, execution_state=state)
    )
    assert outcome.disposition == "partial_failure"
    assert outcome.task_outcomes[0].summary == "Found ticket TCK-101."
    assert outcome.task_outcomes[1].safe_error_code == "SERVICE_UNAVAILABLE"

    reply = await ResponseSynthesisService(_FailingSynthesisGen()).synthesize(outcome)  # type: ignore[arg-type]
    assert "Found ticket TCK-101." in reply
    assert "TCK-101" in reply


@pytest.mark.asyncio
async def test_billing_succeeds_other_task_fails_retains_billing_result() -> None:
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="billing",
                objective="Issue $50 refund",
                expected_outputs=("refund",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="knowledge",
                objective="Fetch policy",
                expected_outputs=("policy",),
            ),
        )
    )
    inv_id = str(uuid4())
    executor = _ScriptedExecutor(
        {
            "task_1": [
                TaskResult(
                    task_id="task_1",
                    status="succeeded",
                    summary="Refunded $50.00.",
                    evidence=(
                        EvidenceRef(
                            source_type="invoice", identifier=inv_id, summary="Refunded"
                        ),
                    ),
                )
            ],
            "task_2": [
                TaskResult(
                    task_id="task_2",
                    status="failed",
                    summary="Knowledge service unavailable.",
                    safe_error_code="SERVICE_UNAVAILABLE",
                )
            ],
        }
    )
    state = await DagScheduler(executor).execute_dag(plan)
    outcome = await AggregationService().aggregate(
        AggregatorInput(plan=plan, execution_state=state)
    )
    assert outcome.disposition == "partial_failure"
    assert outcome.task_outcomes[0].status == "succeeded"
    assert outcome.task_outcomes[1].status == "failed"
    assert len(outcome.evidence) == 1
    assert outcome.evidence[0].identifier == inv_id


@pytest.mark.asyncio
async def test_continue_dag_does_not_rerun_completed_tasks_or_financial_ops() -> None:
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="billing",
                objective="Issue $50 refund",
                expected_outputs=("refund",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="triage",
                objective="Add ticket note",
                expected_outputs=("note",),
            ),
        )
    )
    prior_state = DagExecutionState(
        plan=plan,
        task_statuses={"task_1": "succeeded", "task_2": "pending"},
        task_results={
            "task_1": TaskResult(
                task_id="task_1",
                status="succeeded",
                summary="Refunded $50.00 already.",
            )
        },
    )
    executor = _ScriptedExecutor(
        {
            "task_2": [
                TaskResult(
                    task_id="task_2",
                    status="succeeded",
                    summary="Added note.",
                )
            ]
        }
    )
    final_state = await DagScheduler(executor).continue_dag(prior_state)
    assert executor.calls == ["task_2"]
    assert final_state.get_status("task_1") == "succeeded"
    assert final_state.get_status("task_2") == "succeeded"
