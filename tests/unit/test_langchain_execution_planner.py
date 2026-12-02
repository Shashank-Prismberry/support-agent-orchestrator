"""Unit tests for LangChainExecutionPlanner and deterministic DAG validation."""

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent_orchestrator.application.planning import (
    InvalidPlanProposalError,
    PlannerProviderError,
    PlanningService,
    PlanValidationError,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    LangChainExecutionPlanner,
)
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.planning import Planner, PlanningInput

pytestmark = pytest.mark.asyncio
SECRET_MARKER = "gsk_secret_planner_999"


class _FakeStructuredModel:
    def __init__(self, response: Any = None, exc: BaseException | None = None) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[Any] = []

    async def ainvoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        return self._response


class _FakeChatModel:
    def __init__(self, structured_model: _FakeStructuredModel) -> None:
        self._structured = structured_model
        self.schema_passed: Any = None

    def with_structured_output(self, schema: Any) -> _FakeStructuredModel:
        self.schema_passed = schema
        return self._structured


def _planning_input(text: str = "Check ticket TCK-1 and refund inv-2") -> PlanningInput:
    return PlanningInput(
        analysis=RequestAnalysis(
            mode="deep",
            intent="mixed",
            requested_outcomes=("Check ticket TCK-1", "Issue refund for inv-2"),
        ),
        request=RequestAnalysisInput(current_request=text),
    )


async def test_protocol_and_factory_reuse():
    """LangChainExecutionPlanner satisfies Planner Protocol and reuses factory model."""
    fake_model = _FakeChatModel(_FakeStructuredModel())
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_model

    planner = LangChainExecutionPlanner(model_factory=factory)
    assert isinstance(planner, Planner)
    factory.create_chat_model.assert_called_once()
    assert fake_model.schema_passed is not None


async def test_multi_task_and_parallel_dag_with_planning_service():
    """Wire output converts to PlanProposal and passes PlanningService DAG validation."""
    wire_resp = {
        "disposition": "ready",
        "tasks": [
            {
                "task_id": "t_ticket",
                "specialist": "triage",
                "objective": "Lookup ticket TCK-1",
                "expected_outputs": ["Ticket details"],
                "depends_on": [],
            },
            {
                "task_id": "t_kb",
                "specialist": "knowledge",
                "objective": "Check refund policy",
                "expected_outputs": ["Policy summary"],
                "depends_on": [],
            },
            {
                "task_id": "t_refund",
                "specialist": "billing",
                "objective": "Process refund for inv-2",
                "expected_outputs": ["Refund outcome"],
                "depends_on": ["t_ticket", "t_kb"],
            },
        ],
        "clarification_question": None,
    }
    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(_FakeStructuredModel(response=wire_resp))  # type: ignore[arg-type]
    )
    service = PlanningService(planner)
    result = await service.plan(_planning_input())

    assert result.disposition == "ready"
    assert result.plan is not None
    assert len(result.plan.tasks) == 3
    assert result.plan.tasks[2].depends_on == ("t_ticket", "t_kb")


@pytest.mark.parametrize(
    "bad_tasks",
    [
        # Duplicate task IDs
        [
            {
                "task_id": "t1",
                "specialist": "triage",
                "objective": "A",
                "expected_outputs": ["X"],
                "depends_on": [],
            },
            {
                "task_id": "t1",
                "specialist": "billing",
                "objective": "B",
                "expected_outputs": ["Y"],
                "depends_on": [],
            },
        ],
        # Self-dependency
        [
            {
                "task_id": "t1",
                "specialist": "triage",
                "objective": "A",
                "expected_outputs": ["X"],
                "depends_on": ["t1"],
            },
        ],
        # Cyclic DAG
        [
            {
                "task_id": "t1",
                "specialist": "triage",
                "objective": "A",
                "expected_outputs": ["X"],
                "depends_on": ["t2"],
            },
            {
                "task_id": "t2",
                "specialist": "billing",
                "objective": "B",
                "expected_outputs": ["Y"],
                "depends_on": ["t1"],
            },
        ],
        # Missing dependency reference
        [
            {
                "task_id": "t1",
                "specialist": "triage",
                "objective": "A",
                "expected_outputs": ["X"],
                "depends_on": ["non_existent"],
            },
        ],
    ],
)
async def test_invalid_dag_proposals_rejected_by_planning_service(bad_tasks: list[dict[str, Any]]):
    """PlanningService deterministically rejects duplicate IDs, cycles, and bad deps."""
    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(
            _FakeStructuredModel(response={"disposition": "ready", "tasks": bad_tasks})
        )  # type: ignore[arg-type]
    )
    with pytest.raises((PlanValidationError, PlannerProviderError)):
        await PlanningService(planner).plan(_planning_input())


async def test_malformed_proposal_and_unknown_specialist_rejected():
    """Malformed output or unknown specialist raises InvalidPlanProposalError."""
    bad_resp = {
        "disposition": "ready",
        "tasks": [
            {
                "task_id": "t1",
                "specialist": "unknown_specialist",
                "objective": "A",
                "expected_outputs": ["X"],
                "depends_on": [],
            }
        ],
    }
    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(_FakeStructuredModel(response=bad_resp))  # type: ignore[arg-type]
    )
    with pytest.raises(InvalidPlanProposalError):
        await planner.plan(_planning_input())


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError(f"Groq 500 {SECRET_MARKER}"),
        TimeoutError(f"Timeout {SECRET_MARKER}"),
    ],
)
async def test_provider_and_timeout_errors_never_leak_secrets(exc: BaseException, caplog):
    """Provider/timeout errors raise PlannerProviderError without leaking secrets."""
    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(_FakeStructuredModel(exc=exc))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(PlannerProviderError) as exc_info:
            await planner.plan(_planning_input())

    assert SECRET_MARKER not in str(exc_info.value)
    assert SECRET_MARKER not in caplog.text


async def test_execution_planner_prompt_encodes_specialist_tool_ownership() -> None:
    """System prompt maps ticket searches to triage, refunds to billing, policy to knowledge."""
    from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
        EXECUTION_PLANNER_SYSTEM_PROMPT,
    )

    assert "search_tickets" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "get_ticket_details" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "issue_refund" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert 'MUST be assigned to "triage"' in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert 'Never assign\n  ticket-search or ticket-lookup tasks to "billing"' in (
        EXECUTION_PLANNER_SYSTEM_PROMPT
    )
    assert 'Never assign\n  ticket or invoice operations to "knowledge"' in (
        EXECUTION_PLANNER_SYSTEM_PROMPT
    )
