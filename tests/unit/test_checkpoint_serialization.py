"""Unit tests for LangGraph checkpoint serialization, backward compatibility, and resume."""

from __future__ import annotations

import logging
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from support_agent_orchestrator.application.planning import PlanningResult, PlanningService
from support_agent_orchestrator.application.request_analysis import AnalyzedRequest
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.domain.aggregation import (
    AggregatedExecutionOutcome,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    EvidenceRef,
    PendingApprovalOperation,
    TaskResult,
)
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import (
    PlannedTask,
    PlanProposal,
    TaskCondition,
    ValidatedPlan,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import (
    _coerce_dag_state,
    _coerce_planning_result,
    _coerce_user_context,
    build_orchestration_graph,
)
from support_agent_orchestrator.infrastructure.checkpointing import create_checkpoint_serializer
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import RoutingMessage, SupervisorRouter


def _sample_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=uuid4(),
        email="bob@orga.com",
        full_name="Bob Agent",
        org_id=uuid4(),
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org", "refund.issue"),
        authorized_kb_tiers=("public", "internal"),
    )


def test_checkpoint_serializer_round_trips_all_custom_types_without_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    serde = create_checkpoint_serializer()
    ctx = _sample_context()
    req_input = RequestAnalysisInput(
        current_request="Retrieve tickets and issue $125 refund",
        conversation_context=(RoutingMessage(role="human", content="Previous message"),),
    )
    analysis = RequestAnalysis(
        mode="deep",
        intent="mixed",
        requested_outcomes=("Retrieve tickets", "Issue $125 refund"),
        required_specialists=("triage", "billing"),
    )
    analyzed = AnalyzedRequest(analysis=analysis, request=req_input)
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
                objective="Issue refund",
                expected_outputs=("refund",),
                depends_on=("task_1",),
                condition=TaskCondition(source_task_id="task_1", kind="non_empty_output"),
            ),
        )
    )
    planning_res = PlanningResult(disposition="ready", plan=plan)
    dag_state = DagExecutionState(
        plan=plan,
        task_statuses={"task_1": "succeeded", "task_2": "waiting_for_approval"},
        task_results={
            "task_1": TaskResult(
                task_id="task_1",
                status="succeeded",
                summary="Found 1 ticket",
                evidence=(EvidenceRef(source_type="ticket", identifier="TCK-1", summary="Open"),),
            )
        },
        pending_approval=PendingApprovalOperation(
            task_id="task_2",
            specialist="billing",
            tool_name="issue_refund",
            arguments={"invoice_id": str(uuid4()), "amount": 125.0, "reason": "duplicate"},
            amount="125.00",
            invoice_id=str(uuid4()),
            reason="duplicate",
            idempotency_key="job-1:task_2:issue_refund",
        ),
    )
    outcome = AggregatedExecutionOutcome(
        disposition="completed",
        task_outcomes=(
            TaskOutcomeSummary(
                task_id="task_1",
                specialist="triage",
                status="succeeded",
                summary="Found 1 ticket",
            ),
        ),
    )

    with caplog.at_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus"):
        for obj in (ctx, req_input, analysis, analyzed, planning_res, dag_state, outcome):
            restored = serde.loads_typed(serde.dumps_typed(obj))
            assert type(restored) is type(obj)
            if isinstance(obj, TrustedUserContext):
                rehydrated = _coerce_user_context(restored)
                assert isinstance(rehydrated, TrustedUserContext)
                assert isinstance(rehydrated.permissions, tuple)
                assert rehydrated == obj
            elif isinstance(obj, RequestAnalysisInput):
                assert isinstance(restored.conversation_context, tuple)
                assert restored == obj
            elif isinstance(obj, RequestAnalysis):
                rehydrated = RequestAnalysis.model_validate(restored.__dict__, strict=False)
                assert isinstance(rehydrated.requested_outcomes, tuple)
                assert isinstance(rehydrated.required_specialists, tuple)
                assert rehydrated == obj
            elif isinstance(obj, AnalyzedRequest):
                assert isinstance(restored.request, RequestAnalysisInput)
                assert isinstance(restored.request.conversation_context, tuple)
                rehydrated_analysis = RequestAnalysis.model_validate(
                    restored.analysis.__dict__, strict=False
                )
                assert isinstance(rehydrated_analysis.requested_outcomes, tuple)
                assert isinstance(rehydrated_analysis.required_specialists, tuple)
                assert (
                    AnalyzedRequest(analysis=rehydrated_analysis, request=restored.request) == obj
                )
            elif isinstance(obj, PlanningResult):
                rehydrated = _coerce_planning_result(restored)
                assert isinstance(rehydrated, PlanningResult)
                assert isinstance(rehydrated.plan, ValidatedPlan)
                assert rehydrated.model_dump(mode="json") == obj.model_dump(mode="json")
            elif isinstance(obj, DagExecutionState):
                rehydrated = _coerce_dag_state(restored)
                assert isinstance(rehydrated.plan, ValidatedPlan)
                assert isinstance(rehydrated.pending_approval, PendingApprovalOperation)
                assert isinstance(rehydrated.task_results["task_1"], TaskResult)
                assert rehydrated.model_dump(mode="json") == obj.model_dump(mode="json")
            elif isinstance(obj, AggregatedExecutionOutcome):
                rehydrated = AggregatedExecutionOutcome.model_validate(
                    restored.__dict__, strict=False
                )
                assert isinstance(rehydrated.task_outcomes, tuple)
                assert isinstance(rehydrated.task_outcomes[0], TaskOutcomeSummary)
                assert isinstance(rehydrated.evidence, tuple)
                assert rehydrated.model_dump(mode="json") == obj.model_dump(mode="json")

    assert caplog.text == ""


def test_request_analysis_backward_compatible_without_required_specialists() -> None:
    import json

    legacy_payload = {
        "mode": "quick",
        "intent": "billing",
        "requested_outcomes": ["Check invoice #1"],
    }
    restored = RequestAnalysis.model_validate_json(json.dumps(legacy_payload))
    assert restored.required_specialists == ()
    assert restored.mode == "quick"


def test_checkpoint_serializer_rejects_malformed_payload() -> None:
    serde = create_checkpoint_serializer()
    with pytest.raises(ValueError):
        serde.loads_typed(("msgpack", b"\xc1\x00\xff"))


@pytest.mark.asyncio
async def test_graph_pause_and_resume_with_allowlisted_checkpoint_serializer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    invoice_id = uuid4()
    ctx = _sample_context()

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="deep",
                intent="mixed",
                requested_outcomes=("Retrieve tickets", "Issue $125 refund"),
                required_specialists=("triage", "billing"),
            )

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(
                disposition="ready",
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
                        objective="Issue $125 refund",
                        expected_outputs=("refund",),
                    ),
                ),
            )

    class _Router(SupervisorRouter):
        async def route(self, routing_input: object) -> str:
            raise AssertionError("Supervisor must not run for deep mode")

    from types import SimpleNamespace

    from support_agent_orchestrator.application.specialist_executor import (
        SpecialistTaskDispatcher,
        execution_idempotency_scope,
        request_approval_token,
    )
    from support_agent_orchestrator.application.specialists import SpecialistNode

    class _FakeMcp:
        def __init__(self) -> None:
            self.refund_calls = 0

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, object] | None = None,
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ) -> object:
            if name == "search_tickets":
                return SimpleNamespace(
                    success=True,
                    is_error=False,
                    error=None,
                    data={"tickets": [{"id": "TCK-1", "title": "Dup", "status": "open"}]},
                )
            self.refund_calls += 1
            return SimpleNamespace(
                success=True,
                is_error=False,
                error=None,
                data={
                    "invoice_id": str(invoice_id),
                    "amount": "125.00",
                    "status": "partially_refunded",
                    "refunded_amount": "125.00",
                },
            )

    class _FakeGen:
        async def generate(self, request: object) -> dict[str, object]:
            text = str(getattr(request, "messages", ""))
            if "Retrieve tickets" in text:
                return {"tool_name": "search_tickets", "arguments": {"query": "Dup"}}
            return {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": str(invoice_id),
                    "amount": 125.0,
                    "reason": "duplicate billing",
                },
            }

    class _UnusedGen:
        async def generate(self, request: object) -> str:
            return "unused"

    mcp = _FakeMcp()
    gen = _FakeGen()
    dispatcher = SpecialistTaskDispatcher(
        generators={"triage": gen, "knowledge": gen, "billing": gen},  # type: ignore[dict-item]
        mcp_client=mcp,
    )
    checkpointer = MemorySaver(serde=create_checkpoint_serializer())

    graph = build_orchestration_graph(
        _Router(),
        analyzer=_Analyzer(),
        planning_service=PlanningService(_Planner()),
        conversational_generator=_UnusedGen(),  # type: ignore[arg-type]
        specialists={
            "triage": SpecialistNode("triage", _UnusedGen()),  # type: ignore[arg-type]
            "knowledge": SpecialistNode("knowledge", _UnusedGen()),  # type: ignore[arg-type]
            "billing": SpecialistNode("billing", _UnusedGen()),  # type: ignore[arg-type]
        },
        dag_scheduler=DagScheduler(dispatcher),
        checkpointer=checkpointer,
    )

    thread_id = str(uuid4())
    graph_input = create_internal_graph_input(
        user_context=ctx,
        messages=[HumanMessage(content="Retrieve tickets and issue $125 refund")],
        thread_id=thread_id,
    )

    with caplog.at_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus"):
        with execution_idempotency_scope(str(uuid4())):
            paused = await graph.ainvoke(graph_input)
        assert paused.disposition == "waiting_for_approval"
        assert mcp.refund_calls == 0

        with request_approval_token("tok-1"):
            resumed = await graph.aresume(
                thread_id=thread_id,
                resume_value={"decision": "approved"},
            )
        assert resumed.disposition == "ready"
        assert mcp.refund_calls == 1
        assert resumed.aggregated_outcome is not None
        assert resumed.aggregated_outcome.disposition == "completed"
        assert [o.task_id for o in resumed.aggregated_outcome.task_outcomes] == ["task_1", "task_2"]

    assert caplog.text == ""
