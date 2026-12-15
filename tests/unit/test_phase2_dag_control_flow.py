"""Focused unit tests for Phase 2: Deep DAG Control Flow, Conditions, and Recovery."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.planning import (
    PlanValidationError,
    validate_plan_proposal,
)
from support_agent_orchestrator.application.response_synthesis import (
    ResponseSynthesisService,
    build_synthesis_prompt,
    format_deterministic_fallback,
)
from support_agent_orchestrator.application.scheduler import (
    CONDITION_EVALUATION_ERROR_CODE,
    DagScheduler,
    resolve_task_dependencies,
)
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
)
from support_agent_orchestrator.domain.aggregation import (
    AggregatedExecutionOutcome,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    InvalidTaskTransitionError,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.planning import (
    PlannedTask,
    PlanProposal,
    TaskCondition,
    ValidatedPlan,
)
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.aggregation import AggregatorInput
from support_agent_orchestrator.ports.execution import SpecialistTaskExecutor, SpecialistTaskRequest


def _trusted_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=uuid4(),
        org_id=uuid4(),
        role="customer",
        permissions=("billing:read", "billing:refund"),
        authorized_kb_tiers=("public",),
    )


@dataclass
class _FakeMcpResult:
    success: bool = True
    is_error: bool = False
    data: Any = None
    error: dict[str, Any] | None = None


class _RecordingMcpClient:
    def __init__(self, responses: dict[str, Any] | list[Any]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> _FakeMcpResult:
        self.calls.append((tool_name, dict(arguments), idempotency_key))
        if isinstance(self._responses, list):
            return self._responses.pop(0)
        return self._responses[tool_name]


class _SequenceGenerator(AgentResponseGenerator):
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.requests.append(request)
        return self._outputs.pop(0)


class _MappingExecutor(SpecialistTaskExecutor):
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.executed_task_ids: list[str] = []

    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        self.executed_task_ids.append(request.task_id)
        return await self._handler(request)


# ---------------------------------------------------------------------------
# A. Task status tests
# ---------------------------------------------------------------------------


class TestSkippedTaskStatus:
    def test_valid_transitions_to_skipped_and_terminal_invariants(self) -> None:
        t1 = PlannedTask(
            task_id="t1",
            specialist="billing",
            objective="List invoices",
            expected_outputs=("invoices",),
        )
        t2 = PlannedTask(
            task_id="t2",
            specialist="billing",
            objective="Inspect invoice",
            expected_outputs=("details",),
            depends_on=("t1",),
        )
        plan = ValidatedPlan(tasks=(t1, t2))
        state = create_initial_execution_state(plan)

        state = transition_task(
            state,
            "t2",
            "skipped",
            summary="Skipped because no invoices exist.",
        )
        assert state.get_status("t2") == "skipped"
        result = state.get_result("t2")
        assert result is not None
        assert result.status == "skipped"
        assert result.structured_outputs == ()
        assert result.safe_error_code is None
        assert result.blocked_by == ()

        with pytest.raises(InvalidTaskTransitionError):
            transition_task(state, "t2", "ready")

    def test_skipped_task_cannot_have_fabricated_outputs_or_error_code(self) -> None:
        with pytest.raises(ValidationError, match="structured_outputs"):
            TaskResult(
                task_id="t1",
                status="skipped",
                summary="skipped",
                structured_outputs=({"id": "123"},),
            )
        with pytest.raises(ValidationError, match="error code"):
            TaskResult(
                task_id="t1",
                status="skipped",
                summary="skipped",
                safe_error_code="VALIDATION_ERROR",
            )
        with pytest.raises(ValidationError, match="is_empty_result"):
            TaskResult(
                task_id="t1",
                status="skipped",
                summary="skipped",
                is_empty_result=True,
            )


# ---------------------------------------------------------------------------
# B. Conditional execution & empty-result tests
# ---------------------------------------------------------------------------


class TestConditionalExecution:
    @pytest.mark.asyncio
    async def test_empty_invoice_list_skips_detail_and_refund_tasks(self) -> None:
        mcp = _RecordingMcpClient({"list_invoices": _FakeMcpResult(data=[])})
        gen = _SequenceGenerator(
            [json.dumps({"tool_name": "list_invoices", "arguments": {}})]
        )
        dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp)

        t1 = PlannedTask(
            task_id="list_inv",
            specialist="billing",
            objective="List customer invoices",
            expected_outputs=("invoices",),
        )
        t2 = PlannedTask(
            task_id="get_inv",
            specialist="billing",
            objective="Get latest invoice details",
            expected_outputs=("invoice details",),
            depends_on=("list_inv",),
            condition=TaskCondition(source_task_id="list_inv", kind="non_empty_output"),
        )
        t3 = PlannedTask(
            task_id="refund_inv",
            specialist="billing",
            objective="Issue refund for duplicate charge",
            expected_outputs=("refund status",),
            depends_on=("get_inv",),
            condition=TaskCondition(source_task_id="get_inv", kind="refund_eligible"),
        )
        plan = ValidatedPlan(tasks=(t1, t2, t3))
        scheduler = DagScheduler(dispatcher)
        final_state = await scheduler.execute_dag(plan, user_context=_trusted_context())

        assert final_state.get_status("list_inv") == "succeeded"
        assert final_state.get_result("list_inv").is_empty_result is True
        assert final_state.get_status("get_inv") == "skipped"
        assert final_state.get_status("refund_inv") == "skipped"
        assert len(mcp.calls) == 1
        assert mcp.calls[0][0] == "list_invoices"

    @pytest.mark.asyncio
    async def test_ineligible_invoice_skips_refund_task(self) -> None:
        inv_id = str(uuid4())
        mcp = _RecordingMcpClient(
            {
                "get_invoice_details": _FakeMcpResult(
                    data={
                        "id": inv_id,
                        "status": "paid",
                        "amount": "50.00",
                        "remaining_balance": "50.00",
                        "refund_eligible": False,
                    }
                )
            }
        )
        gen = _SequenceGenerator(
            [json.dumps({"tool_name": "get_invoice_details", "arguments": {"invoice_id": inv_id}})]
        )
        dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp)

        t1 = PlannedTask(
            task_id="get_inv",
            specialist="billing",
            objective="Get invoice details",
            expected_outputs=("invoice details",),
        )
        t2 = PlannedTask(
            task_id="refund_inv",
            specialist="billing",
            objective="Issue refund",
            expected_outputs=("refund",),
            depends_on=("get_inv",),
            condition=TaskCondition(source_task_id="get_inv", kind="refund_eligible"),
        )
        final_state = await DagScheduler(dispatcher).execute_dag(
            ValidatedPlan(tasks=(t1, t2)), user_context=_trusted_context()
        )

        assert final_state.get_status("get_inv") == "succeeded"
        assert final_state.get_status("refund_inv") == "skipped"
        assert "not eligible" in final_state.get_result("refund_inv").summary.lower()
        assert len(mcp.calls) == 1

    @pytest.mark.asyncio
    async def test_already_refunded_invoice_skips_refund_task(self) -> None:
        inv_id = str(uuid4())
        mcp = _RecordingMcpClient(
            {
                "get_invoice_details": _FakeMcpResult(
                    data={
                        "id": inv_id,
                        "status": "refunded",
                        "amount": "50.00",
                        "remaining_balance": "0.00",
                        "refund_eligible": True,
                    }
                )
            }
        )
        gen = _SequenceGenerator(
            [json.dumps({"tool_name": "get_invoice_details", "arguments": {"invoice_id": inv_id}})]
        )
        dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp)

        t1 = PlannedTask(
            task_id="get_inv",
            specialist="billing",
            objective="Get invoice details",
            expected_outputs=("invoice details",),
        )
        t2 = PlannedTask(
            task_id="refund_inv",
            specialist="billing",
            objective="Issue refund",
            expected_outputs=("refund",),
            depends_on=("get_inv",),
            condition=TaskCondition(source_task_id="get_inv", kind="refund_eligible"),
        )
        final_state = await DagScheduler(dispatcher).execute_dag(
            ValidatedPlan(tasks=(t1, t2)), user_context=_trusted_context()
        )

        assert final_state.get_status("get_inv") == "succeeded"
        assert final_state.get_status("refund_inv") == "skipped"
        assert "already been refunded" in final_state.get_result("refund_inv").summary.lower()
        assert len(mcp.calls) == 1

    @pytest.mark.asyncio
    async def test_missing_condition_field_fails_safely(self) -> None:
        async def handler(req: SpecialistTaskRequest) -> TaskResult:
            return TaskResult(
                task_id=req.task_id,
                status="succeeded",
                summary="Found invoice",
                structured_outputs=({"id": str(uuid4()), "status": "paid"},),
            )

        executor = _MappingExecutor(handler)
        t1 = PlannedTask(
            task_id="t1",
            specialist="billing",
            objective="Get invoice",
            expected_outputs=("invoice",),
        )
        t2 = PlannedTask(
            task_id="t2",
            specialist="billing",
            objective="Refund",
            expected_outputs=("refund",),
            depends_on=("t1",),
            condition=TaskCondition(source_task_id="t1", kind="refund_eligible"),
        )
        final_state = await DagScheduler(executor).execute_dag(ValidatedPlan(tasks=(t1, t2)))

        assert final_state.get_status("t2") == "failed"
        assert final_state.get_result("t2").safe_error_code == CONDITION_EVALUATION_ERROR_CODE
        assert executor.executed_task_ids == ["t1"]

    @pytest.mark.asyncio
    async def test_incorrect_condition_type_fails_safely(self) -> None:
        async def handler(req: SpecialistTaskRequest) -> TaskResult:
            return TaskResult(
                task_id=req.task_id,
                status="succeeded",
                summary="Found invoice",
                structured_outputs=({"id": str(uuid4()), "refund_eligible": "yes"},),
            )

        executor = _MappingExecutor(handler)
        t1 = PlannedTask(
            task_id="t1",
            specialist="billing",
            objective="Get invoice",
            expected_outputs=("invoice",),
        )
        t2 = PlannedTask(
            task_id="t2",
            specialist="billing",
            objective="Refund",
            expected_outputs=("refund",),
            depends_on=("t1",),
            condition=TaskCondition(
                source_task_id="t1",
                kind="field_equals",
                field_name="refund_eligible",
                expected_value=True,
            ),
        )
        final_state = await DagScheduler(executor).execute_dag(ValidatedPlan(tasks=(t1, t2)))

        assert final_state.get_status("t2") == "failed"
        assert final_state.get_result("t2").safe_error_code == CONDITION_EVALUATION_ERROR_CODE
        assert executor.executed_task_ids == ["t1"]

    def test_invalid_condition_rejected_before_execution(self) -> None:
        with pytest.raises(ValidationError):
            TaskCondition(source_task_id="t1", kind="field_equals")

        with pytest.raises(ValidationError):
            TaskCondition(
                source_task_id="t1",
                kind="non_empty_output",
                field_name="status",
            )

        with pytest.raises(ValidationError, match="depends_on"):
            PlannedTask(
                task_id="t2",
                specialist="billing",
                objective="Refund",
                expected_outputs=("refund",),
                depends_on=(),
                condition=TaskCondition(source_task_id="t1", kind="non_empty_output"),
            )

        proposal = PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="t1",
                    specialist="billing",
                    objective="List",
                    expected_outputs=("list",),
                ),
                PlannedTask(
                    task_id="t2",
                    specialist="billing",
                    objective="Get",
                    expected_outputs=("get",),
                    depends_on=("t1",),
                ),
            ),
        )
        assert validate_plan_proposal(proposal).tasks[0].task_id == "t1"
        with pytest.raises(PlanValidationError):
            validate_plan_proposal(
                {
                    "disposition": "ready",
                    "tasks": [
                        {
                            "task_id": "t1",
                            "specialist": "billing",
                            "objective": "List",
                            "expected_outputs": ["list"],
                        },
                        {
                            "task_id": "t2",
                            "specialist": "billing",
                            "objective": "Get",
                            "expected_outputs": ["get"],
                            "depends_on": [],
                            "condition": {
                                "source_task_id": "t1",
                                "kind": "non_empty_output",
                            },
                        },
                    ],
                }
            )


# ---------------------------------------------------------------------------
# C. Dependency outcome tests
# ---------------------------------------------------------------------------


class TestDependencyEvaluation:
    @pytest.mark.asyncio
    async def test_failed_and_blocked_and_independent_branches(self) -> None:
        async def handler(req: SpecialistTaskRequest) -> TaskResult:
            if req.task_id == "t1":
                return TaskResult(
                    task_id="t1",
                    status="failed",
                    summary="Lookup failed",
                    safe_error_code="NOT_FOUND",
                )
            return TaskResult(task_id=req.task_id, status="succeeded", summary="Independent ok")

        executor = _MappingExecutor(handler)
        t1 = PlannedTask(
            task_id="t1", specialist="triage", objective="Lookup", expected_outputs=("ticket",)
        )
        t2 = PlannedTask(
            task_id="t2",
            specialist="triage",
            objective="Update",
            expected_outputs=("updated",),
            depends_on=("t1",),
        )
        t3 = PlannedTask(
            task_id="t3",
            specialist="triage",
            objective="Notify",
            expected_outputs=("notified",),
            depends_on=("t2",),
        )
        t4 = PlannedTask(
            task_id="t4",
            specialist="knowledge",
            objective="Answer policy",
            expected_outputs=("policy",),
        )
        final_state = await DagScheduler(executor).execute_dag(
            ValidatedPlan(tasks=(t1, t2, t3, t4))
        )

        assert final_state.get_status("t1") == "failed"
        assert final_state.get_status("t2") == "blocked"
        assert final_state.get_result("t2").blocked_by == ("t1",)
        assert final_state.get_status("t3") == "blocked"
        assert final_state.get_result("t3").blocked_by == ("t2",)
        assert final_state.get_status("t4") == "succeeded"

    def test_multiple_dependencies_wait_and_precedence(self) -> None:
        t1 = PlannedTask(
            task_id="t1", specialist="billing", objective="A", expected_outputs=("a",)
        )
        t2 = PlannedTask(
            task_id="t2", specialist="billing", objective="B", expected_outputs=("b",)
        )
        t3 = PlannedTask(
            task_id="t3",
            specialist="billing",
            objective="C",
            expected_outputs=("c",),
            depends_on=("t1", "t2"),
        )
        state = create_initial_execution_state(ValidatedPlan(tasks=(t1, t2, t3)))
        state = transition_task(state, "t1", "skipped", summary="Not needed")
        state = resolve_task_dependencies(state)
        # t2 is still ready (non-terminal), so t3 must stay pending until t2 resolves.
        assert state.get_status("t3") == "pending"

        state = transition_task(state, "t2", "running")
        state = transition_task(
            state, "t2", "failed", safe_error_code="NOT_FOUND", summary="Missing"
        )
        state = resolve_task_dependencies(state)
        # Failed dependency takes precedence over skipped dependency -> blocked by t2.
        assert state.get_status("t3") == "blocked"
        assert state.get_result("t3").blocked_by == ("t2",)


# ---------------------------------------------------------------------------
# D. Bounded error recovery tests
# ---------------------------------------------------------------------------


class TestBoundedValidationRecovery:
    @pytest.mark.asyncio
    async def test_validation_error_allows_one_bounded_correction(self) -> None:
        inv_id = str(uuid4())
        mcp = _RecordingMcpClient(
            {
                "get_invoice_details": _FakeMcpResult(
                    data={"id": inv_id, "status": "paid", "refund_eligible": True}
                )
            }
        )
        gen = _SequenceGenerator(
            [
                json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": "bad"}}
                ),
                json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": inv_id}}
                ),
            ]
        )
        dispatcher = SpecialistTaskDispatcher(
            billing=gen,
            mcp_client=mcp,
            max_validation_recovery_attempts=1,
        )
        req = SpecialistTaskRequest(
            task_id="t1",
            specialist="billing",
            objective="Get invoice details",
            expected_outputs=("details",),
            user_context=_trusted_context(),
        )
        result = await dispatcher.execute(req)

        assert result.status == "succeeded"
        assert len(gen.requests) == 2
        assert "UNTRUSTED TOOL VALIDATION ERROR" in gen.requests[1].messages[-1].content
        assert len(mcp.calls) == 1
        assert mcp.calls[0][1]["invoice_id"] == inv_id

    @pytest.mark.asyncio
    async def test_repeated_validation_failure_terminates_safely_at_limit(self) -> None:
        mcp = _RecordingMcpClient({})
        gen = _SequenceGenerator(
            [
                json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": "bad-1"}}
                ),
                json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": "bad-2"}}
                ),
                json.dumps(
                    {
                        "tool_name": "get_invoice_details",
                        "arguments": {"invoice_id": str(uuid4())},
                    }
                ),
            ]
        )
        dispatcher = SpecialistTaskDispatcher(
            billing=gen,
            mcp_client=mcp,
            max_validation_recovery_attempts=1,
        )
        req = SpecialistTaskRequest(
            task_id="t1",
            specialist="billing",
            objective="Get invoice details",
            expected_outputs=("details",),
            user_context=_trusted_context(),
        )
        result = await dispatcher.execute(req)

        assert result.status == "failed"
        assert result.safe_error_code == "VALIDATION_ERROR"
        assert len(gen.requests) == 2
        assert len(mcp.calls) == 0

    @pytest.mark.asyncio
    async def test_permission_requires_approval_and_refund_mcp_errors_never_retried(self) -> None:
        inv_id = str(uuid4())

        # 1. FORBIDDEN tool (not in knowledge allowlist) -> never retried
        gen_forbidden = _SequenceGenerator(
            [
                json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {"invoice_id": inv_id, "amount": 10, "reason": "dup"},
                    }
                )
            ]
        )
        disp_forbidden = SpecialistTaskDispatcher(
            knowledge=gen_forbidden, mcp_client=_RecordingMcpClient({})
        )
        res_forbidden = await disp_forbidden.execute(
            SpecialistTaskRequest(
                task_id="t_forb",
                specialist="knowledge",
                objective="Refund",
                expected_outputs=("refund",),
                user_context=_trusted_context(),
            )
        )
        assert res_forbidden.safe_error_code == "FORBIDDEN"
        assert len(gen_forbidden.requests) == 1

        # 2. REQUIRES_APPROVAL -> never retried
        gen_hitl = _SequenceGenerator(
            [
                json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": inv_id,
                            "amount": 150,
                            "reason": "Double charge",
                            "idempotency_key": "idem-hitl-1",
                        },
                    }
                )
            ]
        )
        disp_hitl = SpecialistTaskDispatcher(billing=gen_hitl, mcp_client=_RecordingMcpClient({}))
        res_hitl = await disp_hitl.execute(
            SpecialistTaskRequest(
                task_id="t_hitl",
                specialist="billing",
                objective="Refund",
                expected_outputs=("refund",),
                user_context=_trusted_context(),
            )
        )
        assert res_hitl.safe_error_code == "REQUIRES_APPROVAL"
        assert len(gen_hitl.requests) == 1

        # 3. Refund MCP execution failure -> never automatically retried
        mcp_refund_fail = _RecordingMcpClient(
            [_FakeMcpResult(success=False, is_error=True, error={"code": "VALIDATION_ERROR"})]
        )
        gen_refund = _SequenceGenerator(
            [
                json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": inv_id,
                            "amount": 25,
                            "reason": "Double charge",
                            "idempotency_key": "idem-refund-1",
                        },
                    }
                )
            ]
        )
        disp_refund = SpecialistTaskDispatcher(billing=gen_refund, mcp_client=mcp_refund_fail)
        res_refund = await disp_refund.execute(
            SpecialistTaskRequest(
                task_id="t_refund",
                specialist="billing",
                objective="Refund",
                expected_outputs=("refund",),
                user_context=_trusted_context(),
            )
        )
        assert res_refund.status == "failed"
        assert len(mcp_refund_fail.calls) == 1
        assert len(gen_refund.requests) == 1


# ---------------------------------------------------------------------------
# E. Aggregation & response synthesis tests
# ---------------------------------------------------------------------------


class TestAggregationAndSynthesisPhase2:
    @pytest.mark.asyncio
    async def test_aggregation_empty_lookup_and_skipped_refund_is_completed(self) -> None:
        t1 = PlannedTask(
            task_id="list_inv",
            specialist="billing",
            objective="List invoices",
            expected_outputs=("invoices",),
        )
        t2 = PlannedTask(
            task_id="refund_inv",
            specialist="billing",
            objective="Issue refund",
            expected_outputs=("refund",),
            depends_on=("list_inv",),
            condition=TaskCondition(source_task_id="list_inv", kind="non_empty_output"),
        )
        plan = ValidatedPlan(tasks=(t1, t2))
        state = create_initial_execution_state(plan)
        state = transition_task(
            state,
            "list_inv",
            "running",
        )
        state = transition_task(
            state,
            "list_inv",
            "succeeded",
            result=TaskResult(
                task_id="list_inv",
                status="succeeded",
                summary="No invoices found for your account.",
                is_empty_result=True,
            ),
        )
        state = resolve_task_dependencies(state)

        outcome = await AggregationService().aggregate(
            AggregatorInput(plan=plan, execution_state=state)
        )
        assert outcome.disposition == "completed"
        assert outcome.task_outcomes[0].is_empty_result is True
        assert outcome.task_outcomes[1].status == "skipped"

        fallback = format_deterministic_fallback(outcome)
        assert "No invoices found" in fallback
        assert "skipped" in fallback.lower()
        assert "refund was processed" not in fallback.lower()

        prompt = build_synthesis_prompt(outcome)
        assert "Empty Result: true" in prompt
        assert "Status: skipped" in prompt

        synthesized = await ResponseSynthesisService().synthesize(outcome)
        assert "No invoices found" in synthesized

    def test_partial_failure_still_requires_real_failure_not_only_skips(self) -> None:
        t1 = TaskOutcomeSummary(task_id="t1", status="succeeded", summary="ok")
        t2 = TaskOutcomeSummary(task_id="t2", status="skipped", summary="not eligible")
        with pytest.raises(ValidationError, match="failed, blocked, or cancelled"):
            AggregatedExecutionOutcome(disposition="partial_failure", task_outcomes=(t1, t2))
