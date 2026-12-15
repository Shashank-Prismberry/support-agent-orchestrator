import pytest
from langchain_core.messages import HumanMessage

from support_agent_orchestrator.application.specialists import (
    SpecialistContextError,
    SpecialistExecutionError,
    SpecialistNode,
    _parse_structured_tool_decision,
    build_specialist_nodes,
)
from support_agent_orchestrator.domain.execution import EvidenceRef, TaskResult
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest


class FakeGenerator:
    def __init__(self, result):
        self.result = result
        self.requests = []

    async def generate(self, request: GenerationRequest):
        self.requests.append(request)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeToolExecutor:
    def __init__(self, result: TaskResult) -> None:
        self.result = result
        self.calls: list[tuple[SpecialistTaskRequest, str, dict[str, object]]] = []

    async def execute_tool_decision(
        self,
        request: SpecialistTaskRequest,
        tool_name: str,
        arguments: dict[str, object],
    ) -> TaskResult:
        self.calls.append((request, tool_name, arguments))
        return self.result


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["triage", "knowledge", "billing"])
async def test_specialist_appends_one_response_and_uses_role_only(
    trusted_context, user_message, agent_name
) -> None:
    generator = FakeGenerator(" specialist response ")
    node = SpecialistNode(agent_name, generator)
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[user_message],
    ).to_state()
    state["active_agent"] = agent_name

    update = await node(state)

    assert update["messages"][0].content == "specialist response"
    request = generator.requests[0]
    assert "Org_Admin" in request.system_instruction
    assert "refund.issue" not in request.system_instruction
    assert str(trusted_context.org_id) not in request.system_instruction
    assert request.messages[0].content == user_message.content


@pytest.mark.parametrize(
    "result",
    [
        "{malformed",
        '{"tool_name":"get_ticket_details"}',
        '{"tool_name":"get_ticket_details","arguments":"bad"}',
        '{"arguments":{"ticket_id":"TCK-1"}}',
        '{"tool_name":"get_ticket_details","arguments":null}',
    ],
)
def test_structured_output_parser_rejects_malformed_decisions(result: str) -> None:
    with pytest.raises(SpecialistExecutionError):
        _parse_structured_tool_decision(result)


def test_structured_output_parser_rejects_dictionary_without_tool_name() -> None:
    with pytest.raises(SpecialistExecutionError, match="tool_name"):
        _parse_structured_tool_decision({"arguments": {"ticket_id": "TCK-1"}})


def test_structured_output_parser_rejects_dictionary_without_mapping_arguments() -> None:
    with pytest.raises(SpecialistExecutionError, match="arguments"):
        _parse_structured_tool_decision({"tool_name": "get_ticket_details", "arguments": "bad"})


def test_structured_output_parser_preserves_ordinary_text() -> None:
    assert _parse_structured_tool_decision("The ticket is open.") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        "{malformed",
        '{"tool_name":"get_ticket_details"}',
        '{"tool_name":"get_ticket_details","arguments":"bad"}',
        '{"arguments":{"ticket_id":"TCK-1"}}',
        {"arguments": {"ticket_id": "TCK-1"}},
        {"tool_name": "get_ticket_details", "arguments": "bad"},
    ],
)
async def test_malformed_structured_decision_does_not_invoke_mcp(
    trusted_context,
    user_message,
    result,
) -> None:
    executor = FakeToolExecutor(
        TaskResult(
            task_id="quick_triage_12345678",
            status="succeeded",
            summary="Should not execute.",
        )
    )
    node = SpecialistNode("triage", FakeGenerator(result), executor)
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[user_message],
    ).to_state()
    state["active_agent"] = "triage"

    with pytest.raises(SpecialistExecutionError):
        await node(state)

    assert executor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["triage", "billing"])
async def test_specialist_dispatches_structured_tool_decision(
    trusted_context,
    user_message,
    agent_name,
) -> None:
    generator = FakeGenerator(
        {
            "tool_name": "get_ticket_details" if agent_name == "triage" else "issue_refund",
            "arguments": (
                {"ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12"}
                if agent_name == "triage"
                else {
                    "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                    "amount": "50.00",
                    "reason": "Test",
                    "idempotency_key": "idemp-quick",
                }
            ),
        }
    )
    evidence = (
        EvidenceRef(
            source_type="ticket",
            identifier="769a2504-7c6c-5950-88f9-6382cfeafd12",
            summary="Ticket TCK-777 is open.",
        )
        if agent_name == "triage"
        else EvidenceRef(
            source_type="invoice",
            identifier="inv-1",
            summary="Refund processed.",
        )
    )
    task_result = TaskResult(
        task_id=f"quick_{agent_name}_12345678",
        status="succeeded",
        summary="Verified MCP result.",
        evidence=(evidence,),
    )
    executor = FakeToolExecutor(task_result)
    node = SpecialistNode(agent_name, generator, executor)
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[user_message],
    ).to_state()
    state["active_agent"] = agent_name

    update = await node(state)

    assert len(executor.calls) == 1
    request, tool_name, arguments = executor.calls[0]
    assert request.specialist == agent_name
    assert request.user_context == trusted_context
    assert tool_name in {"get_ticket_details", "issue_refund"}
    assert arguments
    content = update["messages"][0].content
    assert evidence.identifier in content
    assert "successfully" in content or "Verified" in content


@pytest.mark.parametrize(
    ("error_code", "expected_text"),
    [
        ("UNAUTHORIZED", "Authentication"),
        ("FORBIDDEN", "permission"),
        ("NOT_FOUND", "could not be found"),
        ("CONFLICT", "conflicts"),
        ("VALIDATION_ERROR", "invalid"),
        ("REQUIRES_APPROVAL", "approval"),
        ("SERVICE_UNAVAILABLE", "unavailable"),
        ("UNKNOWN_CODE", "could not be completed"),
    ],
)
@pytest.mark.asyncio
async def test_specialist_tool_failure_has_safe_user_response(
    trusted_context,
    user_message,
    error_code,
    expected_text,
) -> None:
    generator = FakeGenerator(
        {
            "tool_name": "get_ticket_details",
            "arguments": {"ticket_id": "missing-ticket"},
        }
    )
    executor = FakeToolExecutor(
        TaskResult(
            task_id="quick_triage_12345678",
            status="failed",
            summary="Internal tool failure.",
            safe_error_code=error_code,
        )
    )
    node = SpecialistNode("triage", generator, executor)
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[user_message],
    ).to_state()
    state["active_agent"] = "triage"

    update = await node(state)

    assert expected_text.lower() in update["messages"][0].content.lower()
    assert "Internal tool failure" not in update["messages"][0].content
    assert executor.calls


@pytest.mark.asyncio
async def test_specialist_rejects_active_agent_mismatch(trusted_context, user_message) -> None:
    node = SpecialistNode("billing", FakeGenerator("response"))
    state = create_internal_graph_input(
        user_context=trusted_context, messages=[user_message]
    ).to_state()
    state["active_agent"] = "triage"

    with pytest.raises(SpecialistContextError, match="does not match"):
        await node(state)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        {},
        {"active_agent": "triage"},
        {"active_agent": "triage", "user_context": None, "messages": []},
        {"active_agent": "triage", "user_context": "forged", "messages": []},
        {"active_agent": "triage", "user_context": {}, "messages": []},
        {"active_agent": "triage", "user_context": None, "messages": "not-a-list"},
        {"active_agent": "triage", "user_context": None, "messages": None},
    ],
)
async def test_specialist_rejects_malformed_state_without_raw_errors(state) -> None:
    node = SpecialistNode("triage", FakeGenerator("response"))

    with pytest.raises(SpecialistContextError, match="Specialist state"):
        await node(state)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_specialist_rejects_non_mapping_state() -> None:
    node = SpecialistNode("triage", FakeGenerator("response"))

    with pytest.raises(SpecialistContextError, match="state is malformed"):
        await node([])  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_specialist_rejects_non_context_mapping_and_non_list_messages(
    trusted_context,
) -> None:
    node = SpecialistNode("triage", FakeGenerator("response"))
    state = {"active_agent": "triage", "user_context": 123, "messages": []}

    with pytest.raises(SpecialistContextError, match="invalid user context"):
        await node(state)  # type: ignore[arg-type]

    state["user_context"] = trusted_context
    state["messages"] = "bad"
    with pytest.raises(SpecialistContextError, match="invalid messages"):
        await node(state)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, 42, "", "   "])
async def test_specialist_rejects_invalid_generation_output(
    trusted_context, user_message, result
) -> None:
    node = SpecialistNode("triage", FakeGenerator(result))
    state = create_internal_graph_input(
        user_context=trusted_context, messages=[user_message]
    ).to_state()
    state["active_agent"] = "triage"

    with pytest.raises(SpecialistExecutionError, match="invalid output"):
        await node(state)


@pytest.mark.asyncio
async def test_specialist_sanitizes_provider_failure() -> None:
    class FailingGenerator:
        async def generate(self, request):
            raise RuntimeError("provider-secret")

    node = SpecialistNode("knowledge", FailingGenerator())
    context = {
        "id": "aaaaaaa1-1111-1111-1111-111111111111",
        "email": "alice@orga.com",
        "full_name": "Alice Admin",
        "org_id": "11111111-1111-1111-1111-111111111111",
        "customer_id": None,
        "role": "Org_Admin",
        "permissions": ["*"],
        "authorized_kb_tiers": ["public"],
    }
    from support_agent_orchestrator.domain.context import TrustedUserContext

    state = {
        "active_agent": "knowledge",
        "user_context": TrustedUserContext.model_validate(context),
        "messages": [HumanMessage(content="Current request")],
    }
    with pytest.raises(SpecialistExecutionError, match="generator failed") as error:
        await node(state)  # type: ignore[arg-type]
    assert "provider-secret" not in str(error.value)


def test_build_specialist_nodes_injects_three_independent_nodes() -> None:
    nodes = build_specialist_nodes(
        triage=FakeGenerator("t"), knowledge=FakeGenerator("k"), billing=FakeGenerator("b")
    )

    assert set(nodes) == {"triage", "knowledge", "billing"}
    assert len({id(node) for node in nodes.values()}) == 3
