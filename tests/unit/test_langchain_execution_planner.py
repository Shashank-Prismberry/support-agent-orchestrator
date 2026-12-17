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
        self.method_kwargs: dict[str, Any] = {}

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FakeStructuredModel:
        self.schema_passed = schema
        self.method_kwargs = dict(kwargs)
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
    assert fake_model.method_kwargs == {"method": "json_schema", "include_raw": False}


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


async def test_wire_schema_simplifies_expected_value_and_converts_domain_types() -> None:
    """Wire expected_value uses str | None and converts cleanly to domain ConditionScalar."""
    from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
        _PlanProposalWire,
        _TaskConditionWire,
    )

    schema = _TaskConditionWire.model_json_schema()
    expected_anyof = schema["properties"]["expected_value"]["anyOf"]
    assert expected_anyof == [{"type": "string"}, {"type": "null"}]

    wire_resp = _PlanProposalWire.model_validate(
        {
            "disposition": "ready",
            "tasks": [
                {
                    "task_id": "t_list",
                    "specialist": "billing",
                    "objective": "List invoices",
                    "expected_outputs": ["invoices"],
                    "depends_on": [],
                },
                {
                    "task_id": "t_det",
                    "specialist": "billing",
                    "objective": "Get details",
                    "expected_outputs": ["details"],
                    "depends_on": ["t_list"],
                    "condition": {
                        "source_task_id": "t_list",
                        "kind": "non_empty_output",
                        "field_name": None,
                        "expected_value": None,
                    },
                },
                {
                    "task_id": "t_bool",
                    "specialist": "billing",
                    "objective": "Check boolean",
                    "expected_outputs": ["ok"],
                    "depends_on": ["t_det"],
                    "condition": {
                        "source_task_id": "t_det",
                        "kind": "field_equals",
                        "field_name": "refund_eligible",
                        "expected_value": "true",
                    },
                },
                {
                    "task_id": "t_int",
                    "specialist": "billing",
                    "objective": "Check int",
                    "expected_outputs": ["ok"],
                    "depends_on": ["t_det"],
                    "condition": {
                        "source_task_id": "t_det",
                        "kind": "field_equals",
                        "field_name": "count",
                        "expected_value": "42",
                    },
                },
                {
                    "task_id": "t_float",
                    "specialist": "billing",
                    "objective": "Check float",
                    "expected_outputs": ["ok"],
                    "depends_on": ["t_det"],
                    "condition": {
                        "source_task_id": "t_det",
                        "kind": "field_equals",
                        "field_name": "amount",
                        "expected_value": "12.5",
                    },
                },
                {
                    "task_id": "t_str",
                    "specialist": "billing",
                    "objective": "Check string",
                    "expected_outputs": ["ok"],
                    "depends_on": ["t_det"],
                    "condition": {
                        "source_task_id": "t_det",
                        "kind": "field_equals",
                        "field_name": "status",
                        "expected_value": "paid",
                    },
                },
            ],
            "clarification_question": None,
        }
    )
    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(_FakeStructuredModel(response=wire_resp))  # type: ignore[arg-type]
    )
    proposal = await planner.plan(_planning_input())
    validated = await PlanningService(planner).plan(_planning_input())
    assert validated.disposition == "ready"

    assert proposal.tasks[1].condition is not None
    assert proposal.tasks[1].condition.kind == "non_empty_output"
    assert proposal.tasks[1].condition.expected_value is None

    assert proposal.tasks[2].condition is not None
    assert proposal.tasks[2].condition.expected_value is True

    assert proposal.tasks[3].condition is not None
    assert proposal.tasks[3].condition.expected_value == 42
    assert type(proposal.tasks[3].condition.expected_value) is int

    assert proposal.tasks[4].condition is not None
    assert proposal.tasks[4].condition.expected_value == 12.5
    assert type(proposal.tasks[4].condition.expected_value) is float

    assert proposal.tasks[5].condition is not None
    assert proposal.tasks[5].condition.expected_value == "paid"


@pytest.mark.parametrize(
    "bad_condition",
    [
        {
            "source_task_id": "t1",
            "kind": "non_empty_output",
            "field_name": None,
            "expected_value": "unexpected",
        },
        {
            "source_task_id": "t1",
            "kind": "field_equals",
            "field_name": "status",
            "expected_value": None,
        },
    ],
)
async def test_invalid_wire_condition_values_are_rejected(bad_condition: dict[str, Any]) -> None:
    """Invalid wire condition combinations fail closed with InvalidPlanProposalError."""
    bad_resp = {
        "disposition": "ready",
        "tasks": [
            {
                "task_id": "t1",
                "specialist": "billing",
                "objective": "List",
                "expected_outputs": ["invoices"],
                "depends_on": [],
            },
            {
                "task_id": "t2",
                "specialist": "billing",
                "objective": "Check",
                "expected_outputs": ["ok"],
                "depends_on": ["t1"],
                "condition": bad_condition,
            },
        ],
    }
    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(_FakeStructuredModel(response=bad_resp))  # type: ignore[arg-type]
    )
    with pytest.raises(InvalidPlanProposalError):
        await planner.plan(_planning_input())


async def test_bad_request_error_logs_sanitized_diagnostics_only(caplog: Any) -> None:
    """Groq BadRequestError logs status/code/type safely without leaking prompt or secrets."""

    class BadRequestError(Exception):
        def __init__(self) -> None:
            super().__init__(f"secret payload {SECRET_MARKER}")
            self.status_code = 400
            self.body = {
                "error": {
                    "type": "invalid_request_error",
                    "code": "json_validate_failed",
                    "message": f"prompt leak {SECRET_MARKER}",
                }
            }

    planner = LangChainExecutionPlanner(
        chat_model=_FakeChatModel(_FakeStructuredModel(exc=BadRequestError()))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(PlannerProviderError, match="BadRequestError"):
            await planner.plan(_planning_input("Customer secret prompt text"))

    assert "status_code=400" in caplog.text
    assert "error_type=invalid_request_error" in caplog.text
    assert "error_code=json_validate_failed" in caplog.text
    assert SECRET_MARKER not in caplog.text
    assert "Customer secret prompt text" not in caplog.text


class _SequentialStructuredModel:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any]) -> Any:
        self.calls.append(list(messages))
        item = self._outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _SequentialChatModel:
    def __init__(self, outcomes: list[Any]) -> None:
        self.runnable = _SequentialStructuredModel(outcomes)
        self.method_kwargs: dict[str, Any] = {}

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _SequentialStructuredModel:
        del schema
        self.method_kwargs = dict(kwargs)
        return self.runnable


async def test_planner_strict_mode_gating_for_groq_oss_and_non_oss_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPT-OSS Groq models use strict=True; non-OSS Groq models omit strict."""
    from langchain_groq import ChatGroq

    recorded: list[dict[str, Any]] = []
    orig = ChatGroq.with_structured_output

    def _spy(self: ChatGroq, schema: Any, **kwargs: Any) -> Any:
        recorded.append({"model_name": self.model_name, "kwargs": kwargs})
        return orig(self, schema, **kwargs)

    monkeypatch.setattr(ChatGroq, "with_structured_output", _spy)

    for oss_name in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        oss_model = ChatGroq(model=oss_name, api_key="test-key")  # type: ignore[arg-type]
        LangChainExecutionPlanner(chat_model=oss_model)
        assert recorded[-1]["kwargs"] == {
            "method": "json_schema",
            "strict": True,
            "include_raw": False,
        }

    llama_model = ChatGroq(model="llama-3.3-70b-versatile", api_key="test-key")  # type: ignore[arg-type]
    LangChainExecutionPlanner(chat_model=llama_model)
    assert recorded[-1]["kwargs"] == {"method": "json_schema", "include_raw": False}


async def test_wire_models_forbid_extra_fields_and_generate_strict_json_schema() -> None:
    """Wire models reject extra fields and emit additionalProperties=false + all required."""
    from langchain_core.utils.function_calling import convert_to_json_schema
    from pydantic import ValidationError

    from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
        _PlannedTaskWire,
        _PlanProposalWire,
        _TaskConditionWire,
    )

    with pytest.raises(ValidationError):
        _TaskConditionWire.model_validate(
            {"source_task_id": "t1", "kind": "non_empty_output", "extra_field": "x"}
        )
    with pytest.raises(ValidationError):
        _PlannedTaskWire.model_validate(
            {
                "task_id": "t1",
                "specialist": "billing",
                "objective": "List invoices",
                "expected_outputs": ["invoices"],
                "unexpected": True,
            }
        )
    with pytest.raises(ValidationError):
        _PlanProposalWire.model_validate({"disposition": "unsupported", "bonus": 1})

    strict_schema = convert_to_json_schema(_PlanProposalWire, strict=True)
    assert strict_schema["additionalProperties"] is False
    assert set(strict_schema["required"]) == {"disposition", "tasks", "clarification_question"}

    task_schema = strict_schema["properties"]["tasks"]["items"]
    assert task_schema["additionalProperties"] is False
    assert set(task_schema["required"]) == {
        "task_id",
        "specialist",
        "objective",
        "expected_outputs",
        "depends_on",
        "condition",
    }

    cond_schema = task_schema["properties"]["condition"]["anyOf"][0]
    assert cond_schema["additionalProperties"] is False
    assert set(cond_schema["required"]) == {
        "source_task_id",
        "kind",
        "field_name",
        "expected_value",
    }


async def test_planner_bounded_retry_recovers_from_output_parser_exception() -> None:
    """One OutputParserException triggers a single repair retry without mutating messages."""
    from langchain_core.exceptions import OutputParserException
    from langchain_core.messages import HumanMessage

    model = _SequentialChatModel(
        [
            OutputParserException("Invalid json output", llm_output="{broken-json"),
            {
                "disposition": "ready",
                "tasks": [
                    {
                        "task_id": "t1",
                        "specialist": "billing",
                        "objective": "List customer invoices",
                        "expected_outputs": ["Invoice list"],
                        "depends_on": [],
                        "condition": None,
                    }
                ],
                "clarification_question": None,
            },
        ]
    )
    planner = LangChainExecutionPlanner(chat_model=model)  # type: ignore[arg-type]
    proposal = await planner.plan(_planning_input())

    assert proposal.disposition == "ready"
    assert len(proposal.tasks) == 1
    assert len(model.runnable.calls) == 2
    assert len(model.runnable.calls[0]) == 2
    assert len(model.runnable.calls[1]) == 3
    assert isinstance(model.runnable.calls[1][-1], HumanMessage)
    assert "_PlanProposalWire" in model.runnable.calls[1][-1].content


async def test_planner_bounded_retry_recovers_from_schema_validation_failure() -> None:
    """One InvalidPlanProposalError / schema validation failure recovers on bounded retry."""
    model = _SequentialChatModel(
        [
            # Invalid: clarification_required without clarification_question
            {
                "disposition": "clarification_required",
                "tasks": [],
                "clarification_question": None,
            },
            {
                "disposition": "clarification_required",
                "tasks": [],
                "clarification_question": "Which invoice ID should I check?",
            },
        ]
    )
    planner = LangChainExecutionPlanner(chat_model=model)  # type: ignore[arg-type]
    proposal = await planner.plan(_planning_input())

    assert proposal.disposition == "clarification_required"
    assert proposal.clarification_question == "Which invoice ID should I check?"
    assert len(model.runnable.calls) == 2


async def test_planner_retry_exhaustion_and_secret_free_diagnostics(
    caplog: Any,
) -> None:
    """Two parse failures exhaust retries (2 calls max) and log secret-free diagnostics."""
    from langchain_core.exceptions import OutputParserException
    from pydantic import ValidationError

    from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
        _PlanProposalWire,
    )

    with pytest.raises(ValueError, match="max_parse_retries"):
        LangChainExecutionPlanner(
            chat_model=_SequentialChatModel([]),  # type: ignore[arg-type]
            max_parse_retries=3,
        )

    try:
        _PlanProposalWire.model_validate({"disposition": "ready", "tasks": None})
    except ValidationError as ve:
        parse_exc = OutputParserException(
            f"Failed with {SECRET_MARKER}",
            llm_output=f'{{"disposition":"ready","tasks":null,"leak":"{SECRET_MARKER}"}}',
        )
        parse_exc.__cause__ = ve

    model = _SequentialChatModel(
        [
            parse_exc,
            OutputParserException(
                f"Bad JSON {SECRET_MARKER}",
                llm_output=f"not json {SECRET_MARKER}",
            ),
            {"disposition": "unsupported", "tasks": [], "clarification_question": None},
        ]
    )
    planner = LangChainExecutionPlanner(chat_model=model)  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        with pytest.raises(InvalidPlanProposalError):
            await planner.plan(_planning_input(f"Secret customer prompt {SECRET_MARKER}"))

    assert len(model.runnable.calls) == 2
    assert "failure_kind=schema_validation" in caplog.text
    assert "failure_kind=json_parse" in caplog.text
    assert "tasks:list_type" in caplog.text
    assert SECRET_MARKER not in caplog.text
    assert "Secret customer prompt" not in caplog.text


async def test_planner_does_not_retry_non_parse_provider_errors() -> None:
    """Connection, timeout, auth, rate-limit, and HTTP 400 errors are never retried."""

    class AuthenticationError(Exception):
        status_code = 401

    class RateLimitError(Exception):
        status_code = 429

    class BadRequestError(Exception):
        status_code = 400

    for exc in (
        ConnectionError("conn down"),
        TimeoutError("timed out"),
        AuthenticationError("bad api key"),
        RateLimitError("rate limited"),
        BadRequestError("invalid request"),
    ):
        model = _SequentialChatModel(
            [
                exc,
                {"disposition": "unsupported", "tasks": [], "clarification_question": None},
            ]
        )
        planner = LangChainExecutionPlanner(chat_model=model)  # type: ignore[arg-type]
        with pytest.raises(PlannerProviderError, match=type(exc).__name__):
            await planner.plan(_planning_input())
        assert len(model.runnable.calls) == 1


async def test_synthetic_mixed_domain_request_plans_triage_and_billing_without_execution() -> None:
    """Synthetic mixed-domain request promotes to deep and validates triage + billing DAG."""
    from support_agent_orchestrator.application.planning import PlanningService
    from support_agent_orchestrator.application.request_analysis import RequestAnalysisService
    from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
    from support_agent_orchestrator.ports.analysis import RequestAnalyzer

    prompt = (
        "Retrieve all support tickets for customer Alice and prepare a $125 refund "
        "for invoice INV-TEST because of a duplicate charge."
    )

    class _AnalyzerStub(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="quick",
                intent="mixed",
                requested_outcomes=(
                    "Retrieve all support tickets for customer Alice",
                    "Prepare a $125 refund for invoice INV-TEST because of a duplicate charge",
                ),
                required_specialists=("triage", "billing"),
            )

    analyzed = await RequestAnalysisService(_AnalyzerStub()).analyze_with_input(prompt)
    assert analyzed.analysis.mode == "deep"
    assert analyzed.analysis.required_specialists == ("triage", "billing")

    model = _SequentialChatModel(
        [
            {
                "disposition": "ready",
                "tasks": [
                    {
                        "task_id": "task_1",
                        "specialist": "triage",
                        "objective": "Retrieve all support tickets for customer Alice",
                        "expected_outputs": ["support_tickets"],
                        "depends_on": [],
                        "condition": None,
                    },
                    {
                        "task_id": "task_2",
                        "specialist": "billing",
                        "objective": "Prepare a $125 refund for invoice INV-TEST",
                        "expected_outputs": ["refund_result"],
                        "depends_on": [],
                        "condition": None,
                    },
                ],
                "clarification_question": None,
            }
        ]
    )
    planning_svc = PlanningService(LangChainExecutionPlanner(chat_model=model))  # type: ignore[arg-type]
    plan_result = await planning_svc.plan(
        PlanningInput(analysis=analyzed.analysis, request=analyzed.request)
    )
    assert plan_result.disposition == "ready"
    assert plan_result.plan is not None
    assert {t.specialist for t in plan_result.plan.tasks} == {"triage", "billing"}


async def test_planner_retries_once_on_groq_json_validate_failed_and_succeeds() -> None:
    """Transient Groq json_validate_failed triggers bounded repair retry and succeeds."""

    class BadRequestError(Exception):
        def __init__(self) -> None:
            super().__init__("Error code: 400 - json_validate_failed")
            self.status_code = 400
            self.body = {
                "error": {
                    "type": "invalid_request_error",
                    "code": "json_validate_failed",
                    "message": "Failed to validate JSON. Please adjust your prompt.",
                }
            }

    valid_plan = {
        "disposition": "ready",
        "tasks": [
            {
                "task_id": "task_1",
                "specialist": "triage",
                "objective": "Search unresolved internet tickets",
                "expected_outputs": ["tickets"],
                "depends_on": [],
                "condition": None,
            }
        ],
        "clarification_question": None,
    }
    seq = _SequentialStructuredModel([BadRequestError(), valid_plan])
    planner = LangChainExecutionPlanner(chat_model=_FakeChatModel(seq))  # type: ignore[arg-type]

    proposal = await planner.plan(_planning_input("Check unresolved internet tickets"))
    assert proposal.disposition == "ready"
    assert len(seq.calls) == 2
    assert len(seq.calls[1]) == 3


async def test_planner_does_not_retry_other_bad_request_errors() -> None:
    """Non-json_validate_failed BadRequestError fails immediately without retry."""

    class BadRequestError(Exception):
        def __init__(self) -> None:
            super().__init__("Error code: 400 - invalid_api_key")
            self.status_code = 400
            self.body = {
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                    "message": "Other 400 error",
                }
            }

    seq = _SequentialStructuredModel([BadRequestError()])
    planner = LangChainExecutionPlanner(chat_model=_FakeChatModel(seq))  # type: ignore[arg-type]

    with pytest.raises(PlannerProviderError, match="BadRequestError"):
        await planner.plan(_planning_input("Check unresolved internet tickets"))
    assert len(seq.calls) == 1
