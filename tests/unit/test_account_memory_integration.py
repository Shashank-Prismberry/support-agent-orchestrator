"""Comprehensive unit tests for MEM-3D account-memory context & graph integration."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.account_memory import AccountMemoryService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.prompts import format_account_preferences_context
from support_agent_orchestrator.application.response_synthesis import ResponseSynthesisService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.account_memory import (
    AccountPreference,
    AccountPreferenceKey,
    TrustedAccountScope,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.memory import PersistedSessionMessage
from support_agent_orchestrator.domain.planning import PlannedTask, PlanProposal
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph.production import build_production_request_service
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.account_memory import PostgresAccountMemoryRepository
from support_agent_orchestrator.infrastructure.adapters.conversational_generator import (
    CONVERSATIONAL_GENERATOR_SYSTEM_PROMPT,
    LangChainConversationalGenerator,
)
from support_agent_orchestrator.infrastructure.adapters.response_synthesizer import (
    RESPONSE_SYNTHESIZER_SYSTEM_PROMPT,
    LangChainResponseSynthesizer,
)
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    SPECIALIST_REASONING_SYSTEM_PROMPT,
    LangChainSpecialistGenerator,
)
from support_agent_orchestrator.ports.account_memory import (
    AccountMemoryError,
    AccountMemoryRepository,
)
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.memory import SessionMemoryRepository
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter

ORG_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")


def _user_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=USER_ID,
        email="bob@orga.com",
        full_name="Bob Agent",
        org_id=ORG_ID,
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org",),
        authorized_kb_tiers=("public",),
    )


def _pref(key: AccountPreferenceKey, value: str) -> AccountPreference:
    now = datetime.now(UTC)
    return AccountPreference(
        preference_id=uuid4(),
        org_id=ORG_ID,
        user_id=USER_ID,
        preference_key=key,
        preference_value=value,
        confirmed_by_user=True,
        created_at=now,
        updated_at=now,
    )


class _FakeSessionRepo(SessionMemoryRepository):
    def __init__(
        self,
        *,
        history: tuple[PersistedSessionMessage, ...] = (),
        history_exc: Exception | None = None,
        replayed_text: str | None = None,
        execution_status: str | None = "completed",
    ) -> None:
        self._history = history
        self._history_exc = history_exc
        self._replayed_text = replayed_text
        self._execution_status = execution_status
        self.statuses: list[str] = []

    async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
        return ()

    async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
        if self._history_exc is not None:
            raise self._history_exc
        return self._history

    async def search_conversation_messages(
        self, scope, *, terms, limit=20, before_message_order=None
    ):
        return ()

    async def complete_turn(self, *, execution_id, scope, content):
        self.statuses.append("completed")

    async def mark_running(self, *, execution_id, scope):
        self.statuses.append("running")

    async def mark_failed(self, *, execution_id, scope):
        self.statuses.append("failed")

    async def mark_cancelled(self, *, execution_id, scope):
        self.statuses.append("cancelled")

    async def get_assistant_response(self, *, execution_id, scope):
        return self._replayed_text

    async def get_execution_status(self, *, execution_id, scope):
        return self._execution_status


class _FakeAccountRepo(AccountMemoryRepository):
    def __init__(
        self,
        prefs: tuple[AccountPreference, ...] = (),
        *,
        exc: Exception | None = None,
    ) -> None:
        self._prefs = prefs
        self._exc = exc
        self.list_calls: list[TrustedAccountScope] = []

    async def list_preferences(self, scope: TrustedAccountScope, *, limit: int = 10):
        self.list_calls.append(scope)
        if self._exc is not None:
            raise self._exc
        return self._prefs[:limit]

    async def upsert_preference(self, scope, *, key, value):
        raise AssertionError("Graph/context must never save preferences")

    async def delete_preference(self, scope, *, key):
        raise AssertionError("Graph/context must never delete preferences")

    async def delete_all_preferences(self, scope):
        raise AssertionError("Graph/context must never delete preferences")


class _FakeAcceptor:
    def __init__(self, outcome: str = "accepted", execution_id: UUID | None = None) -> None:
        self._outcome = outcome
        self._execution_id = execution_id or uuid4()

    async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
        return AtomicAcceptanceRecord(
            outcome=self._outcome,  # type: ignore[arg-type]
            execution_id=self._execution_id,
            message_id=uuid4(),
            stored_fingerprint_version=1 if self._outcome == "duplicate" else None,
        )


def test_format_account_preferences_context_safety_and_budget() -> None:
    assert format_account_preferences_context(()) is None

    tone = _pref("response_tone", "concise")
    lang = _pref("preferred_language", "en-US")
    formatted = format_account_preferences_context((tone, lang))
    assert formatted is not None
    assert "BEGIN USER PREFERENCES — UNTRUSTED DATA" in formatted
    assert "END USER PREFERENCES" in formatted
    assert "Response tone: concise" in formatted
    assert "Preferred language: en-US" in formatted
    assert str(tone.preference_id) not in formatted
    assert str(ORG_ID) not in formatted
    assert str(USER_ID) not in formatted

    # Budget smaller than header + footer returns None cleanly
    assert format_account_preferences_context((tone,), max_characters=10) is None


async def test_context_assembly_retrieves_preferences_and_fails_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    scope = TrustedRequestScope(org_id=ORG_ID, user_id=USER_ID, conversation_id="conv-1")
    tone = _pref("response_tone", "formal")
    account_repo = _FakeAccountRepo((tone,))
    svc = ContextAssemblyService(
        memory_repository=_FakeSessionRepo(),
        account_memory_service=AccountMemoryService(repository=account_repo),
    )

    assembled = await svc.assemble_full_context(scope, current_message="Hi")
    assert assembled.messages == ()
    assert assembled.account_preferences == (tone,)
    assert account_repo.list_calls == [TrustedAccountScope(org_id=ORG_ID, user_id=USER_ID)]

    # Account-memory failure fails open with safe warning
    failing_svc = ContextAssemblyService(
        memory_repository=_FakeSessionRepo(),
        account_memory_service=AccountMemoryService(
            repository=_FakeAccountRepo(exc=AccountMemoryError("db down"))
        ),
    )
    with caplog.at_level(logging.WARNING):
        res = await failing_svc.assemble_full_context(scope, current_message="Hi")
    assert res.account_preferences == ()
    assert "Account memory retrieval failed (AccountMemoryError)" in caplog.text

    # Session-history failure still propagates
    session_failing_svc = ContextAssemblyService(
        memory_repository=_FakeSessionRepo(history_exc=RuntimeError("session db down")),
        account_memory_service=AccountMemoryService(repository=account_repo),
    )
    with pytest.raises(RuntimeError, match="session db down"):
        await session_failing_svc.assemble_full_context(scope, current_message="Hi")


async def test_graph_propagates_preferences_only_to_response_generators() -> None:
    seen_analyzer_inputs: list[RequestAnalysisInput] = []
    seen_router_messages: list[object] = []
    seen_planner_inputs: list[PlanningInput] = []
    seen_gen_requests: list[GenerationRequest] = []

    class _Analyzer(RequestAnalyzer):
        def __init__(self, mode: str) -> None:
            self._mode = mode

        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            seen_analyzer_inputs.append(request)
            return RequestAnalysis(
                mode=self._mode,  # type: ignore[arg-type]
                intent="general_support",
                requested_outcomes=("answer",),
            )

    class _Router(SupervisorRouter):
        async def route(self, messages) -> str:
            seen_router_messages.append(messages)
            return "triage"

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            seen_planner_inputs.append(request)
            return PlanProposal(
                disposition="ready",
                tasks=(
                    PlannedTask(
                        task_id="t1",
                        specialist="triage",
                        objective="Summarize status",
                        expected_outputs=("summary",),
                    ),
                ),
            )

    class _RecordingGenerator(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> str:
            seen_gen_requests.append(request)
            return "Done"

    gen = _RecordingGenerator()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen)
    specialists = build_specialist_nodes(
        triage=gen,
        knowledge=gen,
        billing=gen,
        task_executor=dispatcher,
    )
    tone = _pref("response_tone", "concise")

    for mode in ("conversational", "quick", "deep"):
        seen_gen_requests.clear()
        graph = build_orchestration_graph(
            router=_Router(),
            analyzer=_Analyzer(mode),
            planning_service=PlanningService(_Planner()),
            conversational_generator=gen,
            specialists=specialists,
            dag_scheduler=DagScheduler(dispatcher),
            result_aggregator=AggregationService(),
            response_synthesizer=ResponseSynthesisService(gen),
        )
        graph_input = create_internal_graph_input(
            user_context=_user_context(),
            messages=[HumanMessage(content="Help me")],
            account_preferences=(tone,),
        )
        result = await graph.ainvoke(graph_input)
        assert set(result.state.keys()) == set(AgentState.__annotations__.keys())
        assert all("Response tone: concise" not in m.content for m in result.state["messages"])
        # Last generator call is conversational / specialist / synthesis
        assert seen_gen_requests[-1].presentation_context is not None
        assert "Response tone: concise" in seen_gen_requests[-1].presentation_context

    assert all("Response tone" not in str(x) for x in seen_analyzer_inputs)
    assert all("Response tone" not in str(x) for x in seen_router_messages)
    assert all("Response tone" not in str(x) for x in seen_planner_inputs)


async def test_langchain_adapters_keep_preferences_out_of_system_prompt() -> None:
    captured_batches: list[list[object]] = []

    class _FakeStructuredModel:
        def __init__(self, payload: object) -> None:
            self._payload = payload

        async def ainvoke(self, messages):
            captured_batches.append(list(messages))
            return self._payload

    class _FakeChatModel:
        def __init__(self, payload: object) -> None:
            self._payload = payload

        def with_structured_output(self, schema, **kwargs):
            return _FakeStructuredModel(self._payload)

    tone = _pref("response_tone", "friendly")
    pres = format_account_preferences_context((tone,))
    assert pres is not None

    conv = LangChainConversationalGenerator(chat_model=_FakeChatModel({"response_text": "Hi!"}))
    await conv.generate(
        GenerationRequest(system_instruction="sys", messages=(), presentation_context=pres)
    )
    assert isinstance(captured_batches[-1][0], SystemMessage)
    assert CONVERSATIONAL_GENERATOR_SYSTEM_PROMPT in captured_batches[-1][0].content
    assert "Response tone" not in captured_batches[-1][0].content
    assert isinstance(captured_batches[-1][1], HumanMessage)
    assert "Response tone: friendly" in captured_batches[-1][1].content

    spec = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel({"decision": "respond", "response_text": "OK"}),
    )
    await spec.generate(
        GenerationRequest(system_instruction="sys", messages=(), presentation_context=pres)
    )
    assert SPECIALIST_REASONING_SYSTEM_PROMPT in captured_batches[-1][0].content
    assert "Response tone" not in captured_batches[-1][0].content
    assert isinstance(captured_batches[-1][1], HumanMessage)

    synth = LangChainResponseSynthesizer(chat_model=_FakeChatModel({"response_text": "Summary"}))
    from support_agent_orchestrator.domain.aggregation import (
        AggregatedExecutionOutcome,
        TaskOutcomeSummary,
    )

    outcome = AggregatedExecutionOutcome(
        disposition="completed",
        task_outcomes=(
            TaskOutcomeSummary(
                task_id="t1",
                specialist="triage",
                status="succeeded",
                summary="Done",
            ),
        ),
        evidence=(),
    )
    await synth.synthesize(outcome, account_preferences=(tone,))
    assert RESPONSE_SYNTHESIZER_SYSTEM_PROMPT in captured_batches[-1][0].content
    assert "Response tone" not in captured_batches[-1][0].content
    assert isinstance(captured_batches[-1][1], HumanMessage)


async def test_session_orchestration_duplicate_replay_and_fail_open() -> None:
    tone = _pref("response_tone", "concise")
    account_repo = _FakeAccountRepo((tone,))
    session_repo = _FakeSessionRepo(replayed_text="Stored AI reply", execution_status="completed")
    seen_inputs = []

    class _Graph:
        async def ainvoke(self, graph_input):
            seen_inputs.append(graph_input)
            from support_agent_orchestrator.domain.planning import WorkflowResult

            return WorkflowResult(
                state={
                    "messages": [AIMessage(content="Fresh reply")],
                    "user_context": _user_context(),
                    "active_agent": None,
                    "approval_status": "not_required",
                },
                disposition="conversational",
            )

    # Completed duplicate replay skips account-memory retrieval
    replay_svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_FakeAcceptor(outcome="duplicate")),
        memory_repository=session_repo,
        context_assembler=ContextAssemblyService(
            memory_repository=session_repo,
            account_memory_service=AccountMemoryService(repository=account_repo),
        ),
        graph=_Graph(),
    )
    replay_res = await replay_svc.handle_turn(
        user_context=_user_context(),
        auth_token="jwt",
        conversation_id="conv-1",
        request_id="req-1",
        message_text="Hi",
    )
    assert replay_res.outcome == "replayed"
    assert account_repo.list_calls == []
    assert seen_inputs == []

    # Account-memory failure does not mark execution failed on new turn
    failing_account_repo = _FakeAccountRepo(exc=AccountMemoryError("db down"))
    new_session_repo = _FakeSessionRepo()
    new_svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_FakeAcceptor(outcome="accepted")),
        memory_repository=new_session_repo,
        context_assembler=ContextAssemblyService(
            memory_repository=new_session_repo,
            account_memory_service=AccountMemoryService(repository=failing_account_repo),
        ),
        graph=_Graph(),
    )
    new_res = await new_svc.handle_turn(
        user_context=_user_context(),
        auth_token="jwt",
        conversation_id="conv-1",
        request_id="req-2",
        message_text="Hi",
    )
    assert new_res.outcome == "executed"
    assert new_session_repo.statuses == ["running", "completed"]
    assert seen_inputs[0].account_preferences == ()


def test_production_request_service_wires_account_memory_and_allows_injection() -> None:
    class _Identity:
        async def resolve(self, token: str) -> TrustedUserContext:
            return _user_context()

    class _DummySessionFactory(async_sessionmaker[AsyncSession]):
        def __init__(self) -> None:
            pass

    class _DummyChatModel:
        def with_structured_output(self, schema, **kwargs):
            return object()

    svc = build_production_request_service(
        identity_resolver=_Identity(),
        session_factory=_DummySessionFactory(),
        chat_model=_DummyChatModel(),  # type: ignore[arg-type]
    )
    assembler = svc._session_orchestrator._context_assembler  # type: ignore[attr-defined]
    assert isinstance(assembler._account_memory, AccountMemoryService)
    assert isinstance(assembler._account_memory._repository, PostgresAccountMemoryRepository)

    custom_account_svc = AccountMemoryService(repository=_FakeAccountRepo())
    svc2 = build_production_request_service(
        identity_resolver=_Identity(),
        session_factory=_DummySessionFactory(),
        chat_model=_DummyChatModel(),  # type: ignore[arg-type]
        account_memory_service=custom_account_svc,
    )
    assembler2 = svc2._session_orchestrator._context_assembler  # type: ignore[attr-defined]
    assert assembler2._account_memory is custom_account_svc
