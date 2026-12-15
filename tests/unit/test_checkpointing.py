"""Unit tests for PostgreSQL checkpointer config, thread identity, and sensitive-data safety."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.checkpointing import (
    ThreadScopeMismatchError,
    derive_thread_id,
    validate_thread_id_for_scope,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import PlanProposal
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.checkpointing import (
    CheckpointerConfigurationError,
    create_checkpoint_pool,
    normalize_postgres_checkpoint_dsn,
)
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.memory import SessionMemoryRepository
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
ORG_B = UUID("22222222-2222-2222-2222-222222222222")
USER_A = UUID("aaaaaaa1-1111-1111-1111-111111111111")
USER_B = UUID("bbbbbbb1-1111-1111-1111-111111111111")


def _user_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=USER_A,
        email="alice@orga.com",
        full_name="Alice Admin",
        org_id=ORG_A,
        customer_id=None,
        role="Org_Admin",
        permissions=("*",),
        authorized_kb_tiers=("public",),
    )


def test_normalize_postgres_checkpoint_dsn_validation() -> None:
    dsn = normalize_postgres_checkpoint_dsn(
        "postgresql+asyncpg://orchestrator_user:secret@localhost:5433/orchestrator_db"
    )
    assert dsn.startswith("postgresql://")
    assert dsn.endswith("/orchestrator_db")

    test_dsn = normalize_postgres_checkpoint_dsn(
        "postgresql+asyncpg://orchestrator_user:secret@localhost:5433/orchestrator_test_db"
    )
    assert test_dsn.endswith("/orchestrator_test_db")

    for bad in (
        "",
        "sqlite:///tmp/test.db",
        "postgresql+asyncpg://user:pass@localhost:5433/support_ai_db",
        "not-a-url",
    ):
        with pytest.raises(CheckpointerConfigurationError):
            normalize_postgres_checkpoint_dsn(bad)


def test_create_checkpoint_pool_pins_orchestrator_search_path() -> None:
    pool = create_checkpoint_pool(
        "postgresql+asyncpg://orchestrator_user:secret@localhost:5433/orchestrator_test_db",
        min_size=1,
        max_size=3,
    )
    assert pool.kwargs["options"] == "-c search_path=orchestrator"
    assert pool.kwargs["autocommit"] is True

    with pytest.raises(ValueError):
        create_checkpoint_pool(
            "postgresql+asyncpg://orchestrator_user:secret@localhost:5433/orchestrator_test_db",
            min_size=0,
        )


def test_thread_id_determinism_isolation_and_validation() -> None:
    s1 = TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-1")
    s1_again = TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-1")
    s_diff_org = TrustedRequestScope(org_id=ORG_B, user_id=USER_A, conversation_id="conv-1")
    s_diff_user = TrustedRequestScope(org_id=ORG_A, user_id=USER_B, conversation_id="conv-1")
    s_diff_conv = TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-2")

    t1 = derive_thread_id(s1)
    assert t1 == derive_thread_id(s1_again)
    assert (
        len(
            {
                t1,
                derive_thread_id(s_diff_org),
                derive_thread_id(s_diff_user),
                derive_thread_id(s_diff_conv),
            }
        )
        == 4
    )
    assert str(ORG_A) not in t1
    assert str(USER_A) not in t1
    assert "conv-1" not in t1

    assert validate_thread_id_for_scope(t1, s1) == t1
    with pytest.raises(ThreadScopeMismatchError):
        validate_thread_id_for_scope(t1, s_diff_org)
    with pytest.raises(ThreadScopeMismatchError):
        validate_thread_id_for_scope("", s1)


async def test_graph_with_checkpointer_requires_thread_id_and_excludes_secrets() -> None:
    class _Analyzer(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="conversational",
                intent="general_support",
                requested_outcomes=("greet",),
            )

    class _Router(SupervisorRouter):
        async def route(self, messages) -> str:
            return "triage"

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="clarification_required", clarification_question="?")

    class _Gen(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> str:
            return "Hello!"

    gen = _Gen()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen)
    saver = InMemorySaver()
    graph = build_orchestration_graph(
        router=_Router(),
        analyzer=_Analyzer(),
        planning_service=PlanningService(_Planner()),
        conversational_generator=gen,
        specialists=build_specialist_nodes(
            triage=gen, knowledge=gen, billing=gen, task_executor=dispatcher
        ),
        dag_scheduler=DagScheduler(dispatcher),
        result_aggregator=AggregationService(),
        checkpointer=saver,
    )

    # Missing thread_id fails closed when checkpointer is enabled
    missing_thread_input = create_internal_graph_input(
        user_context=_user_context(),
        messages=[HumanMessage(content="Hi")],
    )
    with pytest.raises(ValueError, match="thread_id"):
        await graph.ainvoke(missing_thread_input)

    # SessionOrchestrationService binds derived thread_id and keeps JWT out of checkpoint
    class _FakeSessionRepo(SessionMemoryRepository):
        async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def search_conversation_messages(
            self, scope, *, terms, limit=20, before_message_order=None
        ):
            return ()

        async def complete_turn(self, *, execution_id, scope, content):
            return None

        async def mark_running(self, *, execution_id, scope):
            return None

        async def mark_failed(self, *, execution_id, scope):
            return None

        async def mark_cancelled(self, *, execution_id, scope):
            return None

        async def get_assistant_response(self, *, execution_id, scope):
            return None

        async def get_execution_status(self, *, execution_id, scope):
            return None

    class _FakeAcceptor:
        async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
            return AtomicAcceptanceRecord(
                outcome="accepted",
                execution_id=uuid4(),
                message_id=uuid4(),
            )

    repo = _FakeSessionRepo()
    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_FakeAcceptor()),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
    )
    raw_jwt = "eyJhbGciOiJIUzI1NiJ9.sensitiveclaimspayload.signature1234567890"
    res = await svc.handle_turn(
        user_context=_user_context(),
        auth_token=raw_jwt,
        conversation_id="conv-1",
        request_id="req-1",
        message_text=f"Hi Bearer {raw_jwt}",
    )
    assert res.outcome == "executed"

    scope = TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-1")
    thread_id = derive_thread_id(scope)
    ckpt = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
    assert ckpt is not None
    serialized = json.dumps(ckpt.checkpoint, default=str) + json.dumps(ckpt.metadata, default=str)
    assert raw_jwt not in serialized
    assert "sensitiveclaimspayload" not in serialized
    assert "eyJhbGciOiJIUzI1NiJ9" not in serialized
    assert isinstance(ckpt.checkpoint["channel_values"]["messages"][-1], AIMessage)


async def test_session_orchestration_recover_abandoned_turn_and_graph_resume() -> None:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    from support_agent_orchestrator.application.request_analysis import AnalyzedRequest
    from support_agent_orchestrator.domain.state import AgentState
    from support_agent_orchestrator.graph.workflow import OrchestrationGraph
    from support_agent_orchestrator.ports.memory import ExecutionRecoveryResult

    saver = InMemorySaver()
    calls: list[str] = []

    class _TestState(AgentState):
        analyzed_request: object
        planning_result: object

    def step_one(state: _TestState) -> dict[str, object]:
        calls.append("step_one")
        return {"active_agent": "triage"}

    def step_two(state: _TestState) -> dict[str, object]:
        calls.append("step_two")
        decision = interrupt({"need": "confirm"})
        return {"messages": [AIMessage(content=f"Resumed:{decision}")]}

    sg = StateGraph(_TestState)
    sg.add_node("step_one", step_one)
    sg.add_node("step_two", step_two)
    sg.add_edge(START, "step_one")
    sg.add_edge("step_one", "step_two")
    sg.add_edge("step_two", END)

    compiled = sg.compile(checkpointer=saver)
    scope = TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-resume")
    thread_id = derive_thread_id(scope)

    graph1 = OrchestrationGraph(compiled, has_checkpointer=True)
    await compiled.ainvoke(
        {
            "messages": [HumanMessage(content="Start")],
            "user_context": _user_context(),
            "active_agent": None,
            "approval_status": "not_required",
            "analyzed_request": AnalyzedRequest(
                request=RequestAnalysisInput(current_request="Start"),
                analysis=RequestAnalysis(
                    mode="quick", intent="general_support", requested_outcomes=("x",)
                ),
            ),
            "planning_result": None,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    assert calls == ["step_one", "step_two"]

    # New OrchestrationGraph instance with same saver resumes without re-running step_one
    graph2 = OrchestrationGraph(compiled, has_checkpointer=True)
    snap = await graph2.aget_state(thread_id=thread_id)
    assert snap.next == ("step_two",)
    resumed = await graph2.aresume(thread_id=thread_id, resume_value="yes")
    assert resumed.state["messages"][-1].content == "Resumed:yes"
    assert calls == ["step_one", "step_two", "step_two"]

    # SessionOrchestrationService.recover_abandoned_turn checks saver and delegates
    recorded: list[tuple[UUID, TrustedRequestScope, bool]] = []

    class _RecRepo(SessionMemoryRepository):
        async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def search_conversation_messages(
            self, scope, *, terms, limit=20, before_message_order=None
        ):
            return ()

        async def complete_turn(self, *, execution_id, scope, content, lease_owner=None):
            return None

        async def mark_running(
            self, *, execution_id, scope, lease_owner=None, lease_ttl_seconds=150.0
        ):
            return "owner-1"

        async def mark_failed(self, *, execution_id, scope, lease_owner=None):
            return None

        async def mark_cancelled(self, *, execution_id, scope, lease_owner=None):
            return None

        async def renew_lease(self, *, execution_id, scope, lease_owner, lease_ttl_seconds=150.0):
            return None

        async def get_assistant_response(self, *, execution_id, scope):
            return None

        async def get_execution_status(self, *, execution_id, scope):
            return None

        async def recover_abandoned_execution(
            self, *, execution_id, scope, has_checkpoint, lease_ttl_seconds=150.0
        ):
            recorded.append((execution_id, scope, has_checkpoint))
            return ExecutionRecoveryResult(
                outcome="checkpoint_available" if has_checkpoint else "marked_failed",
                execution_id=execution_id,
                lease_owner="recovery:1" if has_checkpoint else None,
                thread_id=derive_thread_id(scope) if has_checkpoint else None,
            )

    class _Acc:
        async def accept(self, candidate):
            raise AssertionError("not called")

    exec_id = uuid4()
    repo = _RecRepo()
    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_Acc()),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph1,
    )
    rec = await svc.recover_abandoned_turn(
        user_context=_user_context(),
        conversation_id="conv-resume",
        execution_id=exec_id,
        checkpointer=saver,
    )
    assert rec.outcome == "checkpoint_available"
    assert rec.thread_id == thread_id
    assert recorded == [(exec_id, scope, True)]

    # resume_recovered_turn requires non-empty lease_owner and propagates it to complete_turn
    completed_leases: list[str | None] = []

    class _ResumeRepo(_RecRepo):
        async def complete_turn(self, *, execution_id, scope, content, lease_owner=None):
            completed_leases.append(lease_owner)

    svc2 = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_Acc()),
        memory_repository=_ResumeRepo(),
        context_assembler=ContextAssemblyService(memory_repository=_ResumeRepo()),
        graph=graph2,
    )
    with pytest.raises(ValueError, match="lease_owner"):
        await svc2.resume_recovered_turn(
            user_context=_user_context(),
            conversation_id="conv-resume",
            execution_id=exec_id,
            lease_owner="",
            auth_token="jwt",
        )

    # Re-interrupt a new thread to test resume_recovered_turn end-to-end
    scope_res = TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-resume-2")
    tid_res = derive_thread_id(scope_res)
    await compiled.ainvoke(
        {
            "messages": [HumanMessage(content="Start2")],
            "user_context": _user_context(),
            "active_agent": None,
            "approval_status": "not_required",
            "analyzed_request": AnalyzedRequest(
                request=RequestAnalysisInput(current_request="Start2"),
                analysis=RequestAnalysis(
                    mode="quick", intent="general_support", requested_outcomes=("x",)
                ),
            ),
            "planning_result": None,
        },
        config={"configurable": {"thread_id": tid_res}},
    )
    res_turn = await svc2.resume_recovered_turn(
        user_context=_user_context(),
        conversation_id="conv-resume-2",
        execution_id=exec_id,
        lease_owner="recovery:unique-token",
        auth_token="jwt",
        resume_value="confirmed",
    )
    assert res_turn.response_text == "Resumed:confirmed"
    assert completed_leases == ["recovery:unique-token"]


async def test_multi_turn_checkpoint_no_duplication_and_isolation() -> None:
    from datetime import UTC, datetime

    from langgraph.graph import END, START, StateGraph

    from support_agent_orchestrator.application.request_analysis import AnalyzedRequest
    from support_agent_orchestrator.domain.memory import PersistedSessionMessage
    from support_agent_orchestrator.domain.state import AgentState
    from support_agent_orchestrator.graph.workflow import OrchestrationGraph

    saver = InMemorySaver()
    seen_input_counts: list[int] = []

    class _MultiTurnState(AgentState):
        analyzed_request: object
        planning_result: object

    def responder(state: _MultiTurnState) -> dict[str, object]:
        seen_input_counts.append(len(state["messages"]))
        last_human = state["messages"][-1]
        return {
            "analyzed_request": AnalyzedRequest(
                request=RequestAnalysisInput(current_request=str(last_human.content)),
                analysis=RequestAnalysis(
                    mode="quick", intent="general_support", requested_outcomes=("reply",)
                ),
            ),
            "planning_result": None,
            "messages": [AIMessage(content=f"Reply:{last_human.content}")],
        }

    def _build_graph() -> OrchestrationGraph:
        sg = StateGraph(_MultiTurnState)
        sg.add_node("responder", responder)
        sg.add_edge(START, "responder")
        sg.add_edge("responder", END)
        return OrchestrationGraph(sg.compile(checkpointer=saver), has_checkpointer=True)

    class _MultiAcceptor:
        def __init__(self) -> None:
            self.counter = 0
            self.repo: _MultiMemoryRepo | None = None

        async def accept(self, candidate):
            self.counter += 1
            msg_id = UUID(f"00000000-0000-0000-0000-{self.counter:012d}")
            exec_id = UUID(f"10000000-0000-0000-0000-{self.counter:012d}")
            if self.repo is not None:
                self.repo.append_message(
                    candidate.request.scope.conversation_id,
                    PersistedSessionMessage(
                        message_id=msg_id,
                        role="human",
                        content=candidate.request.message,
                        message_order=self.counter * 2 - 1,
                        created_at=datetime.now(UTC),
                    ),
                )
            return AtomicAcceptanceRecord(
                outcome="accepted",
                execution_id=exec_id,
                message_id=msg_id,
            )

    class _MultiMemoryRepo(SessionMemoryRepository):
        def __init__(self) -> None:
            self.by_conv: dict[str, list[PersistedSessionMessage]] = {}
            self.ai_counter = 0

        def append_message(self, conv_id: str, msg: PersistedSessionMessage) -> None:
            self.by_conv.setdefault(conv_id, []).append(msg)

        async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
            msgs = [
                m
                for m in self.by_conv.get(scope.conversation_id, [])
                if exclude_message_id is None or m.message_id != exclude_message_id
            ]
            return tuple(msgs[-limit:])

        async def search_conversation_messages(
            self, scope, *, terms, limit=20, before_message_order=None
        ):
            return ()

        async def complete_turn(
            self, *, execution_id, scope, content, expected_status="running", lease_owner=None
        ):
            self.ai_counter += 1
            self.append_message(
                scope.conversation_id,
                PersistedSessionMessage(
                    message_id=UUID(f"20000000-0000-0000-0000-{self.ai_counter:012d}"),
                    role="ai",
                    content=content,
                    message_order=len(self.by_conv.get(scope.conversation_id, [])) + 1,
                    created_at=datetime.now(UTC),
                ),
            )

        async def mark_running(
            self, *, execution_id, scope, lease_duration_seconds=150.0, lease_owner=None
        ):
            return lease_owner or "lease-1"

        async def renew_lease(
            self, *, execution_id, scope, lease_owner, lease_duration_seconds=150.0
        ):
            return True

        async def recover_abandoned_execution(
            self,
            *,
            execution_id,
            scope,
            checkpoint_available,
            lease_duration_seconds=150.0,
            recovery_owner=None,
        ):
            raise NotImplementedError

        async def mark_failed(self, *, execution_id, scope, lease_owner=None):
            pass

        async def mark_cancelled(self, *, execution_id, scope, lease_owner=None):
            pass

        async def mark_waiting_for_approval(self, *, execution_id, scope, lease_owner=None):
            pass

        async def claim_waiting_for_approval(
            self, *, execution_id, scope, lease_duration_seconds=150.0, lease_owner=None
        ):
            return "claim"

        async def reclaim_expired_execution_for_approval(
            self, *, execution_id, scope, lease_duration_seconds=150.0, lease_owner=None
        ):
            return None

        async def get_execution_status(self, *, execution_id, scope):
            return "completed"

        async def get_assistant_response(self, *, execution_id, scope):
            return None

    repo = _MultiMemoryRepo()
    acceptor = _MultiAcceptor()
    acceptor.repo = repo

    def _make_svc() -> SessionOrchestrationService:
        return SessionOrchestrationService(
            acceptance_service=RequestAcceptanceService(acceptor),
            memory_repository=repo,
            context_assembler=ContextAssemblyService(memory_repository=repo),
            graph=_build_graph(),
        )

    svc1 = _make_svc()

    thread_a = derive_thread_id(
        TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-multi-A")
    )
    # Turn 1 initializes checkpoint state
    r1 = await svc1.handle_turn(
        user_context=_user_context(),
        conversation_id="conv-multi-A",
        request_id="req-1",
        message_text="Turn 1",
    )
    assert r1.response_text == "Reply:Turn 1"
    snap1 = await _build_graph().aget_state(thread_id=thread_a)
    turn1_human_id = snap1.values["messages"][0].id
    turn1_ai_id = snap1.values["messages"][1].id

    # Turn 2 appends only Turn 2 human + AI
    r2 = await svc1.handle_turn(
        user_context=_user_context(),
        conversation_id="conv-multi-A",
        request_id="req-2",
        message_text="Turn 2",
    )
    assert r2.response_text == "Reply:Turn 2"

    # Simulated worker restart: fresh service + compiled graph sharing same saver
    svc2 = _make_svc()
    r3 = await svc2.handle_turn(
        user_context=_user_context(),
        conversation_id="conv-multi-A",
        request_id="req-3",
        message_text="Turn 3",
    )
    assert r3.response_text == "Reply:Turn 3"

    # Graph saw exactly 1, 3, 5 messages on turns 1, 2, 3 (no duplication!)
    assert seen_input_counts == [1, 3, 5]

    snap_a = await _build_graph().aget_state(thread_id=thread_a)
    msgs_a = snap_a.values["messages"]
    assert [m.content for m in msgs_a] == [
        "Turn 1",
        "Reply:Turn 1",
        "Turn 2",
        "Reply:Turn 2",
        "Turn 3",
        "Reply:Turn 3",
    ]
    # Existing checkpointed message IDs remain stable across turns
    assert msgs_a[0].id == turn1_human_id
    assert msgs_a[1].id == turn1_ai_id
    assert len({m.id for m in msgs_a}) == 6

    # Separate conversation stays isolated
    r_b = await svc2.handle_turn(
        user_context=_user_context(),
        conversation_id="conv-multi-B",
        request_id="req-b1",
        message_text="Other conv",
    )
    assert r_b.response_text == "Reply:Other conv"
    thread_b = derive_thread_id(
        TrustedRequestScope(org_id=ORG_A, user_id=USER_A, conversation_id="conv-multi-B")
    )
    snap_b = await _build_graph().aget_state(thread_id=thread_b)
    assert [m.content for m in snap_b.values["messages"]] == ["Other conv", "Reply:Other conv"]
    assert len((await _build_graph().aget_state(thread_id=thread_a)).values["messages"]) == 6
