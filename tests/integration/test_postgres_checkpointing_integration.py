"""PostgreSQL integration tests for LangGraph checkpointing & execution recovery."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import delete, text, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.acceptance import InboundRequest, TrustedRequestScope
from support_agent_orchestrator.domain.checkpointing import derive_thread_id
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import PlanProposal
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.acceptance import PostgresAtomicRequestAcceptor
from support_agent_orchestrator.infrastructure.acceptance_tables import (
    executions,
    idempotency_records,
    session_messages,
)
from support_agent_orchestrator.infrastructure.checkpointing import postgres_checkpointer_lifespan
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.memory import StaleLeaseError
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter
from tests.pg_safety import (
    UnsafeTestDatabaseError,
    cleanup_checkpoints_for_threads,
    validate_test_database_url,
)

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
ORG_A_ID = UUID("11111111-1111-1111-1111-111111111111")
ORG_B_ID = UUID("22222222-2222-2222-2222-222222222222")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="TEST_DATABASE_URL is not configured for PostgreSQL integration tests",
)


@pytest_asyncio.fixture
async def pg_env() -> AsyncIterator[
    tuple[
        async_sessionmaker[AsyncSession], RequestAcceptanceService, PostgresSessionMemoryRepository
    ]
]:
    try:
        safe_url = validate_test_database_url(TEST_DATABASE_URL)
    except UnsafeTestDatabaseError as exc:
        pytest.fail(str(exc))

    engine: AsyncEngine = create_async_engine(
        safe_url,
        pool_pre_ping=True,
        connect_args={"server_settings": {"search_path": "orchestrator"}},
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    acceptor = RequestAcceptanceService(PostgresAtomicRequestAcceptor(session_factory))
    repo = PostgresSessionMemoryRepository(session_factory)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        yield session_factory, acceptor, repo
    finally:
        await engine.dispose()


def _user_context(org_id: UUID) -> TrustedUserContext:
    return TrustedUserContext(
        id=ALICE_ID,
        email="alice@orga.com",
        full_name="Alice Admin",
        org_id=org_id,
        customer_id=None,
        role="Org_Admin",
        permissions=("*",),
        authorized_kb_tiers=("public",),
    )


async def _cleanup_conversation(
    session_factory: async_sessionmaker[AsyncSession],
    conv_id: str,
) -> None:
    async with session_factory() as session:
        async with session.begin():
            await session.execute(
                delete(idempotency_records).where(idempotency_records.c.conversation_id == conv_id)
            )
            await session.execute(
                delete(session_messages).where(session_messages.c.conversation_id == conv_id)
            )
            await session.execute(delete(executions).where(executions.c.conversation_id == conv_id))


async def test_postgres_checkpointer_persists_and_restores_across_instances(
    pg_env: tuple[
        async_sessionmaker[AsyncSession], RequestAcceptanceService, PostgresSessionMemoryRepository
    ],
) -> None:
    assert TEST_DATABASE_URL is not None
    session_factory, _, _ = pg_env

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="conversational", intent="general_support", requested_outcomes=("greet",)
            )

    class _Router(SupervisorRouter):
        async def route(self, messages) -> str:
            return "triage"

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="clarification_required", clarification_question="?")

    class _Gen(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> str:
            return "Checkpoint reply"

    gen = _Gen()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen)
    conv_id = f"ckpt-conv-{uuid4()}"
    scope_a = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    scope_b = TrustedRequestScope(org_id=ORG_B_ID, user_id=ALICE_ID, conversation_id=conv_id)
    thread_a = derive_thread_id(scope_a)
    thread_b = derive_thread_id(scope_b)

    try:
        async with postgres_checkpointer_lifespan(database_url=TEST_DATABASE_URL) as saver1:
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
                checkpointer=saver1,
            )
            await graph.ainvoke(
                create_internal_graph_input(
                    user_context=_user_context(ORG_A_ID),
                    messages=[HumanMessage(content="Hello")],
                    thread_id=thread_a,
                )
            )

        # Verify tables exist in orchestrator schema and a new checkpointer instance restores state
        async with session_factory() as session:
            for tbl in (
                "checkpoint_migrations",
                "checkpoints",
                "checkpoint_blobs",
                "checkpoint_writes",
            ):
                exists = await session.scalar(text(f"SELECT to_regclass('orchestrator.{tbl}')"))
                assert exists is not None

        async with postgres_checkpointer_lifespan(
            database_url=TEST_DATABASE_URL, setup=False
        ) as saver2:
            restored_a = await saver2.aget_tuple({"configurable": {"thread_id": thread_a}})
            restored_b = await saver2.aget_tuple({"configurable": {"thread_id": thread_b}})
            assert restored_a is not None
            assert (
                restored_a.checkpoint["channel_values"]["messages"][-1].content
                == "Checkpoint reply"
            )
            assert restored_b is None
    finally:
        await cleanup_checkpoints_for_threads(session_factory, [thread_a, thread_b])


async def test_execution_recovery_respects_active_lease_and_unblocks_abandoned_runs(
    pg_env: tuple[
        async_sessionmaker[AsyncSession], RequestAcceptanceService, PostgresSessionMemoryRepository
    ],
) -> None:
    session_factory, acceptor, repo = pg_env
    conv_id = f"rec-conv-{uuid4()}"
    scope = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    try:
        acc = await acceptor.accept(
            InboundRequest(scope=scope, request_id="req-1", message="Hello")
        )
        owner_a = await repo.mark_running(
            execution_id=acc.execution_id, scope=scope, lease_ttl_seconds=60.0
        )

        # Missing or None lease_owner cannot mutate a leased execution
        with pytest.raises(StaleLeaseError):
            await repo.complete_turn(execution_id=acc.execution_id, scope=scope, content="Bypass")
        with pytest.raises(StaleLeaseError):
            await repo.complete_turn(
                execution_id=acc.execution_id, scope=scope, content="Bypass", lease_owner=None
            )
        with pytest.raises(StaleLeaseError):
            await repo.mark_failed(execution_id=acc.execution_id, scope=scope)
        with pytest.raises(StaleLeaseError):
            await repo.mark_cancelled(execution_id=acc.execution_id, scope=scope, lease_owner=None)

        # Active lease must not be marked failed
        active_rec = await repo.recover_abandoned_execution(
            execution_id=acc.execution_id, scope=scope, has_checkpoint=False
        )
        assert active_rec.outcome == "still_active"

        # Expire lease using DB time to simulate crashed worker
        async with session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(executions)
                    .where(executions.c.execution_id == acc.execution_id)
                    .values(lease_expires_at=text("NOW() - interval '10 seconds'"))
                )

        # Even before recovery runs, Worker A's expired lease cannot complete_turn
        with pytest.raises(StaleLeaseError):
            await repo.complete_turn(
                execution_id=acc.execution_id,
                scope=scope,
                content="Expired commit",
                lease_owner=owner_a,
            )

        # Two competing recovery attempts: exactly one claims, the other sees still_active
        repo2 = PostgresSessionMemoryRepository(session_factory)
        rec_a, rec_b = await asyncio.gather(
            repo.recover_abandoned_execution(
                execution_id=acc.execution_id, scope=scope, has_checkpoint=True
            ),
            repo2.recover_abandoned_execution(
                execution_id=acc.execution_id, scope=scope, has_checkpoint=True
            ),
        )
        outcomes = sorted([rec_a.outcome, rec_b.outcome])
        assert outcomes == ["checkpoint_available", "still_active"]
        winner = rec_a if rec_a.outcome == "checkpoint_available" else rec_b
        assert winner.lease_owner is not None
        assert winner.lease_owner != owner_a

        # Winner can renew and complete using its new lease_owner
        await repo2.renew_lease(
            execution_id=acc.execution_id,
            scope=scope,
            lease_owner=winner.lease_owner,
            lease_ttl_seconds=30.0,
        )
        # Worker A cannot complete, fail, or cancel without token or with old token
        for bad_owner in (None, owner_a, "exec:wrong"):
            with pytest.raises(StaleLeaseError):
                await repo.complete_turn(
                    execution_id=acc.execution_id,
                    scope=scope,
                    content="Stale reply",
                    lease_owner=bad_owner,
                )
            with pytest.raises(StaleLeaseError):
                await repo.mark_failed(
                    execution_id=acc.execution_id,
                    scope=scope,
                    lease_owner=bad_owner,
                )
            with pytest.raises(StaleLeaseError):
                await repo.mark_cancelled(
                    execution_id=acc.execution_id,
                    scope=scope,
                    lease_owner=bad_owner,
                )
        await repo2.complete_turn(
            execution_id=acc.execution_id,
            scope=scope,
            content="Recovered reply",
            lease_owner=winner.lease_owner,
        )
        assert (
            await repo2.get_execution_status(execution_id=acc.execution_id, scope=scope)
            == "completed"
        )
        async with session_factory() as session:
            ai_count = await session.scalar(
                text(
                    "SELECT count(*) FROM orchestrator.session_messages "
                    "WHERE execution_id = :eid AND role = 'ai'"
                ),
                {"eid": acc.execution_id},
            )
            assert ai_count == 1

        # Idempotency preserved and new turn accepted
        dup = await acceptor.accept(
            InboundRequest(scope=scope, request_id="req-1", message="Hello")
        )
        assert dup.duplicate is True
        acc2 = await acceptor.accept(
            InboundRequest(scope=scope, request_id="req-2", message="Next turn")
        )
        assert acc2.duplicate is False

        # Without checkpoint on an expired run, mark_failed unblocks conversation
        await repo.mark_running(execution_id=acc2.execution_id, scope=scope, lease_ttl_seconds=60.0)
        async with session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(executions)
                    .where(executions.c.execution_id == acc2.execution_id)
                    .values(lease_expires_at=text("NOW() - interval '10 seconds'"))
                )
        no_ckpt_rec = await repo.recover_abandoned_execution(
            execution_id=acc2.execution_id, scope=scope, has_checkpoint=False
        )
        assert no_ckpt_rec.outcome == "marked_failed"
        assert (
            await repo.get_execution_status(execution_id=acc2.execution_id, scope=scope) == "failed"
        )
    finally:
        await _cleanup_conversation(session_factory, conv_id)


async def test_postgres_graph_instance_resumes_from_interrupted_checkpoint(
    pg_env: tuple[
        async_sessionmaker[AsyncSession], RequestAcceptanceService, PostgresSessionMemoryRepository
    ],
) -> None:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    from support_agent_orchestrator.application.request_analysis import AnalyzedRequest
    from support_agent_orchestrator.domain.state import AgentState
    from support_agent_orchestrator.graph.workflow import OrchestrationGraph

    assert TEST_DATABASE_URL is not None
    conv_id = f"pg-resume-{uuid4()}"
    scope = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    thread_id = derive_thread_id(scope)
    executed: list[str] = []

    class _TestState(AgentState):
        analyzed_request: object
        planning_result: object

    def _build_test_graph(saver):
        def n1(state: _TestState):
            executed.append("n1")
            return {"active_agent": "billing"}

        def n2(state: _TestState):
            executed.append("n2")
            val = interrupt({"action": "approve"})
            return {"messages": [AIMessage(content=f"Approved:{val}")]}

        sg = StateGraph(_TestState)
        sg.add_node("n1", n1)
        sg.add_node("n2", n2)
        sg.add_edge(START, "n1")
        sg.add_edge("n1", "n2")
        sg.add_edge("n2", END)
        return sg.compile(checkpointer=saver)

    try:
        async with postgres_checkpointer_lifespan(database_url=TEST_DATABASE_URL) as saver1:
            c1 = _build_test_graph(saver1)
            await c1.ainvoke(
                {
                    "messages": [HumanMessage(content="Refund")],
                    "user_context": _user_context(ORG_A_ID),
                    "active_agent": None,
                    "approval_status": "not_required",
                    "analyzed_request": AnalyzedRequest(
                        request=RequestAnalysisInput(current_request="Refund"),
                        analysis=RequestAnalysis(
                            mode="quick", intent="billing", requested_outcomes=("refund",)
                        ),
                    ),
                    "planning_result": None,
                },
                config={"configurable": {"thread_id": thread_id}},
            )
        assert executed == ["n1", "n2"]

        async with postgres_checkpointer_lifespan(
            database_url=TEST_DATABASE_URL, setup=False
        ) as saver2:
            g2 = OrchestrationGraph(_build_test_graph(saver2), has_checkpointer=True)
            snap = await g2.aget_state(thread_id=thread_id)
            assert snap.next == ("n2",)
            resumed = await g2.aresume(thread_id=thread_id, resume_value="ok")
            assert resumed.state["messages"][-1].content == "Approved:ok"
            assert executed == ["n1", "n2", "n2"]
    finally:
        await cleanup_checkpoints_for_threads(pg_env[0], [thread_id])
