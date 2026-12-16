"""PostgreSQL integration tests for AGT-3.1 HITL Refund Gate on orchestrator_test_db."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.checkpointing import derive_thread_id
from support_agent_orchestrator.domain.context import TrustedUserContext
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
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.memory import ExecutionTransitionError
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter
from tests.pg_safety import (
    UnsafeTestDatabaseError,
    cleanup_checkpoints_for_threads,
    validate_test_database_url,
)

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
ORG_A_ID = UUID("11111111-1111-1111-1111-111111111111")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
INVOICE_ID = UUID("769a2504-7c6c-5950-88f9-6382cfeafd12")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="TEST_DATABASE_URL is not configured for PostgreSQL integration tests",
)


@pytest_asyncio.fixture
async def pg_hitl() -> AsyncIterator[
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


def _alice() -> TrustedUserContext:
    return TrustedUserContext(
        id=ALICE_ID,
        email="alice@orga.com",
        full_name="Alice Admin",
        org_id=ORG_A_ID,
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


async def test_postgres_hitl_interrupt_concurrent_claim_and_resume(
    pg_hitl: tuple[
        async_sessionmaker[AsyncSession], RequestAcceptanceService, PostgresSessionMemoryRepository
    ],
) -> None:
    assert TEST_DATABASE_URL is not None
    session_factory, acceptor, repo = pg_hitl
    conv_id = f"pg-hitl-{uuid4()}"
    scope = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    thread_id = derive_thread_id(scope)

    class _MCP(MCPToolClient):
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, object]]] = []

        async def discover_tools(self):
            return ()

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, object] | None = None,
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ):
            args = dict(arguments or {})
            self.calls.append((name, args))

            class _Res:
                success = True
                is_error = False
                error = None
                data = {
                    "invoice_id": str(INVOICE_ID),
                    "amount": str(args.get("amount")),
                    "status": "refunded",
                }

            return _Res()

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(mode="quick", intent="billing", requested_outcomes=("refund",))

    class _Router(SupervisorRouter):
        async def route(self, messages) -> str:
            return "billing"

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="clarification_required", clarification_question="?")

    class _BillingGen(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> object:
            return {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": str(INVOICE_ID),
                    "amount": "250.00",
                    "reason": "Damaged unit",
                    "idempotency_key": f"idem-{conv_id}",
                },
            }

    mcp = _MCP()
    gen = _BillingGen()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen, mcp_client=mcp)

    try:
        # Process 1: interrupt and transition to waiting_for_approval (releasing lease)
        async with postgres_checkpointer_lifespan(database_url=TEST_DATABASE_URL) as saver1:
            g1 = build_orchestration_graph(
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
            svc1 = SessionOrchestrationService(
                acceptance_service=acceptor,
                memory_repository=repo,
                context_assembler=ContextAssemblyService(memory_repository=repo),
                graph=g1,
            )
            res1 = await svc1.handle_turn(
                user_context=_alice(),
                auth_token="jwt-alice",
                conversation_id=conv_id,
                request_id="req-1",
                message_text="Refund $250",
            )
            assert res1.outcome == "waiting_for_approval"
            assert res1.execution_id is not None
            assert mcp.calls == []

        # Lease was released while waiting for human approval
        async with session_factory() as session:
            row = (
                await session.execute(
                    select(executions.c.status, executions.c.lease_owner).where(
                        executions.c.execution_id == res1.execution_id
                    )
                )
            ).one()
            assert row.status == "waiting_for_approval"
            assert row.lease_owner is None

        # Two concurrent claim attempts: only one can win, the other fails
        repo2 = PostgresSessionMemoryRepository(session_factory)
        r1, r2 = await asyncio.gather(
            repo.claim_waiting_for_approval(execution_id=res1.execution_id, scope=scope),
            repo2.claim_waiting_for_approval(execution_id=res1.execution_id, scope=scope),
            return_exceptions=True,
        )
        assert sum(isinstance(x, str) for x in (r1, r2)) == 1
        assert sum(isinstance(x, ExecutionTransitionError) for x in (r1, r2)) == 1

        # Reset back to waiting_for_approval using the winning lease_owner so Process 2 can resume
        winner_owner = r1 if isinstance(r1, str) else r2
        assert isinstance(winner_owner, str)
        await repo.mark_waiting_for_approval(
            execution_id=res1.execution_id, scope=scope, lease_owner=winner_owner
        )

        # Process 2: new graph + checkpointer instance resumes and executes refund once
        secret_token = "1893456000.aaaaaaa1.hmacsig"
        async with postgres_checkpointer_lifespan(
            database_url=TEST_DATABASE_URL, setup=False
        ) as saver2:
            g2 = build_orchestration_graph(
                router=_Router(),
                analyzer=_Analyzer(),
                planning_service=PlanningService(_Planner()),
                conversational_generator=gen,
                specialists=build_specialist_nodes(
                    triage=gen, knowledge=gen, billing=gen, task_executor=dispatcher
                ),
                dag_scheduler=DagScheduler(dispatcher),
                result_aggregator=AggregationService(),
                checkpointer=saver2,
            )
            svc2 = SessionOrchestrationService(
                acceptance_service=acceptor,
                memory_repository=repo2,
                context_assembler=ContextAssemblyService(memory_repository=repo2),
                graph=g2,
            )
            res2 = await svc2.submit_refund_decision(
                user_context=_alice(),
                conversation_id=conv_id,
                execution_id=res1.execution_id,
                decision="approved",
                auth_token="jwt-alice",
                approval_token=secret_token,
            )
            assert res2.outcome == "executed"
            assert len(mcp.calls) == 1
            assert mcp.calls[0][1]["approval_token"] == secret_token

            ckpt = await saver2.aget_tuple({"configurable": {"thread_id": thread_id}})
            assert ckpt is not None
            serialized = json.dumps(ckpt.checkpoint, default=str) + json.dumps(
                ckpt.metadata, default=str
            )
            assert secret_token not in serialized
            assert "jwt-alice" not in serialized
    finally:
        await cleanup_checkpoints_for_threads(session_factory, [thread_id])
        await _cleanup_conversation(session_factory, conv_id)


async def test_postgres_hitl_cross_user_owner_scope_and_isolation(
    pg_hitl: tuple[
        async_sessionmaker[AsyncSession], RequestAcceptanceService, PostgresSessionMemoryRepository
    ],
) -> None:
    session_factory, acceptor, repo = pg_hitl
    conv_id = f"pg-hitl-cross-{uuid4().hex[:10]}"
    eve_id = UUID("eeeeeee1-1111-1111-1111-111111111111")
    org_b = UUID("22222222-2222-2222-2222-222222222222")
    eve_scope = TrustedRequestScope(org_id=ORG_A_ID, user_id=eve_id, conversation_id=conv_id)

    try:
        from support_agent_orchestrator.domain.acceptance import InboundRequest

        acc = await acceptor.accept(
            InboundRequest(scope=eve_scope, request_id="r-cross-1", message="Refund $250")
        )
        assert acc.execution_id is not None
        owner_lease = await repo.mark_running(execution_id=acc.execution_id, scope=eve_scope)
        await repo.mark_waiting_for_approval(
            execution_id=acc.execution_id,
            scope=eve_scope,
            lease_owner=owner_lease,
        )

        # Cross-tenant org cannot resolve waiting scope
        assert (
            await repo.resolve_waiting_execution_scope(
                execution_id=acc.execution_id,
                org_id=org_b,
                conversation_id=conv_id,
            )
            is None
        )

        # Same-org admin resolves the customer's owner scope (eve_id)
        resolved = await repo.resolve_waiting_execution_scope(
            execution_id=acc.execution_id,
            org_id=ORG_A_ID,
            conversation_id=conv_id,
        )
        assert resolved == eve_scope

        # Concurrent claims on resolved owner_scope allow only one winner
        claim1, claim2 = await asyncio.gather(
            repo.claim_waiting_for_approval(execution_id=acc.execution_id, scope=resolved),
            repo.claim_waiting_for_approval(execution_id=acc.execution_id, scope=resolved),
            return_exceptions=True,
        )
        winners = [r for r in (claim1, claim2) if isinstance(r, str)]
        losers = [r for r in (claim1, claim2) if isinstance(r, ExecutionTransitionError)]
        assert len(winners) == 1
        assert len(losers) == 1

        # Releasing claim returns execution to waiting_for_approval cleanly
        await repo.mark_waiting_for_approval(
            execution_id=acc.execution_id,
            scope=resolved,
            lease_owner=winners[0],
        )
        assert (
            await repo.get_execution_status(execution_id=acc.execution_id, scope=eve_scope)
            == "waiting_for_approval"
        )
    finally:
        await _cleanup_conversation(session_factory, conv_id)
