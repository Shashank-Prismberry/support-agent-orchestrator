"""Production composition root and lifecycle management for support-agent-orchestrator."""

from __future__ import annotations

import shlex
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.account_memory import AccountMemoryService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.escalation import EscalationHandoffService
from support_agent_orchestrator.application.hitl_decisions import HitlDecisionCoordinator
from support_agent_orchestrator.application.ingress import AuthenticatedRequestService
from support_agent_orchestrator.application.knowledge import KnowledgeRetrievalService
from support_agent_orchestrator.application.pagination_router import ConversationalPaginationRouter
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.application.worker import (
    HitlDecisionStreamProcessor,
    RedisChatJobProcessor,
    RedisChatWorker,
    build_process_consumer_id,
)
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.graph.workflow import OrchestrationGraph, build_orchestration_graph
from support_agent_orchestrator.infrastructure.acceptance import PostgresAtomicRequestAcceptor
from support_agent_orchestrator.infrastructure.account_memory import PostgresAccountMemoryRepository
from support_agent_orchestrator.infrastructure.adapters.backend_client import (
    HttpRefundApprovalClient,
    create_backend_http_client,
)
from support_agent_orchestrator.infrastructure.adapters.conversational_generator import (
    LangChainConversationalGenerator,
)
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    LangChainExecutionPlanner,
)
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.mcp_client import (
    MCPClientConfig,
    ProductionMCPClient,
)
from support_agent_orchestrator.infrastructure.adapters.rag_client import HttpKnowledgeRetriever
from support_agent_orchestrator.infrastructure.adapters.redis_streams import (
    RedisStreamsAdapter,
    create_redis_client,
)
from support_agent_orchestrator.infrastructure.adapters.request_analyzer import (
    LangChainRequestAnalyzer,
)
from support_agent_orchestrator.infrastructure.adapters.response_synthesizer import (
    LangChainResponseSynthesizer,
)
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    LangChainSpecialistGenerator,
)
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    LangChainSupervisorRouter,
)
from support_agent_orchestrator.infrastructure.checkpointing import postgres_checkpointer_lifespan
from support_agent_orchestrator.infrastructure.database import (
    create_database_engine,
    create_session_factory,
)
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from support_agent_orchestrator.infrastructure.pagination_state import PostgresPaginationStateRepository
from support_agent_orchestrator.ports.approval import RefundApprovalClient
from support_agent_orchestrator.ports.identity import IdentityResolver


class MCPConfigurationError(ValueError):
    """Raised when the production MCP connection cannot be configured (never holds secrets)."""


def build_mcp_client_config(settings: Settings) -> MCPClientConfig:
    """Build v4.1 Streamable HTTP (or explicit local-dev STDIO) MCP client config."""
    if not isinstance(settings, Settings):
        raise TypeError("build_mcp_client_config requires a Settings instance")

    if settings.mcp_transport == "streamable_http":
        base_url = (settings.mcp_base_url or "").strip()
        if not base_url:
            raise MCPConfigurationError(
                "MCP_BASE_URL must be configured before starting the Streamable HTTP MCP client."
            )
        service_key = (
            settings.mcp_internal_service_key.get_secret_value().strip()
            if settings.mcp_internal_service_key is not None
            else ""
        )
        if not service_key:
            raise MCPConfigurationError(
                "MCP_INTERNAL_SERVICE_KEY must be set to a non-empty secret for "
                "Streamable HTTP MCP authentication."
            )
        return MCPClientConfig(
            transport="streamable_http",
            base_url=base_url,
            internal_service_key=service_key,
            timeout_seconds=settings.mcp_timeout_seconds,
        )

    command = (settings.mcp_server_command or "").strip()
    if not command:
        raise MCPConfigurationError(
            "MCP_SERVER_COMMAND must be configured before starting the STDIO MCP client."
        )

    return MCPClientConfig(
        transport="stdio",
        command=command,
        args=tuple(shlex.split(settings.mcp_server_args)),
        cwd=(settings.mcp_server_cwd or "").strip() or None,
        timeout_seconds=settings.mcp_timeout_seconds,
    )


def build_production_orchestration_graph(
    *,
    settings: Settings | None = None,
    model_factory: ChatModelFactory | None = None,
    chat_model: BaseChatModel | None = None,
    mcp_client: Any = None,
    checkpointer: BaseCheckpointSaver | None = None,
    knowledge_service: KnowledgeRetrievalService | None = None,
    specialist_max_tool_steps: int = 1,
) -> OrchestrationGraph:
    """Wire all production Groq/LangChain adapters and MCP client into the orchestration graph.

    Exactly one chat model is constructed and shared by every LLM-powered component. Model
    construction is deferred to this call so importing this module never touches credentials.
    """
    resolved_settings = settings
    if chat_model is not None:
        shared_model = chat_model
    else:
        if resolved_settings is None:
            resolved_settings = Settings()  # type: ignore[call-arg]
        factory = model_factory or ChatModelFactory(resolved_settings)
        shared_model = factory.create_chat_model()

    resolved_knowledge_service = knowledge_service
    if (
        resolved_knowledge_service is None
        and resolved_settings is not None
        and (resolved_settings.rag_base_url or "").strip()
    ):
        resolved_knowledge_service = build_production_knowledge_service(resolved_settings)

    triage_gen = LangChainSpecialistGenerator(specialist="triage", chat_model=shared_model)
    knowledge_gen = LangChainSpecialistGenerator(specialist="knowledge", chat_model=shared_model)
    billing_gen = LangChainSpecialistGenerator(specialist="billing", chat_model=shared_model)

    dispatcher = SpecialistTaskDispatcher(
        triage=triage_gen,
        knowledge=knowledge_gen,
        billing=billing_gen,
        mcp_client=mcp_client,
        knowledge_service=resolved_knowledge_service,
    )

    return build_orchestration_graph(
        router=LangChainSupervisorRouter(chat_model=shared_model),
        analyzer=LangChainRequestAnalyzer(chat_model=shared_model),
        planning_service=PlanningService(LangChainExecutionPlanner(chat_model=shared_model)),
        conversational_generator=LangChainConversationalGenerator(chat_model=shared_model),
        specialists=build_specialist_nodes(
            triage=triage_gen,
            knowledge=knowledge_gen,
            billing=billing_gen,
            task_executor=dispatcher,
            knowledge_service=resolved_knowledge_service,
            max_tool_steps=specialist_max_tool_steps,
        ),
        dag_scheduler=DagScheduler(dispatcher, settings=resolved_settings),
        result_aggregator=AggregationService(),
        response_synthesizer=LangChainResponseSynthesizer(chat_model=shared_model),
        checkpointer=checkpointer,
    )


@asynccontextmanager
async def production_orchestration_lifespan(
    *,
    mcp_config: MCPClientConfig | None = None,
    settings: Settings | None = None,
    model_factory: ChatModelFactory | None = None,
    chat_model: BaseChatModel | None = None,
    mcp_client: ProductionMCPClient | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    knowledge_service: KnowledgeRetrievalService | None = None,
    enable_checkpointing: bool = True,
    setup_checkpointer: bool = True,
    specialist_max_tool_steps: int = 4,
) -> AsyncIterator[OrchestrationGraph]:
    """Manage ProductionMCPClient and PostgreSQL checkpointer lifecycles."""
    client = mcp_client
    if client is None:
        config = (
            mcp_config
            if mcp_config is not None
            else build_mcp_client_config(settings if settings is not None else Settings())  # type: ignore[call-arg]
        )
        client = ProductionMCPClient(config)

    async with client as connected_client:
        await connected_client.discover_tools()
        if checkpointer is not None or not enable_checkpointing:
            built_graph = build_production_orchestration_graph(
                settings=settings,
                model_factory=model_factory,
                chat_model=chat_model,
                mcp_client=connected_client,
                checkpointer=checkpointer,
                knowledge_service=knowledge_service,
                specialist_max_tool_steps=specialist_max_tool_steps,
            )
            setattr(built_graph, "_mcp_client", connected_client)
            yield built_graph
        else:
            async with postgres_checkpointer_lifespan(
                settings=settings,
                setup=setup_checkpointer,
            ) as pg_checkpointer:
                built_graph = build_production_orchestration_graph(
                    settings=settings,
                    model_factory=model_factory,
                    chat_model=chat_model,
                    mcp_client=connected_client,
                    checkpointer=pg_checkpointer,
                    knowledge_service=knowledge_service,
                    specialist_max_tool_steps=specialist_max_tool_steps,
                )
                setattr(built_graph, "_mcp_client", connected_client)
                yield built_graph


def build_production_request_service(
    *,
    identity_resolver: IdentityResolver,
    settings: Settings | None = None,
    graph: OrchestrationGraph | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    chat_model: BaseChatModel | None = None,
    mcp_client: Any = None,
    account_memory_service: AccountMemoryService | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    approval_client: RefundApprovalClient | None = None,
    knowledge_service: KnowledgeRetrievalService | None = None,
) -> AuthenticatedRequestService:
    """Wire AuthenticatedRequestService -> SessionOrchestrationService -> Postgres + Graph."""
    resolved_settings = settings or Settings()  # type: ignore[call-arg]
    resolved_graph = graph or build_production_orchestration_graph(
        settings=resolved_settings,
        chat_model=chat_model,
        mcp_client=mcp_client,
        checkpointer=checkpointer,
        knowledge_service=knowledge_service,
    )
    if session_factory is None:
        engine = create_database_engine(resolved_settings)
        resolved_session_factory = create_session_factory(engine)
    else:
        resolved_session_factory = session_factory

    acceptance_service = RequestAcceptanceService(
        PostgresAtomicRequestAcceptor(resolved_session_factory)
    )
    memory_repository = PostgresSessionMemoryRepository(resolved_session_factory)
    resolved_account_memory_service = account_memory_service or AccountMemoryService(
        repository=PostgresAccountMemoryRepository(resolved_session_factory)
    )
    context_assembler = ContextAssemblyService(
        memory_repository=memory_repository,
        account_memory_service=resolved_account_memory_service,
    )
    resolved_mcp = mcp_client or getattr(resolved_graph, "_mcp_client", None)
    pagination_router = (
        ConversationalPaginationRouter(
            mcp_client=resolved_mcp,
            state_repo=PostgresPaginationStateRepository(resolved_session_factory),
        )
        if resolved_mcp is not None
        else None
    )
    session_orchestrator = SessionOrchestrationService(
        acceptance_service=acceptance_service,
        memory_repository=memory_repository,
        context_assembler=context_assembler,
        graph=resolved_graph,
        approval_client=approval_client,
        pagination_router=pagination_router,
    )
    return AuthenticatedRequestService(
        identity_resolver=identity_resolver,
        graph=resolved_graph,
        session_orchestrator=session_orchestrator,
    )


def build_production_knowledge_service(settings: Settings) -> KnowledgeRetrievalService:
    """Wire KnowledgeRetrievalService to the separate external RAG HTTP retriever."""
    token = settings.rag_service_token.get_secret_value() if settings.rag_service_token else None
    retriever = HttpKnowledgeRetriever(
        base_url=settings.rag_base_url,
        service_token=token,
        timeout_seconds=settings.rag_timeout_seconds,
    )
    return KnowledgeRetrievalService(retriever)


@asynccontextmanager
async def production_worker_lifespan(
    *,
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
    mcp_client: ProductionMCPClient | None = None,
    redis_client: Any = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    knowledge_service: KnowledgeRetrievalService | None = None,
    approval_client: RefundApprovalClient | None = None,
    enable_checkpointing: bool = True,
    setup_checkpointer: bool = True,
) -> AsyncIterator[RedisChatWorker]:
    """Compose the v4.1 Redis Streams worker, Streamable HTTP MCP client, and PostgreSQL."""
    resolved_settings = settings or Settings()  # type: ignore[call-arg]
    resolved_settings.validate_production_worker_settings()
    assert resolved_settings.redis_url is not None

    resolved_redis = redis_client or create_redis_client(
        resolved_settings.redis_url.get_secret_value()
    )
    redis_transport = RedisStreamsAdapter(resolved_redis)

    engine = None
    if session_factory is None:
        engine = create_database_engine(resolved_settings)
        resolved_session_factory = create_session_factory(engine)
    else:
        resolved_session_factory = session_factory

    backend_http_client = None
    resolved_approval_client = approval_client
    if resolved_approval_client is None:
        backend_http_client = create_backend_http_client(resolved_settings)
        resolved_approval_client = HttpRefundApprovalClient(backend_http_client)

    client = mcp_client or ProductionMCPClient(build_mcp_client_config(resolved_settings))

    try:
        async with client as connected_mcp:
            await connected_mcp.discover_tools()
            async with production_orchestration_lifespan(
                settings=resolved_settings,
                chat_model=chat_model,
                mcp_client=connected_mcp,
                knowledge_service=knowledge_service,
                enable_checkpointing=enable_checkpointing,
                setup_checkpointer=setup_checkpointer,
            ) as graph:
                acceptance_service = RequestAcceptanceService(
                    PostgresAtomicRequestAcceptor(resolved_session_factory)
                )
                memory_repository = PostgresSessionMemoryRepository(resolved_session_factory)
                account_memory_service = AccountMemoryService(
                    repository=PostgresAccountMemoryRepository(resolved_session_factory)
                )
                context_assembler = ContextAssemblyService(
                    memory_repository=memory_repository,
                    account_memory_service=account_memory_service,
                )
                session_orchestrator = SessionOrchestrationService(
                    acceptance_service=acceptance_service,
                    memory_repository=memory_repository,
                    context_assembler=context_assembler,
                    graph=graph,
                    approval_client=resolved_approval_client,
                    pagination_router=ConversationalPaginationRouter(
                        mcp_client=connected_mcp,
                        state_repo=PostgresPaginationStateRepository(resolved_session_factory),
                    ),
                )
                escalation_service = EscalationHandoffService(connected_mcp)
                chat_consumer_id = build_process_consumer_id(
                    resolved_settings.redis_worker_id, role="chat"
                )
                hitl_consumer_id = build_process_consumer_id(
                    resolved_settings.redis_worker_id, role="hitl"
                )
                processor = RedisChatJobProcessor(
                    transport=redis_transport,
                    graph=graph,
                    session_orchestrator=session_orchestrator,
                    escalation_service=escalation_service,
                    stream_key=resolved_settings.redis_stream_key,
                    dlq_stream_key=resolved_settings.redis_dlq_stream_key,
                    consumer_group=resolved_settings.redis_consumer_group,
                    worker_id=chat_consumer_id,
                    max_delivery_attempts=resolved_settings.redis_max_delivery_attempts,
                    lock_ttl_seconds=resolved_settings.redis_job_lock_ttl_seconds,
                    lock_renew_interval_seconds=resolved_settings.redis_lock_renew_interval_seconds,
                    event_ttl_seconds=resolved_settings.redis_event_ttl_seconds,
                )
                hitl_coordinator = HitlDecisionCoordinator(
                    transport=redis_transport,
                    session_orchestrator=session_orchestrator,
                    job_processor=processor,
                    worker_id=hitl_consumer_id,
                    require_approval_expiry=True,
                )
                hitl_processor = HitlDecisionStreamProcessor(
                    transport=redis_transport,
                    coordinator=hitl_coordinator,
                    stream_key=resolved_settings.hitl_decisions_stream_key,
                    dlq_stream_key=resolved_settings.hitl_decisions_dlq_stream_key,
                    consumer_group=resolved_settings.hitl_decisions_consumer_group,
                    worker_id=hitl_consumer_id,
                    max_delivery_attempts=resolved_settings.redis_max_delivery_attempts,
                )
                yield RedisChatWorker(
                    transport=redis_transport,
                    processor=processor,
                    hitl_processor=hitl_processor,
                    stream_key=resolved_settings.redis_stream_key,
                    consumer_group=resolved_settings.redis_consumer_group,
                    read_count=resolved_settings.redis_read_count,
                    read_block_ms=resolved_settings.redis_read_block_ms,
                    reclaim_idle_ms=resolved_settings.redis_reclaim_idle_ms,
                    max_concurrency=resolved_settings.worker_max_concurrency,
                )
    finally:
        if backend_http_client is not None:
            await backend_http_client.aclose()
        if redis_client is None and hasattr(resolved_redis, "aclose"):
            await resolved_redis.aclose()
        if engine is not None:
            from support_agent_orchestrator.infrastructure.database import dispose_database_engine

            await dispose_database_engine(engine)
