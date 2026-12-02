"""Production composition root and lifecycle management for support-agent-orchestrator."""

from __future__ import annotations

import shlex
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.graph.workflow import OrchestrationGraph, build_orchestration_graph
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


class MCPConfigurationError(ValueError):
    """Raised when the production MCP connection cannot be configured (never holds secrets)."""


def build_mcp_client_config(settings: Settings) -> MCPClientConfig:
    """Build the stdio MCP client configuration from centralized Settings."""
    if not isinstance(settings, Settings):
        raise TypeError("build_mcp_client_config requires a Settings instance")

    command = (settings.mcp_server_command or "").strip()
    if not command:
        raise MCPConfigurationError(
            "MCP_SERVER_COMMAND must be configured before starting the production MCP client."
        )

    return MCPClientConfig(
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

    triage_gen = LangChainSpecialistGenerator(specialist="triage", chat_model=shared_model)
    knowledge_gen = LangChainSpecialistGenerator(specialist="knowledge", chat_model=shared_model)
    billing_gen = LangChainSpecialistGenerator(specialist="billing", chat_model=shared_model)

    dispatcher = SpecialistTaskDispatcher(
        triage=triage_gen,
        knowledge=knowledge_gen,
        billing=billing_gen,
        mcp_client=mcp_client,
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
        ),
        dag_scheduler=DagScheduler(dispatcher, settings=resolved_settings),
        result_aggregator=AggregationService(),
        response_synthesizer=LangChainResponseSynthesizer(chat_model=shared_model),
    )


@asynccontextmanager
async def production_orchestration_lifespan(
    *,
    mcp_config: MCPClientConfig | None = None,
    settings: Settings | None = None,
    model_factory: ChatModelFactory | None = None,
    chat_model: BaseChatModel | None = None,
    mcp_client: ProductionMCPClient | None = None,
) -> AsyncIterator[OrchestrationGraph]:
    """Manage ProductionMCPClient lifecycle around the production orchestration graph."""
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
        yield build_production_orchestration_graph(
            settings=settings,
            model_factory=model_factory,
            chat_model=chat_model,
            mcp_client=connected_client,
        )
