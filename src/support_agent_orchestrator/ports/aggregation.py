"""Provider-independent aggregation port and input models for DAG execution results."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from support_agent_orchestrator.domain.aggregation import AggregatedExecutionOutcome
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.execution import DagExecutionState
from support_agent_orchestrator.domain.planning import ValidatedPlan


class AggregatorInput(BaseModel):
    """Validated, immutable input for aggregating terminal DAG execution results."""

    plan: ValidatedPlan
    execution_state: DagExecutionState
    user_context: TrustedUserContext | None = None
    conversation_channel: ConversationChannel = "customer"

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
    )


@runtime_checkable
class ResultAggregator(Protocol):
    """Provider-independent protocol for aggregating terminal DAG execution outcomes."""

    async def aggregate(self, input_data: AggregatorInput) -> AggregatedExecutionOutcome:
        """Aggregate a terminal DAG execution into a validated, structured outcome."""
        ...
