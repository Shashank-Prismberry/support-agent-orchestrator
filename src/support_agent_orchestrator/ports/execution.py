"""Provider-independent execution port and request models for specialist tasks."""

from typing import Annotated, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import TaskResult
from support_agent_orchestrator.domain.planning import (
    ExpectedOutput,
    SpecialistName,
    TaskId,
    TaskObjective,
)

DependencySummary = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, max_length=1000),
]

MAX_DEPENDENCY_SUMMARIES = 10
MAX_DEPENDENCY_SUMMARY_CHARACTERS = 1000
MAX_TOTAL_DEPENDENCY_CHARACTERS = 5000


class SpecialistTaskRequest(BaseModel):
    """Validated, immutable request for executing a single specialist task."""

    task_id: TaskId
    specialist: SpecialistName
    objective: TaskObjective
    expected_outputs: tuple[ExpectedOutput, ...] = Field(min_length=1, max_length=10)
    dependency_summaries: tuple[DependencySummary, ...] = Field(
        default=(), max_length=MAX_DEPENDENCY_SUMMARIES
    )
    user_context: TrustedUserContext | None = None

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
    )

    @field_validator("expected_outputs", mode="before")
    @classmethod
    def _wrap_expected_outputs(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @field_validator("dependency_summaries", mode="before")
    @classmethod
    def _wrap_dependency_summaries(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_dependency_summary_bounds(self) -> "SpecialistTaskRequest":
        total_len = sum(len(summary) for summary in self.dependency_summaries)
        if total_len > MAX_TOTAL_DEPENDENCY_CHARACTERS:
            raise ValueError(
                f"Total dependency summary length ({total_len}) exceeds "
                f"the maximum allowed {MAX_TOTAL_DEPENDENCY_CHARACTERS} characters"
            )
        return self


@runtime_checkable
class SpecialistTaskExecutor(Protocol):
    """Provider-independent async port for executing a single specialist task."""

    async def execute(self, request: SpecialistTaskRequest) -> TaskResult: ...


@runtime_checkable
class SpecialistToolDecisionExecutor(Protocol):
    """Provider-independent boundary for executing one generated MCP tool decision."""

    async def execute_tool_decision(
        self,
        request: SpecialistTaskRequest,
        tool_name: str,
        arguments: dict[str, object],
    ) -> TaskResult: ...
