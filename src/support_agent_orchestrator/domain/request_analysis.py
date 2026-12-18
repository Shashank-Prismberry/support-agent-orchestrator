"""Validated domain contract for request analysis results."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from support_agent_orchestrator.domain.domain_guardrail import DomainClassification

RequestMode = Literal["conversational", "quick", "context", "deep"]
RequestIntent = Literal["general_support", "knowledge", "billing", "mixed"]
SpecialistDomain = Literal["triage", "knowledge", "billing"]

_RequestedOutcome = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500),
]


class RequestAnalysis(BaseModel):
    """Classification description, independent of identity and execution policy."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: RequestMode
    intent: RequestIntent
    requested_outcomes: tuple[_RequestedOutcome, ...] = Field(min_length=1, max_length=10)
    required_specialists: tuple[SpecialistDomain, ...] = Field(default=(), max_length=10)
    domain_classification: DomainClassification | None = None
    in_scope_request: str | None = Field(default=None, max_length=2000)
    clarification_question: str | None = Field(default=None, max_length=500)
