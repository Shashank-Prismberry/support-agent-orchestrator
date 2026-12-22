"""Application boundary for safely invoking the request analyzer port."""

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import ValidationError

from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.state import sanitize_messages
from support_agent_orchestrator.ports.analysis import (
    MAX_CONTEXT_CHARACTERS,
    MAX_CONTEXT_MESSAGE_CHARACTERS,
    MAX_CONTEXT_MESSAGES,
    RequestAnalysisInput,
    RequestAnalyzer,
)
from support_agent_orchestrator.ports.routing import RoutingMessage


class RequestAnalyzerProviderError(RuntimeError):
    """Safe error raised when the injected analyzer fails."""


class InvalidRequestAnalysisOutputError(RuntimeError):
    """Safe error raised when the analyzer returns an invalid result."""


_current_org_domain_summary: ContextVar[str | None] = ContextVar(
    "current_org_domain_summary",
    default=None,
)
_current_authorized_kb_tiers: ContextVar[frozenset[str] | None] = ContextVar(
    "current_authorized_kb_tiers",
    default=None,
)
_RESTRICTED_KB_TIER_RE = re.compile(r"\b(internal_staff|admin_only)\b", re.IGNORECASE)


_POLICY_KNOWLEDGE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:refund|return|warranty|cancellation|privacy|security|sla|billing)\s+"
    r"(?:polic(?:y|ies)|rules?|exceptions?|guidelines?|procedures?)\b"
    r"|\b(?:return|returning)\s+(?:a|an|my|the)?\s*product\b"
    r"|\b(?:search|check|look\s+up|find|query)\s+(?:the\s+|our\s+)?(?:[\w-]+\s+)?(?:kb|knowledge\s+base)\b"
    r")"
)


def get_request_organization_domain_summary() -> str | None:
    """Return the active request-scoped organization domain summary, if bound."""
    return _current_org_domain_summary.get()


@contextmanager
def request_authorized_kb_tiers(tiers: Sequence[str] | None) -> Iterator[None]:
    """Bind caller authorized KB tiers for the duration of one analyzer call."""
    bound = frozenset(t.lower() for t in tiers) if tiers is not None else None
    token = _current_authorized_kb_tiers.set(bound)
    try:
        yield
    finally:
        _current_authorized_kb_tiers.reset(token)


@contextmanager
def request_organization_domain_summary(summary: str | None) -> Iterator[None]:
    """Bind a sanitized organization domain summary strictly for the duration of one analyzer call."""
    token = _current_org_domain_summary.set(summary)
    try:
        yield
    finally:
        _current_org_domain_summary.reset(token)


@dataclass(frozen=True)
class AnalyzedRequest:
    """Validated analysis paired with the exact sanitized input sent to its analyzer."""

    analysis: RequestAnalysis
    request: RequestAnalysisInput


class RequestAnalysisService:
    """Sanitize and bound request context before calling an analyzer port."""

    def __init__(self, analyzer: RequestAnalyzer) -> None:
        self._analyzer = analyzer

    async def analyze(
        self,
        current_request: str,
        conversation_context: Sequence[AnyMessage] = (),
        *,
        active_ticket_id: str | None = None,
        organization_domain_summary: str | None = None,
    ) -> RequestAnalysis:
        """Analyze sanitized request text without supplying trusted context."""

        return (
            await self.analyze_with_input(
                current_request,
                conversation_context,
                active_ticket_id=active_ticket_id,
                organization_domain_summary=organization_domain_summary,
            )
        ).analysis

    async def analyze_with_input(
        self,
        current_request: str,
        conversation_context: Sequence[AnyMessage] = (),
        *,
        active_ticket_id: str | None = None,
        organization_domain_summary: str | None = None,
    ) -> AnalyzedRequest:
        """Return validated analysis and the exact prepared input sent to the analyzer."""

        context_messages = _recent_messages(conversation_context)
        sanitized = sanitize_messages([HumanMessage(content=current_request), *context_messages])
        current = sanitized[0]
        normalized_ticket_id = (
            active_ticket_id.strip()
            if isinstance(active_ticket_id, str) and active_ticket_id.strip()
            else None
        )
        normalized_domain_summary = (
            organization_domain_summary.strip()[:1200]
            if isinstance(organization_domain_summary, str)
            and organization_domain_summary.strip()
            else None
        )
        analyzer_input = RequestAnalysisInput(
            current_request=current.content,
            conversation_context=_bounded_context(sanitized[1:]),
            active_ticket_id=normalized_ticket_id,
        )

        provider_failed = False
        rate_limited = False
        result: object = None
        try:
            with request_organization_domain_summary(normalized_domain_summary):
                result = await self._analyzer.analyze(analyzer_input)
        except Exception as exc:
            provider_failed = True
            rate_limited = "RateLimitError" in f"{type(exc).__name__} {exc}"
        if provider_failed:
            suffix = " (RateLimitError)" if rate_limited else ""
            raise RequestAnalyzerProviderError(f"The request analyzer failed{suffix}") from None

        try:
            payload = result.model_dump() if isinstance(result, RequestAnalysis) else result
            analysis = RequestAnalysis.model_validate(payload, strict=True)
        except (ValidationError, TypeError, ValueError, AttributeError):
            raise InvalidRequestAnalysisOutputError(
                "The request analyzer returned invalid output"
            ) from None

        distinct_specialists = tuple(dict.fromkeys(analysis.required_specialists))
        effective_mode = analysis.mode
        effective_intent = analysis.intent
        authorized_tiers = _current_authorized_kb_tiers.get()
        mentioned_restricted = [
            m.group(1).lower() for m in _RESTRICTED_KB_TIER_RE.finditer(analyzer_input.current_request)
        ]
        restricted_allowed = not mentioned_restricted or (
            authorized_tiers is not None and all(t in authorized_tiers for t in mentioned_restricted)
        )
        if (
            effective_mode == "conversational"
            and analysis.domain_classification
            not in {"OUT_OF_SCOPE", "AMBIGUOUS", "PROMPT_INJECTION"}
            and restricted_allowed
            and _POLICY_KNOWLEDGE_RE.search(analyzer_input.current_request)
        ):
            distinct_specialists = tuple(dict.fromkeys((*distinct_specialists, "knowledge")))
            effective_mode = "deep" if len(distinct_specialists) > 1 else "quick"
            if effective_intent == "general_support":
                effective_intent = "knowledge"
        elif len(distinct_specialists) > 1:
            effective_mode = "deep"

        if (
            distinct_specialists != analysis.required_specialists
            or effective_mode != analysis.mode
            or effective_intent != analysis.intent
        ):
            analysis = RequestAnalysis(
                mode=effective_mode,
                intent=effective_intent,
                requested_outcomes=analysis.requested_outcomes,
                required_specialists=distinct_specialists,
                domain_classification=analysis.domain_classification,
                in_scope_request=analysis.in_scope_request,
                clarification_question=analysis.clarification_question,
            )
        return AnalyzedRequest(analysis=analysis, request=analyzer_input)


def _recent_messages(messages: Sequence[AnyMessage]) -> tuple[AnyMessage, ...]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("Conversation context must be a sequence of messages")
    conversation_turns = tuple(
        message for message in messages if isinstance(message, (HumanMessage, AIMessage))
    )
    return conversation_turns[-MAX_CONTEXT_MESSAGES:]


def _bounded_context(messages: Sequence[AnyMessage]) -> tuple[RoutingMessage, ...]:
    selected: list[RoutingMessage] = []
    remaining = MAX_CONTEXT_CHARACTERS

    for message in reversed(messages):
        if len(selected) >= MAX_CONTEXT_MESSAGES or remaining <= 0:
            break
        content = message.content
        content = content[-min(len(content), MAX_CONTEXT_MESSAGE_CHARACTERS, remaining) :]
        if not content.strip():
            continue
        selected.append(RoutingMessage(role=message.type, content=content))
        remaining -= len(content)

    selected.reverse()
    return tuple(selected)
