"""Domain contracts for multi-tenant AI domain restrictions and out-of-scope prevention."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

DomainClassification = Literal[
    "GREETING",
    "IN_SCOPE_SUPPORT",
    "IN_SCOPE_KNOWLEDGE",
    "IN_SCOPE_TOOL_REQUEST",
    "IN_SCOPE_STAFF_OPERATION",
    "SUPPORT_FOLLOW_UP",
    "OUT_OF_SCOPE",
    "MIXED_INTENT",
    "AMBIGUOUS",
    "PROMPT_INJECTION",
]

DomainDecisionOutcome = Literal["allow", "allow_partial", "refuse", "clarify"]

OUT_OF_SCOPE_CLASSIFICATIONS: frozenset[str] = frozenset({"OUT_OF_SCOPE", "PROMPT_INJECTION"})

DEFAULT_SUPPORT_TOPICS: tuple[str, ...] = (
    "customer support",
    "account access and authentication",
    "ticket management and issue tracking",
    "billing, invoices, subscriptions, and refunds",
    "supported products, services, and integrations",
    "product troubleshooting and configuration",
)

DEFAULT_PERMITTED_OPERATIONS: tuple[str, ...] = (
    "ticket_lookup",
    "ticket_creation",
    "ticket_status_update",
    "internal_note_summary",
    "customer_reply_drafting",
    "invoice_lookup",
    "refund_inquiry",
    "refund_execution",
    "kb_search",
)

DEFAULT_CUSTOMER_REFUSAL_MESSAGE = (
    "I'm here to help with questions about our products, services, billing, tickets, "
    "and support requests. How can I assist you with those today?"
)

DEFAULT_STAFF_REFUSAL_MESSAGE = (
    "I can assist with customer tickets, internal notes, billing investigations, authorized "
    "support procedures, and drafting customer replies. Which support task would you like help with?"
)

DEFAULT_MIXED_DECLINE_NOTICE = (
    "I handled the support-related part of your request above. I can't assist with the "
    "unrelated portion, as I'm limited to questions about our products, services, billing, "
    "and support operations."
)

DEFAULT_AMBIGUOUS_CLARIFICATION = (
    "Could you clarify how this relates to your account, billing, ticket, or our supported "
    "products and services so I can assist you accurately?"
)


def _clean_tuple(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        text = str(item).strip()
        if text and text.lower() not in seen:
            cleaned.append(text[:120])
            seen.add(text.lower())
    return tuple(cleaned[:40])


class OrganizationDomainConfig(BaseModel):
    """Trusted server-managed domain scope configuration for a single organization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    org_id: UUID | None = None
    organization_description: str = Field(
        default="Multi-tenant customer support, billing, and authorized product assistance.",
        max_length=1500,
    )
    business_domain: str = Field(default="customer_support", min_length=1, max_length=255)
    supported_products: tuple[str, ...] = Field(default=())
    supported_services: tuple[str, ...] = Field(default=())
    allowed_support_topics: tuple[str, ...] = Field(default=DEFAULT_SUPPORT_TOPICS)
    supported_integrations: tuple[str, ...] = Field(default=())
    permitted_operations: tuple[str, ...] = Field(default=DEFAULT_PERMITTED_OPERATIONS)
    customer_refusal_message: str | None = Field(default=None, max_length=500)
    staff_refusal_message: str | None = Field(default=None, max_length=500)

    @field_validator(
        "supported_products",
        "supported_services",
        "allowed_support_topics",
        "supported_integrations",
        "permitted_operations",
        mode="before",
    )
    @classmethod
    def _normalize_tuples(cls, value: object) -> tuple[str, ...]:
        return _clean_tuple(value)

    @field_validator("organization_description", "business_domain", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> str:
        text = str(value).strip() if value is not None else ""
        return text or "customer_support"

    @field_validator("customer_refusal_message", "staff_refusal_message", mode="before")
    @classmethod
    def _strip_optional_refusal(cls, value: object) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned[:500] if cleaned else None

    def all_scope_terms(self) -> tuple[str, ...]:
        """Return deduplicated trusted domain concepts for semantic matching."""
        terms: list[str] = [self.business_domain, self.organization_description]
        terms.extend(self.supported_products)
        terms.extend(self.supported_services)
        terms.extend(self.allowed_support_topics)
        terms.extend(self.supported_integrations)
        terms.extend(self.permitted_operations)
        return tuple(term for term in terms if term and term.strip())

    def to_prompt_summary(self, *, max_characters: int = 1200) -> str:
        """Render a bounded, non-executable summary of trusted tenant domain metadata."""
        lines = [
            f"Business domain: {self.business_domain}",
            f"Organization description: {self.organization_description[:400]}",
        ]
        if self.supported_products:
            lines.append(f"Supported products: {', '.join(self.supported_products[:15])}")
        if self.supported_services:
            lines.append(f"Supported services: {', '.join(self.supported_services[:15])}")
        if self.allowed_support_topics:
            lines.append(f"Allowed topics: {', '.join(self.allowed_support_topics[:15])}")
        if self.supported_integrations:
            lines.append(f"Supported integrations: {', '.join(self.supported_integrations[:15])}")
        summary = "\n".join(lines)
        return summary[:max_characters]


def conservative_default_domain_config(org_id: UUID | None = None) -> OrganizationDomainConfig:
    """Build a conservative customer support domain configuration for an organization."""
    return OrganizationDomainConfig(org_id=org_id)


def resolve_organization_domain_config(
    org_id: UUID,
    config: OrganizationDomainConfig | None,
) -> OrganizationDomainConfig:
    """Fail-closed resolver ensuring org A domain settings never apply to org B."""
    if config is None:
        return conservative_default_domain_config(org_id)
    if config.org_id is not None and config.org_id != org_id:
        return conservative_default_domain_config(org_id)
    return config


class DomainGuardrailDecision(BaseModel):
    """Enforced domain guardrail decision for one user request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: DomainClassification
    outcome: DomainDecisionOutcome
    in_scope_request: str | None = Field(default=None, max_length=4000)
    out_of_scope_segments: tuple[str, ...] = Field(default=())
    refusal_message: str | None = Field(default=None, max_length=1000)
    clarification_question: str | None = Field(default=None, max_length=500)
    detected_reason: str = Field(default="", max_length=300)
    semantic_in_scope_score: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_out_of_scope_score: float = Field(default=0.0, ge=0.0, le=1.0)
    requires_llm_disambiguation: bool = False
