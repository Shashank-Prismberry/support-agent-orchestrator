"""Trusted identity context supplied by the authenticated Backend boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from support_agent_orchestrator.domain.domain_guardrail import OrganizationDomainConfig

ConversationChannel = Literal["customer", "copilot"]
VALID_KB_TIERS: frozenset[str] = frozenset({"public", "internal_staff", "admin_only"})

_FORBIDDEN_RAW_JWT_KEYS: frozenset[str] = frozenset(
    {
        "jwt",
        "jwt_token",
        "token",
        "access_token",
        "session_token",
        "bearer_token",
        "authorization",
    }
)


class InvalidTrustedContextPayloadError(ValueError):
    """Raised when a Backend-supplied v4.1 caller context fails fail-closed validation."""


class TrustedUserContext(BaseModel):
    """Validated trusted context resolved by Backend (via Redis job or legacy /auth/me)."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    id: UUID
    email: str | None = None
    full_name: str | None = None
    org_id: UUID
    customer_id: UUID | None = None
    role: str
    permissions: tuple[str, ...]
    authorized_kb_tiers: tuple[str, ...]
    domain_config: OrganizationDomainConfig | None = None

    @field_validator("role")
    @classmethod
    def _validate_role_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("role must be a non-empty string")
        return cleaned

    @field_validator("permissions", "authorized_kb_tiers")
    @classmethod
    def _validate_string_tuples(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in values:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("permissions and authorized_kb_tiers entries must be non-empty")
            cleaned.append(item.strip())
        return tuple(cleaned)

    @property
    def user_id(self) -> UUID:
        """Canonical alias matching v4.1 job payload schema."""
        return self.id

    def has_permission(self, permission: str) -> bool:
        """Check explicit permission grants without using role-name shortcuts."""
        return "*" in self.permissions or permission in self.permissions

    def to_mcp_context_payload(self) -> dict[str, Any]:
        """Serialize strictly the non-secret v4.1 fields expected by MCP X-User-Context/_meta."""
        return {
            "id": str(self.id),
            "user_id": str(self.id),
            "org_id": str(self.org_id),
            "customer_id": str(self.customer_id) if self.customer_id is not None else None,
            "role": self.role,
            "permissions": list(self.permissions),
            "authorized_kb_tiers": list(self.authorized_kb_tiers),
        }

    @classmethod
    def from_v41_job_context(cls, payload: Mapping[str, object]) -> TrustedUserContext:
        """Validate and construct TrustedUserContext from a Backend Redis job context."""
        if not isinstance(payload, Mapping):
            raise InvalidTrustedContextPayloadError("Job context must be a mapping")

        lower_keys = {str(k).lower() for k in payload.keys()}
        if not lower_keys.isdisjoint(_FORBIDDEN_RAW_JWT_KEYS):
            raise InvalidTrustedContextPayloadError(
                "Raw JWT or bearer credential fields are forbidden inside job context"
            )

        if payload.get("is_active") is False:
            raise InvalidTrustedContextPayloadError("Disabled user context cannot be executed")

        raw_id = payload.get("id")
        raw_user_id = payload.get("user_id")
        if raw_id is not None and raw_user_id is not None and str(raw_id) != str(raw_user_id):
            raise InvalidTrustedContextPayloadError("Conflicting id and user_id in job context")

        resolved_uid = raw_user_id if raw_user_id is not None else raw_id
        if resolved_uid is None or payload.get("org_id") is None or payload.get("role") is None:
            raise InvalidTrustedContextPayloadError(
                "Job context missing required user_id, org_id, or role"
            )

        if "permissions" not in payload or "authorized_kb_tiers" not in payload:
            raise InvalidTrustedContextPayloadError(
                "Job context must explicitly supply permissions and authorized_kb_tiers"
            )

        perms = payload.get("permissions")
        tiers = payload.get("authorized_kb_tiers")
        if (
            isinstance(perms, (str, bytes))
            or not isinstance(perms, Sequence)
            or isinstance(tiers, (str, bytes))
            or not isinstance(tiers, Sequence)
        ):
            raise InvalidTrustedContextPayloadError(
                "permissions and authorized_kb_tiers must be lists of strings"
            )

        if any(str(tier).strip() not in VALID_KB_TIERS for tier in tiers):
            raise InvalidTrustedContextPayloadError(
                "Job context contains an unrecognized authorized_kb_tiers value"
            )

        raw_customer_id = payload.get("customer_id")
        customer_id = (
            None
            if raw_customer_id is None or str(raw_customer_id).strip() == ""
            else raw_customer_id
        )

        email = payload.get("email")
        full_name = payload.get("full_name")
        raw_domain_cfg = payload.get("domain_config")
        parsed_domain_cfg: OrganizationDomainConfig | None = None
        if raw_domain_cfg is not None:
            if not isinstance(raw_domain_cfg, Mapping):
                raise InvalidTrustedContextPayloadError(
                    "Job context domain_config must be a mapping when provided"
                )
            try:
                parsed_domain_cfg = OrganizationDomainConfig.model_validate(raw_domain_cfg)
            except (ValidationError, TypeError, ValueError) as exc:
                raise InvalidTrustedContextPayloadError(
                    "Job context domain_config failed schema validation"
                ) from exc
            if parsed_domain_cfg.org_id is not None and str(parsed_domain_cfg.org_id) != str(
                payload["org_id"]
            ):
                raise InvalidTrustedContextPayloadError(
                    "Job context domain_config org_id mismatches authenticated org_id"
                )

        try:
            return cls(
                id=resolved_uid,  # type: ignore[arg-type]
                email=str(email) if email is not None else None,
                full_name=str(full_name) if full_name is not None else None,
                org_id=payload["org_id"],  # type: ignore[arg-type]
                customer_id=customer_id,  # type: ignore[arg-type]
                role=payload["role"],  # type: ignore[arg-type]
                permissions=tuple(perms),  # type: ignore[arg-type]
                authorized_kb_tiers=tuple(tiers),  # type: ignore[arg-type]
                domain_config=parsed_domain_cfg,
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise InvalidTrustedContextPayloadError(
                "Job context failed fail-closed schema validation"
            ) from exc
