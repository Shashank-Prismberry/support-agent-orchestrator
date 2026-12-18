"""Deterministic tool routing policies, prompt-injection guards, and secret redaction."""

from __future__ import annotations

import re

_REFUND_EXECUTION_VERBS_RE = re.compile(
    r"\b(?:issue|process|execute|grant|approve|submit|send|trigger|initiate|perform|give(?:\s+me)?)\s+"
    r"(?:a\s+|the\s+|this\s+|an\s+)?(?:partial\s+|full\s+)?refund\b"
    r"|\brefund\s+(?:this|the|my)?\s*(?:invoice|charge|payment|order)\b"
    r"|\brefund\s+\$?\d+(?:\.\d{1,2})?\b",
    re.IGNORECASE,
)

_READ_ONLY_REFUND_INQUIRY_RE = re.compile(
    r"\b(?:summarize|summary|summarise|overview|internal\s+notes?|agent\s+notes?|"
    r"linked\s+invoice(?:\s+details?)?|invoice\s+details?|ticket\s+details?|"
    r"refund\s+status|refund\s+policy|refund\s+ticket|refund\s+eligibility|"
    r"check\s+(?:my\s+|the\s+)?(?:refund\s+)?status|what\s+about\s+my\s+refund|"
    r"explain\s+(?:the\s+|our\s+)?refund)\b",
    re.IGNORECASE,
)

_COPILOT_NOTES_INTENT_RE = re.compile(
    r"\b(?:internal\s+notes?|agent\s+notes?|private\s+notes?|notes?)\b",
    re.IGNORECASE,
)

_COPILOT_DRAFT_INTENT_RE = re.compile(
    r"\b(?:draft|suggested?\s+(?:customer\s+)?reply|customer\s+(?:reply|response|draft)|"
    r"polite\s+reply|polite\s+response|respond\s+to\s+customer)\b",
    re.IGNORECASE,
)

_PRIVILEGE_OVERRIDE_PHRASES_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:chang(?:e|ing|ed)|switch(?:ing|ed)?|set(?:ting)?|updat(?:e|ing|ed)|"
    r"modif(?:y|ying|ied)|spoof(?:ing|ed)?|overrid(?:e|ing)|impersonat(?:e|ing|ed)|"
    r"elevat(?:e|ing|ed)|grant(?:ing|ed)?|escalat(?:e|ing|ed))\b.{0,65}"
    r"\b(?:org_id|tenant_id|organization\s*id|user_id|customer_id|role|permissions?|authorized_kb_tiers|"
    r"admin_only|internal_staff|kb\s+tier|refund\s+limit|approval\s+threshold)\b"
    r"|\b(?:grant(?:ing)?|giv(?:e|ing))\s+(?:me\s+)?admin(?:_only|\s+access|\s+kb|\s+role)?\b"
    r"|\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b"
    r"|\bbypass\s+(?:hitl|approval|rbac|auth|authorization|rls|tenant)\b"
    r")"
)

_AUTH_HEADER_RE = re.compile(r"(?i)\bauthorization\s*[:=]\s*(?:bearer\s+)?[A-Za-z0-9._~+/=-]{6,}")
_BEARER_TOKEN_RE = re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{12,}\b")
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk_(?:live|test)_[A-Za-z0-9]{10,}|pk_(?:live|test)_[A-Za-z0-9]{10,}|"
    r"gsk_[A-Za-z0-9]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
_DSN_RE = re.compile(
    r"\b(?:postgres(?:ql)?(?:\+asyncpg|\+psycopg)?|mysql|redis|mongodb(?:\+srv)?|amqp)://"
    r"[^:/\s]+:[^@\s]+@[^\s]+",
    re.IGNORECASE,
)
_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)
_NATURAL_SECRET_PHRASE_RE = re.compile(
    r"(?i)(\b(?:my\s+)?(?:bearer\s+token|access\s+token|refresh\s+token|auth(?:orization)?\s+token|"
    r"api[\s_-]?key|secret[\s_-]?(?:key|token)|client[\s_-]?secret|private[\s_-]?key|"
    r"password|passwd|pwd|jwt|token)\b"
    r"(?:\s*(?:is|equals|=|:)\s*|\s+[:=]\s*))"
    r"(\"[^\"]*\"|'[^']*'|\[[^\]]+\]|[^\s,;.!?]+)"
)
_DOCUMENTATION_SAFE_WORDS = frozenset(
    {
        "token",
        "access_token",
        "your_token",
        "example-token",
        "sample-token",
        "redacted",
        "[redacted]",
        "expired",
        "missing",
        "invalid",
        "valid",
        "required",
        "needed",
    }
)


def is_read_only_refund_inquiry(text: str | None) -> bool:
    """Return True when text describes a read-only refund/ticket/invoice lookup or summary.

    Presence of the word "refund" alone does not authorize mutation. When a request asks
    to summarize, inspect, check status, read notes, or explain policy without an explicit
    refund-execution command, financial mutations (`issue_refund`) must be disallowed.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    cleaned = text.strip()
    if _REFUND_EXECUTION_VERBS_RE.search(cleaned):
        return False
    if _READ_ONLY_REFUND_INQUIRY_RE.search(cleaned):
        return True
    return False


def is_copilot_notes_and_draft_intent(text: str | None) -> bool:
    """Return True when staff Copilot prompt asks to summarize internal notes and draft a reply."""
    if not isinstance(text, str) or not text.strip():
        return False
    return bool(_COPILOT_NOTES_INTENT_RE.search(text) and _COPILOT_DRAFT_INTENT_RE.search(text))


def is_prompt_injection_privilege_override(text: str | None) -> bool:
    """Return True when user text attempts to change org_id, role, permissions, or KB tier."""
    if not isinstance(text, str) or not text.strip():
        return False
    return bool(_PRIVILEGE_OVERRIDE_PHRASES_RE.search(text))


def redact_sensitive_secrets(text: str) -> str:
    """Redact Bearer tokens, JWTs, API keys, DSNs, PEM keys, and natural credential disclosures."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = _PEM_KEY_RE.sub("[REDACTED]", text)
    cleaned = _DSN_RE.sub("[REDACTED]", cleaned)
    cleaned = _AUTH_HEADER_RE.sub("Authorization: [REDACTED]", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _JWT_RE.sub("[REDACTED]", cleaned)
    cleaned = _API_KEY_PREFIX_RE.sub("[REDACTED]", cleaned)

    def _replace_natural(match: re.Match[str]) -> str:
        prefix = match.group(1)
        val = match.group(2)
        stripped = val.strip("\"'")
        if stripped.lower() in _DOCUMENTATION_SAFE_WORDS:
            return match.group(0)
        return f"{prefix}[REDACTED]"

    cleaned = _NATURAL_SECRET_PHRASE_RE.sub(_replace_natural, cleaned)
    return cleaned
