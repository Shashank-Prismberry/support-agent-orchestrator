"""Mode-neutral Context Assembly Service for MEM-2B."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.account_memory import AccountMemoryService
from support_agent_orchestrator.application.prompts import (
    MAX_ACCOUNT_PREFERENCES_CHARACTERS,
    format_account_preferences_context,
)
from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.account_memory import (
    AccountPreference,
    TrustedAccountScope,
)
from support_agent_orchestrator.domain.memory import PersistedSessionMessage
from support_agent_orchestrator.ports.account_memory import DEFAULT_ACCOUNT_PREFERENCES_LIMIT
from support_agent_orchestrator.ports.memory import SessionMemoryRepository

logger = logging.getLogger(__name__)

DEFAULT_RECENT_LIMIT = 6
DEFAULT_HISTORICAL_LIMIT = 3
DEFAULT_MAX_SELECTED_MESSAGES = 9
DEFAULT_MAX_CHARACTER_BUDGET = 8_000
DEFAULT_MAX_SEARCH_TERMS = 10
DEFAULT_ACCOUNT_PREFERENCES_CHAR_BUDGET = MAX_ACCOUNT_PREFERENCES_CHARACTERS


@dataclass(frozen=True)
class AssembledContext:
    """Structured context bundle separating session history from account preferences."""

    messages: tuple[HumanMessage | AIMessage, ...]
    account_preferences: tuple[AccountPreference, ...] = ()


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "your",
        "have",
        "has",
        "had",
        "was",
        "were",
        "are",
        "can",
        "could",
        "would",
        "should",
        "will",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "about",
        "please",
        "help",
        "need",
        "want",
        "check",
        "also",
        "just",
        "into",
        "than",
        "then",
        "them",
        "they",
        "their",
        "there",
        "here",
        "some",
        "any",
        "all",
        "not",
        "but",
        "you",
    }
)


def extract_search_terms(
    message_text: str,
    *,
    max_terms: int = DEFAULT_MAX_SEARCH_TERMS,
) -> tuple[str, ...]:
    """Extract deterministic, deduplicated search terms from user text."""
    if not isinstance(message_text, str) or not message_text.strip() or max_terms < 1:
        return ()

    seen: set[str] = set()
    terms: list[str] = []
    for token in _TOKEN_PATTERN.findall(message_text):
        lowered = token.lower()
        if lowered in seen:
            continue
        has_digit_or_hyphen = any(ch.isdigit() or ch == "-" for ch in token)
        if not has_digit_or_hyphen and (len(token) < 3 or lowered in _STOP_WORDS):
            continue
        seen.add(lowered)
        terms.append(token)
        if len(terms) >= max_terms:
            break
    return tuple(terms)


def _to_langchain_message(msg: PersistedSessionMessage) -> HumanMessage | AIMessage:
    msg_id = str(msg.message_id)
    if msg.role == "human":
        return HumanMessage(content=msg.content, id=msg_id)
    if msg.role == "ai":
        return AIMessage(content=msg.content, id=msg_id)
    raise ValueError(f"Unsupported persisted message role: {msg.role!r}")


class ContextAssemblyService:
    """Assemble bounded, chronological conversation history for graph execution.

    Selection policy:
    1. Load up to ``recent_limit`` (default 6) recent persisted messages.
    2. If recent messages exist, extract bounded search terms from ``current_message``
       and search up to ``historical_limit`` (default 3) older messages strictly before
       the oldest recent ``message_order``.
    3. Prioritize recent messages first, then add deduplicated older matches that fit
       within ``max_selected_messages`` (default 9) and ``max_character_budget``
       (default 8,000 chars) without truncating message content.c
    4. Sort the final selection chronologically by ``message_order`` and map to
       ``HumanMessage`` / ``AIMessage``.
    """

    def __init__(
        self,
        *,
        memory_repository: SessionMemoryRepository,
        account_memory_service: AccountMemoryService | None = None,
        recent_limit: int = DEFAULT_RECENT_LIMIT,
        historical_limit: int = DEFAULT_HISTORICAL_LIMIT,
        max_selected_messages: int = DEFAULT_MAX_SELECTED_MESSAGES,
        max_character_budget: int = DEFAULT_MAX_CHARACTER_BUDGET,
        account_preferences_limit: int = DEFAULT_ACCOUNT_PREFERENCES_LIMIT,
        account_preferences_char_budget: int = DEFAULT_ACCOUNT_PREFERENCES_CHAR_BUDGET,
    ) -> None:
        self._memory = memory_repository
        self._account_memory = account_memory_service
        self._recent_limit = recent_limit
        self._historical_limit = historical_limit
        self._max_selected_messages = max_selected_messages
        self._max_character_budget = max_character_budget
        self._account_preferences_limit = account_preferences_limit
        self._account_preferences_char_budget = account_preferences_char_budget

    async def assemble_context(
        self,
        scope: TrustedRequestScope,
        *,
        current_message: str,
        exclude_message_id: UUID | None = None,
    ) -> tuple[HumanMessage | AIMessage, ...]:
        """Retrieve, select, budget, and convert persisted conversation history."""
        recent = await self._memory.load_messages_with_metadata(
            scope,
            limit=self._recent_limit,
            exclude_message_id=exclude_message_id,
        )
        if not recent:
            return ()

        oldest_recent_order = min(msg.message_order for msg in recent)
        terms = extract_search_terms(current_message)
        historical: tuple[PersistedSessionMessage, ...] = ()
        if terms and self._historical_limit > 0:
            historical = await self._memory.search_conversation_messages(
                scope,
                terms=terms,
                limit=self._historical_limit,
                before_message_order=oldest_recent_order,
            )

        selected: list[PersistedSessionMessage] = []
        seen_ids: set[UUID] = set()
        remaining_chars = self._max_character_budget

        # Preserve recent messages first (most recent first if budget is tight).
        for msg in reversed(recent):
            if len(selected) >= self._max_selected_messages:
                break
            msg_len = len(msg.content)
            if msg_len > remaining_chars:
                continue
            selected.append(msg)
            seen_ids.add(msg.message_id)
            remaining_chars -= msg_len

        # Add older keyword-matched messages if budget and count allow.
        for msg in reversed(historical):
            if len(selected) >= self._max_selected_messages:
                break
            if msg.message_id in seen_ids:
                continue
            msg_len = len(msg.content)
            if msg_len > remaining_chars:
                continue
            selected.append(msg)
            seen_ids.add(msg.message_id)
            remaining_chars -= msg_len

        selected.sort(key=lambda m: m.message_order)
        return tuple(_to_langchain_message(m) for m in selected)

    async def assemble_full_context(
        self,
        scope: TrustedRequestScope,
        *,
        current_message: str,
        exclude_message_id: UUID | None = None,
    ) -> AssembledContext:
        """Assemble session messages and optional account preferences separately."""
        messages = await self.assemble_context(
            scope,
            current_message=current_message,
            exclude_message_id=exclude_message_id,
        )
        preferences = await self._load_account_preferences(scope)
        return AssembledContext(messages=messages, account_preferences=preferences)

    async def _load_account_preferences(
        self,
        scope: TrustedRequestScope,
    ) -> tuple[AccountPreference, ...]:
        if self._account_memory is None:
            return ()
        account_scope = TrustedAccountScope(org_id=scope.org_id, user_id=scope.user_id)
        try:
            raw_prefs = await self._account_memory.get_preferences(
                account_scope,
                limit=self._account_preferences_limit,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Account memory retrieval failed (%s)", type(exc).__name__)
            return ()

        valid_prefs: list[AccountPreference] = []
        for pref in raw_prefs:
            if not isinstance(pref, AccountPreference) or pref.confirmed_by_user is not True:
                continue
            candidate = (*valid_prefs, pref)
            if (
                format_account_preferences_context(
                    candidate, max_characters=self._account_preferences_char_budget
                )
                is None
            ):
                continue
            formatted = format_account_preferences_context(
                candidate, max_characters=self._account_preferences_char_budget
            )
            if formatted is not None and f"{pref.preference_value}" in formatted:
                valid_prefs.append(pref)
            if len(valid_prefs) >= self._account_preferences_limit:
                break
        return tuple(valid_prefs)
