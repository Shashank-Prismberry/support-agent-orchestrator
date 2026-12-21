"""External HTTP RAG retrieval adapter separated from MCP (Contract v4.1)."""

from __future__ import annotations

import logging
import math
from uuid import UUID

import httpx

from support_agent_orchestrator.domain.knowledge import (
    KnowledgeAccessLevel,
    KnowledgeAccessScope,
    KnowledgePassage,
    KnowledgeRetrievalResult,
)
from support_agent_orchestrator.ports.knowledge import KnowledgeRetriever

logger = logging.getLogger(__name__)

_ALLOWED_TIERS = frozenset({"public", "internal_staff", "admin_only"})


class RAGServiceError(RuntimeError):
    """Base error raised when the external RAG service cannot fulfill retrieval."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class RAGServiceUnavailableError(RAGServiceError):
    """Raised when RAG endpoint is unconfigured, unreachable, or not yet exposed (404/503)."""

    def __init__(self, message: str) -> None:
        super().__init__("SERVICE_UNAVAILABLE", message)


class RAGAuthorizationError(RAGServiceError):
    """Raised when RAG rejects service token or caller authorization (401/403)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)


class HttpKnowledgeRetriever(KnowledgeRetriever):
    """HTTP adapter for the independent RAG service (`cp-rag_service`).

    Enforces `org_id` and `authorized_kb_tiers` strictly from trusted `KnowledgeAccessScope`
    (never LLM-supplied) and fails closed if `rag_base_url` / `rag_service_token` or
    `/v1/kb/retrieve` is unavailable.
    """

    def __init__(
        self,
        *,
        base_url: str | None,
        service_token: str | None,
        timeout_seconds: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = (base_url or "").strip().rstrip("/") or None
        self._service_token = (service_token or "").strip() or None
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client

    async def retrieve(
        self,
        query: str,
        *,
        limit: int | None = 5,
        scope: KnowledgeAccessScope,
    ) -> KnowledgeRetrievalResult:
        if not self._base_url:
            raise RAGServiceUnavailableError(
                "External RAG service is not configured (RAG_BASE_URL is unset)."
            )
        if not self._service_token:
            raise RAGAuthorizationError(
                "UNAUTHORIZED",
                "External RAG service credential is missing (RAG_SERVICE_TOKEN is unset).",
            )
        if not isinstance(scope, KnowledgeAccessScope):
            raise RAGAuthorizationError(
                "UNAUTHORIZED",
                "Trusted KnowledgeAccessScope is required for retrieval.",
            )

        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query:
            raise RAGServiceError("VALIDATION_ERROR", "Knowledge retrieval query cannot be empty.")

        bounded_limit = 5 if limit is None else max(1, min(int(limit), 50))
        headers = {
            "Authorization": f"Bearer {self._service_token}",
            "X-Org-ID": str(scope.org_id),
            "X-Authorized-Tiers": ",".join(scope.authorized_kb_tiers),
        }
        payload = {"query": clean_query, "limit": bounded_limit}
        url = f"{self._base_url}/v1/kb/retrieve"

        try:
            if self._http_client is not None:
                response = await self._http_client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self._timeout_seconds)
                ) as client:
                    response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            logger.warning("RAG retrieval timed out (%s)", type(exc).__name__)
            raise RAGServiceUnavailableError("External RAG retrieval request timed out.") from None
        except httpx.HTTPError as exc:
            logger.warning("RAG retrieval transport error (%s)", type(exc).__name__)
            raise RAGServiceUnavailableError("External RAG service is unreachable.") from None

        if response.status_code == 404:
            raise RAGServiceUnavailableError(
                "External RAG retrieval endpoint (/v1/kb/retrieve) is not available."
            )
        if response.status_code == 401:
            raise RAGAuthorizationError("UNAUTHORIZED", "RAG service rejected service credentials.")
        if response.status_code == 403:
            raise RAGAuthorizationError(
                "FORBIDDEN", "Caller lacks permission for requested KB tiers."
            )
        if response.status_code >= 500:
            raise RAGServiceUnavailableError("External RAG service returned a server error.")
        if response.status_code != 200:
            raise RAGServiceError(
                "INTERNAL_ERROR",
                f"Unexpected HTTP {response.status_code} from RAG retrieval service.",
            )

        try:
            body = response.json()
            raw_results = body.get("results", [])
        except (ValueError, AttributeError):
            raise RAGServiceError("INTERNAL_ERROR", "RAG service returned invalid JSON.") from None

        if not isinstance(raw_results, list):
            raise RAGServiceError("INTERNAL_ERROR", "RAG service 'results' must be a list.")

        allowed_scope_tiers = frozenset(scope.authorized_kb_tiers)
        passages: list[KnowledgePassage] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            tier = str(item.get("access_level") or "")
            if tier not in _ALLOWED_TIERS or tier not in allowed_scope_tiers:
                # Defensive guard: never allow RAG response to widen authorized tiers.
                continue
            typed_tier: KnowledgeAccessLevel = tier  # type: ignore[assignment]
            raw_score = item.get("similarity_score")
            if raw_score is None:
                score = 0.0
            else:
                try:
                    score = float(raw_score)
                except (TypeError, ValueError):
                    raise RAGServiceError(
                        "INTERNAL_ERROR",
                        "RAG service returned an invalid similarity_score.",
                    ) from None
                if not math.isfinite(score):
                    raise RAGServiceError(
                        "INTERNAL_ERROR",
                        "RAG service returned a non-finite similarity_score.",
                    )
            passages.append(
                KnowledgePassage(
                    document_id=UUID(str(item["document_id"])),
                    chunk_index=int(item["chunk_index"]),
                    title=str(item["title"])[:255],
                    content=str(item["content"]),
                    access_level=typed_tier,
                    similarity_score=score,
                )
            )
        return KnowledgeRetrievalResult(results=tuple(passages))
