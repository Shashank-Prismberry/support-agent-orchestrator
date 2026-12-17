"""FastAPI HTTP transport for support-agent-orchestrator."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException

from support_agent_orchestrator.application.acceptance import RequestAcceptanceConflictError
from support_agent_orchestrator.application.hitl_decisions import (
    HitlCorrelationError,
    HitlDecisionCoordinator,
    HitlDecisionInProgressError,
    HitlDecisionPayload,
    HitlDecisionValidatePayload,
    HitlDecisionValidationError,
)
from support_agent_orchestrator.application.ingress import (
    AuthenticatedRequestService,
    AuthenticationRequiredError,
    IdentityResolutionError,
)
from support_agent_orchestrator.application.internal_auth import (
    DEFAULT_ALLOWED_BACKEND_SERVICE_IDS,
    InternalServiceAuthError,
    InternalServiceUnavailableError,
    InternalServiceVerifier,
)
from support_agent_orchestrator.application.session_orchestration import (
    DuplicateExecutionNotReplayableError,
    RefundApprovalAuthorizationError,
    RefundApprovalDecisionError,
    SessionTurnResult,
    SessionTurnStatusResult,
)
from support_agent_orchestrator.application.worker import RedisChatJobProcessor
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.graph.production import (
    build_production_request_service,
    production_orchestration_lifespan,
)
from support_agent_orchestrator.infrastructure.adapters.backend_client import (
    BackendAuthorizationError,
    BackendNotFoundError,
    BackendUnavailableError,
    BackendValidationError,
    HttpIdentityResolver,
    HttpRefundApprovalClient,
    create_backend_http_client,
)
from support_agent_orchestrator.infrastructure.adapters.redis_streams import (
    RedisStreamsAdapter,
    create_redis_client,
)
from support_agent_orchestrator.infrastructure.database import (
    create_database_engine,
    create_session_factory,
    dispose_database_engine,
)
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from support_agent_orchestrator.ports.memory import (
    ConversationHistoryRepository,
    ExecutionTransitionError,
    StaleLeaseError,
)

from .schemas import (
    ConversationListResponse,
    ConversationMessageItemResponse,
    ConversationMessagesResponse,
    ConversationSummaryResponse,
    ErrorBody,
    ErrorEnvelope,
    ExecutionStatusResponse,
    HealthResponse,
    InternalHitlDecisionResponse,
    PendingApprovalSummary,
    RefundDecisionRequest,
    SessionTurnRequest,
    SessionTurnResponse,
)

logger = logging.getLogger(__name__)

ReadinessCheck = Callable[[], Awaitable[bool]]
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_HTTP_ERROR_CODES: dict[int, str] = {
    400: "VALIDATION_ERROR",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


def _error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: Any = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=envelope.model_dump())


def _to_turn_response(result: SessionTurnResult) -> SessionTurnResponse:
    pending: PendingApprovalSummary | None = None
    if (
        result.workflow_result is not None
        and result.workflow_result.interrupt_payload is not None
        and result.outcome == "waiting_for_approval"
    ):
        payload = result.workflow_result.interrupt_payload
        if all(k in payload for k in ("invoice_id", "amount", "reason", "idempotency_key")):
            pending = PendingApprovalSummary(
                invoice_id=str(payload["invoice_id"]),
                amount=str(payload["amount"]),
                reason=str(payload["reason"]),
                idempotency_key=str(payload["idempotency_key"]),
            )
    return SessionTurnResponse(
        outcome=result.outcome,
        execution_id=result.execution_id,
        response_text=result.response_text,
        disposition=result.disposition,
        pending_approval=pending,
    )


def create_app(
    *,
    request_service: AuthenticatedRequestService | None = None,
    checkpointer: Any = None,
    readiness_check: ReadinessCheck | None = None,
    settings: Settings | None = None,
    setup_checkpointer: bool = True,
    internal_verifier: InternalServiceVerifier | None = None,
    hitl_coordinator: HitlDecisionCoordinator | None = None,
    conversation_repo: ConversationHistoryRepository | None = None,
) -> FastAPI:
    """Construct the Orchestrator FastAPI app with explicit production or test dependencies."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if request_service is not None:
            app.state.request_service = request_service
            app.state.checkpointer = checkpointer
            app.state.readiness_check = readiness_check
            app.state.internal_verifier = internal_verifier
            app.state.hitl_coordinator = hitl_coordinator
            app.state.conversation_repo = conversation_repo
            yield
            return

        resolved_settings = settings or Settings()  # type: ignore[call-arg]
        engine = create_database_engine(resolved_settings)
        session_factory = create_session_factory(engine)
        http_client = create_backend_http_client(resolved_settings)
        redis_client = (
            create_redis_client(resolved_settings.redis_url.get_secret_value())
            if resolved_settings.redis_url is not None
            else None
        )
        redis_transport = RedisStreamsAdapter(redis_client) if redis_client is not None else None

        async def _db_ready() -> bool:
            try:
                async with engine.connect() as conn:
                    await conn.execute(text("SELECT 1"))
                return True
            except Exception:
                return False

        async with AsyncExitStack() as stack:
            graph = await stack.enter_async_context(
                production_orchestration_lifespan(
                    settings=resolved_settings,
                    setup_checkpointer=setup_checkpointer,
                )
            )
            svc = build_production_request_service(
                identity_resolver=HttpIdentityResolver(http_client),
                settings=resolved_settings,
                graph=graph,
                session_factory=session_factory,
                approval_client=HttpRefundApprovalClient(http_client),
            )
            ckpt = getattr(graph._graph, "checkpointer", None)
            app.state.request_service = svc
            app.state.checkpointer = ckpt
            app.state.conversation_repo = conversation_repo or PostgresSessionMemoryRepository(
                session_factory
            )

            allowed_services = {
                s.strip()
                for s in resolved_settings.allowed_backend_service_ids.split(",")
                if s.strip()
            } or set(DEFAULT_ALLOWED_BACKEND_SERVICE_IDS)
            secret = (
                resolved_settings.internal_service_key.get_secret_value()
                if resolved_settings.internal_service_key is not None
                else None
            )
            app.state.internal_verifier = internal_verifier or InternalServiceVerifier(
                internal_service_key=secret,
                replay_transport=redis_transport,
                allowed_service_ids=allowed_services,
                max_skew_seconds=resolved_settings.internal_signature_max_skew_seconds,
            )
            if hitl_coordinator is not None:
                app.state.hitl_coordinator = hitl_coordinator
            elif redis_transport is not None and svc._session_orchestrator is not None:
                job_proc = RedisChatJobProcessor(
                    transport=redis_transport,
                    session_orchestrator=svc._session_orchestrator,
                )
                app.state.hitl_coordinator = HitlDecisionCoordinator(
                    transport=redis_transport,
                    session_orchestrator=svc._session_orchestrator,
                    job_processor=job_proc,
                    require_approval_expiry=True,
                )
            else:
                app.state.hitl_coordinator = None

            async def _dependencies_ready() -> bool:
                if getattr(app.state, "request_service", None) is None:
                    return False
                if not await _db_ready():
                    return False
                pool = getattr(ckpt, "conn", None)
                if pool is not None:
                    try:
                        async with pool.connection() as pg_conn:
                            await pg_conn.execute("SELECT 1")
                    except Exception:
                        return False
                return True

            app.state.readiness_check = readiness_check or _dependencies_ready
            try:
                yield
            finally:
                if redis_client is not None and hasattr(redis_client, "aclose"):
                    await redis_client.aclose()
                await http_client.aclose()
                await dispose_database_engine(engine)

    app = FastAPI(
        title="Support Agent Orchestrator",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_correlation_middleware(request: Request, call_next: Any) -> Any:
        raw_id = request.headers.get("X-Request-ID")
        correlation_id = (
            raw_id
            if raw_id is not None and _SAFE_REQUEST_ID_RE.fullmatch(raw_id) is not None
            else str(uuid4())
        )
        request.state.correlation_id = correlation_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = correlation_id
        return response

    @app.exception_handler(AuthenticationRequiredError)
    async def _auth_required_handler(_: Request, exc: AuthenticationRequiredError) -> JSONResponse:
        return _error_response(401, "UNAUTHORIZED", str(exc))

    @app.exception_handler(IdentityResolutionError)
    async def _identity_err_handler(_: Request, exc: IdentityResolutionError) -> JSONResponse:
        return _error_response(401, "UNAUTHORIZED", str(exc))

    @app.exception_handler(RefundApprovalAuthorizationError)
    async def _approval_forbidden_handler(
        _: Request, exc: RefundApprovalAuthorizationError
    ) -> JSONResponse:
        return _error_response(403, "FORBIDDEN", str(exc))

    @app.exception_handler(BackendAuthorizationError)
    async def _forbidden_handler(_: Request, exc: BackendAuthorizationError) -> JSONResponse:
        return _error_response(403, "FORBIDDEN", str(exc))

    @app.exception_handler(BackendNotFoundError)
    async def _not_found_handler(_: Request, exc: BackendNotFoundError) -> JSONResponse:
        return _error_response(404, "NOT_FOUND", str(exc))

    @app.exception_handler(BackendUnavailableError)
    async def _unavailable_handler(_: Request, exc: BackendUnavailableError) -> JSONResponse:
        return _error_response(503, "SERVICE_UNAVAILABLE", str(exc))

    @app.exception_handler(RequestAcceptanceConflictError)
    async def _conflict_handler(_: Request, exc: RequestAcceptanceConflictError) -> JSONResponse:
        return _error_response(409, "CONFLICT", str(exc))

    @app.exception_handler(DuplicateExecutionNotReplayableError)
    async def _dup_conflict_handler(
        _: Request, exc: DuplicateExecutionNotReplayableError
    ) -> JSONResponse:
        return _error_response(409, "CONFLICT", str(exc))

    @app.exception_handler(StaleLeaseError)
    async def _stale_lease_handler(_: Request, exc: StaleLeaseError) -> JSONResponse:
        return _error_response(409, "CONFLICT", str(exc))

    @app.exception_handler(ExecutionTransitionError)
    async def _transition_handler(_: Request, exc: ExecutionTransitionError) -> JSONResponse:
        return _error_response(409, "CONFLICT", str(exc))

    @app.exception_handler(BackendValidationError)
    async def _backend_val_handler(_: Request, exc: BackendValidationError) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", str(exc))

    @app.exception_handler(RefundApprovalDecisionError)
    async def _decision_val_handler(_: Request, exc: RefundApprovalDecisionError) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", str(exc))

    @app.exception_handler(InternalServiceAuthError)
    async def _internal_auth_handler(_: Request, exc: InternalServiceAuthError) -> JSONResponse:
        return _error_response(401, "UNAUTHORIZED", str(exc))

    @app.exception_handler(InternalServiceUnavailableError)
    async def _internal_unavail_handler(
        _: Request, exc: InternalServiceUnavailableError
    ) -> JSONResponse:
        return _error_response(503, "SERVICE_UNAVAILABLE", str(exc))

    @app.exception_handler(HitlDecisionValidationError)
    async def _hitl_val_handler(_: Request, exc: HitlDecisionValidationError) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", str(exc))

    @app.exception_handler(HitlCorrelationError)
    async def _hitl_corr_handler(_: Request, exc: HitlCorrelationError) -> JSONResponse:
        return _error_response(409, "CONFLICT", str(exc))

    @app.exception_handler(HitlDecisionInProgressError)
    async def _hitl_in_progress_handler(
        _: Request, exc: HitlDecisionInProgressError
    ) -> JSONResponse:
        return _error_response(409, "CONFLICT", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _request_validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return _error_response(
            422,
            "VALIDATION_ERROR",
            "Request validation failed",
            details=sanitized,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
        message = exc.detail if isinstance(exc.detail, str) else "Request failed"
        return _error_response(exc.status_code, code, message)

    @app.exception_handler(Exception)
    async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        correlation_id = getattr(request.state, "correlation_id", "-")
        logger.warning("Unhandled API error (%s) request_id=%s", type(exc).__name__, correlation_id)
        return _error_response(500, "INTERNAL_ERROR", "An internal orchestration error occurred")

    @app.get("/health/live", response_model=HealthResponse)
    async def health_live() -> HealthResponse:
        return HealthResponse(status="alive")

    @app.get("/health/ready", response_model=HealthResponse)
    async def health_ready(request: Request) -> JSONResponse | HealthResponse:
        check: ReadinessCheck | None = getattr(request.app.state, "readiness_check", None)
        if check is not None and not await check():
            return _error_response(503, "SERVICE_UNAVAILABLE", "Database dependency is not ready")
        return HealthResponse(status="ready")

    @app.post("/api/v1/sessions/turns", response_model=SessionTurnResponse)
    async def submit_session_turn(
        payload: SessionTurnRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> SessionTurnResponse:
        svc: AuthenticatedRequestService = request.app.state.request_service
        result = await svc.handle_session_turn(
            authorization=authorization,
            conversation_id=payload.conversation_id,
            request_id=payload.request_id,
            message_text=payload.message,
        )
        assert isinstance(result, SessionTurnResult)
        return _to_turn_response(result)

    @app.post(
        "/api/v1/executions/{execution_id}/refund-decision",
        response_model=SessionTurnResponse,
    )
    async def submit_refund_decision(
        execution_id: UUID,
        payload: RefundDecisionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> SessionTurnResponse:
        svc: AuthenticatedRequestService = request.app.state.request_service
        result = await svc.submit_refund_decision(
            authorization=authorization,
            conversation_id=payload.conversation_id,
            execution_id=execution_id,
            decision=payload.decision,
            approval_token=payload.approval_token,
        )
        assert isinstance(result, SessionTurnResult)
        return _to_turn_response(result)

    @app.get("/api/v1/executions/{execution_id}", response_model=ExecutionStatusResponse)
    async def get_execution_status(
        execution_id: UUID,
        request: Request,
        conversation_id: str = Query(..., min_length=1, max_length=200),
        authorization: str | None = Header(default=None),
    ) -> ExecutionStatusResponse | JSONResponse:
        svc: AuthenticatedRequestService = request.app.state.request_service
        result = await svc.get_execution_status(
            authorization=authorization,
            conversation_id=conversation_id,
            execution_id=execution_id,
        )
        assert isinstance(result, SessionTurnStatusResult)
        if result.status is None:
            return _error_response(404, "NOT_FOUND", "Execution not found")
        return ExecutionStatusResponse(
            execution_id=result.execution_id,
            status=result.status,
            response_text=result.response_text,
        )

    async def _verify_internal(
        request: Request,
        x_service_id: str | None,
        x_timestamp: str | None,
        x_request_id: str | None,
        x_service_signature: str | None,
        raw_body: bytes,
    ) -> JSONResponse | None:
        verifier: InternalServiceVerifier | None = getattr(
            request.app.state, "internal_verifier", None
        )
        if verifier is None:
            return _error_response(
                503,
                "SERVICE_UNAVAILABLE",
                "Internal service authentication is not configured",
            )
        await verifier.verify_request(
            service_id=x_service_id,
            timestamp=x_timestamp,
            signature=x_service_signature,
            method=request.method,
            path=request.url.path,
            raw_body=raw_body,
            request_id=x_request_id,
        )
        return None

    @app.get(
        "/internal/conversations",
        response_model=ConversationListResponse,
        include_in_schema=False,
    )
    async def list_internal_conversations(
        request: Request,
        org_id: Annotated[UUID, Query(...)],
        user_id: Annotated[UUID, Query(...)],
        mode: Annotated[Literal["customer", "copilot"] | None, Query()] = None,
        ticket_id: Annotated[UUID | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        x_service_id: Annotated[str | None, Header(alias="X-Service-Id")] = None,
        x_timestamp: Annotated[str | None, Header(alias="X-Timestamp")] = None,
        x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
        x_service_signature: Annotated[str | None, Header(alias="X-Service-Signature")] = None,
    ) -> ConversationListResponse | JSONResponse:
        raw_body = await request.body()
        auth_err = await _verify_internal(
            request, x_service_id, x_timestamp, x_request_id, x_service_signature, raw_body
        )
        if auth_err is not None:
            return auth_err

        repo: ConversationHistoryRepository | None = getattr(
            request.app.state, "conversation_repo", None
        )
        if repo is None:
            return _error_response(
                503,
                "SERVICE_UNAVAILABLE",
                "Conversation history repository is not available",
            )

        list_kwargs: dict[str, Any] = {
            "org_id": org_id,
            "user_id": user_id,
            "mode": mode,
            "limit": limit,
            "offset": offset,
        }
        if ticket_id is not None:
            list_kwargs["ticket_id"] = ticket_id
        page = await repo.list_conversations(**list_kwargs)
        return ConversationListResponse(
            items=[
                ConversationSummaryResponse(**item.model_dump())
                for item in page.items
            ],
            total=page.total,
            limit=page.limit,
            offset=page.offset,
        )

    @app.get(
        "/internal/conversations/{conversation_id}/messages",
        response_model=ConversationMessagesResponse,
        include_in_schema=False,
    )
    async def list_internal_conversation_messages(
        conversation_id: str,
        request: Request,
        org_id: Annotated[UUID, Query(...)],
        user_id: Annotated[UUID, Query(...)],
        mode: Annotated[Literal["customer", "copilot"] | None, Query()] = None,
        ticket_id: Annotated[UUID | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
        x_service_id: Annotated[str | None, Header(alias="X-Service-Id")] = None,
        x_timestamp: Annotated[str | None, Header(alias="X-Timestamp")] = None,
        x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
        x_service_signature: Annotated[str | None, Header(alias="X-Service-Signature")] = None,
    ) -> ConversationMessagesResponse | JSONResponse:
        raw_body = await request.body()
        auth_err = await _verify_internal(
            request, x_service_id, x_timestamp, x_request_id, x_service_signature, raw_body
        )
        if auth_err is not None:
            return auth_err

        repo: ConversationHistoryRepository | None = getattr(
            request.app.state, "conversation_repo", None
        )
        if repo is None:
            return _error_response(
                503,
                "SERVICE_UNAVAILABLE",
                "Conversation history repository is not available",
            )

        msg_kwargs: dict[str, Any] = {
            "org_id": org_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "mode": mode,
            "limit": limit,
            "offset": offset,
        }
        if ticket_id is not None:
            msg_kwargs["ticket_id"] = ticket_id
        page = await repo.list_conversation_messages(**msg_kwargs)
        if page is None:
            return _error_response(404, "NOT_FOUND", "Conversation not found")

        return ConversationMessagesResponse(
            conversation_id=page.conversation_id,
            thread_id=page.thread_id,
            mode=page.mode,
            messages=[
                ConversationMessageItemResponse(**msg.model_dump())
                for msg in page.messages
            ],
            total=page.total,
            limit=page.limit,
            offset=page.offset,
        )

    @app.post(
        "/internal/hitl/validate",
        response_model=None,
        include_in_schema=False,
    )
    async def validate_internal_hitl_decision(
        request: Request,
        x_service_id: str | None = Header(default=None, alias="X-Service-Id"),
        x_timestamp: str | None = Header(default=None, alias="X-Timestamp"),
        x_request_id: str | None = Header(default=None, alias="X-Request-ID"),
        x_service_signature: str | None = Header(default=None, alias="X-Service-Signature"),
    ) -> dict[str, Any] | JSONResponse:
        raw_body = await request.body()
        auth_err = await _verify_internal(
            request, x_service_id, x_timestamp, x_request_id, x_service_signature, raw_body
        )
        if auth_err is not None:
            return auth_err

        try:
            decoded = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HitlDecisionValidationError("Malformed HITL validation JSON body") from exc

        try:
            payload = HitlDecisionValidatePayload.model_validate(decoded)
        except ValidationError as exc:
            raise HitlDecisionValidationError("Invalid HITL validation payload") from exc

        coordinator: HitlDecisionCoordinator | None = getattr(
            request.app.state, "hitl_coordinator", None
        )
        if coordinator is None:
            return _error_response(
                503,
                "SERVICE_UNAVAILABLE",
                "HITL decision coordinator is not available",
            )

        effective_mode = await coordinator.validate_decision_correlation(payload)
        return {"valid": True, "mode": effective_mode}

    @app.post(
        "/internal/hitl/decision",
        response_model=InternalHitlDecisionResponse,
        include_in_schema=False,
    )
    async def receive_internal_hitl_decision(
        request: Request,
        x_service_id: str | None = Header(default=None, alias="X-Service-Id"),
        x_timestamp: str | None = Header(default=None, alias="X-Timestamp"),
        x_request_id: str | None = Header(default=None, alias="X-Request-ID"),
        x_service_signature: str | None = Header(default=None, alias="X-Service-Signature"),
    ) -> InternalHitlDecisionResponse | JSONResponse:
        raw_body = await request.body()
        auth_err = await _verify_internal(
            request, x_service_id, x_timestamp, x_request_id, x_service_signature, raw_body
        )
        if auth_err is not None:
            return auth_err

        try:
            decoded = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HitlDecisionValidationError("Malformed HITL decision JSON body") from exc

        try:
            payload = HitlDecisionPayload.model_validate(decoded)
        except ValidationError as exc:
            raise HitlDecisionValidationError("Invalid HITL decision payload") from exc

        coordinator: HitlDecisionCoordinator | None = getattr(
            request.app.state, "hitl_coordinator", None
        )
        if coordinator is None:
            return _error_response(
                503,
                "SERVICE_UNAVAILABLE",
                "HITL decision coordinator is not available",
            )

        outcome = await coordinator.process_decision(payload)
        return InternalHitlDecisionResponse(
            status=outcome.status,
            decision_id=outcome.decision_id,
            execution_id=outcome.execution_id,
            decision=outcome.decision,
        )

    return app


app = create_app()
