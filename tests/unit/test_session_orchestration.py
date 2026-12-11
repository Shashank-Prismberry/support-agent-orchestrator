"""Deterministic unit tests for SessionOrchestrationService."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.session_orchestration import (
    DuplicateExecutionNotReplayableError,
    MissingAssistantResponseError,
    SessionOrchestrationService,
)
from support_agent_orchestrator.application.specialist_executor import get_request_auth_token
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import InternalGraphInput
from support_agent_orchestrator.domain.memory import PersistedSessionMessage
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.ports.memory import SessionMemoryRepository

ORG_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")


def _user_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=USER_ID,
        email="bob@orga.com",
        full_name="Bob Agent",
        org_id=ORG_ID,
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org",),
        authorized_kb_tiers=("public",),
    )


class _FakeAcceptor:
    def __init__(self, record: AtomicAcceptanceRecord) -> None:
        self._record = record

    async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
        return self._record


class _FakeMemoryRepo(SessionMemoryRepository):
    def __init__(
        self,
        *,
        history: tuple[HumanMessage | AIMessage, ...] = (),
        replayed_text: str | None = None,
        execution_status: str | None = "completed",
    ) -> None:
        self.history = history
        self.replayed_text = replayed_text
        self.execution_status = execution_status
        self.statuses: list[str] = []
        self.running_calls: list[tuple[UUID, TrustedRequestScope]] = []
        self.failed_calls: list[tuple[UUID, TrustedRequestScope]] = []
        self.completed_content: str | None = None
        self.excluded_ids: list[UUID | None] = []

    async def load_recent_messages(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = 20,
        exclude_message_id: UUID | None = None,
    ) -> tuple[HumanMessage | AIMessage, ...]:
        self.excluded_ids.append(exclude_message_id)
        return self.history[:limit]

    async def complete_turn(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        content: str,
    ) -> None:
        self.statuses.append("completed")
        self.completed_content = content

    async def mark_running(self, *, execution_id: UUID, scope: TrustedRequestScope) -> None:
        self.statuses.append("running")
        self.running_calls.append((execution_id, scope))

    async def mark_failed(self, *, execution_id: UUID, scope: TrustedRequestScope) -> None:
        self.statuses.append("failed")
        self.failed_calls.append((execution_id, scope))

    async def mark_cancelled(self, *, execution_id: UUID, scope: TrustedRequestScope) -> None:
        self.statuses.append("cancelled")

    async def get_assistant_response(
        self, *, execution_id: UUID, scope: TrustedRequestScope
    ) -> str | None:
        return self.replayed_text

    async def get_execution_status(
        self, *, execution_id: UUID, scope: TrustedRequestScope
    ) -> str | None:
        return self.execution_status

    async def load_messages_with_metadata(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = 20,
        exclude_message_id: UUID | None = None,
    ) -> tuple[PersistedSessionMessage, ...]:
        self.excluded_ids.append(exclude_message_id)
        now = datetime.now(UTC)
        return tuple(
            PersistedSessionMessage(
                message_id=uuid4(),
                role="human" if isinstance(m, HumanMessage) else "ai",
                content=str(m.content),
                message_order=idx + 1,
                created_at=now,
            )
            for idx, m in enumerate(self.history[:limit])
        )

    async def search_conversation_messages(
        self,
        scope: TrustedRequestScope,
        *,
        terms: object,
        limit: int = 20,
        before_message_order: int | None = None,
    ) -> tuple[PersistedSessionMessage, ...]:
        return ()


class _FakeGraph:
    def __init__(
        self,
        *,
        result: WorkflowResult | None = None,
        exc: BaseException | None = None,
    ) -> None:
        self._result = result
        self._exc = exc
        self.inputs: list[InternalGraphInput] = []
        self.seen_tokens: list[str | None] = []

    async def ainvoke(self, graph_input: InternalGraphInput) -> WorkflowResult:
        self.inputs.append(graph_input)
        self.seen_tokens.append(get_request_auth_token())
        if self._exc is not None:
            raise self._exc
        assert self._result is not None
        return self._result


async def test_new_turn_loads_history_executes_graph_and_completes() -> None:
    exec_id, msg_id = uuid4(), uuid4()
    acceptor = _FakeAcceptor(
        AtomicAcceptanceRecord(
            outcome="accepted",
            execution_id=exec_id,
            message_id=msg_id,
        )
    )
    repo = _FakeMemoryRepo(
        history=(HumanMessage(content="Hi"), AIMessage(content="Hello!")),
    )
    graph = _FakeGraph(
        result=WorkflowResult(
            state={
                "messages": [AIMessage(content="Ticket TKT-101 is open.")],
                "user_context": _user_context(),
                "active_agent": "triage",
                "approval_status": "not_required",
            },
            disposition="quick",
        )
    )
    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(acceptor),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
    )

    res = await svc.handle_turn(
        user_context=_user_context(),
        auth_token="jwt-secret-token",
        conversation_id="conv-1",
        request_id="req-1",
        message_text="Check TKT-101",
    )

    assert res.outcome == "executed"
    assert res.execution_id == exec_id
    assert res.response_text == "Ticket TKT-101 is open."
    assert repo.statuses == ["running", "completed"]
    assert repo.completed_content == "Ticket TKT-101 is open."
    assert repo.excluded_ids == [msg_id]
    assert [m.content for m in graph.inputs[0].messages] == ["Hi", "Hello!", "Check TKT-101"]
    assert graph.seen_tokens == ["jwt-secret-token"]
    assert get_request_auth_token() is None


async def test_completed_duplicate_replays_without_invoking_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_id = uuid4()
    acceptor = _FakeAcceptor(
        AtomicAcceptanceRecord(
            outcome="duplicate",
            execution_id=exec_id,
            message_id=uuid4(),
            stored_fingerprint_version=1,
        )
    )
    repo = _FakeMemoryRepo(replayed_text="Stored AI reply", execution_status="completed")
    graph = _FakeGraph()
    context_assembler = ContextAssemblyService(memory_repository=repo)
    assemble_calls = 0
    original_assemble = context_assembler.assemble_context

    async def _spy_assemble(*args: object, **kwargs: object) -> object:
        nonlocal assemble_calls
        assemble_calls += 1
        return await original_assemble(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(context_assembler, "assemble_context", _spy_assemble)

    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(acceptor),
        memory_repository=repo,
        context_assembler=context_assembler,
        graph=graph,
    )

    res = await svc.handle_turn(
        user_context=_user_context(),
        auth_token="jwt-token",
        conversation_id="conv-1",
        request_id="req-1",
        message_text="Check TKT-101",
    )

    assert res.outcome == "replayed"
    assert res.response_text == "Stored AI reply"
    assert assemble_calls == 0
    assert graph.inputs == []
    assert repo.completed_content is None
    assert repo.statuses == []


async def test_active_duplicate_and_conversation_busy_skip_graph() -> None:
    for outcome, status, expected in [
        ("duplicate", "running", "in_progress"),
        ("conversation_busy", None, "conversation_busy"),
    ]:
        acceptor = _FakeAcceptor(
            AtomicAcceptanceRecord(
                outcome=outcome,  # type: ignore[arg-type]
                execution_id=uuid4() if outcome == "duplicate" else None,
                message_id=uuid4() if outcome == "duplicate" else None,
                stored_fingerprint_version=1 if outcome == "duplicate" else None,
            )
        )
        graph = _FakeGraph()
        repo = _FakeMemoryRepo(execution_status=status)
        svc = SessionOrchestrationService(
            acceptance_service=RequestAcceptanceService(acceptor),
            memory_repository=repo,
            context_assembler=ContextAssemblyService(memory_repository=repo),
            graph=graph,
        )
        res = await svc.handle_turn(
            user_context=_user_context(),
            auth_token="jwt-token",
            conversation_id="conv-1",
            request_id="req-1",
            message_text="Hello",
        )
        assert res.outcome == expected
        assert graph.inputs == []


async def test_failed_duplicate_raises_non_replayable_error() -> None:
    acceptor = _FakeAcceptor(
        AtomicAcceptanceRecord(
            outcome="duplicate",
            execution_id=uuid4(),
            message_id=uuid4(),
            stored_fingerprint_version=1,
        )
    )
    repo = _FakeMemoryRepo(execution_status="failed")
    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(acceptor),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=_FakeGraph(),
    )
    with pytest.raises(DuplicateExecutionNotReplayableError):
        await svc.handle_turn(
            user_context=_user_context(),
            auth_token="jwt-token",
            conversation_id="conv-1",
            request_id="req-1",
            message_text="Hello",
        )


async def test_graph_failure_and_cancellation_update_status_and_reset_token() -> None:
    for exc, expected_status in [
        (RuntimeError("boom"), "failed"),
        (asyncio.CancelledError(), "cancelled"),
    ]:
        acceptor = _FakeAcceptor(
            AtomicAcceptanceRecord(
                outcome="accepted",
                execution_id=uuid4(),
                message_id=uuid4(),
            )
        )
        repo = _FakeMemoryRepo()
        svc = SessionOrchestrationService(
            acceptance_service=RequestAcceptanceService(acceptor),
            memory_repository=repo,
            context_assembler=ContextAssemblyService(memory_repository=repo),
            graph=_FakeGraph(exc=exc),
        )
        with pytest.raises(type(exc)):
            await svc.handle_turn(
                user_context=_user_context(),
                auth_token="jwt-token",
                conversation_id="conv-1",
                request_id="req-1",
                message_text="Hello",
            )
        assert repo.statuses == ["running", expected_status]
        assert get_request_auth_token() is None


async def test_non_ai_or_empty_response_marks_failed() -> None:
    acceptor = _FakeAcceptor(
        AtomicAcceptanceRecord(
            outcome="accepted",
            execution_id=uuid4(),
            message_id=uuid4(),
        )
    )
    repo = _FakeMemoryRepo()
    graph = _FakeGraph(
        result=WorkflowResult(
            state={
                "messages": [ToolMessage(content="raw", tool_call_id="1")],
                "user_context": _user_context(),
                "active_agent": "triage",
                "approval_status": "not_required",
            },
            disposition="quick",
        )
    )
    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(acceptor),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
    )
    with pytest.raises(MissingAssistantResponseError):
        await svc.handle_turn(
            user_context=_user_context(),
            auth_token="jwt-token",
            conversation_id="conv-1",
            request_id="req-1",
            message_text="Hello",
        )
    assert repo.statuses == ["running", "failed"]


async def test_context_assembly_failure_marks_execution_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_id = uuid4()
    acceptor = _FakeAcceptor(
        AtomicAcceptanceRecord(
            outcome="accepted",
            execution_id=exec_id,
            message_id=uuid4(),
        )
    )
    repo = _FakeMemoryRepo()
    graph = _FakeGraph()
    context_assembler = ContextAssemblyService(memory_repository=repo)

    async def _failing_assemble(*args: object, **kwargs: object) -> object:
        raise RuntimeError("context assembly failed")

    monkeypatch.setattr(context_assembler, "assemble_context", _failing_assemble)

    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(acceptor),
        memory_repository=repo,
        context_assembler=context_assembler,
        graph=graph,
    )

    with pytest.raises(RuntimeError, match="context assembly failed"):
        await svc.handle_turn(
            user_context=_user_context(),
            auth_token="jwt-token",
            conversation_id="conv-1",
            request_id="req-1",
            message_text="Hello",
        )

    expected_scope = TrustedRequestScope(
        org_id=ORG_ID,
        user_id=USER_ID,
        conversation_id="conv-1",
    )
    assert repo.statuses == ["running", "failed"]
    assert repo.running_calls == [(exec_id, expected_scope)]
    assert repo.failed_calls == [(exec_id, expected_scope)]
    assert graph.inputs == []
