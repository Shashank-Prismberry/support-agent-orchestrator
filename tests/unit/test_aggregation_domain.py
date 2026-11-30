"""Unit tests for aggregation domain contracts and validation."""

import pytest
from pydantic import ValidationError

from support_agent_orchestrator.domain.aggregation import (
    AggregatedEvidence,
    AggregatedExecutionOutcome,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.execution import EvidenceRef, TaskResult


def _make_evidence(
    source_type: str = "kb_passage",
    identifier: str = "doc-1",
    summary: str = "Relevant policy snippet",
) -> EvidenceRef:
    return EvidenceRef(
        source_type=source_type,  # type: ignore[arg-type]
        identifier=identifier,
        summary=summary,
    )


def _make_task_outcome(
    task_id: str = "task-1",
    status: str = "succeeded",
    specialist: str | None = "knowledge",
    summary: str = "Completed task successfully",
    safe_error_code: str | None = None,
    blocked_by: tuple[str, ...] = (),
) -> TaskOutcomeSummary:
    return TaskOutcomeSummary(
        task_id=task_id,
        status=status,  # type: ignore[arg-type]
        specialist=specialist,  # type: ignore[arg-type]
        summary=summary,
        safe_error_code=safe_error_code,
        blocked_by=blocked_by,
    )


class TestTaskOutcomeSummary:
    def test_valid_succeeded_outcome(self) -> None:
        outcome = _make_task_outcome(task_id="t1", status="succeeded")
        assert outcome.task_id == "t1"
        assert outcome.status == "succeeded"
        assert outcome.specialist == "knowledge"
        assert outcome.summary == "Completed task successfully"
        assert outcome.safe_error_code is None
        assert outcome.blocked_by == ()

    def test_succeeded_with_error_code_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot contain an error code"):
            _make_task_outcome(status="succeeded", safe_error_code="PROVIDER_FAILURE")

    def test_succeeded_with_blocked_by_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot specify blocked_by"):
            _make_task_outcome(status="succeeded", blocked_by=("t2",))

    def test_valid_blocked_outcome(self) -> None:
        outcome = _make_task_outcome(
            task_id="t2",
            status="blocked",
            summary="Blocked by prerequisite",
            blocked_by=("t1",),
        )
        assert outcome.status == "blocked"
        assert outcome.blocked_by == ("t1",)

    def test_blocked_without_blocked_by_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must specify at least one blocking dependency"):
            _make_task_outcome(status="blocked", blocked_by=())

    def test_blocked_by_self_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot be blocked by itself"):
            _make_task_outcome(task_id="t1", status="blocked", blocked_by=("t1",))

    def test_blocked_with_error_code_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot specify a failure error code"):
            _make_task_outcome(
                status="blocked",
                blocked_by=("t1",),
                safe_error_code="PROVIDER_FAILURE",
            )

    def test_blocked_duplicate_blockers_rejected(self) -> None:
        with pytest.raises(ValidationError, match="blocked_by contains duplicate"):
            _make_task_outcome(status="blocked", blocked_by=("t1", "t1"))

    def test_valid_failed_outcome(self) -> None:
        outcome = _make_task_outcome(
            status="failed",
            summary="Provider call failed",
            safe_error_code="PROVIDER_FAILURE",
        )
        assert outcome.status == "failed"
        assert outcome.safe_error_code == "PROVIDER_FAILURE"

    def test_failed_with_blocked_by_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot specify blocked_by"):
            _make_task_outcome(
                status="failed",
                safe_error_code="PROVIDER_FAILURE",
                blocked_by=("t1",),
            )

    def test_valid_cancelled_outcome(self) -> None:
        outcome = _make_task_outcome(
            status="cancelled",
            summary="Task was cancelled",
        )
        assert outcome.status == "cancelled"

    def test_cancelled_with_blocked_by_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot specify blocked_by"):
            _make_task_outcome(
                status="cancelled",
                blocked_by=("t1",),
            )

    def test_from_task_result_factory(self) -> None:
        tr = TaskResult(
            task_id="t1",
            status="succeeded",
            summary="Done",
            evidence=(_make_evidence(),),
        )
        outcome = TaskOutcomeSummary.from_task_result(tr, specialist="billing")
        assert outcome.task_id == "t1"
        assert outcome.status == "succeeded"
        assert outcome.specialist == "billing"
        assert outcome.summary == "Done"

    def test_from_task_result_invalid_type_raises(self) -> None:
        with pytest.raises(TypeError, match="requires a TaskResult instance"):
            TaskOutcomeSummary.from_task_result("not-a-task-result")  # type: ignore[arg-type]

    def test_immutability(self) -> None:
        outcome = _make_task_outcome()
        with pytest.raises(ValidationError):
            outcome.summary = "New summary"  # type: ignore[misc]


class TestAggregatedEvidence:
    def test_provenance_preservation(self) -> None:
        ev_ref = _make_evidence(source_type="ticket", identifier="TCK-100", summary="Summary")
        agg_ev = AggregatedEvidence(task_id="t1", evidence=ev_ref)

        assert agg_ev.task_id == "t1"
        assert agg_ev.evidence == ev_ref
        assert agg_ev.source_type == "ticket"
        assert agg_ev.identifier == "TCK-100"
        assert agg_ev.summary == "Summary"

    def test_immutability(self) -> None:
        agg_ev = AggregatedEvidence(task_id="t1", evidence=_make_evidence())
        with pytest.raises(ValidationError):
            agg_ev.task_id = "t2"  # type: ignore[misc]


class TestAggregatedExecutionOutcome:
    def test_valid_completed_outcome(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="succeeded")
        ev1 = AggregatedEvidence(task_id="t1", evidence=_make_evidence(identifier="doc-1"))
        ev2 = AggregatedEvidence(task_id="t2", evidence=_make_evidence(identifier="doc-2"))

        outcome = AggregatedExecutionOutcome(
            disposition="completed",
            task_outcomes=(t1, t2),
            evidence=(ev1, ev2),
        )
        assert outcome.disposition == "completed"
        assert len(outcome.task_outcomes) == 2
        assert len(outcome.evidence) == 2
        assert outcome.failure_reason is None

    def test_completed_rejected_if_any_task_failed(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="failed", safe_error_code="PROVIDER_FAILURE")
        with pytest.raises(ValidationError, match="requires all tasks to succeed"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(t1, t2),
            )

    def test_completed_rejected_if_any_task_blocked(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="blocked", blocked_by=("t1",))
        with pytest.raises(ValidationError, match="requires all tasks to succeed"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(t1, t2),
            )

    def test_completed_rejected_if_failure_reason_provided(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        with pytest.raises(ValidationError, match="cannot have a failure_reason"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(t1,),
                failure_reason="Something failed",
            )

    def test_valid_partial_failure_outcome(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="failed", safe_error_code="PROVIDER_FAILURE")
        t3 = _make_task_outcome(task_id="t3", status="blocked", blocked_by=("t2",))

        outcome = AggregatedExecutionOutcome(
            disposition="partial_failure",
            task_outcomes=(t1, t2, t3),
            failure_reason="One or more tasks failed",
        )
        assert outcome.disposition == "partial_failure"
        assert outcome.failure_reason == "One or more tasks failed"

    def test_partial_failure_rejected_if_no_succeeded_tasks(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="failed", safe_error_code="PROVIDER_FAILURE")
        with pytest.raises(ValidationError, match="requires at least one succeeded task"):
            AggregatedExecutionOutcome(
                disposition="partial_failure",
                task_outcomes=(t1,),
            )

    def test_partial_failure_rejected_if_all_succeeded(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        with pytest.raises(ValidationError, match="cannot have all tasks succeeded"):
            AggregatedExecutionOutcome(
                disposition="partial_failure",
                task_outcomes=(t1,),
            )

    def test_valid_failed_outcome(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="failed", safe_error_code="PROVIDER_FAILURE")
        t2 = _make_task_outcome(task_id="t2", status="blocked", blocked_by=("t1",))

        outcome = AggregatedExecutionOutcome(
            disposition="failed",
            task_outcomes=(t1, t2),
            failure_reason="All root tasks failed",
        )
        assert outcome.disposition == "failed"

    def test_failed_rejected_if_any_succeeded(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="failed", safe_error_code="PROVIDER_FAILURE")
        with pytest.raises(ValidationError, match="cannot have succeeded tasks"):
            AggregatedExecutionOutcome(
                disposition="failed",
                task_outcomes=(t1, t2),
            )

    def test_failed_rejected_if_all_cancelled(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="cancelled")
        with pytest.raises(ValidationError, match="must have disposition 'cancelled'"):
            AggregatedExecutionOutcome(
                disposition="failed",
                task_outcomes=(t1,),
            )

    def test_valid_cancelled_outcome(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="cancelled")
        outcome = AggregatedExecutionOutcome(
            disposition="cancelled",
            task_outcomes=(t1,),
            failure_reason="Operation cancelled by user",
        )
        assert outcome.disposition == "cancelled"

    def test_cancelled_rejected_if_no_cancelled_tasks(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="failed", safe_error_code="PROVIDER_FAILURE")
        with pytest.raises(ValidationError, match="requires at least one cancelled task"):
            AggregatedExecutionOutcome(
                disposition="cancelled",
                task_outcomes=(t1,),
            )

    def test_cancelled_rejected_if_any_succeeded(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="cancelled")
        with pytest.raises(ValidationError, match="must have disposition 'partial_failure'"):
            AggregatedExecutionOutcome(
                disposition="cancelled",
                task_outcomes=(t1, t2),
            )

    def test_duplicate_task_ids_rejected(self) -> None:
        t1a = _make_task_outcome(task_id="t1", status="succeeded")
        t1b = _make_task_outcome(task_id="t1", status="succeeded")
        with pytest.raises(ValidationError, match="contains duplicate task IDs"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(t1a, t1b),
            )

    def test_empty_task_outcomes_rejected(self) -> None:
        with pytest.raises(ValidationError, match="requires at least one task outcome"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(),
            )

    def test_evidence_references_unknown_task_rejected(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        ev = AggregatedEvidence(task_id="t99", evidence=_make_evidence())
        with pytest.raises(ValidationError, match="references unknown task_id 't99'"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(t1,),
                evidence=(ev,),
            )

    def test_evidence_non_deterministic_ordering_rejected(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        t2 = _make_task_outcome(task_id="t2", status="succeeded")
        # Ordering must be sorted by (task_id, source_type, identifier)
        ev_t2 = AggregatedEvidence(task_id="t2", evidence=_make_evidence(identifier="doc-1"))
        ev_t1 = AggregatedEvidence(task_id="t1", evidence=_make_evidence(identifier="doc-2"))

        with pytest.raises(ValidationError, match="must be deterministically sorted"):
            AggregatedExecutionOutcome(
                disposition="completed",
                task_outcomes=(t1, t2),
                evidence=(ev_t2, ev_t1),  # Out of order!
            )

    def test_immutability(self) -> None:
        t1 = _make_task_outcome(task_id="t1", status="succeeded")
        outcome = AggregatedExecutionOutcome(
            disposition="completed",
            task_outcomes=(t1,),
        )
        with pytest.raises(ValidationError):
            outcome.disposition = "failed"  # type: ignore[misc]
