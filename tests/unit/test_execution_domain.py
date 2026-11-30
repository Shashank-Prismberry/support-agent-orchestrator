import types

import pytest
from pydantic import ValidationError

from support_agent_orchestrator.domain.execution import (
    ALLOWED_TRANSITIONS,
    NONTERMINAL_STATUSES,
    TERMINAL_STATUSES,
    DagExecutionState,
    EvidenceRef,
    InvalidTaskTransitionError,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.planning import PlannedTask, ValidatedPlan


def make_plan() -> ValidatedPlan:
    task_1 = PlannedTask(
        task_id="task-1",
        specialist="triage",
        objective="Analyze the initial report",
        expected_outputs=("Summary of ticket issue",),
        depends_on=(),
    )
    task_2 = PlannedTask(
        task_id="task-2",
        specialist="knowledge",
        objective="Retrieve policy documentation",
        expected_outputs=("Relevant refund policy clauses",),
        depends_on=("task-1",),
    )
    task_3 = PlannedTask(
        task_id="task-3",
        specialist="billing",
        objective="Calculate potential refund",
        expected_outputs=("Refund breakdown",),
        depends_on=("task-2",),
    )
    return ValidatedPlan(tasks=(task_1, task_2, task_3))


# --- EvidenceRef Tests ---


def test_evidence_ref_valid_across_all_source_types() -> None:
    for source in ("ticket", "kb_passage", "invoice", "system"):
        ref = EvidenceRef(
            source_type=source,  # type: ignore[arg-type]
            identifier="REF-12345",
            summary="Verified evidence summary",
        )
        assert ref.source_type == source
        assert ref.identifier == "REF-12345"
        assert ref.summary == "Verified evidence summary"


def test_evidence_ref_rejects_invalid_source_type() -> None:
    with pytest.raises(ValidationError):
        EvidenceRef(
            source_type="unsupported_source",  # type: ignore[arg-type]
            identifier="REF-1",
            summary="Summary",
        )


@pytest.mark.parametrize("identifier", ["", "   ", " \t\n "])
def test_evidence_ref_rejects_empty_or_whitespace_identifier(identifier: str) -> None:
    with pytest.raises(ValidationError):
        EvidenceRef(source_type="ticket", identifier=identifier, summary="Summary")


@pytest.mark.parametrize("summary", ["", "   ", " \t\n "])
def test_evidence_ref_rejects_empty_or_whitespace_summary(summary: str) -> None:
    with pytest.raises(ValidationError):
        EvidenceRef(source_type="ticket", identifier="ID-1", summary=summary)


def test_evidence_ref_rejects_lengths_exceeding_bounds() -> None:
    with pytest.raises(ValidationError):
        EvidenceRef(source_type="ticket", identifier="x" * 201, summary="Summary")

    with pytest.raises(ValidationError):
        EvidenceRef(source_type="ticket", identifier="ID-1", summary="s" * 501)


def test_evidence_ref_is_strictly_immutable_and_forbids_extra_fields() -> None:
    ref = EvidenceRef(source_type="ticket", identifier="T-1", summary="Summary")
    with pytest.raises(ValidationError):
        EvidenceRef(source_type="ticket", identifier="T-1", summary="Summary", extra="rejected")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ref.identifier = "T-2"  # type: ignore[misc]


# --- TaskResult Tests ---


def test_task_result_valid_succeeded_defaults() -> None:
    result = TaskResult(task_id="task-1", status="succeeded", summary="Task finished")
    assert result.task_id == "task-1"
    assert result.status == "succeeded"
    assert result.summary == "Task finished"
    assert result.evidence == ()
    assert result.blocked_by == ()
    assert result.safe_error_code is None


def test_task_result_valid_succeeded_with_evidence() -> None:
    evidence = (
        EvidenceRef(source_type="ticket", identifier="T-100", summary="Original ticket details"),
    )
    result = TaskResult(
        task_id="task-1",
        status="succeeded",
        summary="Done",
        evidence=evidence,
    )
    assert result.evidence == evidence


def test_task_result_valid_failed_with_and_without_error_code() -> None:
    failed_with_code = TaskResult(
        task_id="task-1",
        status="failed",
        summary="Provider timeout",
        safe_error_code="PROVIDER_TIMEOUT",
    )
    assert failed_with_code.safe_error_code == "PROVIDER_TIMEOUT"
    assert failed_with_code.blocked_by == ()

    failed_without_code = TaskResult(
        task_id="task-1",
        status="failed",
        summary="Unknown failure",
    )
    assert failed_without_code.safe_error_code is None


def test_task_result_valid_blocked_requires_and_records_blocked_by() -> None:
    result = TaskResult(
        task_id="task-2",
        status="blocked",
        summary="Upstream dependency failed",
        blocked_by=("task-1",),
    )
    assert result.status == "blocked"
    assert result.blocked_by == ("task-1",)
    assert result.safe_error_code is None


def test_task_result_valid_cancelled() -> None:
    result = TaskResult(
        task_id="task-2",
        status="cancelled",
        summary="Workflow cancelled",
        safe_error_code="WORKFLOW_DEADLINE_EXCEEDED",
    )
    assert result.status == "cancelled"
    assert result.blocked_by == ()
    assert result.safe_error_code == "WORKFLOW_DEADLINE_EXCEEDED"


@pytest.mark.parametrize("nonterminal_status", list(NONTERMINAL_STATUSES))
def test_task_result_rejects_nonterminal_status(nonterminal_status: str) -> None:
    with pytest.raises(ValidationError):
        TaskResult(task_id="task-1", status=nonterminal_status)  # type: ignore[arg-type]


def test_task_result_succeeded_rejects_error_code_and_blocked_by() -> None:
    with pytest.raises(ValidationError, match="cannot contain an error code"):
        TaskResult(
            task_id="task-1",
            status="succeeded",
            safe_error_code="UNEXPECTED_ERROR",
        )

    with pytest.raises(ValidationError, match="cannot specify blocked_by"):
        TaskResult(
            task_id="task-1",
            status="succeeded",
            blocked_by=("task-0",),
        )


def test_task_result_blocked_rejects_empty_or_self_or_duplicate_blocked_by() -> None:
    with pytest.raises(ValidationError, match="specify at least one blocking dependency"):
        TaskResult(task_id="task-2", status="blocked", blocked_by=())

    with pytest.raises(ValidationError, match="cannot be blocked by itself"):
        TaskResult(task_id="task-2", status="blocked", blocked_by=("task-2",))

    with pytest.raises(ValidationError, match="duplicate task IDs"):
        TaskResult(task_id="task-2", status="blocked", blocked_by=("task-1", "task-1"))


def test_task_result_blocked_rejects_safe_error_code() -> None:
    with pytest.raises(ValidationError, match="cannot specify a failure error code"):
        TaskResult(
            task_id="task-2",
            status="blocked",
            blocked_by=("task-1",),
            safe_error_code="ERROR_CODE",
        )


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_task_result_failed_and_cancelled_reject_blocked_by(status: str) -> None:
    with pytest.raises(ValidationError, match="cannot specify blocked_by"):
        TaskResult(
            task_id="task-2",
            status=status,  # type: ignore[arg-type]
            blocked_by=("task-1",),
        )


def test_task_result_rejects_bounds_violations() -> None:
    with pytest.raises(ValidationError):
        TaskResult(task_id="task-1", status="succeeded", summary="s" * 1001)

    with pytest.raises(ValidationError):
        TaskResult(task_id="task-1", status="failed", safe_error_code="e" * 101)


def test_task_result_is_strictly_immutable_and_forbids_extra_fields() -> None:
    result = TaskResult(task_id="task-1", status="succeeded")
    with pytest.raises(ValidationError):
        result.summary = "New summary"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        TaskResult(task_id="task-1", status="succeeded", unexpected="value")  # type: ignore[call-arg]


# --- DagExecutionState & create_initial_execution_state Tests ---


def test_create_initial_execution_state_initializes_ready_and_pending() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)

    assert state.plan == plan
    assert state.get_status("task-1") == "ready"  # depends_on == ()
    assert state.get_status("task-2") == "pending"  # depends_on == ('task-1',)
    assert state.get_status("task-3") == "pending"  # depends_on == ('task-2',)
    assert state.ready_task_ids == ("task-1",)
    assert set(state.pending_task_ids) == {"task-2", "task-3"}
    assert state.running_task_ids == ()
    assert state.terminal_task_ids == ()
    assert state.is_terminal is False
    assert len(state.task_results) == 0


def test_create_initial_execution_state_rejects_invalid_plan_type() -> None:
    with pytest.raises(TypeError, match="ValidatedPlan"):
        create_initial_execution_state(None)  # type: ignore[arg-type]


def test_dag_execution_state_validates_plan_and_status_alignment() -> None:
    plan = make_plan()

    # Missing status for plan task
    with pytest.raises(ValidationError, match="missing statuses"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "pending"},
            task_results={},
        )

    # Extra unknown task ID in statuses
    with pytest.raises(ValidationError, match="unknown task IDs"):
        DagExecutionState(
            plan=plan,
            task_statuses={
                "task-1": "ready",
                "task-2": "pending",
                "task-3": "pending",
                "task-999": "pending",
            },
            task_results={},
        )


def test_dag_execution_state_enforces_terminal_status_result_consistency() -> None:
    plan = make_plan()

    # Terminal task missing TaskResult
    with pytest.raises(ValidationError, match="has no TaskResult"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "pending", "task-3": "pending"},
            task_results={},
        )

    # Nonterminal task having a TaskResult
    res_1 = TaskResult(task_id="task-1", status="succeeded")
    with pytest.raises(ValidationError, match="must not have a TaskResult"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "running", "task-2": "pending", "task-3": "pending"},
            task_results={"task-1": res_1},
        )

    # Status contradiction between task_statuses and task_results
    with pytest.raises(ValidationError, match="contradicts task status"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "failed", "task-2": "pending", "task-3": "pending"},
            task_results={"task-1": res_1},  # res_1 has status='succeeded'
        )

    # Result task_id mismatch
    mismatched_res = TaskResult(task_id="task-2", status="succeeded", summary="done")
    with pytest.raises(ValidationError, match="must equal TaskResult.task_id"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "pending", "task-3": "pending"},
            task_results={"task-1": mismatched_res},
        )


def test_dag_execution_state_rejects_blocked_task_with_unknown_dependency_in_blocked_by() -> None:
    plan = make_plan()
    blocked_res = TaskResult(
        task_id="task-2",
        status="blocked",
        blocked_by=("unknown-task-99",),
    )
    with pytest.raises(ValidationError, match="not a direct dependency"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "blocked", "task-3": "pending"},
            task_results={"task-2": blocked_res},
        )


def test_dag_execution_state_task_results_key_must_equal_result_task_id() -> None:
    plan = make_plan()

    # Valid: key matches result.task_id
    valid_res = TaskResult(task_id="task-1", status="succeeded", summary="Done")
    state = DagExecutionState(
        plan=plan,
        task_statuses={"task-1": "succeeded", "task-2": "pending", "task-3": "pending"},
        task_results={"task-1": valid_res},
    )
    assert state.get_result("task-1") == valid_res

    # Invalid: key 'task-2' maps to TaskResult with task_id 'task-1'
    with pytest.raises(
        ValidationError,
        match="task_results mapping key 'task-2' must equal TaskResult.task_id 'task-1'",
    ):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "succeeded", "task-3": "pending"},
            task_results={"task-2": valid_res},
        )

    # Invalid: key 'task-1' maps to TaskResult with task_id 'task-2'
    res_2 = TaskResult(task_id="task-2", status="succeeded", summary="Done 2")
    with pytest.raises(
        ValidationError,
        match="task_results mapping key 'task-1' must equal TaskResult.task_id 'task-2'",
    ):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "succeeded", "task-2": "pending", "task-3": "pending"},
            task_results={"task-1": res_2},
        )


def test_dag_execution_state_blocked_task_only_allows_direct_dependencies() -> None:
    plan = make_plan()
    # In make_plan():
    # task-1: depends_on=()
    # task-2: depends_on=("task-1",)
    # task-3: depends_on=("task-2",)  [transitive dependency: task-1]

    # Valid: direct dependency
    valid_blocked_task2 = TaskResult(task_id="task-2", status="blocked", blocked_by=("task-1",))
    state = DagExecutionState(
        plan=plan,
        task_statuses={"task-1": "failed", "task-2": "blocked", "task-3": "pending"},
        task_results={
            "task-1": TaskResult(task_id="task-1", status="failed"),
            "task-2": valid_blocked_task2,
        },
    )
    assert state.get_result("task-2") == valid_blocked_task2

    valid_blocked_task3 = TaskResult(task_id="task-3", status="blocked", blocked_by=("task-2",))
    state3 = DagExecutionState(
        plan=plan,
        task_statuses={"task-1": "succeeded", "task-2": "failed", "task-3": "blocked"},
        task_results={
            "task-1": TaskResult(task_id="task-1", status="succeeded"),
            "task-2": TaskResult(task_id="task-2", status="failed"),
            "task-3": valid_blocked_task3,
        },
    )
    assert state3.get_result("task-3") == valid_blocked_task3

    # Invalid: Transitive dependency (task-3 blocked by task-1)
    transitive_blocked = TaskResult(task_id="task-3", status="blocked", blocked_by=("task-1",))
    with pytest.raises(
        ValidationError,
        match=(
            "Blocked task 'task-3' references 'task-1' in blocked_by, "
            "which is not a direct dependency"
        ),
    ):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "pending", "task-3": "blocked"},
            task_results={"task-3": transitive_blocked},
        )

    # Invalid: Transitive dependency combined with direct dependency
    mixed_blocked = TaskResult(task_id="task-3", status="blocked", blocked_by=("task-2", "task-1"))
    with pytest.raises(
        ValidationError,
        match=(
            "Blocked task 'task-3' references 'task-1' in blocked_by, "
            "which is not a direct dependency"
        ),
    ):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "pending", "task-3": "blocked"},
            task_results={"task-3": mixed_blocked},
        )

    # Invalid: Unrelated task ID (task-2 blocked by task-3)
    unrelated_blocked = TaskResult(task_id="task-2", status="blocked", blocked_by=("task-3",))
    with pytest.raises(
        ValidationError,
        match=(
            "Blocked task 'task-2' references 'task-3' in blocked_by, "
            "which is not a direct dependency"
        ),
    ):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "blocked", "task-3": "pending"},
            task_results={"task-2": unrelated_blocked},
        )

    # Invalid: Root task cannot have any blockers (task-1 has depends_on=())
    root_blocked = TaskResult(task_id="task-1", status="blocked", blocked_by=("task-2",))
    with pytest.raises(
        ValidationError,
        match=(
            "Blocked task 'task-1' references 'task-2' in blocked_by, "
            "which is not a direct dependency"
        ),
    ):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "blocked", "task-2": "pending", "task-3": "pending"},
            task_results={"task-1": root_blocked},
        )


def test_dag_execution_state_rejects_results_for_tasks_not_in_plan() -> None:
    plan = make_plan()
    alien_res = TaskResult(task_id="task-99", status="succeeded")
    with pytest.raises(ValidationError, match="contains results for unknown tasks"):
        DagExecutionState(
            plan=plan,
            task_statuses={"task-1": "ready", "task-2": "pending", "task-3": "pending"},
            task_results={"task-99": alien_res},
        )


def test_dag_execution_state_nested_collections_are_strictly_immutable() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)

    assert isinstance(state.task_statuses, types.MappingProxyType)
    assert isinstance(state.task_results, types.MappingProxyType)

    with pytest.raises(TypeError):
        state.task_statuses["task-1"] = "running"  # type: ignore[index]

    with pytest.raises(TypeError):
        state.task_results["task-1"] = TaskResult(task_id="task-1", status="succeeded")  # type: ignore[index]

    with pytest.raises(TypeError):
        state.plan.tasks[0] = state.plan.tasks[1]  # type: ignore[index]

    with pytest.raises(ValidationError):
        state.task_statuses = {}  # type: ignore[misc]


def test_dag_execution_state_get_status_and_result_lookups() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)

    assert state.get_status("task-1") == "ready"
    assert state.get_result("task-1") is None

    with pytest.raises(KeyError, match="not found"):
        state.get_status("nonexistent-task")

    with pytest.raises(KeyError, match="not found"):
        state.get_result("nonexistent-task")


# --- State Transition Tests ---


@pytest.mark.parametrize("from_status, to_status", list(ALLOWED_TRANSITIONS))
def test_every_allowed_transition(from_status: str, to_status: str) -> None:
    plan = make_plan()
    task_id = "task-2" if to_status == "blocked" else "task-1"

    # Setup state with task in from_status
    initial_statuses: dict[str, str] = {
        "task-1": "ready" if task_id == "task-2" else from_status,
        "task-2": from_status if task_id == "task-2" else "pending",
        "task-3": "pending",
    }
    initial_results: dict[str, TaskResult] = {}
    if from_status in TERMINAL_STATUSES:
        pytest.fail("ALLOWED_TRANSITIONS must not start from terminal status")

    state = DagExecutionState(
        plan=plan,
        task_statuses=initial_statuses,  # type: ignore[arg-type]
        task_results=initial_results,
    )

    kwargs = {}
    if to_status == "blocked":
        kwargs["blocked_by"] = ("task-1",)
    elif to_status == "failed":
        kwargs["safe_error_code"] = "ERROR_TEST"

    new_state = state.transition(task_id, to_status, **kwargs)  # type: ignore[arg-type]

    # Verify original state unchanged
    assert state.get_status(task_id) == from_status
    assert state.get_result(task_id) is None

    # Verify new state updated
    assert new_state.get_status(task_id) == to_status
    if to_status in TERMINAL_STATUSES:
        res = new_state.get_result(task_id)
        assert res is not None
        assert res.task_id == task_id
        assert res.status == to_status
        if to_status == "blocked":
            assert res.blocked_by == ("task-1",)
        elif to_status == "failed":
            assert res.safe_error_code == "ERROR_TEST"
    else:
        assert new_state.get_result(task_id) is None


@pytest.mark.parametrize("terminal_status", list(TERMINAL_STATUSES))
@pytest.mark.parametrize(
    "attempted_status",
    ["pending", "ready", "running", "succeeded", "failed", "blocked", "cancelled"],
)
def test_terminal_states_are_strictly_immutable(
    terminal_status: str, attempted_status: str
) -> None:
    plan = make_plan()
    task_id = "task-2" if terminal_status == "blocked" else "task-1"
    kwargs = {}
    if terminal_status == "blocked":
        kwargs["blocked_by"] = ("task-1",)

    result = TaskResult(
        task_id=task_id,
        status=terminal_status,  # type: ignore[arg-type]
        **kwargs,
    )
    task_statuses: dict[str, str] = {
        "task-1": "ready" if task_id == "task-2" else terminal_status,
        "task-2": terminal_status if task_id == "task-2" else "pending",
        "task-3": "pending",
    }
    state = DagExecutionState(
        plan=plan,
        task_statuses=task_statuses,  # type: ignore[dict-item]
        task_results={task_id: result},
    )

    with pytest.raises(InvalidTaskTransitionError, match="terminal status"):
        state.transition(task_id, attempted_status)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "from_status, invalid_to",
    [
        ("pending", "running"),  # cannot skip ready
        ("pending", "succeeded"),  # cannot finish without running
        ("pending", "failed"),  # cannot fail without running
        ("pending", "pending"),  # self transition invalid
        ("ready", "pending"),  # cannot move backward
        ("ready", "succeeded"),  # cannot succeed without running
        ("ready", "failed"),  # cannot fail without running
        ("ready", "ready"),  # self transition invalid
        ("running", "pending"),  # cannot move backward
        ("running", "ready"),  # cannot move backward
        ("running", "blocked"),  # running cannot become blocked
        ("running", "running"),  # self transition invalid
    ],
)
def test_invalid_nonterminal_transitions_rejected(from_status: str, invalid_to: str) -> None:
    plan = make_plan()
    task_id = "task-1"

    state = DagExecutionState(
        plan=plan,
        task_statuses={
            task_id: from_status,  # type: ignore[dict-item]
            "task-2": "pending",
            "task-3": "pending",
        },
        task_results={},
    )

    with pytest.raises(InvalidTaskTransitionError, match="Invalid task transition"):
        state.transition(task_id, invalid_to)  # type: ignore[arg-type]


def test_transition_task_with_explicit_task_result() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)

    running_state = state.transition("task-1", "running")
    custom_res = TaskResult(
        task_id="task-1",
        status="succeeded",
        summary="Custom execution summary",
        evidence=(EvidenceRef(source_type="system", identifier="SYS-1", summary="Check passed"),),
    )

    succeeded_state = running_state.transition("task-1", "succeeded", result=custom_res)
    assert succeeded_state.get_result("task-1") == custom_res


def test_transition_task_rejects_result_mismatched_to_task_or_status() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan).transition("task-1", "running")

    mismatched_id_result = TaskResult(task_id="task-2", status="succeeded")
    with pytest.raises(ValueError, match="does not match task_id"):
        state.transition("task-1", "succeeded", result=mismatched_id_result)

    mismatched_status_result = TaskResult(task_id="task-1", status="failed")
    with pytest.raises(ValueError, match="does not match new_status"):
        state.transition("task-1", "succeeded", result=mismatched_status_result)


def test_transition_task_rejects_providing_result_for_nonterminal_transition() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)
    dummy_res = TaskResult(task_id="task-1", status="succeeded")

    with pytest.raises(ValueError, match="cannot have a TaskResult"):
        state.transition("task-1", "running", result=dummy_res)


def test_transition_task_rejects_unknown_task_id() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)

    with pytest.raises(KeyError, match="not found in execution plan"):
        transition_task(state, "unknown-task-id", "ready")


def test_transition_task_rejects_invalid_state_type() -> None:
    with pytest.raises(TypeError, match="DagExecutionState"):
        transition_task(None, "task-1", "ready")  # type: ignore[arg-type]


def test_dag_execution_state_lifecycle_to_complete_termination() -> None:
    plan = make_plan()
    state = create_initial_execution_state(plan)
    assert not state.is_terminal

    # task-1 runs and succeeds
    state = state.transition("task-1", "running")
    state = state.transition("task-1", "succeeded", summary="Task 1 done")
    assert not state.is_terminal

    # task-2 ready, runs, and fails
    state = state.transition("task-2", "ready")
    state = state.transition("task-2", "running")
    state = state.transition("task-2", "failed", safe_error_code="SERVICE_UNAVAILABLE")
    assert not state.is_terminal

    # task-3 is blocked by task-2
    state = state.transition("task-3", "blocked", blocked_by=("task-2",))

    # All tasks are now in terminal states
    assert state.is_terminal
    assert state.terminal_task_ids == ("task-1", "task-2", "task-3")
    assert state.ready_task_ids == ()
    assert state.running_task_ids == ()
    assert state.pending_task_ids == ()
    assert state.get_result("task-3").blocked_by == ("task-2",)  # type: ignore[union-attr]
