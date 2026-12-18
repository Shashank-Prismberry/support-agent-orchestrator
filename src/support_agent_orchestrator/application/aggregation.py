"""Application services and deterministic aggregation for DAG execution outcomes."""

from support_agent_orchestrator.domain.aggregation import (
    AggregatedEvidence,
    AggregatedExecutionOutcome,
    ExecutionDisposition,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.execution import DagExecutionState
from support_agent_orchestrator.domain.planning import SpecialistName, TaskId, ValidatedPlan
from support_agent_orchestrator.ports.aggregation import AggregatorInput, ResultAggregator


class AggregationError(RuntimeError):
    """Raised when execution aggregation cannot be performed due to state inconsistencies."""


class AggregationService(ResultAggregator):
    """Deterministic application service aggregating terminal DAG execution outcomes."""

    async def aggregate(self, input_data: AggregatorInput) -> AggregatedExecutionOutcome:
        """Aggregate terminal DAG execution outcomes deterministically."""
        if not isinstance(input_data, AggregatorInput):
            raise TypeError(
                f"AggregationService.aggregate requires AggregatorInput, "
                f"got {type(input_data).__name__}"
            )

        plan = input_data.plan
        execution_state = input_data.execution_state

        if not isinstance(plan, ValidatedPlan):
            raise TypeError(f"input_data.plan must be a ValidatedPlan, got {type(plan).__name__}")
        if not isinstance(execution_state, DagExecutionState):
            raise TypeError(
                f"input_data.execution_state must be a DagExecutionState, "
                f"got {type(execution_state).__name__}"
            )

        if not execution_state.is_terminal:
            raise AggregationError(
                "Cannot aggregate non-terminal DAG execution state: "
                "some tasks are still running or pending"
            )

        plan_task_ids = tuple(task.task_id for task in plan.tasks)
        execution_task_ids = tuple(execution_state.task_statuses.keys())

        if set(plan_task_ids) != set(execution_task_ids):
            raise AggregationError(
                f"Execution state tasks do not match planned tasks. "
                f"Plan: {set(plan_task_ids)}, Execution: {set(execution_task_ids)}"
            )

        # Specialist mapping from validated plan
        specialist_by_task: dict[TaskId, SpecialistName] = {
            task.task_id: task.specialist for task in plan.tasks
        }

        task_outcomes: list[TaskOutcomeSummary] = []
        raw_evidence_list: list[AggregatedEvidence] = []

        # Iterate strictly in plan definition order to preserve deterministic ordering
        for task in plan.tasks:
            task_id = task.task_id
            task_result = execution_state.task_results.get(task_id)
            if task_result is None:
                raise AggregationError(
                    f"Terminal task '{task_id}' has no corresponding TaskResult in execution state"
                )

            specialist = specialist_by_task.get(task_id)
            outcome = TaskOutcomeSummary.from_task_result(task_result, specialist=specialist)
            task_outcomes.append(outcome)

            for ev in task_result.evidence:
                raw_evidence_list.append(AggregatedEvidence(task_id=task_id, evidence=ev))

        # Deterministically sort evidence by (task_id, source_type, identifier)
        sorted_evidence = tuple(
            sorted(
                raw_evidence_list,
                key=lambda item: (item.task_id, item.source_type, item.identifier),
            )
        )

        disposition, failure_reason = self._determine_disposition(task_outcomes)

        return AggregatedExecutionOutcome(
            disposition=disposition,
            conversation_channel=input_data.conversation_channel,
            task_outcomes=tuple(task_outcomes),
            evidence=sorted_evidence,
            failure_reason=failure_reason,
        )

    @staticmethod
    def _determine_disposition(
        outcomes: list[TaskOutcomeSummary],
    ) -> tuple[ExecutionDisposition, str | None]:
        total_tasks = len(outcomes)
        succeeded_count = sum(1 for o in outcomes if o.status == "succeeded")
        skipped_count = sum(1 for o in outcomes if o.status == "skipped")
        failed_count = sum(1 for o in outcomes if o.status == "failed")
        blocked_count = sum(1 for o in outcomes if o.status == "blocked")
        cancelled_count = sum(1 for o in outcomes if o.status == "cancelled")

        if succeeded_count + skipped_count == total_tasks:
            return "completed", None

        if succeeded_count > 0:
            reasons: list[str] = []
            if failed_count > 0:
                reasons.append(f"{failed_count} task(s) failed")
            if blocked_count > 0:
                reasons.append(f"{blocked_count} task(s) blocked")
            if cancelled_count > 0:
                reasons.append(f"{cancelled_count} task(s) cancelled")
            return "partial_failure", f"Partial execution: {', '.join(reasons)}"

        # succeeded_count == 0
        if cancelled_count == total_tasks:
            return "cancelled", "All planned tasks were cancelled"

        reasons = []
        if failed_count > 0:
            reasons.append(f"{failed_count} task(s) failed")
        if blocked_count > 0:
            reasons.append(f"{blocked_count} task(s) blocked")
        if cancelled_count > 0:
            reasons.append(f"{cancelled_count} task(s) cancelled")
        if skipped_count > 0 and not reasons:
            return "completed", None
        return "failed", f"Execution failed: {', '.join(reasons)}"
