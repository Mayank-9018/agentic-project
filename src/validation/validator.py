"""Independent schedule validator ensuring constraint adherence and schedule feasibility."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol
from pydantic import BaseModel, Field
from src.aps.models import ScheduledOperation


class ScheduleValidationReport(BaseModel):
    """Validation outcome report with detailed constraint audit results."""
    is_valid: bool
    total_operations_checked: int
    collision_count: int
    precedence_violation_count: int
    eligibility_violation_count: int
    calendar_violation_count: int
    late_operation_count: int
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    summary: Dict[str, Any] = Field(default_factory=dict)


class ScheduleValidatorInterface(Protocol):
    """Protocol for schedule validation engines."""

    def validate(
        self, schedule: List[ScheduledOperation], context: Optional[Dict[str, Any]] = None
    ) -> ScheduleValidationReport:
        """Validate a schedule against factory rules and physics."""
        ...


class IndependentScheduleValidator:
    """Rigorous validator verifying resource collisions, sequence precedence, eligibility, and shifts."""

    HOURS_PER_WORKDAY: float = 24.0
    WORKING_HOURS_PER_DAY: float = 16.0

    def validate(
        self, schedule: List[ScheduledOperation], context: Optional[Dict[str, Any]] = None
    ) -> ScheduleValidationReport:
        """Audit the complete operation schedule."""
        errors: List[str] = []
        warnings: List[str] = []
        collision_count = 0
        precedence_count = 0
        eligibility_count = 0
        calendar_count = 0
        late_count = 0

        # Group by machine to check collision / overlap
        machine_ops: Dict[str, List[ScheduledOperation]] = {}
        # Group by order to check precedence
        order_ops: Dict[str, List[ScheduledOperation]] = {}

        for op in schedule:
            machine_ops.setdefault(op.machine, []).append(op)
            order_ops.setdefault(op.order_id, []).append(op)

            # 1. Check machine eligibility
            if op.machine not in op.eligible_machines:
                eligibility_count += 1
                errors.append(
                    f"Eligibility violation: Operation {op.operation_id} assigned to machine {op.machine}, "
                    f"which is not in eligible set {op.eligible_machines}."
                )

            # 2. Check duration sanity
            if op.end_hour <= op.start_hour:
                errors.append(
                    f"Duration violation: Operation {op.operation_id} end_hour ({op.end_hour}) <= start_hour ({op.start_hour})."
                )

            # 3. Check calendar constraints (no working during daily 8-hour break 16:00 - 24:00)
            start_within_day = op.start_hour % self.HOURS_PER_WORKDAY
            if start_within_day >= self.WORKING_HOURS_PER_DAY:
                calendar_count += 1
                errors.append(
                    f"Calendar violation: Operation {op.operation_id} starts during non-working window "
                    f"at hour {op.start_hour:.2f} (offset {start_within_day:.2f})."
                )

            # 4. Check lateness
            if op.end_hour > op.due_hour:
                late_count += 1
                if not op.late:
                    warnings.append(
                        f"Lateness flag discrepancy: Operation {op.operation_id} finishes at {op.end_hour:.2f} "
                        f"past due {op.due_hour:.2f} but marked late=False."
                    )
                else:
                    warnings.append(
                        f"Schedule delay: Operation {op.operation_id} finishes at {op.end_hour:.2f} (due: {op.due_hour:.2f})."
                    )

        # 5. Check machine calendar collisions
        for machine, ops in machine_ops.items():
            sorted_ops = sorted(ops, key=lambda x: x.start_hour)
            for i in range(len(sorted_ops) - 1):
                cur, nxt = sorted_ops[i], sorted_ops[i + 1]
                if cur.end_hour > nxt.start_hour + 1e-6:
                    collision_count += 1
                    errors.append(
                        f"Machine collision on {machine}: Operation {cur.operation_id} ({cur.start_hour:.2f}-{cur.end_hour:.2f}) "
                        f"overlaps with {nxt.operation_id} ({nxt.start_hour:.2f}-{nxt.end_hour:.2f})."
                    )

        # 6. Check routing operation precedence
        for order_id, ops in order_ops.items():
            sorted_route = sorted(ops, key=lambda x: x.sequence)
            for i in range(len(sorted_route) - 1):
                pred, succ = sorted_route[i], sorted_route[i + 1]
                if pred.end_hour > succ.start_hour + 1e-6:
                    precedence_count += 1
                    errors.append(
                        f"Precedence violation for {order_id}: Step {pred.sequence} ({pred.operation_id}) "
                        f"ends at {pred.end_hour:.2f} after successor step {succ.sequence} ({succ.operation_id}) starts at {succ.start_hour:.2f}."
                    )

        is_valid = len(errors) == 0

        return ScheduleValidationReport(
            is_valid=is_valid,
            total_operations_checked=len(schedule),
            collision_count=collision_count,
            precedence_violation_count=precedence_count,
            eligibility_violation_count=eligibility_count,
            calendar_violation_count=calendar_count,
            late_operation_count=late_count,
            errors=errors,
            warnings=warnings,
            summary={
                "status": "PASSED" if is_valid else "FAILED",
                "error_count": len(errors),
                "warning_count": len(warnings),
            },
        )
