"""Tests for human approval mechanism."""
import unittest
from src.aps.models import ScheduleKPIs
from src.human.approval import ApprovalRequest, ConsoleHumanApproval
from src.validation.validator import ScheduleValidationReport


class HumanApprovalTests(unittest.TestCase):
    """Test approval request creation and automated decisions."""

    def test_non_interactive_approval(self):
        approval = ConsoleHumanApproval(non_interactive_default=True)
        request = ApprovalRequest(
            schedule_id="SCHED-001",
            case_id="COM-001",
            kpis=ScheduleKPIs(
                fully_scheduled_orders=25,
                on_time_orders=15,
                late_orders=10,
                changeover_hours=40.0,
                total_load_hours=500.0,
                average_utilization_pct=85.0,
                bottlenecks=["M-CUT-01"],
                utilization_by_machine={"M-CUT-01": 85.0},
            ),
            validation_report=ScheduleValidationReport(
                is_valid=True,
                total_operations_checked=100,
                collision_count=0,
                precedence_violation_count=0,
                eligibility_violation_count=0,
                calendar_violation_count=0,
                late_operation_count=10,
            ),
            agent_reasoning="Re-sequencing prioritized high-margin orders after M-FAB-01 breakdown.",
        )
        decision = approval.request_approval(request)
        self.assertTrue(decision.approved)
        self.assertEqual(decision.status, "APPROVED")


if __name__ == "__main__":
    unittest.main()
