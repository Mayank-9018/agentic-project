"""Human approval mechanism ensuring human-in-the-loop control for production schedules."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol
from pydantic import BaseModel, Field
from src.aps.models import ScheduleKPIs
from src.validation.validator import ScheduleValidationReport


class ApprovalRequest(BaseModel):
    """Payload presented to a human production planner for review and approval."""
    schedule_id: str
    case_id: str
    kpis: ScheduleKPIs
    validation_report: ScheduleValidationReport
    agent_reasoning: str
    recommended_actions: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ApprovalDecision(BaseModel):
    """Human decision record for an evaluated production schedule."""
    schedule_id: str
    approved: bool
    status: str  # "APPROVED", "REJECTED", "MODIFICATION_REQUESTED"
    approver_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    comments: Optional[str] = None
    override_instructions: Optional[Dict[str, Any]] = None


class HumanApprovalInterface(Protocol):
    """Interface for obtaining human approval."""

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """Present schedule to human planner and wait for formal decision."""
        ...


class ConsoleHumanApproval:
    """Console-based interactive approval mechanism for the CLI."""

    def __init__(self, non_interactive_default: Optional[bool] = None):
        # If set, used in non-interactive / automated testing modes
        self.non_interactive_default = non_interactive_default

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """Present the summary to the user and request terminal confirmation."""
        if self.non_interactive_default is not None:
            approved = self.non_interactive_default
            status = "APPROVED" if approved else "REJECTED"
            return ApprovalDecision(
                schedule_id=request.schedule_id,
                approved=approved,
                status=status,
                approver_id="system-non-interactive",
                comments=f"Automated test decision: {status}",
            )

        # Interactive CLI prompt
        print("\n" + "=" * 60)
        print("HUMAN APPROVAL REQUIRED FOR PRODUCTION SCHEDULE REVISION")
        print("=" * 60)
        print(f"Schedule ID : {request.schedule_id}")
        print(f"Case ID     : {request.case_id}")
        print(f"Validation  : {'PASSED' if request.validation_report.is_valid else 'FAILED'}")
        print(f"On-Time/Late: {request.kpis.on_time_orders} on-time / {request.kpis.late_orders} late")
        print(f"Changeover  : {request.kpis.changeover_hours} hours")
        print(f"Avg Util    : {request.kpis.average_utilization_pct}%")
        print(f"Reasoning   : {request.agent_reasoning}")
        if request.recommended_actions:
            print("Recommendations:")
            for action in request.recommended_actions:
                print(f"  - {action}")
        print("=" * 60)

        response = input("Approve this schedule for production execution? [y/N/modify]: ").strip().lower()
        if response in ("y", "yes"):
            comments = input("Optional approval comments: ").strip() or "Approved via CLI"
            return ApprovalDecision(
                schedule_id=request.schedule_id,
                approved=True,
                status="APPROVED",
                approver_id="human_planner",
                comments=comments,
            )
        elif response in ("modify", "m"):
            instructions = input("Enter revision instructions for the AI agent: ").strip()
            return ApprovalDecision(
                schedule_id=request.schedule_id,
                approved=False,
                status="MODIFICATION_REQUESTED",
                approver_id="human_planner",
                comments=instructions,
            )
        else:
            reason = input("Enter rejection reason: ").strip() or "Rejected by human planner"
            return ApprovalDecision(
                schedule_id=request.schedule_id,
                approved=False,
                status="REJECTED",
                approver_id="human_planner",
                comments=reason,
            )
