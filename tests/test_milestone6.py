"""Comprehensive test suite for Milestone 6: APS Integration, Independent Validation, and Human Approval."""
import shutil
import tempfile
import unittest
from pathlib import Path
from typer.testing import CliRunner

from src.agent import ProductionSchedulingAgent
from src.agent.llm import LLMClient
from src.cli.main import app
from src.storage.checkpoints import WorkflowStorageManager


class TestMilestone6APSAndApproval(unittest.TestCase):
    """Integration and safety boundary tests for Milestone 6."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_m6_checkpoints.db"
        self.llm = LLMClient(mock_mode=True)
        self.agent = ProductionSchedulingAgent(
            db_path=self.db_path,
            llm_client=self.llm,
            max_iterations=4,
            max_tool_calls=10,
        )
        self.runner = CliRunner()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_end_to_end_planning_and_approval_flow(self):
        """Test full happy path: disruption -> investigation -> APS -> validation -> pause -> approve."""
        inv_id = "inv-m6-happy"
        res = self.agent.plan_disruption("MAC-001-D1", investigation_id=inv_id)

        # 1. Verify workflow paused at human approval
        self.assertEqual(res["status"], "PENDING_APPROVAL")
        self.assertEqual(res["approval_status"], "PENDING_APPROVAL")
        self.assertEqual(res["candidate_schedule_id"], f"sched-{inv_id}-v1")
        self.assertGreater(len(res["candidate_schedule"]), 0)
        self.assertGreater(res["aps_execution_time_ms"], 0.0)

        # 2. Verify independent validation was executed and passed
        val_report = res["validation_report"]
        self.assertIsNotNone(val_report)
        self.assertTrue(val_report["is_valid"])
        self.assertEqual(val_report["collision_count"], 0)
        self.assertEqual(val_report["precedence_violation_count"], 0)
        self.assertEqual(val_report["eligibility_violation_count"], 0)

        # 3. Verify pending approval queue
        pending = self.agent.list_pending_approvals()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["investigation_id"], inv_id)
        self.assertEqual(pending[0]["schedule_id"], f"sched-{inv_id}-v1")

        # 4. Submit approval as human planner
        approved_res = self.agent.submit_approval(
            investigation_id=inv_id,
            approved=True,
            approver="Planner_Alice",
            comments="Feasible schedule verified with zero collisions.",
        )

        self.assertEqual(approved_res["status"], "COMPLETED_APPROVED")
        self.assertEqual(approved_res["approval_status"], "APPROVED")
        self.assertIsNotNone(approved_res["final_decision_timestamp"])

        # 5. Verify pending queue is now empty
        self.assertEqual(len(self.agent.list_pending_approvals()), 0)

        # 6. Verify audit logs and historical storage
        storage = WorkflowStorageManager(self.db_path)
        logs = storage.get_audit_logs(inv_id)
        stages = [log["stage"] for log in logs]
        self.assertIn("run_aps", stages)
        self.assertIn("validate_schedule", stages)
        self.assertIn("human_approval", stages)
        self.assertIn("handle_approval_decision", stages)
        self.assertIn("finalize_decision", stages)

    def test_rejection_and_controlled_revision_cycle(self):
        """Test rejection triggering automated revision and re-validation."""
        inv_id = "inv-m6-reject"
        res = self.agent.plan_disruption("MAC-001-D1", investigation_id=inv_id, max_revisions=2)

        self.assertEqual(res["status"], "PENDING_APPROVAL")
        self.assertEqual(res["candidate_schedule_id"], f"sched-{inv_id}-v1")
        initial_rule = res["aps_proposal"]["recommended_rule"]
        self.assertEqual(initial_rule, "Forward ASAP")

        # Human rejects version 1 with explicit reason
        revised_res = self.agent.submit_approval(
            investigation_id=inv_id,
            approved=False,
            approver="Planner_Bob",
            reason="High setup times. Request minimize setups dispatch rule.",
        )

        # Should generate version 2 and pause again at PENDING_APPROVAL
        self.assertEqual(revised_res["status"], "PENDING_APPROVAL")
        self.assertEqual(revised_res["revision_count"], 1)
        self.assertEqual(revised_res["candidate_schedule_id"], f"sched-{inv_id}-v2")
        self.assertEqual(revised_res["aps_proposal"]["recommended_rule"], "Minimize Setups")
        self.assertEqual(len(revised_res["candidate_history"]), 1)
        self.assertEqual(revised_res["candidate_history"][0]["schedule_id"], f"sched-{inv_id}-v1")

        # Now approve version 2
        final_res = self.agent.submit_approval(
            investigation_id=inv_id,
            approved=True,
            approver="Planner_Bob",
            comments="Version 2 setup times are acceptable.",
        )

        self.assertEqual(final_res["status"], "COMPLETED_APPROVED")
        self.assertEqual(final_res["revision_count"], 1)

    def test_maximum_revision_limit_enforcement(self):
        """Test that exceeding max revisions permanently halts with REJECTED_FINAL."""
        inv_id = "inv-m6-maxrev"
        self.agent.plan_disruption("MAC-001-D1", investigation_id=inv_id, max_revisions=2)

        # Rejection 1 -> triggers revision 1
        r1 = self.agent.submit_approval(inv_id, approved=False, approver="Planner_Charlie", reason="Rejection 1")
        self.assertEqual(r1["status"], "PENDING_APPROVAL")
        self.assertEqual(r1["revision_count"], 1)

        # Rejection 2 -> triggers revision 2
        r2 = self.agent.submit_approval(inv_id, approved=False, approver="Planner_Charlie", reason="Rejection 2")
        self.assertEqual(r2["status"], "PENDING_APPROVAL")
        self.assertEqual(r2["revision_count"], 2)

        # Rejection 3 -> max revisions exceeded -> terminates
        r3 = self.agent.submit_approval(inv_id, approved=False, approver="Planner_Charlie", reason="Rejection 3")
        self.assertIn(r3["status"], ("COMPLETED_REJECTED", "REJECTED_FINAL"))
        self.assertEqual(r3["approval_status"], "REJECTED_FINAL")

    def test_safety_boundary_agent_cannot_self_approve(self):
        """Test that automated agents or LLMs cannot approve proposals."""
        inv_id = "inv-m6-safety-agent"
        self.agent.plan_disruption("MAC-001-D1", investigation_id=inv_id)

        for prohibited_approver in ("agent", "system", "llm", "ai", "auto", "automated"):
            with self.subTest(approver=prohibited_approver):
                with self.assertRaises(ValueError) as ctx:
                    self.agent.submit_approval(inv_id, approved=True, approver=prohibited_approver)
                self.assertIn("Safety boundary violation", str(ctx.exception))

    def test_safety_boundary_rejection_requires_reason(self):
        """Test that rejecting a schedule without a justification is rejected."""
        inv_id = "inv-m6-safety-reason"
        self.agent.plan_disruption("MAC-001-D1", investigation_id=inv_id)

        with self.assertRaises(ValueError) as ctx:
            self.agent.submit_approval(inv_id, approved=False, approver="Planner_Dave", reason="", comments="")
        self.assertIn("Rejection requires an explicit reason", str(ctx.exception))

    def test_cannot_approve_already_finalized_investigation(self):
        """Test that double-approval or approval on non-pending state fails."""
        inv_id = "inv-m6-finalized"
        self.agent.plan_disruption("MAC-001-D1", investigation_id=inv_id)
        self.agent.submit_approval(inv_id, approved=True, approver="Planner_Eve", comments="Approved once")

        with self.assertRaises(ValueError) as ctx:
            self.agent.submit_approval(inv_id, approved=True, approver="Planner_Eve", comments="Approved twice")
        self.assertIn("Only investigations in 'PENDING_APPROVAL' status can be approved", str(ctx.exception))

    def test_persistence_across_process_restart(self):
        """Test that paused workflow can be loaded and completed by a brand-new agent instance."""
        inv_id = "inv-m6-restart"
        agent1 = ProductionSchedulingAgent(db_path=self.db_path, llm_client=self.llm)
        agent1.plan_disruption("MAC-001-D1", investigation_id=inv_id)

        # Simulate fresh process restart with new agent instance
        agent2 = ProductionSchedulingAgent(db_path=self.db_path, llm_client=self.llm)
        pending = agent2.list_pending_approvals()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["investigation_id"], inv_id)

        # Approve on new instance
        res2 = agent2.submit_approval(inv_id, approved=True, approver="Planner_Frank", comments="Approved after restart")
        self.assertEqual(res2["status"], "COMPLETED_APPROVED")

    def test_cli_plan_and_approval_commands(self):
        """Test Typer CLI commands for planning, listing, and approving."""
        import uuid
        inv_id = f"inv-cli-{uuid.uuid4().hex[:6]}"

        # 1. CLI Plan
        res_plan = self.runner.invoke(app, ["plan", "MAC-001-D1", "--thread-id", inv_id])
        self.assertEqual(res_plan.exit_code, 0)
        self.assertIn("Candidate Production Schedule Proposal", res_plan.output)
        self.assertIn("ACTION REQUIRED: HUMAN APPROVAL CHECKPOINT", res_plan.output)

        # 2. CLI Pending Approvals
        res_pending = self.runner.invoke(app, ["pending-approvals"], env={"COLUMNS": "140"})
        self.assertEqual(res_pending.exit_code, 0)
        self.assertIn(inv_id, res_pending.output)

        # 3. CLI Approval Details
        res_details = self.runner.invoke(app, ["approval-details", inv_id])
        self.assertEqual(res_details.exit_code, 0)
        self.assertIn("Approval Overview", res_details.output)
        self.assertIn(inv_id, res_details.output)

        # 4. CLI Approve
        res_approve = self.runner.invoke(app, ["approve", inv_id, "--approver", "Planner_Grace", "--comment", "Verified via CLI"])
        self.assertEqual(res_approve.exit_code, 0)
        self.assertIn("Schedule Approval Confirmation", res_approve.output)
        self.assertIn("COMPLETED_APPROVED", res_approve.output)


if __name__ == "__main__":
    unittest.main()
