"""Tests for Typer CLI commands and offline execution without credentials."""
import unittest
from typer.testing import CliRunner
from src.cli.main import app

runner = CliRunner()


class CLITests(unittest.TestCase):
    """Test CLI commands run successfully without requiring API keys."""

    def test_status_command_runs_offline(self):
        result = runner.invoke(app, ["status"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Agentic Production Scheduling System Status", result.output)
        self.assertIn("IN-ELEC-01", result.output)
        self.assertIn("gemini-2.0-flash-lite", result.output)

    def test_inspect_case_command(self):
        result = runner.invoke(app, ["inspect-case", "COM-001"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("COM-001", result.output)
        self.assertIn("combined", result.output)
        self.assertIn("M-FAB-01", result.output)

    def test_run_baseline_aps_command(self):
        result = runner.invoke(app, ["run-baseline-aps", "--rule", "Forward ASAP"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Total Operations Scheduled", result.output)
        self.assertIn("100", result.output)

    def test_validate_schedule_command(self):
        result = runner.invoke(app, ["validate-schedule"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Validation Outcome: PASSED", result.output)

    def test_disruption_details_command(self):
        result = runner.invoke(app, ["disruption-details", "MAC-001-D1"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("MAC-001-D1", result.output)
        self.assertIn("M-FAB-01", result.output)

    def test_affected_orders_command(self):
        result = runner.invoke(app, ["affected-orders", "MAC-001-D1"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("ORD-001", result.output)
        self.assertIn("PRD-001", result.output)

    def test_inventory_command(self):
        result = runner.invoke(app, ["inventory", "MAT-001"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Copper busbar", result.output)
        self.assertIn("Net Free Stock", result.output)

    def test_routing_command(self):
        result = runner.invoke(app, ["routing", "PRD-001"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("assembly", result.output)
        self.assertIn("M-CUT-01", result.output)

    def test_machine_details_command(self):
        result = runner.invoke(app, ["machine-details", "M-FAB-01"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("CNC fabrication cell 1", result.output)
        self.assertIn("Alternate Machines in Same Stage", result.output)
        self.assertIn("M-FAB-02", result.output)

    def test_kg_build_command(self):
        result = runner.invoke(app, ["kg-build"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Knowledge Graph Built & Persisted Successfully", result.output)
        self.assertIn("350 nodes", result.output)

    def test_kg_status_command(self):
        result = runner.invoke(app, ["kg-status"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Factory Knowledge Graph Status", result.output)
        self.assertIn("350", result.output)

    def test_kg_machine_command(self):
        result = runner.invoke(app, ["kg-machine", "M-FAB-01"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("M-FAB-01", result.output)
        self.assertIn("M-FAB-02", result.output)

    def test_kg_material_command(self):
        result = runner.invoke(app, ["kg-material", "MAT-001"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("MAT-001", result.output)
        self.assertIn("Copper busbar", result.output)

    def test_kg_product_command(self):
        result = runner.invoke(app, ["kg-product", "PRD-001"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("PRD-001", result.output)
        self.assertIn("Motor Control Panel", result.output)

    def test_kg_order_command(self):
        result = runner.invoke(app, ["kg-order", "ORD-001"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("ORD-001", result.output)
        self.assertIn("PRD-001", result.output)

    def test_kg_disruption_command(self):
        result = runner.invoke(app, ["kg-disruption", "MAC-001-D1"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("MAC-001-D1", result.output)
        self.assertIn("M-FAB-01", result.output)

    def test_rag_ingest_and_status_commands(self):
        ingest_res = runner.invoke(app, ["rag-ingest", "--dir", "data/documents/synthetic", "--reset"])
        self.assertEqual(ingest_res.exit_code, 0)
        self.assertIn("Ingestion complete", ingest_res.output)

        status_res = runner.invoke(app, ["rag-status"])
        self.assertEqual(status_res.exit_code, 0)
        self.assertIn("factory_knowledge_base", status_res.output)
        self.assertIn("Total Indexed Chunks", status_res.output)

    def test_rag_search_command(self):
        # Ensure documents are ingested first
        runner.invoke(app, ["rag-ingest", "--dir", "data/documents/synthetic", "--reset"])
        search_res = runner.invoke(app, ["rag-search", "spindle coolant breakdown", "--threshold", "0.1"])
        if search_res.exit_code != 0:
            print("SEARCH FAIL OUTPUT:", search_res.output, "EXC:", search_res.exception)
        self.assertEqual(search_res.exit_code, 0)
        self.assertIn("Query:", search_res.output)

    def test_rag_machine_and_disruption_commands(self):
        runner.invoke(app, ["rag-ingest", "--dir", "data/documents/synthetic", "--reset"])
        mach_res = runner.invoke(app, ["rag-machine", "M-CUT-01", "--query", "spindle"])
        if mach_res.exit_code != 0:
            print("MACH FAIL OUTPUT:", mach_res.output, "EXC:", mach_res.exception)
        self.assertEqual(mach_res.exit_code, 0)
        self.assertIn("Machine Procedure Guidance", mach_res.output)

        disr_res = runner.invoke(app, ["rag-disruption", "material_shortage"])
        self.assertEqual(disr_res.exit_code, 0)
        self.assertIn("Disruption Resolution Guidance", disr_res.output)

    def test_agent_investigate_status_and_resume_commands(self):
        inv_res = runner.invoke(app, ["agent-investigate", "MAC-001-D1", "--thread-id", "cli-test-inv-01"])
        self.assertEqual(inv_res.exit_code, 0)
        self.assertIn("Agent Investigation Summary", inv_res.output)
        self.assertIn("Structured Impact Assessment", inv_res.output)
        self.assertIn("Structured APS Scheduling Proposal", inv_res.output)

        stat_res = runner.invoke(app, ["agent-status", "cli-test-inv-01"])
        self.assertEqual(stat_res.exit_code, 0)
        self.assertIn("Checkpoint State for Investigation", stat_res.output)
        self.assertIn("COMPLETED", stat_res.output)

        res_res = runner.invoke(app, ["agent-resume", "cli-test-inv-01"])
        self.assertEqual(res_res.exit_code, 0)
        self.assertIn("Resumption complete", res_res.output)


if __name__ == "__main__":
    unittest.main()
