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


if __name__ == "__main__":
    unittest.main()
