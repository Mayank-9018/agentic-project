"""Smoke tests for the synthetic human planner workflow."""
import tempfile
import unittest
from pathlib import Path

from generate_dataset import generate
from human_planner_simulator import (DEFAULT_DURATIONS_SECONDS, MockTimingScheduler,
                                     load_case, run_case)


class FailingScheduler:
    """Test adapter that raises so the workflow failure path can be checked."""
    def schedule(self, case, scheduling_input):
        """Raise a predictable error for the simulator to record."""
        raise RuntimeError("synthetic scheduler failure")


class HumanPlannerSimulatorTests(unittest.TestCase):
    """Check timing replay, scheduler integration, and failure logging."""

    def setUp(self):
        """Build a temporary seeded dataset and load one disruption case."""
        self.tmp = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tmp.name) / "dataset"
        generate(self.dataset, 20261107)
        self.data = load_case(self.dataset, "COM-001")

    def tearDown(self):
        """Remove temporary dataset files after each test."""
        self.tmp.cleanup()

    def test_replay_is_deterministic_for_same_inputs(self):
        """Confirm fixed inputs and timestamps produce identical timing output."""
        a = run_case(self.data, start_timestamp="2026-01-01T00:00:00+00:00")
        b = run_case(self.data, start_timestamp="2026-01-01T00:00:00+00:00")
        self.assertEqual(a, b)
        self.assertEqual(a["experiment_elapsed_seconds"], sum(DEFAULT_DURATIONS_SECONDS.values()) - DEFAULT_DURATIONS_SECONDS["scheduler"] - DEFAULT_DURATIONS_SECONDS["review_validate"])
        self.assertEqual(a["case_inputs"], b["case_inputs"])

    def test_configurable_duration_and_mock_scheduler(self):
        """Confirm duration overrides and timing-only scheduler output are recorded."""
        result = run_case(self.data, {"detect_disruption": 7}, MockTimingScheduler())
        self.assertEqual(result["activity_log"][0]["duration_seconds"], 7)
        scheduler = next(x for x in result["activity_log"] if x["stage"] == "scheduler")
        self.assertEqual(scheduler["status"], "completed")
        self.assertFalse(scheduler["detail"]["scheduler_result"]["schedule_generated"])

    def test_failure_and_downstream_skip_are_logged(self):
        """Confirm scheduler errors are logged and review is skipped afterward."""
        result = run_case(self.data, scheduler=FailingScheduler())
        scheduler = next(x for x in result["activity_log"] if x["stage"] == "scheduler")
        review = next(x for x in result["activity_log"] if x["stage"] == "review_validate")
        self.assertEqual(scheduler["status"], "failed")
        self.assertEqual(review["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
