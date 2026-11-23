"""Smoke tests for the synthetic dataset APS demonstration."""
import unittest
from pathlib import Path

from aps_demo import (MACHINE_ROWS, SCHEDULE_RULES, build_schedule,
                      build_unscheduled_operations, calculate_kpis, load_data)


class APSDemoTests(unittest.TestCase):
    """Check schedule construction, finite capacity, and APS KPI behavior."""

    def setUp(self):
        """Load the committed example dataset for each isolated test."""
        self.data = load_data(Path(__file__).parent / "dataset")

    def test_schedule_uses_dataset_routes_and_four_finite_resources(self):
        """Verify four ordered operations use visible, eligible machine rows."""
        rows = build_schedule(self.data, order_ids={"ORD-001"})
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["stage"] for r in rows], ["cutting_preparation", "fabrication_machining", "assembly", "testing_finishing"])
        self.assertTrue(all(r["machine"] in MACHINE_ROWS for r in rows))
        self.assertTrue(all(r["end_hour"] > r["start_hour"] for r in rows))

    def test_all_auto_schedule_rules_avoid_machine_collisions(self):
        """Verify each dispatch rule produces a finite non-overlapping plan."""
        for rule in SCHEDULE_RULES:
            rows = build_schedule(self.data, rule)
            self.assertEqual(len(rows), 100)
            per_machine = {}
            for row in rows:
                per_machine.setdefault(row["machine"], []).append(row)
            for operations in per_machine.values():
                operations.sort(key=lambda row: row["start_hour"])
                self.assertTrue(all(left["end_hour"] <= right["start_hour"]
                                    for left, right in zip(operations, operations[1:])))
            for order_id in {row["order_id"] for row in rows}:
                route = sorted((row for row in rows if row["order_id"] == order_id), key=lambda row: row["sequence"])
                self.assertTrue(all(left["end_hour"] <= right["start_hour"]
                                    for left, right in zip(route, route[1:])))

    def test_aps_excludes_disruptions_and_builds_operation_backlog(self):
        """Verify the APS excludes disruptions and derives operation-level pending work."""
        self.assertNotIn("disruptions", self.data)
        self.assertEqual(len(build_unscheduled_operations(self.data)), 100)
        metrics = calculate_kpis(build_schedule(self.data, order_ids={"ORD-001"}), total_orders=25)
        self.assertIn("late_orders", metrics)
        self.assertIn("on_time_orders", metrics)
        self.assertIn("bottlenecks", metrics)


if __name__ == "__main__":
    unittest.main()
