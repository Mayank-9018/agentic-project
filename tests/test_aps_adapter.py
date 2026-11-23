"""Tests for APS adapter wrapping aps_demo heuristic."""
import unittest
from src.aps.adapter import DummyAPSAdapter
from src.aps.models import APSInput
from src.config import get_settings


class DummyAPSAdapterTests(unittest.TestCase):
    """Test APS adapter scheduling and KPI calculation."""

    def setUp(self):
        dataset_path = get_settings().resolve_dataset_path()
        self.adapter = DummyAPSAdapter(dataset_path)

    def test_schedule_all_orders_forward_asap(self):
        result = self.adapter.schedule(APSInput(rule="Forward ASAP"))
        self.assertTrue(result.success)
        self.assertEqual(result.operation_count, 100)
        self.assertEqual(result.kpis.fully_scheduled_orders, 25)
        self.assertGreater(result.kpis.changeover_hours, 0)

    def test_schedule_subset_of_orders(self):
        result = self.adapter.schedule(APSInput(affected_order_ids=["ORD-001", "ORD-002"]))
        self.assertTrue(result.success)
        self.assertEqual(result.operation_count, 8)
        self.assertEqual(result.kpis.fully_scheduled_orders, 2)


if __name__ == "__main__":
    unittest.main()
