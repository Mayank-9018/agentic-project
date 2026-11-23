"""Tests for independent schedule validator."""
import unittest
from src.aps.adapter import DummyAPSAdapter
from src.aps.models import APSInput
from src.config import get_settings
from src.validation.validator import IndependentScheduleValidator


class ScheduleValidatorTests(unittest.TestCase):
    """Test independent validation rules against APS output."""

    def setUp(self):
        dataset_path = get_settings().resolve_dataset_path()
        self.adapter = DummyAPSAdapter(dataset_path)
        self.validator = IndependentScheduleValidator()

    def test_valid_schedule_passes_all_checks(self):
        result = self.adapter.schedule(APSInput(rule="Forward ASAP"))
        report = self.validator.validate(result.schedule)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.collision_count, 0)
        self.assertEqual(report.precedence_violation_count, 0)
        self.assertEqual(report.eligibility_violation_count, 0)
        self.assertEqual(report.calendar_violation_count, 0)
        self.assertEqual(len(report.errors), 0)

    def test_detects_artificial_collision(self):
        result = self.adapter.schedule(APSInput(affected_order_ids=["ORD-001"]))
        # Artificially alter start hour of second operation on machine to collide with first
        schedule_copy = [op.model_copy() for op in result.schedule]
        if len(schedule_copy) >= 2:
            schedule_copy[1].machine = schedule_copy[0].machine
            schedule_copy[1].start_hour = schedule_copy[0].start_hour
            schedule_copy[1].end_hour = schedule_copy[0].end_hour
            report = self.validator.validate(schedule_copy)
            self.assertFalse(report.is_valid)
            self.assertGreater(report.collision_count, 0)


if __name__ == "__main__":
    unittest.main()
