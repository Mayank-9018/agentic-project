"""Tests for FactoryDataRepository data access layer."""
import unittest
from pathlib import Path
from src.config import get_settings
from src.data.repository import FactoryDataRepository


class FactoryDataRepositoryTests(unittest.TestCase):
    """Test loading and querying factory CSV tables."""

    def setUp(self):
        dataset_path = get_settings().resolve_dataset_path()
        self.repo = FactoryDataRepository(dataset_path)

    def test_load_factory_config(self):
        cfg = self.repo.get_factory_config()
        self.assertEqual(cfg.factory_id, "IN-ELEC-01")
        self.assertEqual(cfg.machine_count, 6)
        self.assertEqual(cfg.material_count, 12)
        self.assertEqual(cfg.baseline_production_order_count, 25)

    def test_load_machines(self):
        machines = self.repo.get_machines()
        self.assertEqual(len(machines), 6)
        machine_ids = {m.machine_id for m in machines}
        self.assertIn("M-CUT-01", machine_ids)
        self.assertIn("M-FAB-01", machine_ids)
        self.assertIn("M-ASM-01", machine_ids)
        self.assertIn("M-TST-01", machine_ids)

    def test_load_products_and_materials(self):
        products = self.repo.get_products()
        self.assertEqual(len(products), 3)
        materials = self.repo.get_materials()
        self.assertEqual(len(materials), 12)

    def test_load_bom_and_inventory(self):
        bom = self.repo.get_bom()
        self.assertGreater(len(bom), 0)
        inv = self.repo.get_inventory()
        self.assertEqual(len(inv), 12)
        item = self.repo.get_inventory_for_material("MAT-001")
        self.assertIsNotNone(item)
        self.assertGreater(item.free_quantity, 0)

    def test_load_orders_and_routing(self):
        orders = self.repo.get_production_orders()
        self.assertEqual(len(orders), 25)
        routes = self.repo.get_routing()
        self.assertEqual(len(routes), 12)
        prd_routes = self.repo.get_routing_for_product("PRD-001")
        self.assertEqual(len(prd_routes), 4)

    def test_load_cases_and_disruptions(self):
        cases = self.repo.get_experiment_cases()
        self.assertEqual(len(cases), 120)
        bundle = self.repo.get_case_bundle("COM-001")
        self.assertEqual(bundle["case"].experiment_case_id, "COM-001")
        self.assertEqual(len(bundle["events"]), 3)
        self.assertGreater(len(bundle["affected_orders"]), 0)


if __name__ == "__main__":
    unittest.main()
