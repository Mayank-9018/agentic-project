"""Comprehensive unit tests for the operational factory investigation tools layer."""
from __future__ import annotations

import unittest
from src.tools import (
    EntityNotFoundError,
    ToolValidationError,
    check_alternate_capacity,
    find_affected_orders,
    find_eligible_machines,
    get_default_repository,
    get_disruption_details,
    get_machine_details,
    get_machine_status,
    get_material_inventory,
    get_product_bom,
    get_product_details,
    get_production_order,
    get_routing_details,
    list_disruptions,
    list_machines,
    list_materials,
    list_production_orders,
)
from src.tools.catalog import TOOL_CATALOG


class FactoryToolsTests(unittest.TestCase):
    """Test suite covering all factory operational tools and error handling."""

    def setUp(self):
        self.repo = get_default_repository()

    # --------------------------------------------------------------------------
    # Disruption Investigation Tests
    # --------------------------------------------------------------------------

    def test_get_disruption_details_valid(self):
        d = get_disruption_details("MAC-001-D1")
        self.assertEqual(d.disruption_id, "MAC-001-D1")
        self.assertEqual(d.disruption_type, "machine_breakdown")
        self.assertEqual(d.affected_machine_id, "M-FAB-01")
        self.assertEqual(d.start_day, 2)
        self.assertEqual(d.end_day, 3)
        self.assertEqual(d.duration_days, 2)
        self.assertEqual(d.severity, "medium")

    def test_get_disruption_details_invalid_id(self):
        with self.assertRaises(EntityNotFoundError):
            get_disruption_details("NONEXISTENT-DISRUPTION-999")

    def test_get_disruption_details_blank_id(self):
        with self.assertRaises(ToolValidationError):
            get_disruption_details("   ")

    def test_list_disruptions_with_filters(self):
        all_d = list_disruptions()
        self.assertEqual(len(all_d), 180)

        shortages = list_disruptions(disruption_type="material_shortage")
        self.assertTrue(all(d.disruption_type == "material_shortage" for d in shortages))
        self.assertGreater(len(shortages), 0)

        fab_breakdowns = list_disruptions(affected_machine_id="M-FAB-01")
        self.assertTrue(all(d.affected_machine_id == "M-FAB-01" for d in fab_breakdowns))

    # --------------------------------------------------------------------------
    # Machine Information Tests
    # --------------------------------------------------------------------------

    def test_get_machine_details_valid(self):
        m = get_machine_details("M-CUT-01")
        self.assertEqual(m.machine_id, "M-CUT-01")
        self.assertEqual(m.production_stage, "cutting_preparation")
        self.assertEqual(m.nominal_daily_capacity_hours, 16.0)
        self.assertEqual(m.total_horizon_capacity_hours, 80.0)
        self.assertEqual(m.status, "available")

    def test_get_machine_details_invalid(self):
        with self.assertRaises(EntityNotFoundError):
            get_machine_details("M-INVALID-99")

    def test_list_machines(self):
        machines = list_machines()
        self.assertEqual(len(machines), 6)

        fab_machines = list_machines(production_stage="fabrication_machining")
        self.assertEqual(len(fab_machines), 2)
        ids = {m.machine_id for m in fab_machines}
        self.assertSetEqual(ids, {"M-FAB-01", "M-FAB-02"})

    def test_get_machine_status_under_breakdown(self):
        status = get_machine_status("M-FAB-01", disruption_id="MAC-001-D1")
        self.assertFalse(status.is_operational)
        self.assertEqual(status.current_status, "breakdown")
        self.assertEqual(status.disruption_id, "MAC-001-D1")
        self.assertEqual(status.disruption_start_day, 2)
        self.assertEqual(status.disruption_end_day, 3)

    def test_get_machine_status_unaffected_machine(self):
        status = get_machine_status("M-CUT-01", disruption_id="MAC-001-D1")
        self.assertTrue(status.is_operational)
        self.assertEqual(status.current_status, "available")

    # --------------------------------------------------------------------------
    # Production Order Information Tests
    # --------------------------------------------------------------------------

    def test_get_production_order_valid(self):
        o = get_production_order("ORD-001")
        self.assertEqual(o.order_id, "ORD-001")
        self.assertEqual(o.product_id, "PRD-001")
        self.assertEqual(o.quantity, 18)
        self.assertEqual(o.priority, 5)
        self.assertEqual(o.release_day, 4)
        self.assertEqual(o.due_day, 4)

    def test_get_production_order_invalid(self):
        with self.assertRaises(EntityNotFoundError):
            get_production_order("ORD-999")

    def test_list_production_orders_filters(self):
        orders = list_production_orders()
        self.assertEqual(len(orders), 25)

        high_prio = list_production_orders(min_priority=4)
        self.assertTrue(all(o.priority >= 4 for o in high_prio))
        self.assertGreater(len(high_prio), 0)

        prd2_orders = list_production_orders(product_id="PRD-002")
        self.assertTrue(all(o.product_id == "PRD-002" for o in prd2_orders))

    # --------------------------------------------------------------------------
    # Product & Material Information Tests
    # --------------------------------------------------------------------------

    def test_get_product_details_valid(self):
        p = get_product_details("PRD-001")
        self.assertEqual(p.product_id, "PRD-001")
        self.assertEqual(p.product_name, "Motor Control Panel")
        self.assertEqual(len(p.route_stages), 4)
        self.assertEqual(p.standard_lot_size, 5)

    def test_get_product_bom(self):
        bom = get_product_bom("PRD-001")
        self.assertEqual(bom.product_id, "PRD-001")
        self.assertGreater(len(bom.items), 0)
        # Verify copper busbar MAT-001 is included
        mat1 = next(item for item in bom.items if item.material_id == "MAT-001")
        self.assertEqual(mat1.material_name, "Copper busbar")
        self.assertEqual(mat1.quantity_per_finished_unit, 8.0)
        self.assertEqual(mat1.unit_of_measure, "kg")

    def test_get_material_inventory(self):
        inv = get_material_inventory("MAT-001")
        self.assertEqual(inv.material_id, "MAT-001")
        self.assertEqual(inv.material_name, "Copper busbar")
        self.assertEqual(inv.unit_of_measure, "kg")
        self.assertGreater(inv.available_quantity, 0)
        self.assertGreater(inv.reserved_quantity, 0)
        self.assertEqual(inv.free_quantity, inv.available_quantity - inv.reserved_quantity)
        self.assertGreater(inv.safety_stock_quantity, 0)

    def test_list_materials(self):
        mats = list_materials()
        self.assertEqual(len(mats), 12)
        kg_mats = list_materials(unit_of_measure="kg")
        self.assertTrue(all(m.unit_of_measure == "kg" for m in kg_mats))

    # --------------------------------------------------------------------------
    # Routing & Capacity Information Tests
    # --------------------------------------------------------------------------

    def test_get_routing_details(self):
        routes = get_routing_details("PRD-001")
        self.assertEqual(len(routes), 4)
        self.assertEqual([r.sequence for r in routes], [1, 2, 3, 4])
        self.assertIn("M-FAB-01", routes[1].eligible_machine_ids)
        self.assertIn("M-FAB-02", routes[1].eligible_machine_ids)

    def test_find_eligible_machines(self):
        el = find_eligible_machines("PRD-001", stage="fabrication_machining")
        self.assertEqual(len(el), 2)
        machine_ids = {e.machine_id for e in el}
        self.assertSetEqual(machine_ids, {"M-FAB-01", "M-FAB-02"})

    def test_find_affected_orders_machine_breakdown(self):
        report = find_affected_orders("MAC-001-D1")
        self.assertEqual(report.disruption_id, "MAC-001-D1")
        self.assertEqual(report.disruption_type, "machine_breakdown")
        self.assertGreater(report.total_affected_orders, 0)
        # All orders for PRD-001, PRD-002, PRD-003 use M-FAB-01 in sequence 2
        self.assertEqual(report.total_affected_orders, 25)
        self.assertTrue(all("M-FAB-01" in o.impact_reason for o in report.affected_orders))

    def test_find_affected_orders_material_shortage(self):
        report = find_affected_orders("MAT-001-D1")
        self.assertEqual(report.disruption_id, "MAT-001-D1")
        self.assertEqual(report.disruption_type, "material_shortage")
        self.assertGreater(report.total_affected_orders, 0)
        self.assertTrue(all("MAT-001" in o.impact_reason for o in report.affected_orders))

    def test_find_affected_orders_demand_surge(self):
        report = find_affected_orders("DEM-001-D1")
        self.assertEqual(report.disruption_id, "DEM-001-D1")
        self.assertEqual(report.disruption_type, "demand_surge")
        self.assertEqual(report.total_affected_orders, 25)

    def test_check_alternate_capacity_with_existing_alternate(self):
        # M-FAB-01 has alternate M-FAB-02
        report = check_alternate_capacity("M-FAB-01", disruption_id="MAC-001-D1")
        self.assertEqual(report.primary_machine_id, "M-FAB-01")
        self.assertEqual(report.production_stage, "fabrication_machining")
        self.assertEqual(report.primary_machine_status, "disrupted_breakdown")
        self.assertTrue(report.has_available_alternate)
        self.assertEqual(len(report.alternate_machines), 1)

        alt = report.alternate_machines[0]
        self.assertEqual(alt.machine_id, "M-FAB-02")
        self.assertTrue(alt.is_eligible)
        self.assertTrue(alt.is_available)
        self.assertEqual(alt.estimated_daily_capacity_hours, 16.0)
        self.assertIn("static master data", report.data_limitations)

    def test_check_alternate_capacity_single_point_of_failure(self):
        # M-ASM-01 is the only machine for assembly
        report = check_alternate_capacity("M-ASM-01")
        self.assertEqual(report.primary_machine_id, "M-ASM-01")
        self.assertFalse(report.has_available_alternate)
        self.assertEqual(len(report.alternate_machines), 0)
        self.assertIn("single point of failure", report.summary)

    # --------------------------------------------------------------------------
    # Cross-Dataset Consistency Tests
    # --------------------------------------------------------------------------

    def test_cross_dataset_foreign_keys(self):
        machines = {m.machine_id for m in self.repo.get_machines()}
        products = {p.product_id for p in self.repo.get_products()}
        materials = {m.material_id for m in self.repo.get_materials()}

        # BOM references valid products and materials
        for b in self.repo.get_bom():
            self.assertIn(b.product_id, products)
            self.assertIn(b.material_id, materials)

        # Inventory references valid materials
        for inv in self.repo.get_inventory():
            self.assertIn(inv.material_id, materials)

        # Orders reference valid products
        for o in self.repo.get_production_orders():
            self.assertIn(o.product_id, products)

        # Routing references valid products and eligible machines
        for r in self.repo.get_routing():
            self.assertIn(r.product_id, products)
            for m in r.eligible_machines_list:
                self.assertIn(m, machines)

    def test_tool_catalog_completeness(self):
        expected_tools = {
            "get_disruption_details",
            "list_disruptions",
            "get_machine_details",
            "list_machines",
            "get_machine_status",
            "get_production_order",
            "list_production_orders",
            "get_product_details",
            "get_product_bom",
            "get_material_inventory",
            "list_materials",
            "get_routing_details",
            "find_eligible_machines",
            "find_affected_orders",
            "check_alternate_capacity",
        }
        self.assertSetEqual(set(TOOL_CATALOG.keys()), expected_tools)
        for tool in TOOL_CATALOG.values():
            self.assertTrue(tool.read_only)
            self.assertTrue(len(tool.description) > 10)


if __name__ == "__main__":
    unittest.main()
