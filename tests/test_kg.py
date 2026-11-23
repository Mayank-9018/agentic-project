"""Unit tests for NetworkX Knowledge Graph construction, persistence, and queries."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import get_settings
from src.data.repository import FactoryDataRepository
from src.kg.builder import build_factory_knowledge_graph, extract_graph_metadata
from src.kg.manager import FactoryKnowledgeGraph, get_knowledge_graph
from src.tools.exceptions import EntityNotFoundError, ToolValidationError
from src.tools.factory_tools import find_affected_orders, find_eligible_machines


class KnowledgeGraphTests(unittest.TestCase):
    """Test suite covering the NetworkX Knowledge Graph and query engine."""

    @classmethod
    def setUpClass(cls):
        dataset_path = get_settings().resolve_dataset_path()
        cls.repo = FactoryDataRepository(dataset_path)
        cls.kg = FactoryKnowledgeGraph(repository=cls.repo)
        cls.kg.build(force_rebuild=True)

    # --------------------------------------------------------------------------
    # 1. Graph Construction & Schema Verification
    # --------------------------------------------------------------------------

    def test_graph_node_and_edge_counts(self):
        G = self.kg.graph
        # Exact entity counts in synthetic factory
        self.assertEqual(G.number_of_nodes(), 350)
        self.assertEqual(G.number_of_edges(), 463)

    def test_entity_types_presence(self):
        meta = extract_graph_metadata(self.kg.graph)
        expected_entities = {
            "Machine": 6,
            "Product": 3,
            "Material": 12,
            "Supplier": 12,
            "ProductionOrder": 25,
            "Operation": 112,
            "Disruption": 180,
        }
        for etype, count in expected_entities.items():
            self.assertEqual(meta.entity_counts.get(etype), count, f"Mismatch for entity type: {etype}")

    def test_relationship_types_presence(self):
        meta = extract_graph_metadata(self.kg.graph)
        expected_rels = {
            "ORDER_FOR_PRODUCT": 25,
            "PRODUCT_REQUIRES_MATERIAL": 26,
            "ORDER_HAS_OPERATION": 100,
            "PRODUCT_HAS_OPERATION": 12,
            "OPERATION_REQUIRES_MACHINE": 168,
            "MATERIAL_SUPPLIED_BY": 12,
            "DISRUPTION_AFFECTS_MACHINE": 60,
            "DISRUPTION_AFFECTS_MATERIAL": 60,
        }
        for rel, count in expected_rels.items():
            self.assertEqual(meta.relationship_counts.get(rel), count, f"Mismatch for relationship: {rel}")

    def test_rebuild_does_not_duplicate_nodes_or_edges(self):
        initial_nodes = self.kg.graph.number_of_nodes()
        initial_edges = self.kg.graph.number_of_edges()

        # Rebuild again
        meta = self.kg.build(force_rebuild=True)
        self.assertEqual(meta.node_count, initial_nodes)
        self.assertEqual(meta.edge_count, initial_edges)

    # --------------------------------------------------------------------------
    # 2. Graph Persistence (JSON and GraphML)
    # --------------------------------------------------------------------------

    def test_save_and_reload_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "test_kg.json"
            self.kg.save(json_path, format="json")
            self.assertTrue(json_path.exists())

            # Load into fresh KG manager
            new_kg = FactoryKnowledgeGraph(persist_path=json_path)
            success = new_kg.load()
            self.assertTrue(success)
            self.assertEqual(new_kg.graph.number_of_nodes(), 350)
            self.assertEqual(new_kg.graph.number_of_edges(), 463)

    def test_save_and_reload_graphml(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gml_path = Path(tmpdir) / "test_kg.graphml"
            self.kg.save(gml_path, format="graphml")
            self.assertTrue(gml_path.exists())

            # Load into fresh KG manager
            new_kg = FactoryKnowledgeGraph(persist_path=gml_path)
            success = new_kg.load()
            self.assertTrue(success)
            self.assertEqual(new_kg.graph.number_of_nodes(), 350)
            self.assertEqual(new_kg.graph.number_of_edges(), 463)

    def test_graph_status_report(self):
        status = self.kg.status()
        self.assertTrue(status.is_built)
        self.assertEqual(status.node_count, 350)
        self.assertEqual(status.edge_count, 463)
        self.assertIsNotNone(status.metadata)

    # --------------------------------------------------------------------------
    # 3. Query Capabilities
    # --------------------------------------------------------------------------

    def test_query_machine_impact_valid(self):
        res = self.kg.query_machine_impact("M-FAB-01")
        self.assertEqual(res.machine_id, "M-FAB-01")
        self.assertEqual(res.production_stage, "fabrication_machining")
        self.assertEqual(len(res.requiring_operations), 3)
        self.assertEqual(len(res.affected_products), 3)
        self.assertEqual(len(res.affected_orders), 25)
        self.assertEqual(res.alternate_eligible_machines, ["M-FAB-02"])
        self.assertIn("M-FAB-01", res.summary)

    def test_query_machine_impact_invalid(self):
        with self.assertRaises(EntityNotFoundError):
            self.kg.query_machine_impact("M-NONEXISTENT")

    def test_query_material_dependencies(self):
        res = self.kg.query_material_dependencies("MAT-001")
        self.assertEqual(res.material_id, "MAT-001")
        self.assertEqual(res.material_name, "Copper busbar")
        self.assertEqual(res.unit_of_measure, "kg")
        self.assertEqual(res.supplier_id, "SUP-001")
        self.assertEqual(len(res.dependent_products), 3)
        self.assertEqual(len(res.dependent_orders), 25)
        self.assertGreater(res.total_demanded_quantity, 1000.0)

    def test_query_product_dependencies(self):
        res = self.kg.query_product_dependencies("PRD-001")
        self.assertEqual(res.product_id, "PRD-001")
        self.assertEqual(res.product_name, "Motor Control Panel")
        self.assertEqual(len(res.required_materials), 10)
        self.assertEqual(len(res.routing_operations), 4)
        self.assertIn("cutting_preparation", res.eligible_machines_by_stage)
        self.assertIn("fabrication_machining", res.eligible_machines_by_stage)
        self.assertGreater(len(res.production_orders), 0)

    def test_query_order_dependencies(self):
        res = self.kg.query_order_dependencies("ORD-001")
        self.assertEqual(res.order_id, "ORD-001")
        self.assertEqual(res.product_id, "PRD-001")
        self.assertEqual(res.quantity, 18)
        self.assertEqual(len(res.routing_operations), 4)
        # MAT-001 BOM is 8.0 per unit -> 18 * 8.0 = 144.0 kg
        mat1 = next(m for m in res.required_materials if m["material_id"] == "MAT-001")
        self.assertEqual(mat1["quantity_needed"], 144.0)

    def test_query_disruption_impact_machine_breakdown(self):
        res = self.kg.query_disruption_impact("MAC-001-D1")
        self.assertEqual(res.disruption_id, "MAC-001-D1")
        self.assertEqual(res.disruption_type, "machine_breakdown")
        self.assertEqual(res.target_entity_id, "M-FAB-01")
        self.assertEqual(len(res.affected_products), 3)
        self.assertEqual(len(res.affected_orders), 25)
        self.assertTrue(len(res.relationship_paths) > 0)
        self.assertTrue(len(res.explanations) > 0)

    def test_query_disruption_impact_material_shortage(self):
        res = self.kg.query_disruption_impact("MAT-001-D1")
        self.assertEqual(res.disruption_id, "MAT-001-D1")
        self.assertEqual(res.disruption_type, "material_shortage")
        self.assertEqual(res.target_entity_id, "MAT-001")
        self.assertEqual(len(res.affected_products), 3)
        self.assertEqual(len(res.affected_orders), 25)

    def test_query_disruption_impact_demand_surge(self):
        res = self.kg.query_disruption_impact("DEM-001-D1")
        self.assertEqual(res.disruption_id, "DEM-001-D1")
        self.assertEqual(res.disruption_type, "demand_surge")
        self.assertEqual(len(res.affected_orders), 25)

    def test_query_alternate_machines_single_point_of_failure(self):
        res = self.kg.query_alternate_machines("M-ASM-01")
        self.assertEqual(res.primary_machine_id, "M-ASM-01")
        self.assertEqual(len(res.eligible_alternate_machines), 0)
        self.assertIn("single point of failure", res.summary)

    def test_query_alternate_machines_with_alternates(self):
        res = self.kg.query_alternate_machines("M-FAB-01")
        self.assertEqual(res.primary_machine_id, "M-FAB-01")
        self.assertEqual(res.eligible_alternate_machines, ["M-FAB-02"])

    # --------------------------------------------------------------------------
    # 4. Cross-Tool Consistency Verification
    # --------------------------------------------------------------------------

    def test_cross_check_affected_orders_with_operational_tools(self):
        # Compare KG disruption query against find_affected_orders tool
        kg_res = self.kg.query_disruption_impact("MAC-001-D1")
        tool_res = find_affected_orders("MAC-001-D1")

        kg_order_ids = {o["order_id"] for o in kg_res.affected_orders}
        tool_order_ids = {o.order_id for o in tool_res.affected_orders}
        self.assertSetEqual(kg_order_ids, tool_order_ids)

    def test_cross_check_material_shortage_with_operational_tools(self):
        kg_res = self.kg.query_disruption_impact("MAT-001-D1")
        tool_res = find_affected_orders("MAT-001-D1")

        kg_order_ids = {o["order_id"] for o in kg_res.affected_orders}
        tool_order_ids = {o.order_id for o in tool_res.affected_orders}
        self.assertSetEqual(kg_order_ids, tool_order_ids)


if __name__ == "__main__":
    unittest.main()
