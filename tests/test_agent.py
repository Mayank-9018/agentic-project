"""Unit and integration test suite for the LangGraph production scheduling agent."""
import shutil
import tempfile
import unittest
from pathlib import Path

from src.agent import (
    LLMClient,
    ProductionSchedulingAgent,
    ToolCallDecision,
    get_agent_tool_registry,
)
from src.agent.models import APSPlanProposal, ImpactAssessment


class TestLangGraphAgent(unittest.TestCase):
    """Test suite covering autonomous tool selection, bounded iterations, and checkpoint persistence."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_checkpoints.db"
        self.llm = LLMClient(mock_mode=True)
        self.agent = ProductionSchedulingAgent(
            db_path=self.db_path,
            llm_client=self.llm,
            max_iterations=4,
            max_tool_calls=10,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_successful_investigation_machine_breakdown(self):
        """Test full investigation lifecycle on a machine breakdown disruption."""
        res = self.agent.run_investigation("MAC-001-D1", investigation_id="inv-mac-001")

        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["disruption_id"], "MAC-001-D1")
        self.assertIn("M-FAB-01", res["affected_machines"])
        self.assertGreater(len(res["affected_orders"]), 0)
        self.assertGreater(len(res["evidence_items"]), 0)

        # Check evidence categorization
        sources = {e["source_type"] for e in res["evidence_items"]}
        self.assertIn("operational_tool", sources)
        self.assertIn("knowledge_graph", sources)

        # Check structured outputs
        assessment = res["impact_assessment"]
        self.assertIsNotNone(assessment)
        self.assertIn("confirmed_affected_machines", assessment)
        self.assertIn("M-FAB-01", assessment["confirmed_affected_machines"])

        proposal = res["aps_proposal"]
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal["disruption_reference"], "MAC-001-D1")
        self.assertEqual(proposal["recommended_rule"], "Forward ASAP")
        self.assertTrue(proposal["human_approval_required"])

    def test_successful_investigation_material_shortage(self):
        """Test tool selection differences on a material shortage disruption."""
        res = self.agent.run_investigation("MAT-001-D1", investigation_id="inv-mat-001")

        self.assertEqual(res["status"], "COMPLETED")
        tools_ran = [t["tool_name"] for t in res["tool_history"]]
        self.assertIn("get_material_inventory", tools_ran)
        self.assertNotIn("check_alternate_capacity", tools_ran)
        self.assertGreater(len(res["material_risks"]), 0)
        self.assertEqual(res["aps_proposal"]["recommended_rule"], "Minimize Setups")

    def test_investigation_iteration_limit(self):
        """Test that workflow halts gracefully when max_iterations is reached."""
        limited_agent = ProductionSchedulingAgent(
            db_path=self.db_path,
            llm_client=self.llm,
            max_iterations=1,
            max_tool_calls=10,
        )
        res = limited_agent.run_investigation("MAC-001-D1", investigation_id="inv-limit-iter")

        self.assertEqual(res["status"], "PARTIAL_LIMIT_REACHED")
        self.assertIn("Investigation halted due to reaching limit", " ".join(res.get("warnings", [])))
        self.assertFalse(res["impact_assessment"]["is_complete"])

    def test_investigation_tool_call_limit(self):
        """Test that workflow respects hard max_tool_calls limit."""
        limited_agent = ProductionSchedulingAgent(
            db_path=self.db_path,
            llm_client=self.llm,
            max_iterations=5,
            max_tool_calls=2,
        )
        res = limited_agent.run_investigation("MAC-001-D1", investigation_id="inv-limit-tools")

        self.assertLessEqual(res["tool_call_count"], 2)
        self.assertEqual(res["status"], "PARTIAL_LIMIT_REACHED")
        self.assertIn("Tool Calls: 2/2", " ".join(res.get("warnings", [])))

    def test_sqlite_checkpoint_persistence_and_resumption(self):
        """Test that state persists in SQLite and can be retrieved by investigation ID."""
        inv_id = "inv-checkpoint-test"
        res = self.agent.run_investigation("MAC-001-D1", investigation_id=inv_id)

        # Retrieve checkpoint directly
        saved_state = self.agent.get_investigation_state(inv_id)
        self.assertIsNotNone(saved_state)
        self.assertEqual(saved_state["investigation_id"], inv_id)
        self.assertEqual(saved_state["disruption_id"], "MAC-001-D1")
        self.assertEqual(saved_state["status"], "COMPLETED")
        self.assertEqual(len(saved_state["evidence_items"]), len(res["evidence_items"]))

    def test_mock_llm_mode_works_without_api_key(self):
        """Test that Mock LLM mode functions deterministically with no Gemini credentials."""
        mock_client = LLMClient(api_key=None, mock_mode=True)
        decision = mock_client.plan_next_step("MAC-001-D1", 1, [], [], [])
        self.assertIsInstance(decision, ToolCallDecision)
        self.assertFalse(decision.is_investigation_complete)
        self.assertGreater(len(decision.tool_calls), 0)

    def test_registry_contains_operational_kg_and_rag_tools(self):
        """Verify the unified registry houses tools from all three architectural layers."""
        reg = get_agent_tool_registry()
        tools = {t["name"] for t in reg.list_tools()}

        # Operational
        self.assertIn("get_disruption_details", tools)
        self.assertIn("find_affected_orders", tools)
        self.assertIn("check_alternate_capacity", tools)

        # Knowledge Graph
        self.assertIn("kg_disruption_impact", tools)
        self.assertIn("kg_machine_impact", tools)

        # RAG
        self.assertIn("rag_retrieve_procedures", tools)
        self.assertIn("rag_retrieve_disruption_guidance", tools)


if __name__ == "__main__":
    unittest.main()
