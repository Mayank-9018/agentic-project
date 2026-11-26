"""Tests for the FastAPI web GUI backend."""
import shutil
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.web.app import create_app


class TestWebGUI(unittest.TestCase):
    """End-to-end API tests for the EasyUI Web Console backend."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_web.db"
        self.web_app = create_app(db_path=self.db_path, mock_mode=True)
        self.client = TestClient(self.web_app)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_index_and_status_endpoints(self):
        res_html = self.client.get("/")
        self.assertEqual(res_html.status_code, 200)
        self.assertIn("Production Scheduling Assistant", res_html.text)
        self.assertIn("KnowledgeGraphView", res_html.text)
        self.assertIn("SimpleFlowStepper", res_html.text)
        self.assertIn("HistoryPage", res_html.text)
        self.assertIn("DataPage", res_html.text)
        self.assertIn("LogsPage", res_html.text)
        self.assertIn("Disruption Impact: What Will Be Affected", res_html.text)
        self.assertIn("What Changed & Why", res_html.text)
        self.assertIn("ModelPicker", res_html.text)
        self.assertIn("Gemini 3.5 Flash Lite", res_html.text)
        self.assertIn("Gemini 3.8 Flash", res_html.text)
        self.assertIn("Gemini 4 Argon", res_html.text)
        self.assertIn("Gemini 4 Hydrogen", res_html.text)

        res_status = self.client.get("/api/status")
        self.assertEqual(res_status.status_code, 200)
        data = res_status.json()
        self.assertEqual(data["factory"]["factory_id"], "IN-ELEC-01")
        self.assertEqual(data["mode"], "Offline Mock")

        res_dis = self.client.get("/api/disruptions?limit=5")
        self.assertEqual(res_dis.status_code, 200)
        self.assertEqual(len(res_dis.json()["disruptions"]), 5)

        res_data = self.client.get("/api/data")
        self.assertEqual(res_data.status_code, 200)
        fdata = res_data.json()
        self.assertEqual(len(fdata["machines"]), 6)
        self.assertEqual(len(fdata["orders"]), 25)
        self.assertGreater(len(fdata["materials"]), 0)

    def test_natural_language_prompt_and_kg_view(self):
        res = self.client.post(
            "/api/plan",
            json={"prompt": "Machine M-FAB-01 broke down for 2 days", "thread_id": "web-nl-1"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIsNotNone(data["disruption_resolution"])
        self.assertIn("MAC-", data["disruption_resolution"]["disruption_id"])
        kg = data["knowledge_graph"]
        self.assertIsNotNone(kg)
        self.assertGreater(len(kg["nodes"]), 20)
        self.assertTrue(any(n["relevant"] for n in kg["nodes"]))
        self.assertTrue(any(not n["relevant"] for n in kg["nodes"]))
        self.assertGreater(len(kg["edges"]), 0)
        self.assertIn("SQLite checkpoint", kg["retention_summary"])

        # Verify detailed logs endpoint captures input, prompt, tools, and planning stages
        res_logs = self.client.get("/api/logs?case_id=web-nl-1")
        self.assertEqual(res_logs.status_code, 200)
        logs = res_logs.json()["logs"]
        stages = {l["stage"] for l in logs}
        self.assertIn("user_input_received", stages)
        self.assertIn("llm_reasoning", stages)
        self.assertIn("tool_execution", stages)
        self.assertIn("impact_assessment", stages)
        self.assertIn("aps_proposal", stages)
        self.assertIn("run_aps", stages)
        self.assertIn("validate_schedule", stages)
        self.assertIn("human_approval", stages)

        # Verify natural-language schedule narrative is generated
        narrative = data.get("schedule_narrative")
        self.assertIsNotNone(narrative)
        self.assertGreater(len(narrative["changes"]), 0)
        self.assertTrue(len(narrative["why"]) > 10)

    def test_custom_machine_prompt_m_tst_01(self):
        """Verify mentioning a machine with no pre-canned CSV disruption creates a custom disruption for that exact machine."""
        res = self.client.post(
            "/api/plan",
            json={"prompt": "Machine breakdown for 3 days M-TST-01", "thread_id": "web-tst-01"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["disruption_resolution"]["disruption_id"], "CUSTOM-M-TST-01-3D")
        self.assertIn("M-TST-01", data["state"]["affected_machines"])
        highlighted = {n["id"] for n in data["knowledge_graph"]["nodes"] if n["relevant"]}
        self.assertIn("M-TST-01", highlighted)
        self.assertNotIn("M-FAB-01", highlighted)

    def test_incomplete_prompt_requests_clarification_without_assuming(self):
        """Verify incomplete inputs like 'Material shortage' never assume MAT-001 or duration."""
        res = self.client.post("/api/plan", json={"prompt": "Material shortage"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["needs_clarification"])
        self.assertIn("material_id", data["clarification"]["missing_fields"])
        self.assertIn("duration_days", data["clarification"]["missing_fields"])
        self.assertNotIn("state", data)

        res2 = self.client.post("/api/plan", json={"prompt": "Machine breakdown"})
        self.assertEqual(res2.status_code, 200)
        data2 = res2.json()
        self.assertTrue(data2["needs_clarification"])
        self.assertIn("machine_id", data2["clarification"]["missing_fields"])
        self.assertIn("duration_days", data2["clarification"]["missing_fields"])

        res3 = self.client.post("/api/plan", json={"prompt": "Demand Upsurge of Miniature circuit breaker"})
        self.assertEqual(res3.status_code, 200)
        data3 = res3.json()
        self.assertTrue(data3["needs_clarification"])
        self.assertEqual(data3["clarification"]["detected_type"], "demand_surge")
        self.assertEqual(data3["clarification"]["detected_product_id"], "PRD-003")
        self.assertNotIn("machine_id", data3["clarification"]["missing_fields"])
        self.assertIn("duration_days", data3["clarification"]["missing_fields"])

    def test_material_shortage_kg_edges_highlighted(self):
        """Verify Material -> Product (BOM_FOR) edges are marked relevant for material shortages."""
        res = self.client.post(
            "/api/plan",
            json={"disruption_id": "MAT-001-D1", "thread_id": "web-mat-kg"},
        )
        self.assertEqual(res.status_code, 200)
        edges = res.json()["knowledge_graph"]["edges"]
        bom_edges = [e for e in edges if e["source"].startswith("MAT-") and e["label"] == "BOM_FOR" and e["relevant"]]
        self.assertGreater(len(bom_edges), 0)

    def test_plan_reject_and_approve_lifecycle_via_api(self):
        # 1. Trigger plan
        res_plan = self.client.post("/api/plan", json={"disruption_id": "MAC-001-D1", "thread_id": "web-inv-1"})
        self.assertEqual(res_plan.status_code, 200)
        payload = res_plan.json()
        self.assertEqual(payload["state"]["status"], "PENDING_APPROVAL")
        self.assertEqual(payload["state"]["candidate_schedule_id"], "sched-web-inv-1-v1")
        self.assertGreater(len(payload["audit_logs"]), 0)

        # 2. Runs list should show 1 pending
        res_runs = self.client.get("/api/runs")
        self.assertEqual(res_runs.status_code, 200)
        self.assertEqual(res_runs.json()["pending_count"], 1)

        # 3. Reject with reason -> triggers revision v2
        res_rej = self.client.post(
            "/api/runs/web-inv-1/reject",
            json={"approver": "Planner_Alice", "reason": "High setup times, minimize setups"},
        )
        self.assertEqual(res_rej.status_code, 200)
        rej_state = res_rej.json()["state"]
        self.assertEqual(rej_state["status"], "PENDING_APPROVAL")
        self.assertEqual(rej_state["candidate_schedule_id"], "sched-web-inv-1-v2")
        self.assertEqual(rej_state["aps_proposal"]["recommended_rule"], "Minimize Setups")

        # 4. Safety check: agent cannot self-approve
        res_bad = self.client.post(
            "/api/runs/web-inv-1/approve",
            json={"approver": "agent", "comment": "auto"},
        )
        self.assertEqual(res_bad.status_code, 400)

        # 5. Approve v2
        res_app = self.client.post(
            "/api/runs/web-inv-1/approve",
            json={"approver": "Planner_Alice", "comment": "Looks great"},
        )
        self.assertEqual(res_app.status_code, 200)
        self.assertEqual(res_app.json()["state"]["status"], "COMPLETED_APPROVED")

        # 6. Pending count is now 0
        res_runs2 = self.client.get("/api/runs")
        self.assertEqual(res_runs2.json()["pending_count"], 0)


if __name__ == "__main__":
    unittest.main()
