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

        res_status = self.client.get("/api/status")
        self.assertEqual(res_status.status_code, 200)
        data = res_status.json()
        self.assertEqual(data["factory"]["factory_id"], "IN-ELEC-01")
        self.assertEqual(data["mode"], "Offline Mock")

        res_dis = self.client.get("/api/disruptions?limit=5")
        self.assertEqual(res_dis.status_code, 200)
        self.assertEqual(len(res_dis.json()["disruptions"]), 5)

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
        self.assertGreater(len(kg["nodes"]), 0)
        self.assertGreater(len(kg["edges"]), 0)
        self.assertIn("SQLite checkpoint", kg["retention_summary"])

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
