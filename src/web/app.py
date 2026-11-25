"""FastAPI backend serving the EasyUI-styled web dashboard for the LangGraph scheduling agent."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent import LLMClient, ProductionSchedulingAgent
from src.config import get_settings
from src.data.repository import FactoryDataRepository
from src.storage.checkpoints import WorkflowStorageManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class PlanRequest(BaseModel):
    disruption_id: str = Field(..., description="Disruption ID (e.g., MAC-001-D1)")
    thread_id: Optional[str] = Field(default=None, description="Optional investigation thread ID")
    max_iterations: int = Field(default=4, ge=1, le=10)
    max_tool_calls: int = Field(default=10, ge=1, le=30)
    max_revisions: int = Field(default=2, ge=0, le=5)


class ApproveRequest(BaseModel):
    approver: str = Field(..., min_length=1, description="Authorized human planner name")
    comment: Optional[str] = Field(default=None, description="Optional approval notes")


class RejectRequest(BaseModel):
    approver: str = Field(..., min_length=1, description="Authorized human planner name")
    reason: str = Field(..., min_length=1, description="Mandatory rejection reason")


def create_app(
    db_path: Optional[Path | str] = None,
    mock_mode: Optional[bool] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    web_app = FastAPI(
        title="Agentic Production Scheduling Console",
        description="Clean web GUI visualizing LangGraph disruption investigation, APS scheduling, validation, and human approval.",
        version="1.0.0",
    )

    def _get_agent(max_iterations: int = 4, max_tool_calls: int = 10) -> ProductionSchedulingAgent:
        llm = LLMClient(mock_mode=mock_mode) if mock_mode is not None else None
        return ProductionSchedulingAgent(
            db_path=db_path,
            llm_client=llm,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
        )

    def _get_storage() -> WorkflowStorageManager:
        settings = get_settings()
        target_db = Path(db_path or settings.sqlite_db_path).resolve()
        return WorkflowStorageManager(target_db)

    @web_app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))

    @web_app.get("/api/status")
    def get_system_status() -> Dict[str, Any]:
        settings = get_settings()
        dataset_path = settings.resolve_dataset_path()
        factory_info: Dict[str, Any] = {}
        if dataset_path.exists():
            repo = FactoryDataRepository(dataset_path)
            cfg = repo.get_factory_config()
            factory_info = {
                "factory_id": cfg.factory_id,
                "description": cfg.factory_description,
                "horizon_days": cfg.planning_horizon_working_days,
                "horizon_hours": cfg.planning_horizon_hours,
                "stages": cfg.production_stages,
                "machines_count": len(repo.get_machines()),
                "products_count": len(repo.get_products()),
                "orders_count": len(repo.get_production_orders()),
                "disruptions_count": len(repo.get_disruptions()),
            }
        return {
            "gemini_model_id": settings.gemini_model_id,
            "gemini_configured": settings.is_gemini_configured() if mock_mode is None else (not mock_mode),
            "mode": "Offline Mock" if (mock_mode is True or not settings.is_gemini_configured()) else "Live Gemini",
            "default_rule": settings.default_schedule_rule,
            "factory": factory_info,
        }

    @web_app.get("/api/disruptions")
    def list_disruptions(limit: int = 100) -> Dict[str, Any]:
        settings = get_settings()
        repo = FactoryDataRepository(settings.resolve_dataset_path())
        disruptions = repo.get_disruptions()[:limit]
        return {
            "disruptions": [
                {
                    "disruption_id": d.disruption_id,
                    "scenario": d.scenario,
                    "disruption_type": d.disruption_type,
                    "affected_machine_id": d.affected_machine_id,
                    "affected_material_id": d.affected_material_id,
                    "start_day": d.start_day,
                    "end_day": d.end_day,
                    "severity": d.severity,
                    "description": d.description,
                }
                for d in disruptions
            ]
        }

    @web_app.get("/api/runs")
    def list_runs(limit: int = 50) -> Dict[str, Any]:
        storage = _get_storage()
        records = storage.list_all_approval_records(limit=limit)
        pending_count = sum(1 for r in records if r.get("status") == "PENDING_APPROVAL")
        return {
            "runs": records,
            "pending_count": pending_count,
        }

    @web_app.post("/api/plan")
    def run_plan(req: PlanRequest) -> Dict[str, Any]:
        agent = _get_agent(max_iterations=req.max_iterations, max_tool_calls=req.max_tool_calls)
        try:
            state = agent.plan_disruption(
                disruption_id=req.disruption_id,
                investigation_id=req.thread_id,
                max_iterations=req.max_iterations,
                max_tool_calls=req.max_tool_calls,
                max_revisions=req.max_revisions,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        inv_id = state.get("investigation_id", "")
        audit_logs = agent.storage.get_audit_logs(inv_id) if inv_id else []
        approval_record = agent.get_approval_details(inv_id) if inv_id else None
        return {
            "state": dict(state),
            "audit_logs": audit_logs,
            "approval_record": approval_record,
        }

    @web_app.get("/api/runs/{investigation_id}")
    def get_run_details(investigation_id: str) -> Dict[str, Any]:
        agent = _get_agent()
        state = agent.get_investigation_state(investigation_id)
        if not state:
            raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
        audit_logs = agent.storage.get_audit_logs(investigation_id)
        approval_record = agent.get_approval_details(investigation_id)
        return {
            "state": dict(state),
            "audit_logs": audit_logs,
            "approval_record": approval_record,
        }

    @web_app.post("/api/runs/{investigation_id}/approve")
    def approve_run(investigation_id: str, req: ApproveRequest) -> Dict[str, Any]:
        agent = _get_agent()
        try:
            state = agent.submit_approval(
                investigation_id=investigation_id,
                approved=True,
                approver=req.approver,
                comments=req.comment,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        audit_logs = agent.storage.get_audit_logs(investigation_id)
        approval_record = agent.get_approval_details(investigation_id)
        return {
            "state": dict(state),
            "audit_logs": audit_logs,
            "approval_record": approval_record,
        }

    @web_app.post("/api/runs/{investigation_id}/reject")
    def reject_run(investigation_id: str, req: RejectRequest) -> Dict[str, Any]:
        agent = _get_agent()
        try:
            state = agent.submit_approval(
                investigation_id=investigation_id,
                approved=False,
                approver=req.approver,
                reason=req.reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        audit_logs = agent.storage.get_audit_logs(investigation_id)
        approval_record = agent.get_approval_details(investigation_id)
        return {
            "state": dict(state),
            "audit_logs": audit_logs,
            "approval_record": approval_record,
        }

    return web_app


app = create_app()
