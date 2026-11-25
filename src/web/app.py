"""FastAPI backend serving the EasyUI-styled web dashboard for the LangGraph scheduling agent."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent import LLMClient, ProductionSchedulingAgent
from src.config import get_settings
from src.data.repository import FactoryDataRepository
from src.kg import get_knowledge_graph
from src.storage.checkpoints import WorkflowStorageManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class PlanRequest(BaseModel):
    disruption_id: Optional[str] = Field(default=None, description="Explicit Disruption ID (optional if prompt is given)")
    prompt: Optional[str] = Field(default=None, description="Plain-language description of what happened on the shop floor")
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


def resolve_disruption_from_text(text: str, repo: FactoryDataRepository) -> Dict[str, Any]:
    """Map a plain-language disruption description to the closest factory disruption event."""
    disruptions = repo.get_disruptions()
    if not disruptions:
        raise ValueError("No disruption events found in factory dataset.")

    cleaned = text.strip()
    upper = cleaned.upper()

    # 1. Direct disruption ID match
    for d in disruptions:
        if d.disruption_id.upper() in upper:
            return {
                "disruption_id": d.disruption_id,
                "scenario": d.scenario,
                "disruption_type": d.disruption_type,
                "description": d.description,
                "match_reason": f"Matched explicit disruption ID {d.disruption_id}.",
                "original_prompt": cleaned,
            }

    # 2. Keyword & entity scoring
    lower = cleaned.lower()
    tokens = set(re.findall(r"[a-z0-9\-]+", lower))

    is_breakdown = any(k in lower for k in ("break", "broke", "down", "offline", "fault", "fail", "motor", "spindle", "machine"))
    is_material = any(k in lower for k in ("material", "shortage", "stock", "supply", "copper", "steel", "wire", "inventory", "missing"))
    is_surge = any(k in lower for k in ("surge", "demand", "urgent", "rush", "spike", "extra", "increase"))

    best_d = disruptions[0]
    best_score = -1

    for d in disruptions:
        score = 0
        if d.affected_machine_id and d.affected_machine_id.lower() in lower:
            score += 20
        if d.affected_material_id and d.affected_material_id.lower() in lower:
            score += 20

        dtype = d.disruption_type.lower()
        if is_breakdown and "breakdown" in dtype:
            score += 10
        if is_material and "shortage" in dtype:
            score += 10
        if is_surge and "surge" in dtype:
            score += 10

        desc_tokens = set(re.findall(r"[a-z0-9\-]+", d.description.lower()))
        score += len(tokens & desc_tokens)

        if score > best_score:
            best_score = score
            best_d = d

    reason = (
        f"Identified '{best_d.scenario}' ({best_d.disruption_id}) from your description"
        if best_score > 0
        else f"Mapped to baseline disruption '{best_d.scenario}' ({best_d.disruption_id})"
    )

    return {
        "disruption_id": best_d.disruption_id,
        "scenario": best_d.scenario,
        "disruption_type": best_d.disruption_type,
        "description": best_d.description,
        "match_reason": reason,
        "original_prompt": cleaned,
    }


def build_kg_view(disruption_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a clean, layered Knowledge Graph view + retention explanation for the UI."""
    kg = get_knowledge_graph()
    g = kg.graph

    nodes_map: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, str]] = []
    seen_edges = set()

    def add_node(nid: str, label: str, ntype: str, layer: int) -> None:
        if nid not in nodes_map:
            nodes_map[nid] = {
                "id": nid,
                "label": label,
                "type": ntype,
                "layer": layer,
            }

    def add_edge(src: str, tgt: str, rel: str) -> None:
        key = (src, tgt, rel)
        if key not in seen_edges and src in nodes_map and tgt in nodes_map:
            seen_edges.add(key)
            edges.append({"source": src, "target": tgt, "label": rel})

    layer_for_type = {
        "Disruption": 0,
        "Machine": 1,
        "Material": 1,
        "Supplier": 1,
        "Product": 2,
        "RoutingOperation": 2,
        "ProductionOrder": 3,
    }

    # Add root disruption node
    if disruption_id in g:
        d_attrs = g.nodes[disruption_id]
        add_node(disruption_id, d_attrs.get("label", disruption_id), "Disruption", 0)

        # Hop 1: Disruption -> Machine / Material
        hop1_ids: List[str] = []
        for _, tgt, edata in g.out_edges(disruption_id, data=True):
            t_attrs = g.nodes[tgt]
            ttype = t_attrs.get("entity_type", "Resource")
            add_node(tgt, t_attrs.get("machine_name") or t_attrs.get("material_name") or tgt, ttype, layer_for_type.get(ttype, 1))
            add_edge(disruption_id, tgt, edata.get("relationship", "AFFECTS"))
            hop1_ids.append(tgt)

        # Hop 2: Resource -> Products / Operations (also check incoming/outgoing depending on KG direction)
        hop2_products: List[str] = []
        for r_id in hop1_ids:
            # Outgoing and incoming neighbors to capture Product <-> Operation <-> Machine/Material
            neighbors = list(g.successors(r_id)) + list(g.predecessors(r_id))
            for nb in neighbors:
                if nb == disruption_id:
                    continue
                n_attrs = g.nodes[nb]
                ntype = n_attrs.get("entity_type", "")
                if ntype == "Product":
                    add_node(nb, n_attrs.get("product_name") or nb, "Product", 2)
                    add_edge(r_id, nb, "IMPACTS")
                    if nb not in hop2_products:
                        hop2_products.append(nb)
                elif ntype == "RoutingOperation":
                    # Find parent product of this operation
                    for p_nb in list(g.predecessors(nb)) + list(g.successors(nb)):
                        p_attrs = g.nodes[p_nb]
                        if p_attrs.get("entity_type") == "Product":
                            add_node(p_nb, p_attrs.get("product_name") or p_nb, "Product", 2)
                            add_edge(r_id, p_nb, "USED_IN")
                            if p_nb not in hop2_products:
                                hop2_products.append(p_nb)

        # Hop 3: Products -> Affected Orders (cap at 6 representative orders so graph stays clean)
        order_count = 0
        for p_id in hop2_products:
            for nb in list(g.predecessors(p_id)) + list(g.successors(p_id)):
                n_attrs = g.nodes[nb]
                if n_attrs.get("entity_type") == "ProductionOrder":
                    if order_count < 6:
                        add_node(nb, nb, "ProductionOrder", 3)
                        add_edge(p_id, nb, "DEMANDS")
                    order_count += 1

    # Fallback if disruption wasn't in KG or had sparse edges: synthesize from state
    if not nodes_map:
        add_node(disruption_id, disruption_id, "Disruption", 0)
        for m in state.get("affected_machines", [])[:3]:
            add_node(m, m, "Machine", 1)
            add_edge(disruption_id, m, "AFFECTS")
        for p in state.get("affected_products", [])[:3]:
            add_node(p, p, "Product", 2)
            for m in state.get("affected_machines", [])[:1]:
                add_edge(m, p, "USED_IN")
        for o in state.get("affected_orders", [])[:5]:
            add_node(o, o, "ProductionOrder", 3)
            for p in state.get("affected_products", [])[:1]:
                add_edge(p, o, "IMPACTS")

    kg_tools_used = [
        t.get("tool_name")
        for t in state.get("tool_history", [])
        if str(t.get("tool_name", "")).startswith("kg_")
    ]
    kg_evidence = [
        e.get("claim")
        for e in state.get("evidence_items", [])
        if e.get("source_type") == "knowledge_graph"
    ]

    return {
        "nodes": list(nodes_map.values()),
        "edges": edges,
        "total_graph_nodes": g.number_of_nodes(),
        "total_graph_edges": g.number_of_edges(),
        "kg_tools_used": kg_tools_used,
        "kg_findings": kg_evidence,
        "retention_summary": (
            f"The agent queried the NetworkX Knowledge Graph ({g.number_of_nodes()} factory entities, "
            f"{g.number_of_edges()} links) to trace multi-hop dependencies from {disruption_id}. "
            f"Those findings ({len(state.get('affected_machines', []))} machines, "
            f"{len(state.get('affected_products', []))} products, "
            f"{len(state.get('affected_orders', []))} orders) were saved into SQLite checkpoint "
            f"'{state.get('investigation_id')}' so the APS scheduler and human approval step retain full context."
        ),
    }


def create_app(
    db_path: Optional[Path | str] = None,
    mock_mode: Optional[bool] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    web_app = FastAPI(
        title="Agentic Production Scheduling Console",
        description="User-friendly EasyUI web GUI for natural-language disruption planning, Knowledge Graph inspection, and human approval.",
        version="1.1.0",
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
                "machines_count": len(repo.get_machines()),
                "products_count": len(repo.get_products()),
                "orders_count": len(repo.get_production_orders()),
                "disruptions_count": len(repo.get_disruptions()),
            }
        return {
            "gemini_model_id": settings.gemini_model_id,
            "mode": "Offline Mock" if (mock_mode is True or not settings.is_gemini_configured()) else "Live Gemini",
            "factory": factory_info,
        }

    @web_app.get("/api/disruptions")
    def list_disruptions(limit: int = 50) -> Dict[str, Any]:
        settings = get_settings()
        repo = FactoryDataRepository(settings.resolve_dataset_path())
        disruptions = repo.get_disruptions()[:limit]
        return {
            "disruptions": [
                {
                    "disruption_id": d.disruption_id,
                    "scenario": d.scenario,
                    "disruption_type": d.disruption_type,
                    "severity": d.severity,
                    "description": d.description,
                }
                for d in disruptions
            ]
        }

    @web_app.get("/api/runs")
    def list_runs(limit: int = 30) -> Dict[str, Any]:
        storage = _get_storage()
        records = storage.list_all_approval_records(limit=limit)
        pending_count = sum(1 for r in records if r.get("status") == "PENDING_APPROVAL")
        return {
            "runs": records,
            "pending_count": pending_count,
        }

    def _enrich_response(state: Dict[str, Any], storage: WorkflowStorageManager, agent: ProductionSchedulingAgent, resolution_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        inv_id = state.get("investigation_id", "")
        disr_id = state.get("disruption_id", "")
        return {
            "state": state,
            "audit_logs": storage.get_audit_logs(inv_id) if inv_id else [],
            "approval_record": agent.get_approval_details(inv_id) if inv_id else None,
            "knowledge_graph": build_kg_view(disr_id, state) if disr_id else None,
            "disruption_resolution": resolution_info,
        }

    @web_app.post("/api/plan")
    def run_plan(req: PlanRequest) -> Dict[str, Any]:
        settings = get_settings()
        repo = FactoryDataRepository(settings.resolve_dataset_path())

        resolution_info: Optional[Dict[str, Any]] = None
        target_disruption_id = req.disruption_id

        if req.prompt and req.prompt.strip():
            resolution_info = resolve_disruption_from_text(req.prompt, repo)
            target_disruption_id = resolution_info["disruption_id"]
        elif not target_disruption_id:
            raise HTTPException(status_code=400, detail="Please enter a disruption description or select a disruption ID.")

        agent = _get_agent(max_iterations=req.max_iterations, max_tool_calls=req.max_tool_calls)
        try:
            state = agent.plan_disruption(
                disruption_id=target_disruption_id,
                investigation_id=req.thread_id,
                max_iterations=req.max_iterations,
                max_tool_calls=req.max_tool_calls,
                max_revisions=req.max_revisions,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _enrich_response(dict(state), agent.storage, agent, resolution_info)

    @web_app.get("/api/runs/{investigation_id}")
    def get_run_details(investigation_id: str) -> Dict[str, Any]:
        agent = _get_agent()
        state = agent.get_investigation_state(investigation_id)
        if not state:
            raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
        return _enrich_response(dict(state), agent.storage, agent)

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

        return _enrich_response(dict(state), agent.storage, agent)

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

        return _enrich_response(dict(state), agent.storage, agent)

    return web_app


app = create_app()
