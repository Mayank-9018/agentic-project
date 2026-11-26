"""FastAPI backend serving the EasyUI-styled web dashboard for the LangGraph scheduling agent."""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent import LLMClient, ProductionSchedulingAgent
from src.aps.adapter import DummyAPSAdapter
from src.aps.models import APSInput
from src.config import get_settings
from src.data.models import DisruptionEvent
from src.data.repository import FactoryDataRepository
from src.kg import get_knowledge_graph
from src.storage.checkpoints import WorkflowStorageManager
from src.tools.factory_tools import get_default_repository

STATIC_DIR = Path(__file__).resolve().parent / "static"


class PlanRequest(BaseModel):
    disruption_id: Optional[str] = Field(default=None, description="Explicit Disruption ID (optional if prompt is given)")
    prompt: Optional[str] = Field(default=None, description="Plain-language description of what happened on the shop floor")
    model_id: Optional[str] = Field(default=None, description="Selected LLM model ID")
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


def resolve_disruption_from_text(
    text: str,
    repo: FactoryDataRepository,
    llm_client: LLMClient,
) -> Dict[str, Any]:
    """Use the LLM to interpret a plain-language disruption report without assuming missing details."""
    disruptions = repo.get_disruptions()
    if not disruptions:
        raise ValueError("No disruption events found in factory dataset.")

    machines = repo.get_machines()
    materials = repo.get_materials()
    products = repo.get_products()

    factory_context = {
        "machines": [{"id": m.machine_id, "name": m.machine_name, "stage": m.production_stage} for m in machines],
        "materials": [{"id": m.material_id, "name": m.material_name} for m in materials],
        "products": [{"id": p.product_id, "name": p.product_name, "family": p.product_family} for p in products],
        "disruption_ids": [d.disruption_id for d in disruptions],
    }

    intake = llm_client.parse_disruption_input(text, factory_context)

    # 1. Explicit disruption ID matched
    if intake.explicit_disruption_id:
        for d in disruptions:
            if d.disruption_id.upper() == intake.explicit_disruption_id.upper():
                return {
                    "needs_clarification": False,
                    "disruption_id": d.disruption_id,
                    "scenario": d.scenario,
                    "disruption_type": d.disruption_type,
                    "description": d.description,
                    "match_reason": f"Matched explicit disruption ID {d.disruption_id}.",
                    "original_prompt": text.strip(),
                    "intake_prompt": intake.prompt_sent,
                    "intake_response": intake.raw_response,
                }

    # 2. LLM determined details are missing -> ask user instead of assuming
    if intake.needs_clarification:
        return {
            "needs_clarification": True,
            "original_prompt": text.strip(),
            "detected_type": intake.disruption_type,
            "detected_machine_id": intake.machine_id,
            "detected_material_id": intake.material_id,
            "detected_product_id": intake.product_id,
            "detected_days": intake.duration_days,
            "missing_fields": intake.missing_fields,
            "message": intake.clarification_question or "Please provide the missing details below so I do not make assumptions.",
            "reasoning": intake.reasoning,
            "options": {
                "machines": [{"id": m.machine_id, "label": f"{m.machine_id} — {m.machine_name} ({m.production_stage})"} for m in machines],
                "materials": [{"id": m.material_id, "label": f"{m.material_id} — {m.material_name}"} for m in materials],
                "products": [{"id": p.product_id, "label": f"{p.product_id} — {p.product_name}"} for p in products],
            },
        }

    # 3. All required details extracted by LLM -> map to dataset or create runtime DisruptionEvent
    dtype = intake.disruption_type
    days = intake.duration_days or 1

    if dtype == "machine_breakdown" and intake.machine_id:
        matching_existing = [
            d for d in disruptions
            if d.affected_machine_id == intake.machine_id and (d.end_day - d.start_day + 1) == days
        ]
        if matching_existing:
            best_d = matching_existing[0]
            return {
                "needs_clarification": False,
                "disruption_id": best_d.disruption_id,
                "scenario": best_d.scenario,
                "disruption_type": best_d.disruption_type,
                "description": best_d.description,
                "match_reason": f"LLM identified '{intake.machine_id}' ({days}-day breakdown: {best_d.disruption_id}).",
                "original_prompt": text.strip(),
                "intake_prompt": intake.prompt_sent,
                "intake_response": intake.raw_response,
            }

        custom_id = f"CUSTOM-{intake.machine_id}-{days}D"
        custom_event = DisruptionEvent(
            disruption_id=custom_id,
            scenario="machine_breakdown",
            disruption_type="machine_breakdown",
            affected_machine_id=intake.machine_id,
            affected_material_id=None,
            start_day=1,
            end_day=days,
            severity="high",
            description=text.strip(),
        )
        repo.register_custom_disruption(custom_event)
        get_default_repository().register_custom_disruption(custom_event)
        kg = get_knowledge_graph()
        if custom_id not in kg.graph:
            kg.graph.add_node(custom_id, entity_type="Disruption", label=custom_id, scenario="machine_breakdown", disruption_type="machine_breakdown", severity="high")
            if intake.machine_id in kg.graph:
                kg.graph.add_edge(custom_id, intake.machine_id, relationship="AFFECTS")
        return {
            "needs_clarification": False,
            "disruption_id": custom_id,
            "scenario": custom_event.scenario,
            "disruption_type": custom_event.disruption_type,
            "description": custom_event.description,
            "match_reason": f"LLM identified machine {intake.machine_id} ({days}-day breakdown) -> {custom_id}.",
            "original_prompt": text.strip(),
            "intake_prompt": intake.prompt_sent,
            "intake_response": intake.raw_response,
        }

    if dtype == "material_shortage" and intake.material_id:
        matching_existing = [
            d for d in disruptions
            if d.affected_material_id == intake.material_id and (d.end_day - d.start_day + 1) == days
        ]
        if matching_existing:
            best_d = matching_existing[0]
            return {
                "needs_clarification": False,
                "disruption_id": best_d.disruption_id,
                "scenario": best_d.scenario,
                "disruption_type": best_d.disruption_type,
                "description": best_d.description,
                "match_reason": f"LLM identified '{intake.material_id}' ({days}-day shortage: {best_d.disruption_id}).",
                "original_prompt": text.strip(),
                "intake_prompt": intake.prompt_sent,
                "intake_response": intake.raw_response,
            }

        custom_id = f"CUSTOM-{intake.material_id}-{days}D"
        custom_event = DisruptionEvent(
            disruption_id=custom_id,
            scenario="material_shortage",
            disruption_type="material_shortage",
            affected_machine_id=None,
            affected_material_id=intake.material_id,
            start_day=1,
            end_day=days,
            severity="high",
            description=text.strip(),
        )
        repo.register_custom_disruption(custom_event)
        get_default_repository().register_custom_disruption(custom_event)
        kg = get_knowledge_graph()
        if custom_id not in kg.graph:
            kg.graph.add_node(custom_id, entity_type="Disruption", label=custom_id, scenario="material_shortage", disruption_type="material_shortage", severity="high")
            if intake.material_id in kg.graph:
                kg.graph.add_edge(custom_id, intake.material_id, relationship="AFFECTS")
        return {
            "needs_clarification": False,
            "disruption_id": custom_id,
            "scenario": custom_event.scenario,
            "disruption_type": custom_event.disruption_type,
            "description": custom_event.description,
            "match_reason": f"LLM identified material {intake.material_id} ({days}-day shortage) -> {custom_id}.",
            "original_prompt": text.strip(),
            "intake_prompt": intake.prompt_sent,
            "intake_response": intake.raw_response,
        }

    # demand_surge
    matching_surge = [
        d for d in disruptions
        if "surge" in d.disruption_type.lower() and (d.end_day - d.start_day + 1) == days
    ]
    best_surge = matching_surge[0] if matching_surge else next((d for d in disruptions if "surge" in d.disruption_type.lower()), disruptions[0])
    prod_note = f" for {intake.product_id}" if intake.product_id else ""
    return {
        "needs_clarification": False,
        "disruption_id": best_surge.disruption_id,
        "scenario": best_surge.scenario,
        "disruption_type": best_surge.disruption_type,
        "description": best_surge.description,
        "match_reason": f"LLM identified demand surge{prod_note} ({days} day(s): {best_surge.disruption_id}).",
        "original_prompt": text.strip(),
        "intake_prompt": intake.prompt_sent,
        "intake_response": intake.raw_response,
    }


def build_kg_view(disruption_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the full factory Knowledge Graph with relevant disruption nodes highlighted."""
    kg = get_knowledge_graph()
    g = kg.graph

    affected_machines = set(state.get("affected_machines", []))
    affected_products = set(state.get("affected_products", []))
    affected_orders = set(state.get("affected_orders", []))

    disr_details = state.get("disruption_details") or {}
    if disr_details.get("affected_machine_id") or disr_details.get("affected_machine"):
        affected_machines.add(disr_details.get("affected_machine_id") or disr_details.get("affected_machine"))
    affected_materials = set()
    if disr_details.get("affected_material_id") or disr_details.get("affected_material"):
        affected_materials.add(disr_details.get("affected_material_id") or disr_details.get("affected_material"))

    nodes_map: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []
    seen_edges = set()

    def add_node(nid: str, label: str, ntype: str, layer: int, relevant: bool) -> None:
        if nid not in nodes_map:
            nodes_map[nid] = {
                "id": nid,
                "label": label,
                "type": ntype,
                "layer": layer,
                "relevant": relevant,
            }
        elif relevant:
            nodes_map[nid]["relevant"] = True

    def add_edge(src: str, tgt: str, rel: str, relevant: bool) -> None:
        key = (src, tgt, rel)
        if key not in seen_edges and src in nodes_map and tgt in nodes_map:
            seen_edges.add(key)
            edges.append({"source": src, "target": tgt, "label": rel, "relevant": relevant})

    # 1. Active Disruption Node (Layer 0)
    d_label = disruption_id
    if disruption_id in g:
        d_label = g.nodes[disruption_id].get("label", disruption_id)
    add_node(disruption_id, d_label, "Disruption", 0, True)

    # 2. All Machines & Materials from KG (Layer 1)
    for nid, attrs in g.nodes(data=True):
        etype = attrs.get("entity_type")
        if etype == "Machine":
            is_rel = nid in affected_machines
            add_node(nid, attrs.get("machine_name") or nid, "Machine", 1, is_rel)
        elif etype == "Material":
            is_rel = nid in affected_materials
            add_node(nid, attrs.get("material_name") or nid, "Material", 1, is_rel)
        elif etype == "Product":
            is_rel = nid in affected_products
            add_node(nid, attrs.get("product_name") or nid, "Product", 2, is_rel)
        elif etype == "ProductionOrder":
            is_rel = nid in affected_orders
            add_node(nid, nid, "ProductionOrder", 3, is_rel)

    # 3. Edges from Disruption -> Affected Resources
    if disruption_id in g:
        for _, tgt, edata in g.out_edges(disruption_id, data=True):
            if tgt in nodes_map:
                nodes_map[tgt]["relevant"] = True
                if nodes_map[tgt]["type"] == "Machine":
                    affected_machines.add(tgt)
                elif nodes_map[tgt]["type"] == "Material":
                    affected_materials.add(tgt)
                add_edge(disruption_id, tgt, edata.get("relationship", "AFFECTS"), True)

    # Ensure state-discovered machines/materials also link from disruption
    for m in affected_machines | affected_materials:
        if m in nodes_map:
            add_edge(disruption_id, m, "AFFECTS", True)

    # 4. Connect Resources (Layer 1) -> Products (Layer 2) via RoutingOperation or BOM
    for nid, attrs in g.nodes(data=True):
        etype = attrs.get("entity_type")
        if etype == "RoutingOperation":
            # Find connected machines and products
            connected_machines = [nb for nb in list(g.successors(nid)) + list(g.predecessors(nid)) if g.nodes[nb].get("entity_type") == "Machine"]
            connected_products = [nb for nb in list(g.successors(nid)) + list(g.predecessors(nid)) if g.nodes[nb].get("entity_type") == "Product"]
            for m in connected_machines:
                for p in connected_products:
                    rel = (m in affected_machines) and (p in affected_products or not affected_products)
                    if m in affected_machines:
                        nodes_map[p]["relevant"] = True
                    add_edge(m, p, "USED_IN", rel)
        elif etype == "Material":
            for p in list(g.successors(nid)) + list(g.predecessors(nid)):
                if g.nodes[p].get("entity_type") == "Product":
                    rel = nid in affected_materials
                    if rel:
                        nodes_map[p]["relevant"] = True
                    add_edge(nid, p, "BOM_FOR", rel)

    # 5. Connect Products (Layer 2) -> ProductionOrders (Layer 3)
    for o_id, o_attrs in g.nodes(data=True):
        if o_attrs.get("entity_type") == "ProductionOrder":
            for p in list(g.successors(o_id)) + list(g.predecessors(o_id)):
                if g.nodes[p].get("entity_type") == "Product":
                    rel = (o_id in affected_orders) and nodes_map.get(p, {}).get("relevant", False)
                    add_edge(p, o_id, "DEMANDS", rel)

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

    relevant_count = sum(1 for n in nodes_map.values() if n["relevant"])

    return {
        "nodes": list(nodes_map.values()),
        "edges": edges,
        "total_graph_nodes": g.number_of_nodes(),
        "total_graph_edges": g.number_of_edges(),
        "displayed_nodes": len(nodes_map),
        "relevant_nodes_count": relevant_count,
        "kg_tools_used": kg_tools_used,
        "kg_findings": kg_evidence,
        "retention_summary": (
            f"The agent queried the NetworkX Knowledge Graph ({g.number_of_nodes()} factory entities, "
            f"{g.number_of_edges()} links) and highlighted {relevant_count} relevant entities out of "
            f"{len(nodes_map)} core factory nodes. Those findings were saved into SQLite checkpoint "
            f"'{state.get('investigation_id')}' so the APS scheduler and human approval step retain full context."
        ),
    }


def build_schedule_narrative(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a plain-language explanation of what changed in the proposed schedule and why."""
    candidate_ops = state.get("candidate_schedule") or []
    if not candidate_ops:
        return {"summary": "", "changes": [], "why": ""}

    proposal = state.get("aps_proposal") or {}
    rule = proposal.get("recommended_rule", "Forward ASAP")
    disr_id = state.get("disruption_id", "unknown")
    disr_details = state.get("disruption_details") or {}
    kpis = state.get("candidate_kpis") or {}

    # Compare against baseline schedule for the same affected orders using Forward ASAP
    settings = get_settings()
    adapter = DummyAPSAdapter(settings.resolve_dataset_path())
    order_ids = proposal.get("relevant_affected_orders") or state.get("affected_orders") or None
    baseline_res = adapter.schedule(APSInput(affected_order_ids=order_ids, rule="Forward ASAP"))
    baseline_by_op = {op.operation_id: op for op in baseline_res.schedule}

    rerouted_ops: List[str] = []
    shifted_ops: List[str] = []
    for op in candidate_ops:
        base = baseline_by_op.get(op["operation_id"])
        if not base:
            continue
        if op["machine"] != base.machine:
            rerouted_ops.append(f"{op['operation_id']} ({base.machine} → {op['machine']})")
        elif abs(op["start_hour"] - base.start_hour) > 0.05:
            delta = op["start_hour"] - base.start_hour
            direction = f"+{delta:.1f}h later" if delta > 0 else f"{delta:.1f}h earlier"
            shifted_ops.append(f"{op['operation_id']} ({direction})")

    changes: List[str] = [
        f"Rescheduled {len(candidate_ops)} operations across {kpis.get('fully_scheduled_orders', 0)} impacted production orders using '{rule}'.",
    ]
    if rerouted_ops:
        sample = ", ".join(rerouted_ops[:4]) + (f" (+{len(rerouted_ops) - 4} more)" if len(rerouted_ops) > 4 else "")
        changes.append(f"Reassigned {len(rerouted_ops)} operation(s) to different machines: {sample}.")
    else:
        changes.append("Kept primary machine assignments intact while re-sequencing operation start times.")

    if shifted_ops:
        sample_s = ", ".join(shifted_ops[:4]) + (f" (+{len(shifted_ops) - 4} more)" if len(shifted_ops) > 4 else "")
        changes.append(f"Adjusted timing for {len(shifted_ops)} operation(s) relative to baseline: {sample_s}.")

    late_count = kpis.get("late_orders", 0)
    on_time_count = kpis.get("on_time_orders", 0)
    changes.append(
        f"Resulting delivery outlook: {on_time_count} order(s) on time, {late_count} order(s) delayed, "
        f"{kpis.get('changeover_hours', 0.0)}h total changeover time."
    )

    # Plain-language "Why"
    scenario = disr_details.get("scenario", "disruption")
    target = disr_details.get("affected_machine") or disr_details.get("affected_material") or "factory orders"
    rule_why = {
        "Forward ASAP": "dispatches operations as early as capacity allows to minimize late deliveries",
        "Minimize Setups": "groups similar product families together to reduce changeover/setup hours",
        "Backward from Due Date": "prioritizes operations closest to their customer due dates",
    }.get(rule, "optimizes finite-capacity machine sequencing")

    why_text = (
        f"Because {disr_id} ({scenario}) impacts {target}, the agent selected '{rule}', which {rule_why}."
    )
    if state.get("revision_count", 0) > 0 and state.get("rejection_reason"):
        why_text += f" This is Revision #{state['revision_count']} created in response to planner feedback: \"{state['rejection_reason']}\"."

    summary = (
        f"Proposed schedule {state.get('candidate_schedule_id')} re-sequences {len(candidate_ops)} operations "
        f"under '{rule}' ({on_time_count} on-time, {late_count} late) to mitigate {disr_id}."
    )

    return {
        "summary": summary,
        "changes": changes,
        "why": why_text,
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

    def _get_agent(
        max_iterations: int = 4,
        max_tool_calls: int = 10,
        model_id: Optional[str] = None,
    ) -> ProductionSchedulingAgent:
        if mock_mode is not None:
            llm = LLMClient(model_id=model_id, mock_mode=mock_mode)
        elif model_id:
            llm = LLMClient(model_id=model_id)
        else:
            llm = None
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

    @web_app.get("/api/data")
    def get_all_factory_data() -> Dict[str, Any]:
        """Return all factory master datasets for the Data explorer page."""
        settings = get_settings()
        repo = FactoryDataRepository(settings.resolve_dataset_path())
        inv_by_mat = {i.material_id: i for i in repo.get_inventory()}
        return {
            "machines": [m.model_dump() for m in repo.get_machines()],
            "materials": [
                {
                    **m.model_dump(),
                    "available_stock": inv_by_mat[m.material_id].available_quantity if m.material_id in inv_by_mat else 0,
                    "reserved_stock": inv_by_mat[m.material_id].reserved_quantity if m.material_id in inv_by_mat else 0,
                    "safety_stock": inv_by_mat[m.material_id].safety_stock_quantity if m.material_id in inv_by_mat else 0,
                }
                for m in repo.get_materials()
            ],
            "products": [p.model_dump() for p in repo.get_products()],
            "orders": [o.model_dump() for o in repo.get_production_orders()],
            "disruptions": [d.model_dump() for d in repo.get_disruptions()],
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
            "schedule_narrative": build_schedule_narrative(state) if state.get("candidate_schedule") else None,
            "disruption_resolution": resolution_info,
        }

    @web_app.post("/api/plan")
    def run_plan(req: PlanRequest) -> Dict[str, Any]:
        settings = get_settings()
        repo = FactoryDataRepository(settings.resolve_dataset_path())

        agent = _get_agent(max_iterations=req.max_iterations, max_tool_calls=req.max_tool_calls, model_id=req.model_id)
        inv_id = req.thread_id or f"inv-{uuid.uuid4().hex[:8]}"
        resolution_info: Optional[Dict[str, Any]] = None
        target_disruption_id = req.disruption_id

        if req.prompt and req.prompt.strip():
            try:
                resolution_info = resolve_disruption_from_text(req.prompt, repo, agent.llm)
            except Exception as exc:
                agent.storage.log_workflow_stage(
                    case_id=inv_id,
                    stage="workflow_error",
                    status="LLM_ERROR",
                    details={"raw_prompt": req.prompt, "error": str(exc)},
                )
                raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}") from exc
            if resolution_info.get("needs_clarification"):
                return {
                    "needs_clarification": True,
                    "clarification": resolution_info,
                }
            target_disruption_id = resolution_info["disruption_id"]
        elif not target_disruption_id:
            raise HTTPException(status_code=400, detail="Please enter a disruption description or select a disruption ID.")

        agent.storage.log_workflow_stage(
            case_id=inv_id,
            stage="user_input_received",
            status="RECEIVED",
            details={
                "raw_prompt": req.prompt,
                "explicit_disruption_id": req.disruption_id,
                "resolved_disruption_id": target_disruption_id,
                "resolution": resolution_info,
            },
        )

        try:
            state = agent.plan_disruption(
                disruption_id=target_disruption_id,
                investigation_id=inv_id,
                max_iterations=req.max_iterations,
                max_tool_calls=req.max_tool_calls,
                max_revisions=req.max_revisions,
            )
        except Exception as exc:
            agent.storage.log_workflow_stage(
                case_id=inv_id,
                stage="workflow_error",
                status="ERROR",
                details={"error": str(exc)},
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _enrich_response(dict(state), agent.storage, agent, resolution_info)

    @web_app.get("/api/logs")
    def list_logs(
        case_id: Optional[str] = None,
        stage: Optional[str] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Return detailed chronological/reverse-chronological execution logs."""
        storage = _get_storage()
        logs = storage.list_recent_audit_logs(case_id=case_id or None, stage=stage or None, limit=limit)
        return {"logs": logs}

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
