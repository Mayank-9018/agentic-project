"""LangGraph state graph assembling the bounded production disruption investigation workflow."""
from __future__ import annotations

import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.agent.llm import LLMClient, ToolCallDecision
from src.agent.models import (
    AgentWorkflowState,
    APSPlanProposal,
    EvidenceItem,
    EvidenceSourceType,
    ImpactAssessment,
    ToolExecutionRecord,
)
from src.agent.tools import get_agent_tool_registry
from src.config import get_settings

logger = logging.getLogger(__name__)


class ProductionSchedulingAgent:
    """Bounded, single-agent investigation workflow orchestrated by LangGraph.

    Enforces:
    - Autonomously selecting and calling operational, KG, and RAG tools.
    - Explicit evidence classification (operational vs KG vs RAG synthetic/actual).
    - Hard bounded iteration and tool-call limits.
    - Outputting structured ImpactAssessment and APSPlanProposal.
    - Non-execution boundary: proposes APS inputs, never triggers production schedule changes.
    - SQLite state checkpointing and resumption.
    """

    DEFAULT_MAX_ITERATIONS = 4
    DEFAULT_MAX_TOOL_CALLS = 10

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        llm_client: Optional[LLMClient] = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ):
        settings = get_settings()
        self.db_path = Path(db_path or settings.sqlite_db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.llm = llm_client or LLMClient()
        self.registry = get_agent_tool_registry()
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls

        # Initialize SQLite connection and checkpointer
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(conn=self._conn)
        self.checkpointer.setup()

        # Build workflow graph
        self.graph = self._build_workflow()

    def _build_workflow(self) -> Any:
        """Construct the LangGraph StateGraph topology."""
        workflow = StateGraph(AgentWorkflowState)

        # Nodes
        workflow.add_node("initialize_investigation", self._node_initialize)
        workflow.add_node("select_tools", self._node_select_tools)
        workflow.add_node("execute_tools", self._node_execute_tools)
        workflow.add_node("evaluate_sufficiency", self._node_evaluate_sufficiency)
        workflow.add_node("prepare_impact_assessment", self._node_prepare_impact_assessment)
        workflow.add_node("prepare_aps_proposal", self._node_prepare_aps_proposal)

        # Edges
        workflow.add_edge(START, "initialize_investigation")
        workflow.add_edge("initialize_investigation", "select_tools")
        workflow.add_edge("select_tools", "execute_tools")
        workflow.add_edge("execute_tools", "evaluate_sufficiency")

        # Conditional routing after evaluation
        workflow.add_conditional_edges(
            "evaluate_sufficiency",
            self._route_sufficiency,
            {
                "continue": "select_tools",
                "conclude": "prepare_impact_assessment",
            },
        )
        workflow.add_edge("prepare_impact_assessment", "prepare_aps_proposal")
        workflow.add_edge("prepare_aps_proposal", END)

        return workflow.compile(checkpointer=self.checkpointer)

    # --------------------------------------------------------------------------
    # Node Implementations
    # --------------------------------------------------------------------------

    def _node_initialize(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Initialize state parameters, limits, and investigation ID."""
        inv_id = state.get("investigation_id") or f"inv-{uuid.uuid4().hex[:8]}"
        return {
            "investigation_id": inv_id,
            "iteration": 1,
            "max_iterations": state.get("max_iterations", self.max_iterations),
            "tool_call_count": 0,
            "max_tool_calls": state.get("max_tool_calls", self.max_tool_calls),
            "tool_history": [],
            "evidence_items": [],
            "unresolved_questions": [],
            "affected_machines": [],
            "affected_orders": [],
            "affected_products": [],
            "material_risks": [],
            "capacity_risks": [],
            "errors": [],
            "warnings": [],
            "status": "INITIALIZED",
            "is_sufficient": False,
        }

    def _node_select_tools(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """LLM reasons about available evidence and decides next tools to execute."""
        disruption_id = state["disruption_id"]
        iteration = state.get("iteration", 1)
        evidence = state.get("evidence_items", [])
        unresolved = state.get("unresolved_questions", [])
        tool_history = state.get("tool_history", [])

        decision = self.llm.plan_next_step(
            disruption_id=disruption_id,
            iteration=iteration,
            evidence=evidence,
            unresolved=unresolved,
            tool_history=tool_history,
        )

        # Filter out repeated tool calls with identical arguments unless justified
        filtered_calls = []
        for call in decision.tool_calls:
            t_name = call.get("tool_name")
            t_args = call.get("arguments", {})
            already_ran = any(
                h.get("tool_name") == t_name and h.get("arguments") == t_args
                for h in tool_history
            )
            if not already_ran:
                filtered_calls.append(call)
            else:
                state.setdefault("warnings", []).append(f"Skipped duplicate tool call: {t_name} with {t_args}")

        return {
            "agent_reasoning": decision.thought,
            "is_sufficient": decision.is_investigation_complete,
            "status": "INVESTIGATING",
            "pending_tool_calls": filtered_calls,
            "recommended_rule": decision.recommended_rule,
        }

    def _node_execute_tools(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Execute selected tools, capture output, and formulate structured evidence."""
        pending_calls = state.get("pending_tool_calls", [])
        tool_history = list(state.get("tool_history", []))
        evidence_items = list(state.get("evidence_items", []))
        affected_machines = list(state.get("affected_machines", []))
        affected_orders = list(state.get("affected_orders", []))
        affected_products = list(state.get("affected_products", []))
        material_risks = list(state.get("material_risks", []))
        capacity_risks = list(state.get("capacity_risks", []))
        disruption_details = state.get("disruption_details")
        call_count = state.get("tool_call_count", 0)
        iteration = state.get("iteration", 1)

        for call in pending_calls:
            if call_count >= state.get("max_tool_calls", self.max_tool_calls):
                break

            name = call["tool_name"]
            args = call.get("arguments", {})
            call_count += 1

            try:
                output = self.registry.execute_tool(name, **args)
                record = ToolExecutionRecord(
                    tool_name=name,
                    arguments=args,
                    output=output,
                    iteration=iteration,
                    success=True,
                )
                tool_history.append(record.model_dump())

                # Formulate evidence item from output
                self._extract_evidence(
                    tool_name=name,
                    output=output,
                    evidence_items=evidence_items,
                    affected_machines=affected_machines,
                    affected_orders=affected_orders,
                    affected_products=affected_products,
                    material_risks=material_risks,
                    capacity_risks=capacity_risks,
                )
                if name == "get_disruption_details":
                    disruption_details = output

            except Exception as exc:
                record = ToolExecutionRecord(
                    tool_name=name,
                    arguments=args,
                    output=None,
                    iteration=iteration,
                    success=False,
                    error_message=str(exc),
                )
                tool_history.append(record.model_dump())
                state.setdefault("errors", []).append(f"Tool {name} error: {exc}")

        return {
            "tool_history": tool_history,
            "evidence_items": evidence_items,
            "tool_call_count": call_count,
            "affected_machines": sorted(list(set(affected_machines))),
            "affected_orders": sorted(list(set(affected_orders))),
            "affected_products": sorted(list(set(affected_products))),
            "material_risks": list(set(material_risks)),
            "capacity_risks": list(set(capacity_risks)),
            "disruption_details": disruption_details,
            "pending_tool_calls": [],
        }

    def _extract_evidence(
        self,
        tool_name: str,
        output: Any,
        evidence_items: List[Dict[str, Any]],
        affected_machines: List[str],
        affected_orders: List[str],
        affected_products: List[str],
        material_risks: List[str],
        capacity_risks: List[str],
    ) -> None:
        """Categorize evidence source type and extract verified operational facts."""
        ev_id = f"ev-{len(evidence_items) + 1:03d}"

        if tool_name == "get_disruption_details":
            mach = output.get("affected_machine_id")
            mat = output.get("affected_material_id")
            if mach:
                affected_machines.append(mach)
            if mat:
                material_risks.append(f"Shortage of material {mat}: withheld {output.get('withheld_quantity', 0)} units")

            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=EvidenceSourceType.OPERATIONAL_TOOL,
                source_name=tool_name,
                claim=f"Disruption scenario '{output.get('scenario')}' affecting {mach or mat} for {output.get('duration_days')} days.",
                raw_data=output,
                is_confirmed_fact=True,
            )
            d = item.model_dump()
            d["source_type"] = "operational_tool"
            evidence_items.append(d)

        elif tool_name == "find_affected_orders":
            orders = [o.get("order_id") for o in output.get("affected_orders", []) if isinstance(o, dict)]
            prods = output.get("affected_product_ids", [])
            affected_orders.extend(orders)
            affected_products.extend(prods)
            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=EvidenceSourceType.OPERATIONAL_TOOL,
                source_name=tool_name,
                claim=f"Identified {len(orders)} production orders impacted across products {prods}: {orders[:5]}",
                raw_data={"order_count": len(orders), "sample_orders": orders[:5], "products": prods},
                is_confirmed_fact=True,
            )
            d = item.model_dump()
            d["source_type"] = "operational_tool"
            evidence_items.append(d)

        elif tool_name == "check_alternate_capacity":
            alts = output.get("alternate_machines", [])
            spof = output.get("single_point_of_failure", False)
            if spof:
                capacity_risks.append(f"CRITICAL: Machine {output.get('machine_id')} is a single point of failure.")
            else:
                capacity_risks.append(f"Machine {output.get('machine_id')} has alternate capacity on {alts}.")

            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=EvidenceSourceType.OPERATIONAL_TOOL,
                source_name=tool_name,
                claim=f"Capacity check for {output.get('machine_id')}: SPOF={spof}, Alternates={alts}.",
                raw_data=output,
                is_confirmed_fact=True,
            )
            d = item.model_dump()
            d["source_type"] = "operational_tool"
            evidence_items.append(d)

        elif tool_name.startswith("kg_"):
            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=EvidenceSourceType.KNOWLEDGE_GRAPH,
                source_name=tool_name,
                claim=f"Topological KG path trace: {output.get('summary', 'Path analysis complete')}",
                raw_data=output,
                is_confirmed_fact=False,  # Structural topology, not current schedule timeline
            )
            d = item.model_dump()
            d["source_type"] = "knowledge_graph"
            evidence_items.append(d)

        elif tool_name.startswith("rag_"):
            passages = output.get("passages", [])
            is_synth = any(p.get("is_synthetic", False) for p in passages)
            source_type = "synthetic_demo" if is_synth else "actual_document"
            claim_text = f"Retrieved {len(passages)} passages from RAG ({'SYNTHETIC DEMO' if is_synth else 'OFFICIAL'})."
            if passages:
                top_doc = passages[0].get("document_title", "Document")
                claim_text += f" Top reference: '{top_doc}'."

            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=EvidenceSourceType(source_type),
                source_name=tool_name,
                claim=claim_text,
                raw_data={"passage_count": len(passages)},
                is_confirmed_fact=False,  # Procedural guideline, not shop-floor telemetry
            )
            # Store source_type as string for robust serializability
            d = item.model_dump()
            d["source_type"] = source_type
            evidence_items.append(d)

    def _node_evaluate_sufficiency(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Assess whether gathered evidence is sufficient or if bounded limits were reached."""
        iteration = state.get("iteration", 1)
        max_iters = state.get("max_iterations", self.max_iterations)
        tool_calls = state.get("tool_call_count", 0)
        max_calls = state.get("max_tool_calls", self.max_tool_calls)

        is_complete = state.get("is_sufficient", False)
        status = state.get("status", "INVESTIGATING")

        # Check termination condition
        if is_complete:
            status = "ASSESSING"
        elif iteration >= max_iters or tool_calls >= max_calls:
            status = "PARTIAL_LIMIT_REACHED"
            is_complete = True
            warnings = list(state.get("warnings", []))
            unresolved = list(state.get("unresolved_questions", []))
            warnings.append(
                f"Investigation halted due to reaching limit (Iteration: {iteration}/{max_iters}, Tool Calls: {tool_calls}/{max_calls})."
            )
            unresolved.append(
                "Investigation terminated early due to bounded iteration/tool limits."
            )
            return {
                "iteration": iteration,
                "is_sufficient": True,
                "status": "PARTIAL_LIMIT_REACHED",
                "warnings": warnings,
                "unresolved_questions": unresolved,
            }
        else:
            iteration += 1

        return {
            "iteration": iteration,
            "is_sufficient": is_complete,
            "status": status,
        }

    def _route_sufficiency(self, state: AgentWorkflowState) -> str:
        """Route to next iteration or conclude to structured assessment."""
        return "conclude" if state.get("is_sufficient", False) else "continue"

    def _node_prepare_impact_assessment(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Prepare structured ImpactAssessment distinguishing confirmed vs potential impact."""
        disr = state.get("disruption_details") or {}
        evidence = state.get("evidence_items", [])

        # Compile references
        refs = [f"[{e['source_type']}] {e['source_name']}: {e['claim']}" for e in evidence]

        is_limit_reached = state.get("status") == "PARTIAL_LIMIT_REACHED" or state.get("_was_limit_reached", False)

        assessment = ImpactAssessment(
            disruption_summary=(
                f"Disruption {state['disruption_id']} ({disr.get('scenario', 'Unknown')}): "
                f"Affects resource {disr.get('affected_machine') or disr.get('affected_material')} "
                f"for {disr.get('duration_days', 0)} days."
            ),
            confirmed_affected_machines=state.get("affected_machines", []),
            potentially_affected_orders=state.get("affected_orders", []),
            affected_products=state.get("affected_products", []),
            material_risks=state.get("material_risks", []),
            capacity_risks=state.get("capacity_risks", []),
            operational_constraints=[
                "Ensure preceding fabrication steps complete before routing to alternate work centers.",
                "Review machine tooling penalties when rerouting across product families.",
            ],
            evidence_references=refs,
            uncertainties=state.get("unresolved_questions", [
                "Uncertainty: Final duration of physical equipment repair may vary.",
            ]),
            recommended_actions=[
                "Formulate APS rescheduling request with appropriate dispatch rule.",
                "Request production manager human approval prior to executing schedule changes.",
            ],
            is_complete=not is_limit_reached,
        )

        next_status = "PARTIAL_LIMIT_REACHED" if is_limit_reached else "PROPOSING_APS"
        return {
            "impact_assessment": assessment.model_dump(),
            "status": next_status,
            "_was_limit_reached": is_limit_reached,
        }

    def _node_prepare_aps_proposal(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Prepare structured APSPlanProposal adhering to existing APS input models."""
        disr = state.get("disruption_details") or {}
        rule = state.get("recommended_rule", "Forward ASAP")

        proposal = APSPlanProposal(
            disruption_reference=state["disruption_id"],
            affected_resources=state.get("affected_machines", []),
            relevant_affected_orders=state.get("affected_orders", []),
            recommended_rule=rule,
            known_constraints=[
                f"Resource {disr.get('affected_machine')} unavailable during disruption window.",
                "Preserve non-overlapping machine processing constraints.",
            ],
            scheduling_assumptions=[
                "Alternate machine routing can absorb deferred operations subject to setup matrix.",
                "Material safety stock can cover initial buffer if material shortage duration is brief.",
            ],
            unresolved_information=state.get("unresolved_questions", []),
            ready_for_aps=True,
            human_approval_required=True,
        )

        is_limit_reached = state.get("status") == "PARTIAL_LIMIT_REACHED" or state.get("_was_limit_reached", False)
        final_status = "PARTIAL_LIMIT_REACHED" if is_limit_reached else "COMPLETED"
        return {
            "aps_proposal": proposal.model_dump(),
            "status": final_status,
        }

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    def run_investigation(
        self,
        disruption_id: str,
        investigation_id: Optional[str] = None,
        max_iterations: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
    ) -> AgentWorkflowState:
        """Run or resume an investigation workflow thread."""
        inv_id = investigation_id or f"inv-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": inv_id}}

        initial_state: AgentWorkflowState = {
            "investigation_id": inv_id,
            "disruption_id": disruption_id,
            "max_iterations": max_iterations or self.max_iterations,
            "max_tool_calls": max_tool_calls or self.max_tool_calls,
        }

        # Invoke the compiled graph
        final_state = self.graph.invoke(initial_state, config=config)
        return final_state

    def get_investigation_state(self, investigation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve historical state from SQLite checkpoints by investigation thread ID."""
        config = {"configurable": {"thread_id": investigation_id}}
        checkpoint_tuple = self.checkpointer.get_tuple(config)
        if checkpoint_tuple and checkpoint_tuple.checkpoint:
            return checkpoint_tuple.checkpoint.get("channel_values", {})
        return None
