"""LangGraph state graph assembling the bounded production disruption investigation workflow."""
from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.agent.llm import LLMClient, ToolCallDecision
from src.agent.models import (
    AgentWorkflowState,
    APSPlanProposal,
    ApprovalDecisionRecord,
    CandidateScheduleSnapshot,
    EvidenceItem,
    EvidenceSourceType,
    ImpactAssessment,
    ToolExecutionRecord,
)
from src.agent.tools import get_agent_tool_registry
from src.aps.adapter import DummyAPSAdapter
from src.aps.models import APSInput, ScheduledOperation
from src.config import get_settings
from src.storage.checkpoints import HistoricalCaseRecord, WorkflowStorageManager
from src.validation.validator import IndependentScheduleValidator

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

        # Storage manager for audit logs, historical cases, and approval records
        self.storage = WorkflowStorageManager(self.db_path)

        # Build workflow graph
        self.graph = self._build_workflow()

    def _build_workflow(self) -> Any:
        """Construct the LangGraph StateGraph topology."""
        workflow = StateGraph(AgentWorkflowState)

        # Milestone 5 Investigation Nodes
        workflow.add_node("initialize_investigation", self._node_initialize)
        workflow.add_node("select_tools", self._node_select_tools)
        workflow.add_node("execute_tools", self._node_execute_tools)
        workflow.add_node("evaluate_sufficiency", self._node_evaluate_sufficiency)
        workflow.add_node("prepare_impact_assessment", self._node_prepare_impact_assessment)
        workflow.add_node("prepare_aps_proposal", self._node_prepare_aps_proposal)

        # Milestone 6 APS & Validation & Approval Nodes
        workflow.add_node("run_aps", self._node_run_aps)
        workflow.add_node("validate_schedule", self._node_validate_schedule)
        workflow.add_node("handle_validation_result", self._node_handle_validation_result)
        workflow.add_node("human_approval", self._node_human_approval)
        workflow.add_node("handle_approval_decision", self._node_handle_approval_decision)
        workflow.add_node("finalize_decision", self._node_finalize_decision)

        # Edges - Investigation Phase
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

        # Routing after proposal: proceed to APS if auto_plan=True, else stop (M5 compatibility)
        workflow.add_conditional_edges(
            "prepare_aps_proposal",
            self._route_after_proposal,
            {
                "run_aps": "run_aps",
                "end": END,
            },
        )

        # Schedule execution and validation flow
        workflow.add_edge("run_aps", "validate_schedule")
        workflow.add_edge("validate_schedule", "handle_validation_result")

        # Routing after validation check
        workflow.add_conditional_edges(
            "handle_validation_result",
            self._route_validation,
            {
                "human_approval": "human_approval",
                "retry": "run_aps",
                "failed": "finalize_decision",
            },
        )

        # Human approval pause & resume checkpoint
        workflow.add_conditional_edges(
            "human_approval",
            self._route_approval,
            {
                "pause": END,
                "decided": "handle_approval_decision",
            },
        )

        # Routing after human planner decision
        workflow.add_conditional_edges(
            "handle_approval_decision",
            self._route_after_decision,
            {
                "revise": "run_aps",
                "finalize": "finalize_decision",
            },
        )

        workflow.add_edge("finalize_decision", END)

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
            "auto_plan": state.get("auto_plan", False),
            "candidate_history": state.get("candidate_history", []),
            "revision_count": state.get("revision_count", 0),
            "max_revisions": state.get("max_revisions", 2),
            "validation_attempts": state.get("validation_attempts", 0),
            "max_validation_retries": state.get("max_validation_retries", 2),
            "approval_status": state.get("approval_status", "NONE"),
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

        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="llm_reasoning",
            status=decision.llm_mode.upper(),
            details={
                "iteration": iteration,
                "llm_mode": decision.llm_mode,
                "prompt_sent": decision.prompt_sent,
                "raw_response": decision.raw_response,
                "thought": decision.thought,
                "planned_tool_calls": filtered_calls,
                "is_investigation_complete": decision.is_investigation_complete,
                "recommended_rule": decision.recommended_rule,
            },
        )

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

                self.storage.log_workflow_stage(
                    case_id=state["investigation_id"],
                    stage="tool_execution",
                    status="SUCCESS",
                    details={
                        "iteration": iteration,
                        "tool_name": name,
                        "arguments": args,
                        "output": output,
                    },
                )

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
                self.storage.log_workflow_stage(
                    case_id=state["investigation_id"],
                    stage="tool_execution",
                    status="ERROR",
                    details={
                        "iteration": iteration,
                        "tool_name": name,
                        "arguments": args,
                        "error": str(exc),
                    },
                )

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
        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="impact_assessment",
            status=next_status,
            details=assessment.model_dump(),
        )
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
        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="aps_proposal",
            status=final_status,
            details=proposal.model_dump(),
        )
        return {
            "aps_proposal": proposal.model_dump(),
            "status": final_status,
        }

    # --------------------------------------------------------------------------
    # Milestone 6 Node Implementations & Routing
    # --------------------------------------------------------------------------

    def _route_after_proposal(self, state: AgentWorkflowState) -> str:
        """Route to APS execution if auto_plan is active, otherwise complete at proposal."""
        return "run_aps" if state.get("auto_plan", False) else "end"

    def _node_run_aps(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Execute heuristic APS scheduler using DummyAPSAdapter with validated inputs."""
        proposal = state.get("aps_proposal") or {}
        order_ids = proposal.get("relevant_affected_orders") or state.get("affected_orders")
        raw_rule = proposal.get("recommended_rule") or state.get("recommended_rule", "Forward ASAP")
        valid_rules = ("Forward ASAP", "Minimize Setups", "Backward from Due Date")
        rule = raw_rule if raw_rule in valid_rules else "Forward ASAP"

        settings = get_settings()
        adapter = DummyAPSAdapter(settings.resolve_dataset_path())

        aps_input = APSInput(
            affected_order_ids=order_ids if order_ids else None,
            rule=rule,
            machine_overrides=state.get("machine_overrides", None),
        )

        version = state.get("revision_count", 0) + 1
        schedule_id = f"sched-{state['investigation_id']}-v{version}"

        t0 = time.perf_counter()
        result = adapter.schedule(aps_input)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        scheduled_ops = [op.model_dump() for op in result.schedule]
        kpis_dict = result.kpis.model_dump()

        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="run_aps",
            status="SUCCESS",
            details={
                "schedule_id": schedule_id,
                "version": version,
                "rule": rule,
                "operation_count": len(scheduled_ops),
                "execution_time_ms": elapsed_ms,
                "kpis": kpis_dict,
            },
        )

        return {
            "candidate_schedule_id": schedule_id,
            "candidate_schedule": scheduled_ops,
            "candidate_kpis": kpis_dict,
            "aps_execution_time_ms": elapsed_ms,
            "status": "RUNNING_APS",
        }

    def _node_validate_schedule(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Audit candidate schedule using IndependentScheduleValidator."""
        raw_ops = state.get("candidate_schedule") or []
        scheduled_ops = [ScheduledOperation(**op) for op in raw_ops]

        validator = IndependentScheduleValidator()
        report = validator.validate(scheduled_ops)
        report_dict = report.model_dump()

        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="validate_schedule",
            status="VALID" if report.is_valid else "INVALID",
            details={
                "schedule_id": state.get("candidate_schedule_id"),
                "is_valid": report.is_valid,
                "error_count": len(report.errors),
                "warning_count": len(report.warnings),
                "errors": report.errors,
            },
        )

        return {
            "validation_report": report_dict,
            "status": "VALIDATING_SCHEDULE",
        }

    def _node_handle_validation_result(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Evaluate validation report and manage bounded retry attempts if constraints failed."""
        report = state.get("validation_report") or {}
        is_valid = report.get("is_valid", False)

        if is_valid:
            return {"status": "VALIDATED"}

        attempts = state.get("validation_attempts", 0) + 1
        max_retries = state.get("max_validation_retries", 2)

        if attempts < max_retries:
            current_rule = state.get("aps_proposal", {}).get("recommended_rule", "Forward ASAP")
            rules = ["Forward ASAP", "Minimize Setups", "Backward from Due Date"]
            next_rule = rules[(rules.index(current_rule) + 1) % len(rules)] if current_rule in rules else "Forward ASAP"

            proposal = dict(state.get("aps_proposal", {}))
            proposal["recommended_rule"] = next_rule

            warnings = list(state.get("warnings", []))
            warnings.append(
                f"Schedule validation failed (attempt {attempts}/{max_retries}). "
                f"Switching dispatch rule to '{next_rule}' and retrying."
            )

            return {
                "validation_attempts": attempts,
                "aps_proposal": proposal,
                "warnings": warnings,
                "status": "VALIDATION_RETRYING",
            }
        else:
            errors = list(state.get("errors", []))
            errors.append(f"Schedule validation failed after {attempts} attempts. Constraints could not be resolved.")
            return {
                "validation_attempts": attempts,
                "errors": errors,
                "status": "VALIDATION_FAILED",
                "approval_status": "REJECTED_VALIDATION",
            }

    def _route_validation(self, state: AgentWorkflowState) -> str:
        """Route to human approval if valid, retry APS if retries remain, else fail."""
        report = state.get("validation_report") or {}
        if report.get("is_valid", False):
            return "human_approval"
        attempts = state.get("validation_attempts", 0)
        max_retries = state.get("max_validation_retries", 2)
        if attempts < max_retries:
            return "retry"
        return "failed"

    def _node_human_approval(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Persistent human approval checkpoint.

        Registers candidate schedule in persistent approval records and pauses awaiting planner decision.
        """
        self.storage.record_pending_approval(
            investigation_id=state["investigation_id"],
            schedule_id=state.get("candidate_schedule_id", "sched-unknown"),
            disruption_id=state.get("disruption_id", "unknown"),
            kpis=state.get("candidate_kpis", {}),
            validation_report=state.get("validation_report", {}),
            candidate_history=state.get("candidate_history", []),
        )

        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="human_approval",
            status="PENDING_APPROVAL",
            details={
                "schedule_id": state.get("candidate_schedule_id"),
                "has_decision": state.get("approval_decision") is not None,
            },
        )

        return {
            "status": "PENDING_APPROVAL",
            "approval_status": "PENDING_APPROVAL",
        }

    def _route_approval(self, state: AgentWorkflowState) -> str:
        """Check if a human decision has been registered; pause at checkpoint if None."""
        if state.get("approval_decision") is not None:
            return "decided"
        return "pause"

    def _node_handle_approval_decision(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Process human planner approval, rejection, or modification instructions."""
        decision = state.get("approval_decision") or {}
        approved = bool(decision.get("approved", False))
        approver = decision.get("approver", "human_planner")
        comments = decision.get("comments")
        reason = decision.get("reason") or comments

        if approved:
            self.storage.record_approval_decision(
                investigation_id=state["investigation_id"],
                status="APPROVED",
                approver=approver,
                comments=comments,
                reason=reason,
            )
            self.storage.log_workflow_stage(
                case_id=state["investigation_id"],
                stage="handle_approval_decision",
                status="APPROVED",
                details={"approver": approver, "comments": comments},
            )
            return {
                "approval_status": "APPROVED",
                "status": "APPROVED",
                "rejection_reason": None,
            }
        else:
            # Human rejected / requested revision
            current_rev = state.get("revision_count", 0)
            max_rev = state.get("max_revisions", 2)

            snapshot = CandidateScheduleSnapshot(
                schedule_id=state.get("candidate_schedule_id", f"sched-v{current_rev+1}"),
                version=current_rev + 1,
                rule=state.get("aps_proposal", {}).get("recommended_rule", "Forward ASAP"),
                kpis=state.get("candidate_kpis", {}),
                validation_report=state.get("validation_report", {}),
                operations_count=len(state.get("candidate_schedule", [])),
                aps_execution_time_ms=state.get("aps_execution_time_ms", 0.0),
            )
            history = list(state.get("candidate_history", []))
            history.append(snapshot.model_dump())

            if current_rev < max_rev:
                new_rev = current_rev + 1
                current_rule = state.get("aps_proposal", {}).get("recommended_rule", "Forward ASAP")
                rules = ["Forward ASAP", "Minimize Setups", "Backward from Due Date"]

                combined_text = f"{comments or ''} {reason or ''}".lower()
                if "backward" in combined_text or "due date" in combined_text:
                    new_rule = "Backward from Due Date"
                elif "minimize setups" in combined_text or "setups" in combined_text:
                    new_rule = "Minimize Setups"
                elif "forward" in combined_text or "asap" in combined_text:
                    new_rule = "Forward ASAP"
                else:
                    new_rule = rules[(rules.index(current_rule) + 1) % len(rules)] if current_rule in rules else "Minimize Setups"

                proposal = dict(state.get("aps_proposal", {}))
                proposal["recommended_rule"] = new_rule

                warnings = list(state.get("warnings", []))
                warnings.append(
                    f"Revision {new_rev}/{max_rev} requested by {approver}: '{reason}'. "
                    f"Switched dispatch rule to '{new_rule}'."
                )

                self.storage.record_approval_decision(
                    investigation_id=state["investigation_id"],
                    status="REVISION_REQUESTED",
                    approver=approver,
                    comments=comments,
                    reason=reason,
                )
                self.storage.log_workflow_stage(
                    case_id=state["investigation_id"],
                    stage="handle_approval_decision",
                    status="REVISION_REQUESTED",
                    details={"revision": new_rev, "new_rule": new_rule, "reason": reason},
                )

                return {
                    "revision_count": new_rev,
                    "rejection_reason": reason,
                    "approval_status": "REVISION_REQUESTED",
                    "status": "REVISING_PROPOSAL",
                    "aps_proposal": proposal,
                    "candidate_history": history,
                    "approval_decision": None,
                    "warnings": warnings,
                }
            else:
                self.storage.record_approval_decision(
                    investigation_id=state["investigation_id"],
                    status="REJECTED_FINAL",
                    approver=approver,
                    comments=comments,
                    reason=reason,
                )
                self.storage.log_workflow_stage(
                    case_id=state["investigation_id"],
                    stage="handle_approval_decision",
                    status="REJECTED_FINAL",
                    details={"max_revisions": max_rev, "reason": reason},
                )
                return {
                    "approval_status": "REJECTED_FINAL",
                    "status": "REJECTED_FINAL",
                    "rejection_reason": reason,
                    "candidate_history": history,
                }

    def _route_after_decision(self, state: AgentWorkflowState) -> str:
        """Route to APS revision loop if revision requested, else finalize."""
        status = state.get("approval_status")
        if status == "REVISION_REQUESTED":
            return "revise"
        return "finalize"

    def _node_finalize_decision(self, state: AgentWorkflowState) -> Dict[str, Any]:
        """Finalize simulated planning decision and update persistent records."""
        now = datetime.now(timezone.utc).isoformat()
        current_status = state.get("status")

        if current_status == "APPROVED" or state.get("approval_status") == "APPROVED":
            final_status = "COMPLETED_APPROVED"
            disr = state.get("disruption_details") or {}
            record = HistoricalCaseRecord(
                case_id=state["investigation_id"],
                scenario=disr.get("scenario", "Unknown"),
                disruptions=[disr] if disr else [],
                actions_taken=[
                    f"Selected APS rule: {state.get('aps_proposal', {}).get('recommended_rule')}",
                    f"Generated schedule {state.get('candidate_schedule_id')}",
                    f"Approved by planner {state.get('approval_decision', {}).get('approver')}",
                ],
                initial_kpis={},
                revised_kpis=state.get("candidate_kpis", {}),
                human_feedback=state.get("approval_decision", {}).get("comments"),
                created_at=now,
            )
            self.storage.save_historical_case(record)
        elif current_status in ("REJECTED_FINAL", "REJECTED") or state.get("approval_status") == "REJECTED_FINAL":
            final_status = "COMPLETED_REJECTED"
        elif current_status == "VALIDATION_FAILED":
            final_status = "VALIDATION_FAILED"
        else:
            final_status = current_status or "COMPLETED"

        self.storage.log_workflow_stage(
            case_id=state["investigation_id"],
            stage="finalize_decision",
            status=final_status,
            details={
                "schedule_id": state.get("candidate_schedule_id"),
                "approval_status": state.get("approval_status"),
                "final_status": final_status,
            },
        )

        return {
            "status": final_status,
            "final_decision_timestamp": now,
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
        auto_plan: bool = False,
    ) -> AgentWorkflowState:
        """Run or resume an investigation workflow thread (stops at APS proposal unless auto_plan=True)."""
        inv_id = investigation_id or f"inv-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": inv_id}}

        initial_state: AgentWorkflowState = {
            "investigation_id": inv_id,
            "disruption_id": disruption_id,
            "max_iterations": max_iterations or self.max_iterations,
            "max_tool_calls": max_tool_calls or self.max_tool_calls,
            "auto_plan": auto_plan,
        }

        final_state = self.graph.invoke(initial_state, config=config)
        return final_state

    def plan_disruption(
        self,
        disruption_id: str,
        investigation_id: Optional[str] = None,
        max_iterations: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
        max_revisions: int = 2,
    ) -> AgentWorkflowState:
        """Execute end-to-end planning workflow from disruption investigation to human approval pause."""
        inv_id = investigation_id or f"inv-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": inv_id}}

        initial_state: AgentWorkflowState = {
            "investigation_id": inv_id,
            "disruption_id": disruption_id,
            "max_iterations": max_iterations or self.max_iterations,
            "max_tool_calls": max_tool_calls or self.max_tool_calls,
            "max_validation_retries": 2,
            "validation_attempts": 0,
            "max_revisions": max_revisions,
            "revision_count": 0,
            "candidate_history": [],
            "auto_plan": True,
        }

        final_state = self.graph.invoke(initial_state, config=config)
        return final_state

    def submit_approval(
        self,
        investigation_id: str,
        approved: bool,
        approver: str,
        comments: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> AgentWorkflowState:
        """Submit a formal human approval or rejection decision and resume workflow."""
        # Safety Boundary: AI agent cannot approve its own proposal
        if not approver or approver.strip().lower() in ("agent", "system", "llm", "ai", "auto", "automated"):
            raise ValueError(
                "Safety boundary violation: The AI agent cannot approve its own scheduling proposal. "
                "Human approval by an authorized human planner is strictly required."
            )

        current_state = self.get_investigation_state(investigation_id)
        if not current_state:
            raise ValueError(f"Investigation '{investigation_id}' not found in SQLite checkpoint store.")

        # Safety Check: Must be awaiting approval
        status = current_state.get("status")
        app_status = current_state.get("approval_status")
        if status != "PENDING_APPROVAL" and app_status != "PENDING_APPROVAL":
            raise ValueError(
                f"Investigation '{investigation_id}' is in status '{status}' (approval: '{app_status}'). "
                f"Only investigations in 'PENDING_APPROVAL' status can be approved or rejected."
            )

        # Safety Check: Must have passed independent validation
        val_report = current_state.get("validation_report") or {}
        if approved and not val_report.get("is_valid", False):
            raise ValueError(
                "Safety boundary violation: Candidate schedule failed independent constraint validation "
                "and cannot be approved for production execution."
            )

        if not approved and not (reason or comments):
            raise ValueError("Rejection requires an explicit reason explaining the planner's decision.")

        decision: Dict[str, Any] = {
            "schedule_id": current_state.get("candidate_schedule_id"),
            "approved": approved,
            "status": "APPROVED" if approved else "REJECTED",
            "approver": approver.strip(),
            "decision_timestamp": datetime.now(timezone.utc).isoformat(),
            "comments": comments,
            "reason": reason or comments,
        }

        config = {"configurable": {"thread_id": investigation_id}}
        self.graph.update_state(config, {"approval_decision": decision})
        final_state = self.graph.invoke(None, config=config)
        return final_state

    def list_pending_approvals(self) -> List[Dict[str, Any]]:
        """List all candidate schedules currently awaiting human planner approval."""
        return self.storage.list_pending_approvals()

    def get_approval_details(self, investigation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve full approval record and candidate history for an investigation."""
        return self.storage.get_approval_record(investigation_id)

    def get_investigation_state(self, investigation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve historical state from SQLite checkpoints by investigation thread ID."""
        config = {"configurable": {"thread_id": investigation_id}}
        checkpoint_tuple = self.checkpointer.get_tuple(config)
        if checkpoint_tuple and checkpoint_tuple.checkpoint:
            return checkpoint_tuple.checkpoint.get("channel_values", {})
        return None
