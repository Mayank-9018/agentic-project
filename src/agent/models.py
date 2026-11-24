"""Typed data models for the LangGraph agent investigation state, evidence, and structured outputs."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class EvidenceSourceType(str, Enum):
    """Classification of knowledge/evidence provenance."""
    OPERATIONAL_TOOL = "operational_tool"  # Confirmed factory ground truth
    KNOWLEDGE_GRAPH = "knowledge_graph"    # Topological multi-hop relationships
    ACTUAL_DOCUMENT = "actual_document"    # Official factory policy/SOP
    SYNTHETIC_DOCUMENT = "synthetic_demo"  # Synthetic demonstration procedure
    AGENT_REASONING = "agent_reasoning"    # LLM inference / hypothesis


class EvidenceItem(BaseModel):
    """An individual piece of verifiable evidence collected during investigation."""
    evidence_id: str
    source_type: EvidenceSourceType
    source_name: str  # Tool name or document ID
    claim: str        # What this evidence proves or indicates
    raw_data: Optional[Dict[str, Any]] = None
    is_confirmed_fact: bool = False
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ImpactAssessment(BaseModel):
    """Structured assessment of disruption impact and downstream risks."""
    disruption_summary: str
    confirmed_affected_machines: List[str] = Field(default_factory=list)
    potentially_affected_orders: List[str] = Field(default_factory=list)
    affected_products: List[str] = Field(default_factory=list)
    material_risks: List[str] = Field(default_factory=list)
    capacity_risks: List[str] = Field(default_factory=list)
    operational_constraints: List[str] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    uncertainties: List[str] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)
    is_complete: bool = True


class APSPlanProposal(BaseModel):
    """Structured proposal for an APS rescheduling run (proposal only, NOT execution)."""
    disruption_reference: str
    affected_resources: List[str] = Field(default_factory=list)
    relevant_affected_orders: List[str] = Field(default_factory=list)
    recommended_rule: str = "Forward ASAP"  # "Forward ASAP", "Backward from Due Date", "Minimize Setups"
    known_constraints: List[str] = Field(default_factory=list)
    scheduling_assumptions: List[str] = Field(default_factory=list)
    unresolved_information: List[str] = Field(default_factory=list)
    ready_for_aps: bool = False
    human_approval_required: bool = True


class ToolExecutionRecord(BaseModel):
    """Record of a tool call executed during the investigation."""
    tool_name: str
    arguments: Dict[str, Any]
    output: Any
    iteration: int
    success: bool = True
    error_message: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AgentWorkflowState(TypedDict, total=False):
    """Typed shared state dictionary tracked across LangGraph workflow nodes.

    Strictly serializable for SQLite checkpointing.
    """
    # Disruption Context
    investigation_id: str
    disruption_id: str
    disruption_details: Optional[Dict[str, Any]]
    scenario: str

    # Investigation & Reasoning
    affected_machines: List[str]
    affected_orders: List[str]
    affected_products: List[str]
    material_risks: List[str]
    capacity_risks: List[str]

    # Tool Execution & Provenance
    tool_history: List[Dict[str, Any]]
    evidence_items: List[Dict[str, Any]]
    unresolved_questions: List[str]

    # Internal communication between nodes
    pending_tool_calls: List[Dict[str, Any]]
    recommended_rule: str

    # Investigation Limits & Iteration Tracking
    iteration: int
    max_iterations: int
    tool_call_count: int
    max_tool_calls: int
    is_sufficient: bool
    status: str  # "INITIALIZED", "INVESTIGATING", "EVALUATING", "ASSESSING", "PROPOSING_APS", "COMPLETED", "PARTIAL_LIMIT_REACHED", "ERROR"

    # Structured Outputs
    impact_assessment: Optional[Dict[str, Any]]
    aps_proposal: Optional[Dict[str, Any]]

    # Agent Audit Trail
    agent_reasoning: str
    errors: List[str]
    warnings: List[str]

    # M6 Candidate Schedule & APS Execution
    auto_plan: bool  # Whether workflow should proceed to run APS and schedule validation
    candidate_schedule_id: Optional[str]
    candidate_schedule: Optional[List[Dict[str, Any]]]
    candidate_kpis: Optional[Dict[str, Any]]
    aps_execution_time_ms: float

    # M6 Validation
    validation_report: Optional[Dict[str, Any]]
    validation_attempts: int
    max_validation_retries: int

    # M6 Human Approval & Revision Governance
    approval_status: str  # "NONE", "PENDING_APPROVAL", "APPROVED", "REJECTED", "REVISION_REQUESTED", "REJECTED_FINAL", "REJECTED_VALIDATION"
    approval_decision: Optional[Dict[str, Any]]
    rejection_reason: Optional[str]
    revision_count: int
    max_revisions: int
    candidate_history: List[Dict[str, Any]]
    final_decision_timestamp: Optional[str]


class CandidateScheduleSnapshot(BaseModel):
    """Immutable snapshot of a candidate production schedule iteration."""
    schedule_id: str
    version: int
    rule: str
    kpis: Dict[str, Any]
    validation_report: Dict[str, Any]
    operations_count: int
    aps_execution_time_ms: float
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ApprovalDecisionRecord(BaseModel):
    """Structured audit record of human planner approval or rejection."""
    schedule_id: str
    approved: bool
    status: str  # "APPROVED", "REJECTED", "REVISION_REQUESTED"
    approver: str
    decision_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    comments: Optional[str] = None
    reason: Optional[str] = None

