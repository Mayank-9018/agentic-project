"""LangGraph workflow state definition."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class AgentWorkflowState(TypedDict, total=False):
    """Shared state dictionary tracked across LangGraph workflow nodes."""

    # Disruption Context
    case_id: str
    scenario: str
    disruptions: List[Dict[str, Any]]

    # Investigation & Reasoning
    affected_machines: List[str]
    affected_materials: List[str]
    affected_orders: List[str]
    affected_products: List[str]
    material_shortages: Dict[str, float]
    capacity_bottlenecks: List[str]
    risk_assessment: Dict[str, Any]

    # Scheduling
    scheduling_rule: str
    aps_input: Dict[str, Any]
    generated_schedule: List[Dict[str, Any]]
    kpis: Dict[str, Any]

    # Validation & Audit
    validation_report: Dict[str, Any]
    validation_passed: bool

    # Human-in-the-Loop
    approval_request: Dict[str, Any]
    approval_decision: Dict[str, Any]
    approval_status: str  # "PENDING", "APPROVED", "REJECTED", "MODIFICATION_REQUESTED"

    # Agent Audit Trail
    agent_reasoning: str
    messages: List[Dict[str, Any]]
    stage_durations: Dict[str, float]
    error: Optional[str]
