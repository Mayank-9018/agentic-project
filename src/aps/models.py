"""Domain models for Advanced Planning and Scheduling (APS) input and output."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class APSInput(BaseModel):
    """Input payload submitted to the APS scheduling engine."""
    affected_order_ids: Optional[List[str]] = Field(
        default=None,
        description="List of order IDs to schedule. If None, all planned orders are scheduled."
    )
    rule: str = Field(
        default="Forward ASAP",
        description="Dispatch heuristic: 'Forward ASAP', 'Backward from Due Date', or 'Minimize Setups'."
    )
    machine_overrides: Optional[Dict[Tuple[str, int], str]] = Field(
        default=None,
        description="Mapping from (order_id, sequence) to specific machine_id override."
    )


class ScheduledOperation(BaseModel):
    """An individual operation scheduled on a specific machine timeline."""
    order_id: str
    product_id: str
    operation_id: str
    part_name: str
    product_family: str
    quantity: int
    priority: int
    due_hour: float
    release_hour: float
    stage: str
    sequence: int
    eligible_machines: List[str]
    machine: str
    start_hour: float
    end_hour: float
    processing_hours: float
    setup_hours: float
    setup_matrix_penalty: float
    tooling_constraint: str
    late: bool

    @property
    def duration_hours(self) -> float:
        return self.setup_hours + self.processing_hours


class ScheduleKPIs(BaseModel):
    """Key Performance Indicators calculated for a generated schedule."""
    fully_scheduled_orders: int
    on_time_orders: int
    late_orders: int
    changeover_hours: float
    total_load_hours: float
    average_utilization_pct: float
    bottlenecks: List[str]
    utilization_by_machine: Dict[str, float]


class APSResult(BaseModel):
    """Result returned by the APS scheduling adapter."""
    success: bool = True
    mode: str = "dummy_aps_heuristic"
    operation_count: int
    schedule: List[ScheduledOperation]
    kpis: ScheduleKPIs
    metadata: Dict[str, Any] = Field(default_factory=dict)
