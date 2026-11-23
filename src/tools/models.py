"""Structured response models for factory operational tools."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DisruptionDetails(BaseModel):
    """Detailed record of a factory disruption event."""
    disruption_id: str
    scenario: str
    disruption_type: str
    affected_machine_id: Optional[str] = None
    affected_material_id: Optional[str] = None
    start_day: int
    end_day: int
    duration_days: int
    withheld_quantity: float
    demand_surge_fraction: float
    severity: str
    description: str


class MachineDetails(BaseModel):
    """Detailed record of a factory machine resource."""
    machine_id: str
    machine_name: str
    production_stage: str
    capacity_hours_per_shift: float
    shifts_per_working_day: int
    nominal_daily_capacity_hours: float
    total_horizon_capacity_hours: float
    availability_start_day: int
    availability_end_day: int
    status: str


class MachineStatusSummary(BaseModel):
    """Operational status summary for a machine under potential disruption conditions."""
    machine_id: str
    machine_name: str
    production_stage: str
    is_operational: bool
    current_status: str  # "operational", "breakdown", "disrupted"
    disruption_id: Optional[str] = None
    disruption_start_day: Optional[int] = None
    disruption_end_day: Optional[int] = None
    disruption_severity: Optional[str] = None
    notes: str


class OrderDetails(BaseModel):
    """Detailed record of a make-to-stock production order."""
    order_id: str
    product_id: str
    product_family: str
    quantity: int
    priority: int
    release_day: int
    due_day: int
    status: str
    completed_quantity: int
    customer_region: Optional[str] = None


class ProductDetails(BaseModel):
    """Detailed record of a finished goods product."""
    product_id: str
    product_name: str
    product_family: str
    route_stages: List[str]
    standard_lot_size: int
    unit: str
    notes: Optional[str] = None


class BOMItemDetails(BaseModel):
    """Line item in a product Bill of Materials with material master data."""
    bom_id: str
    material_id: str
    material_name: str
    unit_of_measure: str
    quantity_per_finished_unit: float
    nominal_lead_time_days: int
    supplier_id: str


class BOMDetails(BaseModel):
    """Complete Bill of Materials for a specific product."""
    product_id: str
    product_name: str
    product_family: str
    items: List[BOMItemDetails]


class MaterialInventoryDetails(BaseModel):
    """Detailed material inventory record highlighting free vs reserved stock."""
    material_id: str
    material_name: str
    unit_of_measure: str
    available_quantity: float
    reserved_quantity: float
    free_quantity: float
    safety_stock_quantity: float
    is_below_safety_stock: bool
    warehouse_id: str
    nominal_lead_time_days: int
    supplier_id: str


class MaterialSummary(BaseModel):
    """Summary record for a material and its current inventory position."""
    material_id: str
    material_name: str
    unit_of_measure: str
    available_quantity: float
    reserved_quantity: float
    free_quantity: float
    safety_stock_quantity: float
    supplier_id: str


class RoutingStepDetails(BaseModel):
    """Detailed operational step in a product routing sequence."""
    routing_id: str
    product_id: str
    sequence: int
    production_stage: str
    eligible_machine_ids: List[str]
    processing_hours_per_unit: float
    setup_hours: float
    parallel_operation_allowed: bool


class EligibleMachineSummary(BaseModel):
    """Summary of a machine eligible to execute a specific routing operation."""
    machine_id: str
    machine_name: str
    production_stage: str
    is_available: bool
    setup_hours: float
    processing_hours_per_unit: float


class OrderImpactSummary(BaseModel):
    """Summary of why an individual production order is impacted by a disruption."""
    order_id: str
    product_id: str
    product_family: str
    quantity: int
    priority: int
    release_day: int
    due_day: int
    impact_reason: str
    affected_resource: str
    severity: str


class AffectedOrdersReport(BaseModel):
    """Structured report detailing all orders impacted by a specific disruption."""
    disruption_id: str
    disruption_type: str
    scenario: str
    severity: str
    affected_orders: List[OrderImpactSummary]
    total_affected_orders: int
    affected_product_ids: List[str]
    summary: str


class AlternateMachineCapacity(BaseModel):
    """Evaluation of an individual alternate machine resource."""
    machine_id: str
    machine_name: str
    production_stage: str
    is_eligible: bool
    is_available: bool
    estimated_daily_capacity_hours: float
    estimated_horizon_capacity_hours: float
    current_disruption: Optional[str] = None
    status_notes: str


class AlternateCapacityReport(BaseModel):
    """Comprehensive evaluation of alternate machine capacity for a disrupted stage."""
    primary_machine_id: str
    primary_machine_name: str
    production_stage: str
    primary_machine_status: str
    alternate_machines: List[AlternateMachineCapacity]
    has_available_alternate: bool
    data_limitations: str
    summary: str
