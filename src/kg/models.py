"""Data models for Knowledge Graph query results and metadata."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class GraphBuildMetadata(BaseModel):
    """Metadata detailing the origin, timestamp, and scale of the built graph."""
    built_at: str
    source_dataset_path: str
    factory_id: str
    node_count: int
    edge_count: int
    entity_counts: Dict[str, int]
    relationship_counts: Dict[str, int]


class GraphStatusReport(BaseModel):
    """Current in-memory and persistence status of the Knowledge Graph."""
    is_built: bool
    is_persisted: bool
    graph_path: Optional[str] = None
    node_count: int = 0
    edge_count: int = 0
    metadata: Optional[GraphBuildMetadata] = None


class MachineImpactResult(BaseModel):
    """Impact analysis when a specific machine resource is affected."""
    machine_id: str
    machine_name: str
    production_stage: str
    nominal_daily_capacity_hours: float
    requiring_operations: List[Dict[str, Any]]
    affected_products: List[Dict[str, Any]]
    affected_orders: List[Dict[str, Any]]
    alternate_eligible_machines: List[str]
    summary: str


class MaterialDependencyResult(BaseModel):
    """Dependency analysis for a raw material / component."""
    material_id: str
    material_name: str
    unit_of_measure: str
    supplier_id: str
    nominal_lead_time_days: int
    dependent_products: List[Dict[str, Any]]
    dependent_orders: List[Dict[str, Any]]
    total_demanded_quantity: float
    summary: str


class ProductDependencyResult(BaseModel):
    """Full architectural bill of materials and routing dependencies for a product."""
    product_id: str
    product_name: str
    product_family: str
    standard_lot_size: int
    required_materials: List[Dict[str, Any]]
    routing_operations: List[Dict[str, Any]]
    eligible_machines_by_stage: Dict[str, List[str]]
    production_orders: List[Dict[str, Any]]
    summary: str


class OrderDependencyResult(BaseModel):
    """Multi-hop dependency footprint for a specific planned order."""
    order_id: str
    product_id: str
    product_name: str
    product_family: str
    quantity: int
    priority: int
    release_day: int
    due_day: int
    required_materials: List[Dict[str, Any]]
    routing_operations: List[Dict[str, Any]]
    eligible_machines: List[str]
    summary: str


class DisruptionImpactResult(BaseModel):
    """Multi-hop root-cause and downstream propagation report for a disruption."""
    disruption_id: str
    scenario: str
    disruption_type: str
    severity: str
    start_day: int
    end_day: int
    target_entity_id: Optional[str] = None
    target_entity_type: Optional[str] = None
    affected_products: List[Dict[str, Any]]
    affected_orders: List[Dict[str, Any]]
    relationship_paths: List[str]
    explanations: List[str]
    summary: str


class AlternateMachinesResult(BaseModel):
    """Alternate machines capable of executing operations for a given machine's stage."""
    primary_machine_id: str
    primary_machine_name: str
    production_stage: str
    eligible_alternate_machines: List[str]
    shared_operations: List[Dict[str, Any]]
    disclaimer: str
    summary: str
