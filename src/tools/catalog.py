"""Catalog and metadata definitions for operational factory investigation tools.

This module provides structured metadata, parameter schemas, error modes,
and read-only flags suitable for registering tools with Gemini or other LLMs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ToolParameterSchema(BaseModel):
    """Schema definition for an individual tool parameter."""
    name: str
    type: str
    description: str
    required: bool
    default: Optional[Any] = None


class ToolDefinition(BaseModel):
    """Declarative definition of an agent operational tool."""
    name: str
    description: str
    read_only: bool = True
    parameters: List[ToolParameterSchema]
    output_schema: str
    possible_errors: List[str]


TOOL_CATALOG: Dict[str, ToolDefinition] = {
    "get_disruption_details": ToolDefinition(
        name="get_disruption_details",
        description="Retrieve complete details for a specific factory disruption event by its ID, including scenario, affected machine/material, duration days, withheld quantities, and severity.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="disruption_id",
                type="string",
                description="Unique identifier of the disruption event (e.g. 'MAC-001-D1', 'MAT-001-D1', 'DEM-001-D1').",
                required=True,
            )
        ],
        output_schema="DisruptionDetails",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (ID not found)"],
    ),
    "list_disruptions": ToolDefinition(
        name="list_disruptions",
        description="List and filter factory disruptions by scenario, disruption type, severity, affected machine, or affected material.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="scenario",
                type="string",
                description="Filter by scenario: 'machine_breakdown', 'material_shortage', 'demand_surge', or 'combined'.",
                required=False,
            ),
            ToolParameterSchema(
                name="disruption_type",
                type="string",
                description="Filter by type: 'machine_breakdown', 'material_shortage', or 'demand_surge'.",
                required=False,
            ),
            ToolParameterSchema(
                name="severity",
                type="string",
                description="Filter by severity level: 'medium' or 'high'.",
                required=False,
            ),
            ToolParameterSchema(
                name="affected_machine_id",
                type="string",
                description="Filter by machine ID (e.g. 'M-FAB-01').",
                required=False,
            ),
            ToolParameterSchema(
                name="affected_material_id",
                type="string",
                description="Filter by material ID (e.g. 'MAT-001').",
                required=False,
            ),
        ],
        output_schema="List[DisruptionDetails]",
        possible_errors=[],
    ),
    "get_machine_details": ToolDefinition(
        name="get_machine_details",
        description="Retrieve full configuration, nominal daily capacity, and shift parameters for a factory machine resource.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="machine_id",
                type="string",
                description="Machine identifier (e.g. 'M-CUT-01', 'M-FAB-01', 'M-ASM-01', 'M-TST-01').",
                required=True,
            )
        ],
        output_schema="MachineDetails",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (machine not found)"],
    ),
    "list_machines": ToolDefinition(
        name="list_machines",
        description="List all factory machines with optional filtering by production stage or status.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="production_stage",
                type="string",
                description="Filter by stage: 'cutting_preparation', 'fabrication_machining', 'assembly', or 'testing_finishing'.",
                required=False,
            ),
            ToolParameterSchema(
                name="status",
                type="string",
                description="Filter by operational status (e.g. 'available').",
                required=False,
            ),
        ],
        output_schema="List[MachineDetails]",
        possible_errors=[],
    ),
    "get_machine_status": ToolDefinition(
        name="get_machine_status",
        description="Evaluate the operational status of a machine, factoring in whether it is currently disrupted by an ongoing event.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="machine_id",
                type="string",
                description="Machine identifier to check.",
                required=True,
            ),
            ToolParameterSchema(
                name="disruption_id",
                type="string",
                description="Optional disruption ID to evaluate impact specifically for.",
                required=False,
            ),
        ],
        output_schema="MachineStatusSummary",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (machine or disruption not found)"],
    ),
    "get_production_order": ToolDefinition(
        name="get_production_order",
        description="Retrieve details of a make-to-stock production order including product ID, quantity, priority, and due day.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="order_id",
                type="string",
                description="Order identifier (e.g. 'ORD-001' to 'ORD-025').",
                required=True,
            )
        ],
        output_schema="OrderDetails",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (order not found)"],
    ),
    "list_production_orders": ToolDefinition(
        name="list_production_orders",
        description="List and filter planned production orders by product, family, priority, release day, or due day.",
        read_only=True,
        parameters=[
            ToolParameterSchema(name="status", type="string", description="Filter by status ('planned', etc.).", required=False),
            ToolParameterSchema(name="product_id", type="string", description="Filter by product ('PRD-001', 'PRD-002', 'PRD-003').", required=False),
            ToolParameterSchema(name="product_family", type="string", description="Filter by product family.", required=False),
            ToolParameterSchema(name="min_priority", type="integer", description="Minimum priority (1-5).", required=False),
            ToolParameterSchema(name="max_priority", type="integer", description="Maximum priority (1-5).", required=False),
            ToolParameterSchema(name="release_day", type="integer", description="Exact release day (1-5).", required=False),
            ToolParameterSchema(name="due_day", type="integer", description="Exact due day (1-5).", required=False),
        ],
        output_schema="List[OrderDetails]",
        possible_errors=[],
    ),
    "get_product_details": ToolDefinition(
        name="get_product_details",
        description="Retrieve specifications, lot sizing, and route stages for a finished product.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="product_id",
                type="string",
                description="Product identifier (e.g. 'PRD-001', 'PRD-002', 'PRD-003').",
                required=True,
            )
        ],
        output_schema="ProductDetails",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (product not found)"],
    ),
    "get_product_bom": ToolDefinition(
        name="get_product_bom",
        description="Retrieve the complete Bill of Materials (BOM) for a product, showing component materials, quantities, lead times, and suppliers.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="product_id",
                type="string",
                description="Product identifier to inspect BOM for.",
                required=True,
            )
        ],
        output_schema="BOMDetails",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (product not found)"],
    ),
    "get_material_inventory": ToolDefinition(
        name="get_material_inventory",
        description="Retrieve stock levels for a raw material, clearly distinguishing available, reserved, net free, and safety stock quantities.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="material_id",
                type="string",
                description="Material identifier (e.g. 'MAT-001' to 'MAT-012').",
                required=True,
            )
        ],
        output_schema="MaterialInventoryDetails",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (material not found)"],
    ),
    "list_materials": ToolDefinition(
        name="list_materials",
        description="List factory raw materials with stock positions and optional supplier/UOM filters.",
        read_only=True,
        parameters=[
            ToolParameterSchema(name="supplier_id", type="string", description="Filter by supplier ID.", required=False),
            ToolParameterSchema(name="unit_of_measure", type="string", description="Filter by UOM ('kg', 'sheet', 'pack').", required=False),
        ],
        output_schema="List[MaterialSummary]",
        possible_errors=[],
    ),
    "get_routing_details": ToolDefinition(
        name="get_routing_details",
        description="Retrieve the sequential routing steps, eligible machine alternatives, processing hours per unit, and setup hours for a product.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="product_id",
                type="string",
                description="Product identifier to inspect routing for.",
                required=True,
            )
        ],
        output_schema="List[RoutingStepDetails]",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (product not found)"],
    ),
    "find_eligible_machines": ToolDefinition(
        name="find_eligible_machines",
        description="Find all machines authorized by product routing to execute a given stage or sequence.",
        read_only=True,
        parameters=[
            ToolParameterSchema(name="product_id", type="string", description="Product identifier.", required=True),
            ToolParameterSchema(name="stage", type="string", description="Optional stage filter.", required=False),
            ToolParameterSchema(name="sequence", type="integer", description="Optional sequence step number (1-4).", required=False),
        ],
        output_schema="List[EligibleMachineSummary]",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (product not found)"],
    ),
    "find_affected_orders": ToolDefinition(
        name="find_affected_orders",
        description="Identify which planned production orders are impacted by a specific disruption event, analyzing routing dependencies, material shortages, and demand surges.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="disruption_id",
                type="string",
                description="Disruption identifier (e.g. 'MAC-001-D1', 'MAT-001-D1').",
                required=True,
            )
        ],
        output_schema="AffectedOrdersReport",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (disruption not found)"],
    ),
    "check_alternate_capacity": ToolDefinition(
        name="check_alternate_capacity",
        description="Evaluate alternate machine resources for a given machine's stage, strictly distinguishing eligibility, availability, and nominal capacity, and reporting dataset limitations.",
        read_only=True,
        parameters=[
            ToolParameterSchema(
                name="machine_id",
                type="string",
                description="Primary machine identifier to find alternates for (e.g. 'M-FAB-01', 'M-ASM-01').",
                required=True,
            ),
            ToolParameterSchema(
                name="disruption_id",
                type="string",
                description="Optional disruption ID to check if candidate alternates are also disrupted.",
                required=False,
            ),
        ],
        output_schema="AlternateCapacityReport",
        possible_errors=["ToolValidationError (blank ID)", "EntityNotFoundError (machine not found)"],
    ),
}
