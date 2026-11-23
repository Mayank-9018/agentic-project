"""Operational factory investigation tools for disruption analysis and scheduling preparation.

All tools are read-only and designed to work independently of any LLM.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
from src.config import get_settings
from src.data.models import Machine, ProductionOrder, RoutingOperation
from src.data.repository import FactoryDataRepository
from src.tools.exceptions import EntityNotFoundError, ToolValidationError
from src.tools.models import (
    AffectedOrdersReport,
    AlternateCapacityReport,
    AlternateMachineCapacity,
    BOMDetails,
    BOMItemDetails,
    DisruptionDetails,
    EligibleMachineSummary,
    MachineDetails,
    MachineStatusSummary,
    MaterialInventoryDetails,
    MaterialSummary,
    OrderDetails,
    OrderImpactSummary,
    ProductDetails,
    RoutingStepDetails,
)

_default_repository: Optional[FactoryDataRepository] = None


def get_default_repository() -> FactoryDataRepository:
    """Return a singleton instance of FactoryDataRepository for default tool calls."""
    global _default_repository
    if _default_repository is None:
        dataset_path = get_settings().resolve_dataset_path()
        _default_repository = FactoryDataRepository(dataset_path)
    return _default_repository


def set_default_repository(repo: Optional[FactoryDataRepository]) -> None:
    """Set or reset the default repository (useful for isolated testing)."""
    global _default_repository
    _default_repository = repo


def _resolve_repo(repo: Optional[FactoryDataRepository]) -> FactoryDataRepository:
    return repo if repo is not None else get_default_repository()


# ==============================================================================
# A. Disruption Investigation Tools
# ==============================================================================

def get_disruption_details(
    disruption_id: str, repository: Optional[FactoryDataRepository] = None
) -> DisruptionDetails:
    """Retrieve complete details for a specific disruption event by its ID.

    Parameters:
        disruption_id: The unique disruption identifier (e.g. 'MAC-001-D1', 'MAT-001-D1').
        repository: Optional custom repository instance.

    Returns:
        DisruptionDetails object with disruption type, affected resource, dates, and severity.

    Raises:
        ToolValidationError: If disruption_id is empty or whitespace.
        EntityNotFoundError: If no disruption matches disruption_id.
    """
    if not disruption_id or not disruption_id.strip():
        raise ToolValidationError("disruption_id cannot be empty.")
    disruption_id = disruption_id.strip()

    repo = _resolve_repo(repository)
    event = repo.get_disruption(disruption_id)
    if event is None:
        raise EntityNotFoundError(f"Disruption with ID '{disruption_id}' not found.")

    return DisruptionDetails(
        disruption_id=event.disruption_id,
        scenario=event.scenario,
        disruption_type=event.disruption_type,
        affected_machine_id=event.affected_machine_id,
        affected_material_id=event.affected_material_id,
        start_day=event.start_day,
        end_day=event.end_day,
        duration_days=event.duration_days,
        withheld_quantity=event.withheld_quantity,
        demand_surge_fraction=event.demand_surge_fraction,
        severity=event.severity,
        description=event.description,
    )


def list_disruptions(
    scenario: Optional[str] = None,
    disruption_type: Optional[str] = None,
    severity: Optional[str] = None,
    affected_machine_id: Optional[str] = None,
    affected_material_id: Optional[str] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> List[DisruptionDetails]:
    """List and filter disruption events from the factory catalog.

    Parameters:
        scenario: Filter by disruption scenario (e.g. 'machine_breakdown', 'combined').
        disruption_type: Filter by type ('machine_breakdown', 'material_shortage', 'demand_surge').
        severity: Filter by severity ('medium', 'high').
        affected_machine_id: Filter by affected machine resource.
        affected_material_id: Filter by affected raw material.
        repository: Optional custom repository instance.

    Returns:
        List of matching DisruptionDetails objects.
    """
    repo = _resolve_repo(repository)
    events = repo.get_disruptions()

    results: List[DisruptionDetails] = []
    for e in events:
        if scenario and e.scenario != scenario:
            continue
        if disruption_type and e.disruption_type != disruption_type:
            continue
        if severity and e.severity != severity:
            continue
        if affected_machine_id and e.affected_machine_id != affected_machine_id:
            continue
        if affected_material_id and e.affected_material_id != affected_material_id:
            continue

        results.append(
            DisruptionDetails(
                disruption_id=e.disruption_id,
                scenario=e.scenario,
                disruption_type=e.disruption_type,
                affected_machine_id=e.affected_machine_id,
                affected_material_id=e.affected_material_id,
                start_day=e.start_day,
                end_day=e.end_day,
                duration_days=e.duration_days,
                withheld_quantity=e.withheld_quantity,
                demand_surge_fraction=e.demand_surge_fraction,
                severity=e.severity,
                description=e.description,
            )
        )
    return results


# ==============================================================================
# B. Machine Information Tools
# ==============================================================================

def get_machine_details(
    machine_id: str, repository: Optional[FactoryDataRepository] = None
) -> MachineDetails:
    """Retrieve full configuration and nominal capacity details for a factory machine.

    Parameters:
        machine_id: Machine identifier (e.g. 'M-CUT-01', 'M-FAB-01', 'M-ASM-01').
        repository: Optional custom repository instance.

    Returns:
        MachineDetails model containing stage, shift count, and capacity boundaries.

    Raises:
        ToolValidationError: If machine_id is blank.
        EntityNotFoundError: If machine_id is not in machines.csv.
    """
    if not machine_id or not machine_id.strip():
        raise ToolValidationError("machine_id cannot be empty.")
    machine_id = machine_id.strip()

    repo = _resolve_repo(repository)
    m = repo.get_machine(machine_id)
    if m is None:
        raise EntityNotFoundError(f"Machine with ID '{machine_id}' not found.")

    return MachineDetails(
        machine_id=m.machine_id,
        machine_name=m.machine_name,
        production_stage=m.production_stage,
        capacity_hours_per_shift=m.capacity_hours_per_shift,
        shifts_per_working_day=m.shifts_per_working_day,
        nominal_daily_capacity_hours=m.nominal_daily_capacity_hours,
        total_horizon_capacity_hours=m.total_horizon_capacity_hours,
        availability_start_day=m.availability_start_day,
        availability_end_day=m.availability_end_day,
        status=m.status,
    )


def list_machines(
    production_stage: Optional[str] = None,
    status: Optional[str] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> List[MachineDetails]:
    """List machines in the factory with optional stage and status filters.

    Parameters:
        production_stage: Filter by stage ('cutting_preparation', 'fabrication_machining', 'assembly', 'testing_finishing').
        status: Filter by status ('available', etc.).
        repository: Optional custom repository instance.

    Returns:
        List of matching MachineDetails.
    """
    repo = _resolve_repo(repository)
    machines = repo.get_machines()

    results: List[MachineDetails] = []
    for m in machines:
        if production_stage and m.production_stage != production_stage:
            continue
        if status and m.status != status:
            continue
        results.append(
            MachineDetails(
                machine_id=m.machine_id,
                machine_name=m.machine_name,
                production_stage=m.production_stage,
                capacity_hours_per_shift=m.capacity_hours_per_shift,
                shifts_per_working_day=m.shifts_per_working_day,
                nominal_daily_capacity_hours=m.nominal_daily_capacity_hours,
                total_horizon_capacity_hours=m.total_horizon_capacity_hours,
                availability_start_day=m.availability_start_day,
                availability_end_day=m.availability_end_day,
                status=m.status,
            )
        )
    return results


def get_machine_status(
    machine_id: str,
    disruption_id: Optional[str] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> MachineStatusSummary:
    """Evaluate operational status of a machine taking into account disruption events.

    Parameters:
        machine_id: Machine identifier.
        disruption_id: Optional disruption ID to evaluate impact specifically for.
        repository: Optional custom repository instance.

    Returns:
        MachineStatusSummary indicating whether the machine is operational or disrupted.

    Raises:
        EntityNotFoundError: If machine_id or disruption_id does not exist.
    """
    if not machine_id or not machine_id.strip():
        raise ToolValidationError("machine_id cannot be empty.")
    machine_id = machine_id.strip()

    repo = _resolve_repo(repository)
    m = repo.get_machine(machine_id)
    if m is None:
        raise EntityNotFoundError(f"Machine with ID '{machine_id}' not found.")

    disruption_event = None
    if disruption_id:
        disruption_event = repo.get_disruption(disruption_id)
        if disruption_event is None:
            raise EntityNotFoundError(f"Disruption with ID '{disruption_id}' not found.")

    # Check if machine is directly disrupted
    if disruption_event and disruption_event.affected_machine_id == machine_id:
        return MachineStatusSummary(
            machine_id=m.machine_id,
            machine_name=m.machine_name,
            production_stage=m.production_stage,
            is_operational=False,
            current_status="breakdown",
            disruption_id=disruption_event.disruption_id,
            disruption_start_day=disruption_event.start_day,
            disruption_end_day=disruption_event.end_day,
            disruption_severity=disruption_event.severity,
            notes=(
                f"Machine disrupted by {disruption_event.disruption_id} "
                f"({disruption_event.disruption_type}) during Days {disruption_event.start_day}-{disruption_event.end_day}. "
                "Derived from dataset disruption event; live machine telemetry is not available."
            ),
        )

    # If disruption_id was not provided, check across all breakdown disruptions
    if not disruption_id:
        for d in repo.get_disruptions():
            if d.disruption_type == "machine_breakdown" and d.affected_machine_id == machine_id:
                return MachineStatusSummary(
                    machine_id=m.machine_id,
                    machine_name=m.machine_name,
                    production_stage=m.production_stage,
                    is_operational=False,
                    current_status="breakdown",
                    disruption_id=d.disruption_id,
                    disruption_start_day=d.start_day,
                    disruption_end_day=d.end_day,
                    disruption_severity=d.severity,
                    notes=(
                        f"Machine subject to known breakdown scenario {d.disruption_id} "
                        f"on Days {d.start_day}-{d.end_day}. Live machine telemetry is not available."
                    ),
                )

    # Otherwise operational based on master data
    return MachineStatusSummary(
        machine_id=m.machine_id,
        machine_name=m.machine_name,
        production_stage=m.production_stage,
        is_operational=(m.status == "available"),
        current_status=m.status,
        notes="Operational according to static factory master data. Live machine telemetry is not available.",
    )


# ==============================================================================
# C. Production Order Information Tools
# ==============================================================================

def get_production_order(
    order_id: str, repository: Optional[FactoryDataRepository] = None
) -> OrderDetails:
    """Retrieve full details for a make-to-stock production order.

    Parameters:
        order_id: Order identifier (e.g. 'ORD-001').
        repository: Optional custom repository instance.

    Returns:
        OrderDetails with quantity, priority, release day, and due day.

    Raises:
        ToolValidationError: If order_id is empty.
        EntityNotFoundError: If order_id does not exist.
    """
    if not order_id or not order_id.strip():
        raise ToolValidationError("order_id cannot be empty.")
    order_id = order_id.strip()

    repo = _resolve_repo(repository)
    order = repo.get_production_order(order_id)
    if order is None:
        raise EntityNotFoundError(f"Production order '{order_id}' not found.")

    return OrderDetails(
        order_id=order.order_id,
        product_id=order.product_id,
        product_family=order.product_family,
        quantity=order.quantity,
        priority=order.priority,
        release_day=order.release_day,
        due_day=order.due_day,
        status=order.status,
        completed_quantity=order.completed_quantity,
        customer_region=order.customer_region,
    )


def list_production_orders(
    status: Optional[str] = None,
    product_id: Optional[str] = None,
    product_family: Optional[str] = None,
    min_priority: Optional[int] = None,
    max_priority: Optional[int] = None,
    release_day: Optional[int] = None,
    due_day: Optional[int] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> List[OrderDetails]:
    """List production orders with flexible filtering options.

    Parameters:
        status: Filter by status ('planned', 'in_progress', etc.).
        product_id: Filter by product (e.g. 'PRD-001').
        product_family: Filter by family ('motor_control_panel', etc.).
        min_priority: Minimum priority threshold (1-5, where 5 is highest).
        max_priority: Maximum priority threshold.
        release_day: Exact release day.
        due_day: Exact due day.
        repository: Optional custom repository instance.

    Returns:
        List of matching OrderDetails objects.
    """
    repo = _resolve_repo(repository)
    orders = repo.get_production_orders()

    results: List[OrderDetails] = []
    for o in orders:
        if status and o.status != status:
            continue
        if product_id and o.product_id != product_id:
            continue
        if product_family and o.product_family != product_family:
            continue
        if min_priority is not None and o.priority < min_priority:
            continue
        if max_priority is not None and o.priority > max_priority:
            continue
        if release_day is not None and o.release_day != release_day:
            continue
        if due_day is not None and o.due_day != due_day:
            continue

        results.append(
            OrderDetails(
                order_id=o.order_id,
                product_id=o.product_id,
                product_family=o.product_family,
                quantity=o.quantity,
                priority=o.priority,
                release_day=o.release_day,
                due_day=o.due_day,
                status=o.status,
                completed_quantity=o.completed_quantity,
                customer_region=o.customer_region,
            )
        )
    return results


# ==============================================================================
# D. Product and Material Information Tools
# ==============================================================================

def get_product_details(
    product_id: str, repository: Optional[FactoryDataRepository] = None
) -> ProductDetails:
    """Retrieve specifications, lot sizing, and routing stages for a finished product.

    Parameters:
        product_id: Product identifier (e.g. 'PRD-001', 'PRD-002', 'PRD-003').
        repository: Optional custom repository instance.

    Returns:
        ProductDetails object.

    Raises:
        EntityNotFoundError: If product_id does not exist.
    """
    if not product_id or not product_id.strip():
        raise ToolValidationError("product_id cannot be empty.")
    product_id = product_id.strip()

    repo = _resolve_repo(repository)
    p = repo.get_product(product_id)
    if p is None:
        raise EntityNotFoundError(f"Product '{product_id}' not found.")

    stages = [s.strip() for s in p.route_stages.split("|") if s.strip()]
    return ProductDetails(
        product_id=p.product_id,
        product_name=p.product_name,
        product_family=p.product_family,
        route_stages=stages,
        standard_lot_size=p.standard_lot_size,
        unit=p.unit,
        notes=p.notes,
    )


def get_product_bom(
    product_id: str, repository: Optional[FactoryDataRepository] = None
) -> BOMDetails:
    """Retrieve complete Bill of Materials (BOM) for a product, enriched with material info.

    Parameters:
        product_id: Product identifier.
        repository: Optional custom repository instance.

    Returns:
        BOMDetails containing list of BOM items, required quantities, and material lead times.

    Raises:
        EntityNotFoundError: If product_id is not in catalog.
    """
    if not product_id or not product_id.strip():
        raise ToolValidationError("product_id cannot be empty.")
    product_id = product_id.strip()

    repo = _resolve_repo(repository)
    p = repo.get_product(product_id)
    if p is None:
        raise EntityNotFoundError(f"Product '{product_id}' not found.")

    bom_lines = repo.get_bom_for_product(product_id)
    materials = {m.material_id: m for m in repo.get_materials()}

    items: List[BOMItemDetails] = []
    for line in bom_lines:
        mat = materials.get(line.material_id)
        mat_name = mat.material_name if mat else line.material_id
        uom = mat.unit_of_measure if mat else "units"
        lead_time = mat.nominal_lead_time_working_days if mat else 0
        supp = mat.supplier_id if mat else "UNKNOWN"

        items.append(
            BOMItemDetails(
                bom_id=line.bom_id,
                material_id=line.material_id,
                material_name=mat_name,
                unit_of_measure=uom,
                quantity_per_finished_unit=line.quantity_per_finished_unit,
                nominal_lead_time_days=lead_time,
                supplier_id=supp,
            )
        )

    return BOMDetails(
        product_id=p.product_id,
        product_name=p.product_name,
        product_family=p.product_family,
        items=items,
    )


def get_material_inventory(
    material_id: str, repository: Optional[FactoryDataRepository] = None
) -> MaterialInventoryDetails:
    """Retrieve stock levels for a raw material, distinguishing available, reserved, and safety stock.

    Parameters:
        material_id: Material identifier (e.g. 'MAT-001' to 'MAT-012').
        repository: Optional custom repository instance.

    Returns:
        MaterialInventoryDetails with breakdown of available, reserved, free, and safety stock.

    Raises:
        EntityNotFoundError: If material_id does not exist.
    """
    if not material_id or not material_id.strip():
        raise ToolValidationError("material_id cannot be empty.")
    material_id = material_id.strip()

    repo = _resolve_repo(repository)
    mat = repo.get_material(material_id)
    if mat is None:
        raise EntityNotFoundError(f"Material '{material_id}' not found in material master.")

    inv = repo.get_inventory_for_material(material_id)
    if inv is None:
        raise EntityNotFoundError(f"No inventory record found for material '{material_id}'.")

    is_below_safety = inv.free_quantity < inv.safety_stock_quantity

    return MaterialInventoryDetails(
        material_id=mat.material_id,
        material_name=mat.material_name,
        unit_of_measure=mat.unit_of_measure,
        available_quantity=inv.available_quantity,
        reserved_quantity=inv.reserved_quantity,
        free_quantity=inv.free_quantity,
        safety_stock_quantity=inv.safety_stock_quantity,
        is_below_safety_stock=is_below_safety,
        warehouse_id=inv.warehouse_id,
        nominal_lead_time_days=mat.nominal_lead_time_working_days,
        supplier_id=mat.supplier_id,
    )


def list_materials(
    supplier_id: Optional[str] = None,
    unit_of_measure: Optional[str] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> List[MaterialSummary]:
    """List materials with stock level summaries and optional filtering.

    Parameters:
        supplier_id: Filter by supplier ID (e.g. 'SUP-001').
        unit_of_measure: Filter by UOM ('kg', 'sheet', 'pack').
        repository: Optional custom repository instance.

    Returns:
        List of MaterialSummary objects.
    """
    repo = _resolve_repo(repository)
    materials = repo.get_materials()
    inventory_map = {i.material_id: i for i in repo.get_inventory()}

    results: List[MaterialSummary] = []
    for m in materials:
        if supplier_id and m.supplier_id != supplier_id:
            continue
        if unit_of_measure and m.unit_of_measure != unit_of_measure:
            continue

        inv = inventory_map.get(m.material_id)
        avail = inv.available_quantity if inv else 0.0
        res = inv.reserved_quantity if inv else 0.0
        free = inv.free_quantity if inv else 0.0
        safety = inv.safety_stock_quantity if inv else 0.0

        results.append(
            MaterialSummary(
                material_id=m.material_id,
                material_name=m.material_name,
                unit_of_measure=m.unit_of_measure,
                available_quantity=avail,
                reserved_quantity=res,
                free_quantity=free,
                safety_stock_quantity=safety,
                supplier_id=m.supplier_id,
            )
        )
    return results


# ==============================================================================
# E. Routing and Capacity Information Tools
# ==============================================================================

def get_routing_details(
    product_id: str, repository: Optional[FactoryDataRepository] = None
) -> List[RoutingStepDetails]:
    """Retrieve operational route steps, eligible machines, and process times for a product.

    Parameters:
        product_id: Product identifier.
        repository: Optional custom repository instance.

    Returns:
        List of RoutingStepDetails ordered by operation sequence (1, 2, 3, 4).

    Raises:
        EntityNotFoundError: If product_id does not exist.
    """
    if not product_id or not product_id.strip():
        raise ToolValidationError("product_id cannot be empty.")
    product_id = product_id.strip()

    repo = _resolve_repo(repository)
    p = repo.get_product(product_id)
    if p is None:
        raise EntityNotFoundError(f"Product '{product_id}' not found.")

    routes = repo.get_routing_for_product(product_id)
    return [
        RoutingStepDetails(
            routing_id=r.routing_id,
            product_id=r.product_id,
            sequence=r.sequence,
            production_stage=r.production_stage,
            eligible_machine_ids=r.eligible_machines_list,
            processing_hours_per_unit=r.processing_hours_per_unit,
            setup_hours=r.setup_hours,
            parallel_operation_allowed=r.parallel_operation_allowed,
        )
        for r in routes
    ]


def find_eligible_machines(
    product_id: str,
    stage: Optional[str] = None,
    sequence: Optional[int] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> List[EligibleMachineSummary]:
    """Find all machines eligible to process operations for a product.

    Parameters:
        product_id: Product identifier.
        stage: Optional stage filter ('cutting_preparation', 'fabrication_machining', etc.).
        sequence: Optional operation sequence filter (1, 2, 3, 4).
        repository: Optional custom repository instance.

    Returns:
        List of EligibleMachineSummary containing machine name, stage, and process parameters.

    Raises:
        EntityNotFoundError: If product_id does not exist.
    """
    if not product_id or not product_id.strip():
        raise ToolValidationError("product_id cannot be empty.")
    product_id = product_id.strip()

    repo = _resolve_repo(repository)
    p = repo.get_product(product_id)
    if p is None:
        raise EntityNotFoundError(f"Product '{product_id}' not found.")

    routes = repo.get_routing_for_product(product_id)
    machines_map = {m.machine_id: m for m in repo.get_machines()}

    results: List[EligibleMachineSummary] = []
    for r in routes:
        if stage and r.production_stage != stage:
            continue
        if sequence is not None and r.sequence != sequence:
            continue

        for mid in r.eligible_machines_list:
            mach = machines_map.get(mid)
            name = mach.machine_name if mach else mid
            m_stage = mach.production_stage if mach else r.production_stage
            avail = (mach.status == "available") if mach else False

            results.append(
                EligibleMachineSummary(
                    machine_id=mid,
                    machine_name=name,
                    production_stage=m_stage,
                    is_available=avail,
                    setup_hours=r.setup_hours,
                    processing_hours_per_unit=r.processing_hours_per_unit,
                )
            )
    return results


def find_affected_orders(
    disruption_id: str, repository: Optional[FactoryDataRepository] = None
) -> AffectedOrdersReport:
    """Identify which planned production orders are impacted by a disruption event.

    Cross-references disruption characteristics against routing, BOM, and inventory:
    - machine_breakdown: Identifies orders requiring that machine during or after the breakdown.
    - material_shortage: Identifies orders requiring that material where inventory is withheld.
    - demand_surge: Identifies orders subject to surge conditions across the planning horizon.

    Parameters:
        disruption_id: Disruption identifier.
        repository: Optional custom repository instance.

    Returns:
        AffectedOrdersReport detailing all affected orders with specific impact reasons.

    Raises:
        EntityNotFoundError: If disruption_id does not exist.
    """
    if not disruption_id or not disruption_id.strip():
        raise ToolValidationError("disruption_id cannot be empty.")
    disruption_id = disruption_id.strip()

    repo = _resolve_repo(repository)
    event = repo.get_disruption(disruption_id)
    if event is None:
        raise EntityNotFoundError(f"Disruption with ID '{disruption_id}' not found.")

    orders = repo.get_production_orders()
    routings = repo.get_routing()
    bom = repo.get_bom()
    inventory_map = {i.material_id: i for i in repo.get_inventory()}

    impacted_orders: List[OrderImpactSummary] = []
    affected_product_ids: Set[str] = set()

    if event.disruption_type == "machine_breakdown" and event.affected_machine_id:
        target_machine = event.affected_machine_id
        # Products requiring this machine
        for r in routings:
            if target_machine in r.eligible_machines_list:
                affected_product_ids.add(r.product_id)

        for o in orders:
            if o.product_id in affected_product_ids:
                # Order requires this machine
                impacted_orders.append(
                    OrderImpactSummary(
                        order_id=o.order_id,
                        product_id=o.product_id,
                        product_family=o.product_family,
                        quantity=o.quantity,
                        priority=o.priority,
                        release_day=o.release_day,
                        due_day=o.due_day,
                        impact_reason=(
                            f"Order requires production stage on machine {target_machine}, "
                            f"which is broken down from Day {event.start_day} to Day {event.end_day}."
                        ),
                        affected_resource=target_machine,
                        severity=event.severity,
                    )
                )

    elif event.disruption_type == "material_shortage" and event.affected_material_id:
        target_material = event.affected_material_id
        bom_usage = {b.product_id: b.quantity_per_finished_unit for b in bom if b.material_id == target_material}
        affected_product_ids.update(bom_usage.keys())

        inv = inventory_map.get(target_material)
        free_stock = inv.free_quantity if inv else 0.0

        for o in orders:
            if o.product_id in affected_product_ids:
                qty_needed = o.quantity * bom_usage[o.product_id]
                impacted_orders.append(
                    OrderImpactSummary(
                        order_id=o.order_id,
                        product_id=o.product_id,
                        product_family=o.product_family,
                        quantity=o.quantity,
                        priority=o.priority,
                        release_day=o.release_day,
                        due_day=o.due_day,
                        impact_reason=(
                            f"Order requires {qty_needed:.1f} {inv.unit_of_measure if inv else 'units'} of {target_material}. "
                            f"Material supply has {event.withheld_quantity:.1f} withheld from Day {event.start_day} to Day {event.end_day} "
                            f"(current net free inventory: {free_stock:.1f})."
                        ),
                        affected_resource=target_material,
                        severity=event.severity,
                    )
                )

    elif event.disruption_type == "demand_surge":
        # Demand surge impacts planning horizon delivery commitments
        surge_pct = event.demand_surge_fraction * 100.0
        for o in orders:
            affected_product_ids.add(o.product_id)
            impacted_orders.append(
                OrderImpactSummary(
                    order_id=o.order_id,
                    product_id=o.product_id,
                    product_family=o.product_family,
                    quantity=o.quantity,
                    priority=o.priority,
                    release_day=o.release_day,
                    due_day=o.due_day,
                    impact_reason=(
                        f"Factory demand surge of +{surge_pct:.0f}% on Day {event.start_day} stresses capacity "
                        f"and increases delivery risk for planned order (due Day {o.due_day})."
                    ),
                    affected_resource=f"Demand Surge (+{surge_pct:.0f}%)",
                    severity=event.severity,
                )
            )

    summary_text = (
        f"Disruption {event.disruption_id} ({event.disruption_type}, severity: {event.severity}) "
        f"impacts {len(impacted_orders)} out of {len(orders)} total orders "
        f"across {len(affected_product_ids)} products."
    )

    return AffectedOrdersReport(
        disruption_id=event.disruption_id,
        disruption_type=event.disruption_type,
        scenario=event.scenario,
        severity=event.severity,
        affected_orders=impacted_orders,
        total_affected_orders=len(impacted_orders),
        affected_product_ids=sorted(affected_product_ids),
        summary=summary_text,
    )


def check_alternate_capacity(
    machine_id: str,
    disruption_id: Optional[str] = None,
    repository: Optional[FactoryDataRepository] = None,
) -> AlternateCapacityReport:
    """Analyze alternative machine capacity when a primary machine is disrupted or constrained.

    Distinguishes strictly between:
    1. Machine Eligibility (can the machine physically execute the route stage?).
    2. Machine Availability (is the alternate marked 'available' and free from disruption?).
    3. Estimated Capacity (nominal shift hours vs horizon working limits).

    Parameters:
        machine_id: Primary machine identifier to evaluate alternatives for.
        disruption_id: Optional disruption ID to check if alternatives are also disrupted.
        repository: Optional custom repository instance.

    Returns:
        AlternateCapacityReport with alternate machines, availability status, and explicit limitations.

    Raises:
        EntityNotFoundError: If machine_id does not exist.
    """
    if not machine_id or not machine_id.strip():
        raise ToolValidationError("machine_id cannot be empty.")
    machine_id = machine_id.strip()

    repo = _resolve_repo(repository)
    primary = repo.get_machine(machine_id)
    if primary is None:
        raise EntityNotFoundError(f"Machine with ID '{machine_id}' not found.")

    all_machines = repo.get_machines()
    routings = repo.get_routing()
    disruptions = repo.get_disruptions()

    # Find machines in the same production stage
    same_stage_machines = [
        m for m in all_machines if m.production_stage == primary.production_stage and m.machine_id != primary.machine_id
    ]

    # Active disruptions affecting any machine
    active_machine_disruptions: Dict[str, str] = {}
    if disruption_id:
        d = repo.get_disruption(disruption_id)
        if d and d.affected_machine_id:
            active_machine_disruptions[d.affected_machine_id] = d.disruption_id
    else:
        for d in disruptions:
            if d.disruption_type == "machine_breakdown" and d.affected_machine_id:
                active_machine_disruptions[d.affected_machine_id] = d.disruption_id

    # Check primary machine status
    primary_disrupted = machine_id in active_machine_disruptions
    primary_status_desc = "disrupted_breakdown" if primary_disrupted else primary.status

    alternates: List[AlternateMachineCapacity] = []
    has_available_alternate = False

    for alt in same_stage_machines:
        # 1. Eligibility Check: Check if alt is listed in routing for this stage
        is_eligible = any(
            alt.machine_id in r.eligible_machines_list
            for r in routings
            if r.production_stage == primary.production_stage
        )

        # 2. Availability Check: Is it marked 'available' in master data and NOT disrupted?
        alt_disruption = active_machine_disruptions.get(alt.machine_id)
        is_available = (alt.status == "available") and (alt_disruption is None)

        if is_eligible and is_available:
            has_available_alternate = True

        status_notes = (
            f"Eligible for {alt.production_stage}. "
            + (f"Currently disrupted by {alt_disruption}." if alt_disruption else "Available for scheduling.")
        )

        alternates.append(
            AlternateMachineCapacity(
                machine_id=alt.machine_id,
                machine_name=alt.machine_name,
                production_stage=alt.production_stage,
                is_eligible=is_eligible,
                is_available=is_available,
                estimated_daily_capacity_hours=alt.nominal_daily_capacity_hours,
                estimated_horizon_capacity_hours=alt.total_horizon_capacity_hours,
                current_disruption=alt_disruption,
                status_notes=status_notes,
            )
        )

    data_limitations_note = (
        "Capacity estimates reflect static master data (16 hours/day over a 5-day horizon = 80 working hours). "
        "The datasets do not include dynamic shift logs, operator skills, real-time buffer states, or scheduled maintenance. "
        "Exact remaining available hours under current WIP load requires scheduling engine evaluation."
    )

    if not alternates:
        summary_text = (
            f"Machine {primary.machine_id} ({primary.production_stage}) has NO alternate machines in the factory. "
            "It represents a single point of failure."
        )
    elif has_available_alternate:
        eligible_avail = [a.machine_id for a in alternates if a.is_eligible and a.is_available]
        summary_text = (
            f"Machine {primary.machine_id} has {len(eligible_avail)} eligible and available alternate(s): "
            f"{', '.join(eligible_avail)}. Each offers up to {primary.nominal_daily_capacity_hours}h/day nominal capacity."
        )
    else:
        summary_text = (
            f"Machine {primary.machine_id} has {len(alternates)} machine(s) in stage '{primary.production_stage}', "
            "but none are currently eligible and available."
        )

    return AlternateCapacityReport(
        primary_machine_id=primary.machine_id,
        primary_machine_name=primary.machine_name,
        production_stage=primary.production_stage,
        primary_machine_status=primary_status_desc,
        alternate_machines=alternates,
        has_available_alternate=has_available_alternate,
        data_limitations=data_limitations_note,
        summary=summary_text,
    )
