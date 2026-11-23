"""Knowledge Graph query engine for factory impact, dependency, and topological analysis."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
import networkx as nx

from src.kg.models import (
    AlternateMachinesResult,
    DisruptionImpactResult,
    MachineImpactResult,
    MaterialDependencyResult,
    OrderDependencyResult,
    ProductDependencyResult,
)
from src.tools.exceptions import EntityNotFoundError, ToolValidationError


class KnowledgeGraphQueryEngine:
    """Provides high-level topological queries over the factory NetworkX graph."""

    def __init__(self, graph: nx.DiGraph):
        self.graph = graph

    def _ensure_node(self, node_id: str, expected_type: Optional[str] = None) -> Dict[str, Any]:
        """Validate node exists and optionally matches expected entity_type."""
        if not node_id or not str(node_id).strip():
            raise ToolValidationError("Entity ID cannot be empty.")
        node_id = str(node_id).strip()
        if node_id not in self.graph:
            raise EntityNotFoundError(f"Entity '{node_id}' not found in Knowledge Graph.")
        data = self.graph.nodes[node_id]
        if expected_type and data.get("entity_type") != expected_type:
            raise ToolValidationError(
                f"Entity '{node_id}' is of type '{data.get('entity_type')}', expected '{expected_type}'."
            )
        return data

    # --------------------------------------------------------------------------
    # A. Machine Impact Analysis
    # --------------------------------------------------------------------------
    def query_machine_impact(self, machine_id: str) -> MachineImpactResult:
        """Trace operations, products, and production orders impacted by a machine."""
        m_data = self._ensure_node(machine_id, "Machine")

        # 1. Incoming edges with OPERATION_REQUIRES_MACHINE
        requiring_ops: List[Dict[str, Any]] = []
        affected_product_ids: Set[str] = set()

        for u, _, edge_data in self.graph.in_edges(machine_id, data=True):
            if edge_data.get("relationship") == "OPERATION_REQUIRES_MACHINE":
                op_data = self.graph.nodes[u]
                if op_data.get("operation_category") == "RoutingOperation":
                    p_id = op_data.get("product_id")
                    if p_id:
                        affected_product_ids.add(p_id)
                    requiring_ops.append({
                        "operation_id": u,
                        "product_id": p_id,
                        "stage": op_data.get("stage"),
                        "sequence": op_data.get("sequence"),
                        "setup_hours": op_data.get("setup_hours"),
                        "run_hours_per_unit": op_data.get("processing_hours_per_unit"),
                    })

        # 2. Products
        affected_products: List[Dict[str, Any]] = []
        for p_id in sorted(affected_product_ids):
            p_data = self.graph.nodes[p_id]
            affected_products.append({
                "product_id": p_id,
                "name": p_data.get("name"),
                "family": p_data.get("family"),
            })

        # 3. Orders for those products
        affected_orders: List[Dict[str, Any]] = []
        for p_id in affected_product_ids:
            for u, _, edge_data in self.graph.in_edges(p_id, data=True):
                if edge_data.get("relationship") == "ORDER_FOR_PRODUCT":
                    o_data = self.graph.nodes[u]
                    affected_orders.append({
                        "order_id": u,
                        "product_id": p_id,
                        "quantity": o_data.get("quantity"),
                        "priority": o_data.get("priority"),
                        "due_day": o_data.get("due_day"),
                    })
        affected_orders.sort(key=lambda x: (-x["priority"], x["due_day"], x["order_id"]))

        # 4. Alternate machines for the requiring routing operations
        alternate_machines: Set[str] = set()
        for op in requiring_ops:
            op_id = op["operation_id"]
            for _, target, edge_data in self.graph.out_edges(op_id, data=True):
                if edge_data.get("relationship") == "OPERATION_REQUIRES_MACHINE" and target != machine_id:
                    alternate_machines.add(target)

        summary = (
            f"Machine {machine_id} ({m_data.get('name')}, stage: {m_data.get('stage')}) is required by "
            f"{len(requiring_ops)} routing operations across {len(affected_products)} product catalog items, "
            f"directly affecting {len(affected_orders)} planned production orders. "
            f"Eligible alternate machines for same operations: {', '.join(sorted(alternate_machines)) or 'None (Single Point of Failure)'}."
        )

        return MachineImpactResult(
            machine_id=machine_id,
            machine_name=m_data.get("name", machine_id),
            production_stage=m_data.get("stage", ""),
            nominal_daily_capacity_hours=m_data.get("nominal_daily_capacity_hours", 16.0),
            requiring_operations=requiring_ops,
            affected_products=affected_products,
            affected_orders=affected_orders,
            alternate_eligible_machines=sorted(alternate_machines),
            summary=summary,
        )

    # --------------------------------------------------------------------------
    # B. Material Dependency Analysis
    # --------------------------------------------------------------------------
    def query_material_dependencies(self, material_id: str) -> MaterialDependencyResult:
        """Trace BOM dependencies, supplier info, and orders demanding a raw material."""
        mat_data = self._ensure_node(material_id, "Material")

        # 1. Supplier
        supplier_id = mat_data.get("supplier_id", "UNKNOWN")
        lead_time = mat_data.get("nominal_lead_time_days", 0)

        # 2. Products requiring material via BOM
        dependent_products: List[Dict[str, Any]] = []
        bom_usage_per_unit: Dict[str, float] = {}

        for u, _, edge_data in self.graph.in_edges(material_id, data=True):
            if edge_data.get("relationship") == "PRODUCT_REQUIRES_MATERIAL":
                p_data = self.graph.nodes[u]
                qty = edge_data.get("quantity_per_finished_unit", 1.0)
                bom_usage_per_unit[u] = qty
                dependent_products.append({
                    "product_id": u,
                    "product_name": p_data.get("name"),
                    "product_family": p_data.get("family"),
                    "quantity_per_finished_unit": qty,
                })

        # 3. Orders for those products
        dependent_orders: List[Dict[str, Any]] = []
        total_demand = 0.0

        for p in dependent_products:
            p_id = p["product_id"]
            qty_per_unit = bom_usage_per_unit[p_id]
            for u, _, edge_data in self.graph.in_edges(p_id, data=True):
                if edge_data.get("relationship") == "ORDER_FOR_PRODUCT":
                    o_data = self.graph.nodes[u]
                    order_qty = o_data.get("quantity", 0)
                    demanded = order_qty * qty_per_unit
                    total_demand += demanded
                    dependent_orders.append({
                        "order_id": u,
                        "product_id": p_id,
                        "order_quantity": order_qty,
                        "material_demanded": round(demanded, 2),
                        "priority": o_data.get("priority"),
                        "due_day": o_data.get("due_day"),
                    })

        dependent_orders.sort(key=lambda x: (-x["priority"], x["due_day"], x["order_id"]))

        summary = (
            f"Material {material_id} ({mat_data.get('name')}) is supplied by {supplier_id} (lead time: {lead_time} days). "
            f"It is required by {len(dependent_products)} products and demanded by {len(dependent_orders)} planned orders, "
            f"representing a cumulative demand of {total_demand:.2f} {mat_data.get('unit_of_measure')}."
        )

        return MaterialDependencyResult(
            material_id=material_id,
            material_name=mat_data.get("name", material_id),
            unit_of_measure=mat_data.get("unit_of_measure", "units"),
            supplier_id=supplier_id,
            nominal_lead_time_days=lead_time,
            dependent_products=dependent_products,
            dependent_orders=dependent_orders,
            total_demanded_quantity=round(total_demand, 2),
            summary=summary,
        )

    # --------------------------------------------------------------------------
    # C. Product Dependency Analysis
    # --------------------------------------------------------------------------
    def query_product_dependencies(self, product_id: str) -> ProductDependencyResult:
        """Trace full BOM materials, sequential routing operations, and eligible machines for a product."""
        p_data = self._ensure_node(product_id, "Product")

        # 1. Required Materials (BOM)
        materials: List[Dict[str, Any]] = []
        for _, v, edge_data in self.graph.out_edges(product_id, data=True):
            if edge_data.get("relationship") == "PRODUCT_REQUIRES_MATERIAL":
                mat_node = self.graph.nodes[v]
                materials.append({
                    "material_id": v,
                    "material_name": mat_node.get("name"),
                    "quantity_per_unit": edge_data.get("quantity_per_finished_unit"),
                    "unit_of_measure": mat_node.get("unit_of_measure"),
                    "supplier_id": mat_node.get("supplier_id"),
                })

        # 2. Routing Operations & Eligible Machines
        routing_ops: List[Dict[str, Any]] = []
        machines_by_stage: Dict[str, List[str]] = {}

        for _, v, edge_data in self.graph.out_edges(product_id, data=True):
            if edge_data.get("relationship") == "PRODUCT_HAS_OPERATION":
                op_data = self.graph.nodes[v]
                stage = op_data.get("stage")
                # Machines for this operation
                eligible_machines = [
                    target for _, target, ed in self.graph.out_edges(v, data=True)
                    if ed.get("relationship") == "OPERATION_REQUIRES_MACHINE"
                ]
                machines_by_stage[stage] = sorted(eligible_machines)
                routing_ops.append({
                    "routing_id": v,
                    "sequence": op_data.get("sequence"),
                    "stage": stage,
                    "eligible_machines": sorted(eligible_machines),
                    "setup_hours": op_data.get("setup_hours"),
                    "run_hours_per_unit": op_data.get("processing_hours_per_unit"),
                })

        routing_ops.sort(key=lambda x: x["sequence"])

        # 3. Production Orders for this product
        orders: List[Dict[str, Any]] = []
        for u, _, edge_data in self.graph.in_edges(product_id, data=True):
            if edge_data.get("relationship") == "ORDER_FOR_PRODUCT":
                o_data = self.graph.nodes[u]
                orders.append({
                    "order_id": u,
                    "quantity": o_data.get("quantity"),
                    "priority": o_data.get("priority"),
                    "release_day": o_data.get("release_day"),
                    "due_day": o_data.get("due_day"),
                    "status": o_data.get("status"),
                })
        orders.sort(key=lambda x: (-x["priority"], x["due_day"]))

        summary = (
            f"Product {product_id} ({p_data.get('name')}, family: {p_data.get('family')}) requires "
            f"{len(materials)} materials and 4 routing stages. Currently scheduled across "
            f"{len(orders)} planned production orders."
        )

        return ProductDependencyResult(
            product_id=product_id,
            product_name=p_data.get("name", product_id),
            product_family=p_data.get("family", ""),
            standard_lot_size=p_data.get("standard_lot_size", 1),
            required_materials=materials,
            routing_operations=routing_ops,
            eligible_machines_by_stage=machines_by_stage,
            production_orders=orders,
            summary=summary,
        )

    # --------------------------------------------------------------------------
    # D. Order Dependency Analysis
    # --------------------------------------------------------------------------
    def query_order_dependencies(self, order_id: str) -> OrderDependencyResult:
        """Trace an order's product, specific material demand quantities, and machine requirements."""
        o_data = self._ensure_node(order_id, "ProductionOrder")
        p_id = o_data.get("product_id")
        p_data = self.graph.nodes[p_id]
        order_qty = o_data.get("quantity", 0)

        # Materials required scaled to order quantity
        materials: List[Dict[str, Any]] = []
        for _, v, edge_data in self.graph.out_edges(p_id, data=True):
            if edge_data.get("relationship") == "PRODUCT_REQUIRES_MATERIAL":
                mat_node = self.graph.nodes[v]
                qty_per_unit = edge_data.get("quantity_per_finished_unit", 1.0)
                materials.append({
                    "material_id": v,
                    "material_name": mat_node.get("name"),
                    "quantity_needed": round(order_qty * qty_per_unit, 2),
                    "unit_of_measure": mat_node.get("unit_of_measure"),
                })

        # Operations for this order
        operations: List[Dict[str, Any]] = []
        all_eligible_machines: Set[str] = set()

        for _, v, edge_data in self.graph.out_edges(order_id, data=True):
            if edge_data.get("relationship") == "ORDER_HAS_OPERATION":
                op_data = self.graph.nodes[v]
                machs = [
                    m for _, m, ed in self.graph.out_edges(v, data=True)
                    if ed.get("relationship") == "OPERATION_REQUIRES_MACHINE"
                ]
                all_eligible_machines.update(machs)
                operations.append({
                    "operation_id": v,
                    "sequence": op_data.get("sequence"),
                    "stage": op_data.get("stage"),
                    "required_processing_hours": op_data.get("required_processing_hours"),
                    "setup_hours": op_data.get("setup_hours"),
                    "eligible_machines": sorted(machs),
                })

        operations.sort(key=lambda x: x["sequence"])

        summary = (
            f"Order {order_id} requires {order_qty} units of {p_id} ({p_data.get('name')}), "
            f"demanding {len(materials)} raw materials across 4 sequential operations "
            f"(due Day {o_data.get('due_day')}, priority {o_data.get('priority')})."
        )

        return OrderDependencyResult(
            order_id=order_id,
            product_id=p_id,
            product_name=p_data.get("name", p_id),
            product_family=p_data.get("family", ""),
            quantity=order_qty,
            priority=o_data.get("priority", 1),
            release_day=o_data.get("release_day", 1),
            due_day=o_data.get("due_day", 5),
            required_materials=materials,
            routing_operations=operations,
            eligible_machines=sorted(all_eligible_machines),
            summary=summary,
        )

    # --------------------------------------------------------------------------
    # E. Disruption Impact Analysis with Multi-Hop Explanations
    # --------------------------------------------------------------------------
    def query_disruption_impact(self, disruption_id: str) -> DisruptionImpactResult:
        """Trace topological paths from a disruption to impacted machines, materials, products, and orders."""
        d_data = self._ensure_node(disruption_id, "Disruption")
        d_type = d_data.get("disruption_type")
        scenario = d_data.get("scenario")
        severity = d_data.get("severity")
        start_day = d_data.get("start_day", 1)
        end_day = d_data.get("end_day", 5)

        target_id: Optional[str] = None
        target_type: Optional[str] = None
        affected_product_ids: Set[str] = set()
        affected_orders: List[Dict[str, Any]] = []
        paths: List[str] = []
        explanations: List[str] = []

        if d_type == "machine_breakdown":
            target_id = d_data.get("affected_machine_id")
            target_type = "Machine"
            if target_id and target_id in self.graph:
                m_impact = self.query_machine_impact(target_id)
                affected_product_ids = {p["product_id"] for p in m_impact.affected_products}
                affected_orders = m_impact.affected_orders

                # Formulate multi-hop explanation paths
                for op in m_impact.requiring_operations:
                    op_id = op["operation_id"]
                    p_id = op["product_id"]
                    paths.append(f"{disruption_id} -> [DISRUPTION_AFFECTS_MACHINE] -> {target_id} <- [OPERATION_REQUIRES_MACHINE] <- {op_id} <- [PRODUCT_HAS_OPERATION] <- {p_id}")

                for o in affected_orders:
                    explanations.append(
                        f"Order {o['order_id']} ({o['product_id']}) requires machine {target_id} "
                        f"which is broken down from Day {start_day} to Day {end_day} (Severity: {severity})."
                    )

        elif d_type == "material_shortage":
            target_id = d_data.get("affected_material_id")
            target_type = "Material"
            if target_id and target_id in self.graph:
                mat_impact = self.query_material_dependencies(target_id)
                affected_product_ids = {p["product_id"] for p in mat_impact.dependent_products}
                affected_orders = mat_impact.dependent_orders
                withheld = d_data.get("withheld_quantity", 0.0)

                for p in mat_impact.dependent_products:
                    p_id = p["product_id"]
                    paths.append(f"{disruption_id} -> [DISRUPTION_AFFECTS_MATERIAL] -> {target_id} <- [PRODUCT_REQUIRES_MATERIAL] <- {p_id}")

                for o in affected_orders:
                    explanations.append(
                        f"Order {o['order_id']} ({o['product_id']}) demands {o['material_demanded']} units of {target_id}, "
                        f"which has supply withheld by {withheld} units from Day {start_day} to Day {end_day}."
                    )

        elif d_type == "demand_surge":
            # Demand surge affects market demand across all products and orders
            target_id = "All Products"
            target_type = "MarketDemand"
            surge_pct = d_data.get("demand_surge_fraction", 0.0) * 100.0

            for p_id in sorted([n for n, d in self.graph.nodes(data=True) if d.get("entity_type") == "Product"]):
                affected_product_ids.add(p_id)
                paths.append(f"{disruption_id} -> [DEMAND_SURGE +{surge_pct:.0f}%] -> {p_id}")

            for u, d in self.graph.nodes(data=True):
                if d.get("entity_type") == "ProductionOrder":
                    affected_orders.append({
                        "order_id": u,
                        "product_id": d.get("product_id"),
                        "quantity": d.get("quantity"),
                        "priority": d.get("priority"),
                        "due_day": d.get("due_day"),
                    })
                    explanations.append(
                        f"Order {u} ({d.get('product_id')}) due Day {d.get('due_day')} is impacted by +{surge_pct:.0f}% demand surge "
                        f"on Day {start_day}, causing delivery lead-time strain."
                    )
            affected_orders.sort(key=lambda x: (-x["priority"], x["due_day"]))

        products_list = [
            {"product_id": pid, "name": self.graph.nodes[pid].get("name")}
            for pid in sorted(affected_product_ids)
        ]

        summary = (
            f"Disruption {disruption_id} ({d_type}, scenario: {scenario}, severity: {severity}) "
            f"affects target {target_id} ({target_type}), propagating impact to {len(affected_product_ids)} products "
            f"and {len(affected_orders)} production orders across {len(paths)} topological relationship paths."
        )

        return DisruptionImpactResult(
            disruption_id=disruption_id,
            scenario=scenario,
            disruption_type=d_type,
            severity=severity,
            start_day=start_day,
            end_day=end_day,
            target_entity_id=target_id,
            target_entity_type=target_type,
            affected_products=products_list,
            affected_orders=affected_orders,
            relationship_paths=paths[:10],  # Return representative paths
            explanations=explanations,
            summary=summary,
        )

    # --------------------------------------------------------------------------
    # F. Alternate Resource Discovery
    # --------------------------------------------------------------------------
    def query_alternate_machines(self, machine_id: str) -> AlternateMachinesResult:
        """Find other machines that share routing operation eligibility with the target machine."""
        m_data = self._ensure_node(machine_id, "Machine")
        primary_stage = m_data.get("stage", "")

        # 1. Routing operations that require machine_id
        shared_ops: List[Dict[str, Any]] = []
        alternate_machines: Set[str] = set()

        for u, _, edge_data in self.graph.in_edges(machine_id, data=True):
            if edge_data.get("relationship") == "OPERATION_REQUIRES_MACHINE":
                op_data = self.graph.nodes[u]
                if op_data.get("operation_category") == "RoutingOperation":
                    # Look for other machines connected to this operation
                    sibling_machines = [
                        m for _, m, ed in self.graph.out_edges(u, data=True)
                        if ed.get("relationship") == "OPERATION_REQUIRES_MACHINE" and m != machine_id
                    ]
                    alternate_machines.update(sibling_machines)
                    shared_ops.append({
                        "routing_id": u,
                        "product_id": op_data.get("product_id"),
                        "sequence": op_data.get("sequence"),
                        "stage": op_data.get("stage"),
                        "alternate_machines": sorted(sibling_machines),
                    })

        disclaimer = (
            "Knowledge Graph identifies topological eligibility based on product routing. "
            "It does NOT evaluate current operational availability, breakdown states, or capacity load. "
            "Use the operational tool 'check_alternate_capacity' to evaluate availability."
        )

        if not alternate_machines:
            summary = (
                f"Machine {machine_id} ({m_data.get('name')}, stage: {primary_stage}) has NO alternate machines "
                "in routing definitions. It is a single point of failure."
            )
        else:
            summary = (
                f"Machine {machine_id} ({primary_stage}) shares routing eligibility with {len(alternate_machines)} "
                f"alternate machine(s): {', '.join(sorted(alternate_machines))}."
            )

        return AlternateMachinesResult(
            primary_machine_id=machine_id,
            primary_machine_name=m_data.get("name", machine_id),
            production_stage=primary_stage,
            eligible_alternate_machines=sorted(alternate_machines),
            shared_operations=shared_ops,
            disclaimer=disclaimer,
            summary=summary,
        )
