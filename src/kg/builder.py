"""NetworkX Knowledge Graph constructor from factory datasets."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Set
import networkx as nx

from src.data.repository import FactoryDataRepository
from src.kg.models import GraphBuildMetadata


def build_factory_knowledge_graph(repository: FactoryDataRepository) -> nx.DiGraph:
    """Build a directed Knowledge Graph connecting all factory entities and operations.

    Node Types:
        - Machine: 6 machine resources with stage and capacity attributes.
        - Product: 3 finished catalog products.
        - Material: 12 raw materials and components.
        - Supplier: 4 primary suppliers linked to materials.
        - ProductionOrder: 25 make-to-stock planned orders.
        - Operation: Routing operations (RT-xxx-x) and order operation steps (ORD-xxx-xx).
        - Disruption: 180 scenario disruption events.

    Edge Relationships:
        - ORDER_FOR_PRODUCT (ProductionOrder -> Product)
        - PRODUCT_REQUIRES_MATERIAL (Product -> Material)
        - ORDER_HAS_OPERATION (ProductionOrder -> Operation)
        - PRODUCT_HAS_OPERATION (Product -> Operation)
        - OPERATION_REQUIRES_MACHINE (Operation -> Machine)
        - MATERIAL_SUPPLIED_BY (Material -> Supplier)
        - DISRUPTION_AFFECTS_MACHINE (Disruption -> Machine)
        - DISRUPTION_AFFECTS_MATERIAL (Disruption -> Material)
    """
    G = nx.DiGraph()
    factory_cfg = repository.get_factory_config()

    # 1. Machines
    for m in repository.get_machines():
        G.add_node(
            m.machine_id,
            entity_type="Machine",
            name=m.machine_name,
            stage=m.production_stage,
            nominal_daily_capacity_hours=m.nominal_daily_capacity_hours,
            shifts_per_working_day=m.shifts_per_working_day,
            status=m.status,
            source="machines.csv",
        )

    # 2. Products
    for p in repository.get_products():
        G.add_node(
            p.product_id,
            entity_type="Product",
            name=p.product_name,
            family=p.product_family,
            standard_lot_size=p.standard_lot_size,
            unit=p.unit,
            source="products.csv",
        )

    # 3. Materials & Suppliers
    seen_suppliers: Set[str] = set()
    for mat in repository.get_materials():
        G.add_node(
            mat.material_id,
            entity_type="Material",
            name=mat.material_name,
            unit_of_measure=mat.unit_of_measure,
            nominal_lead_time_days=mat.nominal_lead_time_working_days,
            supplier_id=mat.supplier_id,
            source="materials.csv",
        )
        if mat.supplier_id not in seen_suppliers:
            G.add_node(
                mat.supplier_id,
                entity_type="Supplier",
                name=f"Supplier {mat.supplier_id}",
                source="materials.csv",
            )
            seen_suppliers.add(mat.supplier_id)

        G.add_edge(
            mat.material_id,
            mat.supplier_id,
            relationship="MATERIAL_SUPPLIED_BY",
            lead_time_days=mat.nominal_lead_time_working_days,
        )

    # 4. BOM (Product -> Material)
    for b in repository.get_bom():
        G.add_edge(
            b.product_id,
            b.material_id,
            relationship="PRODUCT_REQUIRES_MATERIAL",
            bom_id=b.bom_id,
            quantity_per_finished_unit=b.quantity_per_finished_unit,
        )

    # 5. Routing Operations (Product -> Operation -> Machine)
    for r in repository.get_routing():
        op_id = r.routing_id
        G.add_node(
            op_id,
            entity_type="Operation",
            operation_category="RoutingOperation",
            product_id=r.product_id,
            sequence=r.sequence,
            stage=r.production_stage,
            processing_hours_per_unit=r.processing_hours_per_unit,
            setup_hours=r.setup_hours,
            parallel_operation_allowed=r.parallel_operation_allowed,
            source="routing.csv",
        )
        G.add_edge(
            r.product_id,
            op_id,
            relationship="PRODUCT_HAS_OPERATION",
            sequence=r.sequence,
            stage=r.production_stage,
        )
        for m_id in r.eligible_machines_list:
            G.add_edge(
                op_id,
                m_id,
                relationship="OPERATION_REQUIRES_MACHINE",
                eligible=True,
                setup_hours=r.setup_hours,
                processing_hours_per_unit=r.processing_hours_per_unit,
            )

    # 6. Production Orders & Order Operations
    for o in repository.get_production_orders():
        G.add_node(
            o.order_id,
            entity_type="ProductionOrder",
            product_id=o.product_id,
            product_family=o.product_family,
            quantity=o.quantity,
            priority=o.priority,
            release_day=o.release_day,
            due_day=o.due_day,
            status=o.status,
            customer_region=o.customer_region or "",
            source="production_orders.csv",
        )
        G.add_edge(
            o.order_id,
            o.product_id,
            relationship="ORDER_FOR_PRODUCT",
            quantity=o.quantity,
            due_day=o.due_day,
        )

        # Connect order to individual operational steps
        for r in repository.get_routing_for_product(o.product_id):
            order_op_id = f"{o.order_id}-{r.sequence:02d}"
            G.add_node(
                order_op_id,
                entity_type="Operation",
                operation_category="OrderOperation",
                order_id=o.order_id,
                routing_id=r.routing_id,
                product_id=o.product_id,
                sequence=r.sequence,
                stage=r.production_stage,
                required_processing_hours=round(o.quantity * r.processing_hours_per_unit, 2),
                setup_hours=r.setup_hours,
                source="derived:order+routing",
            )
            G.add_edge(
                o.order_id,
                order_op_id,
                relationship="ORDER_HAS_OPERATION",
                sequence=r.sequence,
                stage=r.production_stage,
            )
            for m_id in r.eligible_machines_list:
                G.add_edge(
                    order_op_id,
                    m_id,
                    relationship="OPERATION_REQUIRES_MACHINE",
                    eligible=True,
                )

    # 7. Disruptions
    for d in repository.get_disruptions():
        G.add_node(
            d.disruption_id,
            entity_type="Disruption",
            scenario=d.scenario,
            disruption_type=d.disruption_type,
            affected_machine_id=d.affected_machine_id or "",
            affected_material_id=d.affected_material_id or "",
            start_day=d.start_day,
            end_day=d.end_day,
            duration_days=d.duration_days,
            withheld_quantity=d.withheld_quantity,
            demand_surge_fraction=d.demand_surge_fraction,
            severity=d.severity,
            description=d.description,
            source="disruptions.csv",
        )
        if d.affected_machine_id:
            G.add_edge(
                d.disruption_id,
                d.affected_machine_id,
                relationship="DISRUPTION_AFFECTS_MACHINE",
                start_day=d.start_day,
                end_day=d.end_day,
                severity=d.severity,
            )
        if d.affected_material_id:
            G.add_edge(
                d.disruption_id,
                d.affected_material_id,
                relationship="DISRUPTION_AFFECTS_MATERIAL",
                start_day=d.start_day,
                end_day=d.end_day,
                withheld_quantity=d.withheld_quantity,
                severity=d.severity,
            )

    # Store Graph-level Metadata
    G.graph["factory_id"] = factory_cfg.factory_id
    G.graph["built_at"] = datetime.now(timezone.utc).isoformat()
    G.graph["source_dataset_path"] = str(repository.dataset_path)

    return G


def extract_graph_metadata(G: nx.DiGraph) -> GraphBuildMetadata:
    """Extract summary statistics and entity/relationship counts from a Knowledge Graph."""
    entity_counts: Dict[str, int] = {}
    for _, data in G.nodes(data=True):
        etype = data.get("entity_type", "Unknown")
        entity_counts[etype] = entity_counts.get(etype, 0) + 1

    rel_counts: Dict[str, int] = {}
    for _, _, data in G.edges(data=True):
        rel = data.get("relationship", "Unknown")
        rel_counts[rel] = rel_counts.get(rel, 0) + 1

    return GraphBuildMetadata(
        built_at=G.graph.get("built_at", datetime.now(timezone.utc).isoformat()),
        source_dataset_path=G.graph.get("source_dataset_path", ""),
        factory_id=G.graph.get("factory_id", "IN-ELEC-01"),
        node_count=G.number_of_nodes(),
        edge_count=G.number_of_edges(),
        entity_counts=entity_counts,
        relationship_counts=rel_counts,
    )
