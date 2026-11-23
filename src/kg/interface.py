"""Knowledge Graph interface and placeholders using NetworkX."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Set
from src.data.repository import FactoryDataRepository


class KnowledgeGraphInterface(Protocol):
    """Interface for querying structural relationships in factory entities."""

    def build_graph(self, repository: FactoryDataRepository) -> None:
        """Construct knowledge graph from factory repository."""
        ...

    def get_affected_orders_for_machine(self, machine_id: str) -> List[str]:
        """Find orders dependent on a given machine."""
        ...

    def get_affected_orders_for_material(self, material_id: str) -> List[str]:
        """Find orders dependent on a given raw material."""
        ...

    def get_substitute_machines(self, machine_id: str, stage: str) -> List[str]:
        """Find alternate machines capable of executing the stage."""
        ...


class NetworkXKnowledgeGraphPlaceholder:
    """NetworkX knowledge graph placeholder providing factory topological queries."""

    def __init__(self, repository: Optional[FactoryDataRepository] = None):
        self.repository = repository
        self._is_built = False

    def build_graph(self, repository: FactoryDataRepository) -> None:
        """Construct graph relations (placeholder for full construction in Milestone 2/3)."""
        self.repository = repository
        self._is_built = True

    def get_affected_orders_for_machine(self, machine_id: str) -> List[str]:
        if not self.repository:
            return []
        routings = self.repository.get_routing()
        affected_products = {
            r.product_id for r in routings if machine_id in r.eligible_machines_list
        }
        orders = self.repository.get_production_orders()
        return [o.order_id for o in orders if o.product_id in affected_products]

    def get_affected_orders_for_material(self, material_id: str) -> List[str]:
        if not self.repository:
            return []
        bom = self.repository.get_bom()
        affected_products = {b.product_id for b in bom if b.material_id == material_id}
        orders = self.repository.get_production_orders()
        return [o.order_id for o in orders if o.product_id in affected_products]

    def get_substitute_machines(self, machine_id: str, stage: str) -> List[str]:
        if not self.repository:
            return []
        machines = self.repository.get_machines()
        return [
            m.machine_id
            for m in machines
            if m.production_stage == stage and m.machine_id != machine_id and m.status == "available"
        ]
