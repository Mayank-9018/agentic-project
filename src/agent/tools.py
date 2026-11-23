"""Declarative tool definitions and signatures for the Gemini scheduling agent."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from src.aps.models import APSInput
from src.data.repository import FactoryDataRepository


class FactoryAgentTools:
    """Provides structured tool interfaces for factory data inspection and APS invocation."""

    def __init__(self, repository: FactoryDataRepository):
        self.repository = repository

    def inspect_inventory(self, material_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Tool: Query stock levels, safety stocks, and reservations for materials."""
        items = self.repository.get_inventory()
        if material_id:
            items = [i for i in items if i.material_id == material_id]
        return [i.model_dump() for i in items]

    def inspect_machine_status(self, machine_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Tool: Query machine status, capacity, and operational stages."""
        machines = self.repository.get_machines()
        if machine_id:
            machines = [m for m in machines if m.machine_id == machine_id]
        return [m.model_dump() for m in machines]

    def inspect_orders(self, product_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Tool: Query active production orders, priorities, and deadlines."""
        orders = self.repository.get_production_orders()
        if product_id:
            orders = [o for o in orders if o.product_id == product_id]
        return [o.model_dump() for o in orders]

    def inspect_bom(self, product_id: str) -> List[Dict[str, Any]]:
        """Tool: Query Bill of Materials for a specific product."""
        items = self.repository.get_bom_for_product(product_id)
        return [b.model_dump() for b in items]

    def inspect_routing(self, product_id: str) -> List[Dict[str, Any]]:
        """Tool: Query route stages and eligible machine alternatives for a product."""
        routes = self.repository.get_routing_for_product(product_id)
        return [r.model_dump() for r in routes]
