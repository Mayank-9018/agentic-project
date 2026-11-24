"""Unified tool registry exposing Operational, Knowledge Graph, and RAG tools to the agent."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from src.kg import get_knowledge_graph
from src.rag.tools import (
    retrieve_disruption_guidance,
    retrieve_machine_procedures,
    retrieve_planning_documents,
)
from src.tools.factory_tools import (
    check_alternate_capacity,
    find_affected_orders,
    get_disruption_details,
    get_machine_details,
    get_machine_status,
    get_material_inventory,
    get_product_bom,
    get_product_details,
    get_production_order,
    get_routing_details,
    list_disruptions,
    list_machines,
    list_materials,
    list_production_orders,
)

logger = logging.getLogger(__name__)


class AgentToolRegistry:
    """Manages the catalog of executable tools available to the LangGraph agent.

    Integrates:
    - Operational factory tools (ground-truth CSV data).
    - Knowledge Graph topological queries (NetworkX).
    - RAG semantic retrieval (local ChromaDB).
    """

    def __init__(self) -> None:
        self._tools: Dict[str, Callable[..., Any]] = {}
        self._tool_descriptions: Dict[str, str] = {}
        self._register_all_tools()

    def _register_all_tools(self) -> None:
        # 1. Operational Factory Tools
        self.register(
            "get_disruption_details",
            lambda disruption_id: get_disruption_details(disruption_id).model_dump(),
            "Retrieve details for a specific disruption ID (scenario, severity, affected machine/material, duration).",
        )
        self.register(
            "find_affected_orders",
            lambda disruption_id: find_affected_orders(disruption_id).model_dump(),
            "Identify all production orders directly or indirectly affected by a disruption event.",
        )
        self.register(
            "get_machine_status",
            lambda machine_id, disruption_id=None: get_machine_status(machine_id, disruption_id).model_dump(),
            "Get the current operational status and active disruption impact for a machine.",
        )
        self.register(
            "get_machine_details",
            lambda machine_id: get_machine_details(machine_id).model_dump(),
            "Retrieve specifications, stage, and capacity parameters for a machine.",
        )
        self.register(
            "check_alternate_capacity",
            lambda machine_id: check_alternate_capacity(machine_id).model_dump(),
            "Check available alternate machines and backup routing capacity for a machine.",
        )
        self.register(
            "get_material_inventory",
            lambda material_id: get_material_inventory(material_id).model_dump(),
            "Get current stock, reserved stock, available quantity, and safety stock for a material.",
        )
        self.register(
            "get_product_bom",
            lambda product_id: [b.model_dump() for b in get_product_bom(product_id)],
            "Retrieve the complete Bill of Materials (BOM) components required for a product.",
        )
        self.register(
            "get_routing_details",
            lambda product_id: get_routing_details(product_id).model_dump(),
            "Retrieve production routing steps, stages, processing hours, and eligible machines for a product.",
        )
        self.register(
            "get_production_order",
            lambda order_id: get_production_order(order_id).model_dump(),
            "Retrieve order priority, planned quantity, due date, and status for a production order.",
        )

        # 2. Knowledge Graph Topological Tools
        self.register(
            "kg_disruption_impact",
            lambda disruption_id: get_knowledge_graph().query_disruption_impact(disruption_id).model_dump(),
            "Trace multi-hop topological disruption propagation paths and order explanations via the Knowledge Graph.",
        )
        self.register(
            "kg_machine_impact",
            lambda machine_id: get_knowledge_graph().query_machine_impact(machine_id).model_dump(),
            "Trace topological downstream routing operations, products, and orders affected by a machine.",
        )
        self.register(
            "kg_material_dependencies",
            lambda material_id: get_knowledge_graph().query_material_dependencies(material_id).model_dump(),
            "Trace BOM dependencies, supplier sourcing, and downstream order demand for a material.",
        )

        # 3. RAG Retrieval Tools
        self.register(
            "rag_retrieve_procedures",
            lambda machine_id, query=None: retrieve_machine_procedures(machine_id, query=query).model_dump(),
            "Retrieve operational procedures, manuals, and recovery guidelines from the vector database for a machine.",
        )
        self.register(
            "rag_retrieve_disruption_guidance",
            lambda disruption_type, query=None: retrieve_disruption_guidance(disruption_type, query=query).model_dump(),
            "Retrieve escalation policies and mitigation protocols from the vector database for a disruption category.",
        )
        self.register(
            "rag_retrieve_planning_policies",
            lambda query: retrieve_planning_documents(query).model_dump(),
            "Retrieve factory production rescheduling governance and dispatch rule policies from the vector database.",
        )

    def register(self, name: str, func: Callable[..., Any], description: str) -> None:
        """Register a tool in the catalog."""
        self._tools[name] = func
        self._tool_descriptions[name] = description

    def get_tool(self, name: str) -> Optional[Callable[..., Any]]:
        """Get the callable function for a registered tool."""
        return self._tools.get(name)

    def execute_tool(self, name: str, **kwargs: Any) -> Any:
        """Execute a registered tool by name with arguments."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered in AgentToolRegistry.")
        return self._tools[name](**kwargs)

    def list_tools(self) -> List[Dict[str, str]]:
        """List all registered tools and their descriptions."""
        return [{"name": k, "description": v} for k, v in self._tool_descriptions.items()]


_REGISTRY: Optional[AgentToolRegistry] = None


def get_agent_tool_registry() -> AgentToolRegistry:
    """Singleton getter for the unified agent tool registry."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = AgentToolRegistry()
    return _REGISTRY
