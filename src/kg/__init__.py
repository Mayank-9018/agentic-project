"""Knowledge Graph module utilizing NetworkX for factory topological modeling."""
from src.kg.builder import build_factory_knowledge_graph, extract_graph_metadata
from src.kg.manager import (
    FactoryKnowledgeGraph,
    get_knowledge_graph,
    set_knowledge_graph,
)
from src.kg.models import (
    AlternateMachinesResult,
    DisruptionImpactResult,
    GraphBuildMetadata,
    GraphStatusReport,
    MachineImpactResult,
    MaterialDependencyResult,
    OrderDependencyResult,
    ProductDependencyResult,
)
from src.kg.query import KnowledgeGraphQueryEngine

__all__ = [
    "FactoryKnowledgeGraph",
    "get_knowledge_graph",
    "set_knowledge_graph",
    "build_factory_knowledge_graph",
    "extract_graph_metadata",
    "KnowledgeGraphQueryEngine",
    # Models
    "GraphBuildMetadata",
    "GraphStatusReport",
    "MachineImpactResult",
    "MaterialDependencyResult",
    "ProductDependencyResult",
    "OrderDependencyResult",
    "DisruptionImpactResult",
    "AlternateMachinesResult",
]
