"""High-level Knowledge Graph manager handling construction, persistence, and queries."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import networkx as nx

from src.config import get_settings
from src.data.repository import FactoryDataRepository
from src.kg.builder import build_factory_knowledge_graph, extract_graph_metadata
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
from src.tools.exceptions import ToolError


class FactoryKnowledgeGraph:
    """Manages local NetworkX Knowledge Graph lifecycle, storage, and queries."""

    def __init__(
        self,
        repository: Optional[FactoryDataRepository] = None,
        persist_path: Optional[Path] = None,
    ):
        self.repository = repository
        settings = get_settings()
        self.persist_path = persist_path or settings.kg_persist_path
        self._graph: Optional[nx.DiGraph] = None
        self._query_engine: Optional[KnowledgeGraphQueryEngine] = None
        self._metadata: Optional[GraphBuildMetadata] = None

    @property
    def graph(self) -> nx.DiGraph:
        """Return the active NetworkX graph, building or loading if needed."""
        if self._graph is None:
            # Attempt to load from disk first
            if not self.load():
                self.build()
        return self._graph  # type: ignore

    @property
    def query_engine(self) -> KnowledgeGraphQueryEngine:
        """Return the active query engine."""
        if self._query_engine is None or self._graph is None:
            self._query_engine = KnowledgeGraphQueryEngine(self.graph)
        return self._query_engine

    def build(
        self,
        repository: Optional[FactoryDataRepository] = None,
        force_rebuild: bool = False,
    ) -> GraphBuildMetadata:
        """Construct Knowledge Graph from factory master data and disruptions."""
        if self._graph is not None and not force_rebuild:
            if self._metadata is None:
                self._metadata = extract_graph_metadata(self._graph)
            return self._metadata

        repo = repository or self.repository
        if repo is None:
            dataset_path = get_settings().resolve_dataset_path()
            repo = FactoryDataRepository(dataset_path)

        self.repository = repo
        self._graph = build_factory_knowledge_graph(repo)
        self._metadata = extract_graph_metadata(self._graph)
        self._query_engine = KnowledgeGraphQueryEngine(self._graph)
        return self._metadata

    def save(
        self,
        path: Optional[Path] = None,
        format: str = "json",
    ) -> Path:
        """Persist the Knowledge Graph to disk in JSON or GraphML format.

        Parameters:
            path: Optional destination file path.
            format: 'json' (default) or 'graphml'.
        """
        target_path = Path(path or self.persist_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        g = self.graph

        if format.lower() == "graphml":
            # GraphML requires strings/primitives for all attributes
            nx.write_graphml(g, target_path)
        else:
            # Structured JSON Node-Link format with metadata
            meta = extract_graph_metadata(g)
            data = nx.node_link_data(g)
            payload = {
                "metadata": meta.model_dump(),
                "graph_data": data,
            }
            with target_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

        return target_path

    def load(
        self,
        path: Optional[Path] = None,
        format: Optional[str] = None,
    ) -> bool:
        """Load Knowledge Graph from local file. Returns True if successful."""
        target_path = Path(path or self.persist_path)
        if not target_path.exists() or not target_path.is_file():
            return False

        detected_format = format or ("graphml" if target_path.suffix == ".graphml" else "json")
        try:
            if detected_format.lower() == "graphml":
                self._graph = nx.read_graphml(target_path)
                self._metadata = extract_graph_metadata(self._graph)
            else:
                with target_path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                if "graph_data" in payload:
                    self._graph = nx.node_link_graph(payload["graph_data"])
                    if "metadata" in payload:
                        self._metadata = GraphBuildMetadata(**payload["metadata"])
                    else:
                        self._metadata = extract_graph_metadata(self._graph)
                else:
                    self._graph = nx.node_link_graph(payload)
                    self._metadata = extract_graph_metadata(self._graph)

            self._query_engine = KnowledgeGraphQueryEngine(self._graph)
            return True
        except Exception:
            return False

    def status(self) -> GraphStatusReport:
        """Return the current build, persistence, and scale status of the graph."""
        is_built = self._graph is not None
        target_path = Path(self.persist_path)
        is_persisted = target_path.exists() and target_path.is_file()

        if is_built:
            meta = self._metadata or extract_graph_metadata(self._graph)
            node_count = self._graph.number_of_nodes()
            edge_count = self._graph.number_of_edges()
        elif is_persisted:
            # Probe metadata from file
            success = self.load()
            if success and self._graph:
                meta = self._metadata
                node_count = self._graph.number_of_nodes()
                edge_count = self._graph.number_of_edges()
                is_built = True
            else:
                meta = None
                node_count = 0
                edge_count = 0
        else:
            meta = None
            node_count = 0
            edge_count = 0

        return GraphStatusReport(
            is_built=is_built,
            is_persisted=is_persisted,
            graph_path=str(target_path) if is_persisted else None,
            node_count=node_count,
            edge_count=edge_count,
            metadata=meta,
        )

    # --------------------------------------------------------------------------
    # Query Delegation
    # --------------------------------------------------------------------------
    def query_machine_impact(self, machine_id: str) -> MachineImpactResult:
        return self.query_engine.query_machine_impact(machine_id)

    def query_material_dependencies(self, material_id: str) -> MaterialDependencyResult:
        return self.query_engine.query_material_dependencies(material_id)

    def query_product_dependencies(self, product_id: str) -> ProductDependencyResult:
        return self.query_engine.query_product_dependencies(product_id)

    def query_order_dependencies(self, order_id: str) -> OrderDependencyResult:
        return self.query_engine.query_order_dependencies(order_id)

    def query_disruption_impact(self, disruption_id: str) -> DisruptionImpactResult:
        return self.query_engine.query_disruption_impact(disruption_id)

    def query_alternate_machines(self, machine_id: str) -> AlternateMachinesResult:
        return self.query_engine.query_alternate_machines(machine_id)


_default_kg: Optional[FactoryKnowledgeGraph] = None


def get_knowledge_graph(
    repository: Optional[FactoryDataRepository] = None,
    persist_path: Optional[Path] = None,
) -> FactoryKnowledgeGraph:
    """Return a singleton instance of FactoryKnowledgeGraph."""
    global _default_kg
    if _default_kg is None:
        _default_kg = FactoryKnowledgeGraph(repository=repository, persist_path=persist_path)
    return _default_kg


def set_knowledge_graph(kg: Optional[FactoryKnowledgeGraph]) -> None:
    """Reset the singleton instance (useful for test isolation)."""
    global _default_kg
    _default_kg = kg
