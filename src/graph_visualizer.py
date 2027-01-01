"""Render the semantic graph of a document as text, JSON, HTML or GraphML."""

import json
import logging
from dataclasses import dataclass
from typing import Optional

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """Options of the visualization. ``layout`` has no effect."""

    max_nodes: int = 50
    min_importance: float = 0.0
    show_edge_weights: bool = True
    highlight_skeleton: bool = True  # Mark the listed nodes with a star
    layout: str = "spring"  # spring, circular, hierarchical


class GraphVisualizer:
    """
    Render and export the graphs of a compressor.
    """

    def __init__(self, compressor):
        """
        Create a visualizer.

        Args:
            compressor: SemanticCompressor instance with graphs and chunks
        """
        self.compressor = compressor
        self.config = VisualizationConfig()

    def render_ascii(self, file_id: str, config: Optional[VisualizationConfig] = None) -> str:
        """
        Return the most important nodes and their edges as text.

        Args:
            file_id: Document ID to visualize
            config: Optional visualization configuration

        Example:
            ```
            Semantic Graph: paper (10 nodes, 15 edges)

            Top Nodes by Importance:
            * paper_n0 [0.18] "Quantum computing uses qubits..."
            * paper_n3 [0.14] "Superposition enables parallel..."

            Edge Connections (top nodes):
              n0 --[0.82]--> n3
            ```
        """
        config = config or self.config

        if file_id not in self.compressor.graphs:
            raise ValueError(f"No graph found for file_id: {file_id}")

        graph = self.compressor.graphs[file_id]
        chunks = self.compressor.chunks

        nodes_with_importance = [
            (node_id, chunks[node_id].importance)
            for node_id in graph.nodes
            if node_id in chunks and chunks[node_id].importance >= config.min_importance
        ]
        nodes_with_importance.sort(key=lambda x: x[1], reverse=True)

        top_nodes = nodes_with_importance[: config.max_nodes]

        lines = []
        lines.append(
            f"Semantic Graph: {file_id} ({len(graph.nodes)} nodes, {len(graph.edges)} edges)\n"
        )

        lines.append("Top Nodes by Importance:")
        for node_id, importance in top_nodes:
            chunk = chunks[node_id]
            preview = chunk.text[:50] + "..." if len(chunk.text) > 50 else chunk.text
            preview = preview.replace("\n", " ")

            marker = "*" if config.highlight_skeleton else " "
            lines.append(f'{marker} {node_id} [{importance:.2f}] "{preview}"')

        lines.append("\nEdge Connections (top nodes):")
        top_node_ids = {node_id for node_id, _ in top_nodes[:10]}

        edge_count = 0
        for u, v, data in graph.edges(data=True):
            if u in top_node_ids or v in top_node_ids:
                weight = data.get("weight", 0.0)
                u_short = u.split("_")[-1]  # The "n0" of "paper_n0"
                v_short = v.split("_")[-1]

                if config.show_edge_weights:
                    lines.append(f"  {u_short} --[{weight:.2f}]--> {v_short}")
                else:
                    lines.append(f"  {u_short} --> {v_short}")

                edge_count += 1
                if edge_count >= 20:
                    lines.append(f"  ... ({len(graph.edges) - 20} more edges)")
                    break

        return "\n".join(lines)

    def export_json(self, file_id: str, config: Optional[VisualizationConfig] = None) -> str:
        """
        Return the graph as JSON.

        Args:
            file_id: Document ID to export
            config: Optional visualization configuration

        Example:
            ```json
            {
              "file_id": "paper",
              "nodes": [
                {
                  "id": "paper_n0",
                  "text": "Quantum computing...",
                  "importance": 0.18,
                  "tokens": 45,
                  "position": 0,
                  "entities": ["quantum"]
                }
              ],
              "edges": [
                {"source": "paper_n0", "target": "paper_n3", "weight": 0.82}
              ],
              "stats": {
                "total_nodes": 10,
                "total_edges": 15,
                "avg_importance": 0.10,
                "max_importance": 0.18,
                "min_importance": 0.02
              }
            }
            ```
        """
        config = config or self.config

        if file_id not in self.compressor.graphs:
            raise ValueError(f"No graph found for file_id: {file_id}")

        graph = self.compressor.graphs[file_id]
        chunks = self.compressor.chunks

        nodes = []
        for node_id in graph.nodes:
            if node_id not in chunks:
                continue

            chunk = chunks[node_id]
            if chunk.importance < config.min_importance:
                continue

            nodes.append(
                {
                    "id": node_id,
                    "text": chunk.text,
                    "importance": float(chunk.importance),
                    "tokens": chunk.metadata.get("tokens", 0),
                    "position": chunk.metadata.get("position", 0),
                    "entities": chunk.metadata.get("entities", []),
                }
            )

        nodes.sort(key=lambda n: n["importance"], reverse=True)

        nodes = nodes[: config.max_nodes]
        node_ids = {n["id"] for n in nodes}

        edges = []
        for u, v, data in graph.edges(data=True):
            if u in node_ids and v in node_ids:
                edges.append(
                    {
                        "source": u,
                        "target": v,
                        "weight": float(data.get("weight", 0.0)),
                    }
                )

        importance_values = [n["importance"] for n in nodes]
        avg_importance = (
            sum(importance_values) / len(importance_values) if importance_values else 0.0
        )

        result = {
            "file_id": file_id,
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "avg_importance": round(avg_importance, 4),
                "max_importance": max(importance_values) if importance_values else 0.0,
                "min_importance": min(importance_values) if importance_values else 0.0,
            },
        }

        return json.dumps(result, indent=2)

    def export_graphml(self, file_id: str, output_path: str) -> str:
        """
        Write the graph to a GraphML file, for example for Gephi or Cytoscape.

        Args:
            file_id: Document ID to export
            output_path: Path of the file

        Returns:
            Message with the path and the size of the graph
        """
        if file_id not in self.compressor.graphs:
            raise ValueError(f"No graph found for file_id: {file_id}")

        graph = self.compressor.graphs[file_id]
        chunks = self.compressor.chunks

        annotated_graph = nx.Graph()

        for node_id in graph.nodes:
            if node_id in chunks:
                chunk = chunks[node_id]
                annotated_graph.add_node(
                    node_id,
                    text=chunk.text[:200],  # Limits the size of the file
                    importance=float(chunk.importance),
                    tokens=chunk.metadata.get("tokens", 0),
                    position=chunk.metadata.get("position", 0),
                )

        for u, v, data in graph.edges(data=True):
            annotated_graph.add_edge(u, v, weight=float(data.get("weight", 0.0)))

        nx.write_graphml(annotated_graph, output_path)

        return f"Exported graph to {output_path} ({len(annotated_graph.nodes)} nodes, {len(annotated_graph.edges)} edges)"

    def visualize_html(
        self, file_id: str, output_path: str, config: Optional[VisualizationConfig] = None
    ) -> str:
        """
        Write an interactive HTML page with the graph. This needs the pyvis package.

        The color and size of a node show its importance, and the width of an edge shows the
        similarity.

        Args:
            file_id: Document ID to visualize
            output_path: Path of the file
            config: Optional visualization configuration

        Returns:
            Message with the path and the number of nodes
        """
        try:
            from pyvis.network import Network
        except ImportError:
            raise ImportError(
                "pyvis is required for HTML visualization. Install with: pip install pyvis"
            )

        config = config or self.config

        if file_id not in self.compressor.graphs:
            raise ValueError(f"No graph found for file_id: {file_id}")

        graph = self.compressor.graphs[file_id]
        chunks = self.compressor.chunks

        net = Network(
            height="750px", width="100%", notebook=False, heading=f"Semantic Graph: {file_id}"
        )
        net.barnes_hut()

        nodes_with_importance = [
            (node_id, chunks[node_id].importance)
            for node_id in graph.nodes
            if node_id in chunks and chunks[node_id].importance >= config.min_importance
        ]
        nodes_with_importance.sort(key=lambda x: x[1], reverse=True)
        top_nodes = nodes_with_importance[: config.max_nodes]
        node_ids = {node_id for node_id, _ in top_nodes}

        for node_id, importance in top_nodes:
            chunk = chunks[node_id]
            preview = chunk.text[:100] + "..." if len(chunk.text) > 100 else chunk.text

            # High importance is green, low importance is red.
            importance_normalized = min(importance * 5, 1.0)
            color = f"rgba({int(255 * (1 - importance_normalized))}, {int(255 * importance_normalized)}, 0, 0.8)"

            size = 10 + (importance * 100)

            net.add_node(
                node_id,
                label=node_id.split("_")[-1],
                title=f"{node_id}\nImportance: {importance:.3f}\n\n{preview}",
                color=color,
                size=size,
            )

        for u, v, data in graph.edges(data=True):
            if u in node_ids and v in node_ids:
                weight = data.get("weight", 0.0)
                width = 1 + (weight * 5)
                net.add_edge(u, v, value=width, title=f"Similarity: {weight:.2f}")

        net.save_graph(output_path)

        return f"Generated interactive visualization: {output_path} ({len(node_ids)} nodes)"

    def explain_compression_decision(self, file_id: str, node_id: str) -> str:
        """
        Return whether a node is in the skeleton, with its importance and its neighbors.

        Args:
            file_id: Document ID
            node_id: Node to explain

        Example:
            ```
            Node: paper_n3
            Status: [KEPT] (in skeleton)

            Reasons:
            - Importance score: 0.140 (rank 2/10, top 20%)
            - Connectivity: 5 strong edges (7 total)
            - Key entities: ['superposition', 'entanglement']
            - Token count: 42

            Top Connected Nodes:
              - paper_n0 (similarity: 0.82, importance: 0.180)
            ```
        """
        if file_id not in self.compressor.graphs:
            raise ValueError(f"No graph found for file_id: {file_id}")

        graph = self.compressor.graphs[file_id]
        chunks = self.compressor.chunks

        if node_id not in chunks or node_id not in graph:
            raise ValueError(f"Node {node_id} not found in chunks")

        chunk = chunks[node_id]

        # The selection of the skeleton itself handles equal scores and repeated passages.
        file_nodes = [(nid, chunks[nid]) for nid in graph if nid in chunks]
        _, count = self.compressor._skeleton_budget(file_id, file_nodes)
        in_skeleton = node_id in self.compressor._select_skeleton_nodes(file_nodes, count)

        lines = []
        lines.append(f"Node: {node_id}")
        status_marker = "[KEPT] (in skeleton)" if in_skeleton else "[DROPPED] (hidden in skeleton)"
        lines.append(f"Status: {status_marker}\n")

        lines.append("Reasons:")

        rank = sum(1 for _, node in file_nodes if node.importance > chunk.importance) + 1
        top_percent = max(1, round(100 * rank / len(file_nodes)))
        lines.append(
            f"- Importance score: {chunk.importance:.3f} (rank {rank}/{len(file_nodes)}, top {top_percent}%)"
        )

        edges = list(graph.edges(node_id, data=True))
        high_weight_edges = [
            e for e in edges if e[2].get("weight", 0) > self.compressor.similarity_threshold
        ]
        lines.append(f"- Connectivity: {len(high_weight_edges)} strong edges ({len(edges)} total)")

        entities = chunk.metadata.get("entities", [])
        if entities:
            lines.append(f"- Key entities: {entities}")

        tokens = chunk.metadata.get("tokens", 0)
        lines.append(f"- Token count: {tokens}")

        if edges:
            lines.append("\nTop Connected Nodes:")
            sorted_edges = sorted(edges, key=lambda e: e[2].get("weight", 0), reverse=True)
            for u, v, data in sorted_edges[:5]:
                other = v if u == node_id else u
                weight = data.get("weight", 0.0)
                other_importance = chunks[other].importance if other in chunks else 0.0
                lines.append(
                    f"  - {other} (similarity: {weight:.2f}, importance: {other_importance:.3f})"
                )

        return "\n".join(lines)
