"""Experimental graph of text, code and image items with similarity search.

Each item becomes a node with an embedding. Edges connect similar nodes, and PageRank calculates
the importance of a node. Image items need the CLIP model and Pillow.
"""

import base64
import logging
from io import BytesIO
from dataclasses import dataclass, field
from typing import Any
from enum import Enum

import numpy as np
import networkx as nx

from .embeddings import EmbeddingManager, embedding_dimension
from .pagerank_numpy import compute_pagerank
from .similarity import cosine_similarity

logger = logging.getLogger(__name__)


class ModalityType(Enum):
    """Type of the content of a node."""

    TEXT = "text"
    CODE = "code"
    IMAGE = "image"


@dataclass
class MultiModalNode:
    """Node with the content, embedding and importance of one item."""

    node_id: str
    modality: ModalityType
    content: str | bytes  # bytes for images
    embedding: np.ndarray
    importance: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_text(content: str | bytes) -> str:
    return content if isinstance(content, str) else content.decode("utf-8", errors="replace")


def _as_bytes(content: str | bytes) -> bytes:
    return content if isinstance(content, bytes) else content.encode("utf-8")


class MultiModalCompressor:
    """Store text, code and image items of projects and search them by similarity.

    The data is kept in memory. Similarity is only defined between embeddings of the same size, so
    the text, code and image models must produce embeddings of the same size to be used together.
    """

    def __init__(
        self,
        use_clip_for_images: bool = True,
        use_codebert_for_code: bool = False,
    ):
        """Load the embedding models.

        Args:
            use_clip_for_images: Load CLIP. Without it, image items are skipped
            use_codebert_for_code: Use CodeBERT for code instead of the text model
        """
        embedding_manager = EmbeddingManager()

        self.text_encoder = embedding_manager.get_text_embedder()

        if use_codebert_for_code:
            self.code_encoder = embedding_manager.get_code_embedder()
        else:
            self.code_encoder = self.text_encoder

        self.image_encoder = None
        if use_clip_for_images:
            try:
                self.image_encoder = embedding_manager.get_image_embedder()
            except Exception as e:
                logger.warning("Images are not supported because CLIP is not available: %s", e)

        self.nodes: dict[str, MultiModalNode] = {}
        self.graphs: dict[str, nx.Graph] = {}

        self.embedding_dim = embedding_dimension(self.text_encoder)

    def _encode_text(self, text: str) -> np.ndarray:
        """Return the embedding of a text."""
        return self.text_encoder.encode([text], show_progress_bar=False)[0]

    def _encode_code(self, code: str) -> np.ndarray:
        """Return the embedding of source code."""
        return self.code_encoder.encode([code], show_progress_bar=False)[0]

    def _encode_image(self, image_data: bytes) -> np.ndarray | None:
        """Return the CLIP embedding of an image.

        Args:
            image_data: Content of an image file, such as PNG or JPEG

        Returns:
            The embedding, or None if CLIP is not available or the image cannot be read
        """
        if self.image_encoder is None:
            logger.warning("The image model is not available")
            return None

        try:
            from PIL import Image

            image = Image.open(BytesIO(image_data))

            embedding = self.image_encoder.encode([image], show_progress_bar=False)[0]
            return embedding
        except Exception as e:
            logger.warning("The image cannot be encoded: %s", e)
            return None

    @staticmethod
    def _similarity(first: np.ndarray, second: np.ndarray) -> float:
        """Return the cosine similarity, or 0 if the models have different vector sizes."""
        if len(first) != len(second):
            return 0.0
        return float(cosine_similarity([first], [second])[0][0])

    def ingest_mixed_content(
        self,
        content_items: list[dict] | str,
        project_id: str | list[dict],
        similarity_threshold: float = 0.70,
    ) -> dict:
        """Build the graph of a project from text, code and image items.

        An earlier version of the project is replaced.

        The first two arguments can be passed in either order.

        Args:
            content_items: List of dicts with:
                - 'type': 'text', 'code' or 'image'. Other types are treated as text
                - 'content': str for text and code, bytes for images
                - 'path': Path of an image, instead of 'content'
                - 'metadata': Optional metadata
            project_id: Unique ID of the project
            similarity_threshold: Similarity above which two nodes are connected

        Returns:
            Dictionary with the number of nodes by type and the number of edges

        Example:
            content_items = [
                {'type': 'text', 'content': 'README content...', 'metadata': {'file': 'README.md'}},
                {'type': 'code', 'content': 'def train()...', 'metadata': {'file': 'train.py'}},
                {'type': 'image', 'content': b'...png bytes...', 'metadata': {'file': 'diagram.png'}},
            ]
        """
        if isinstance(content_items, str) and isinstance(project_id, list):
            content_items, project_id = project_id, content_items

        if not isinstance(content_items, list) or not isinstance(project_id, str):
            raise ValueError("content_items must be a list and project_id must be a string")

        logger.info("Ingesting mixed content for project: %s", project_id)

        nodes = []

        for i, item in enumerate(content_items):
            content_type = item.get("type", "text")
            content = item.get("content", "")
            metadata = item.get("metadata", {})

            embedding: np.ndarray | None
            if content_type == "text":
                modality = ModalityType.TEXT
                embedding = self._encode_text(content)
            elif content_type == "code":
                modality = ModalityType.CODE
                embedding = self._encode_code(content)
            elif content_type == "image":
                modality = ModalityType.IMAGE
                if not content and item.get("path"):
                    with open(item["path"], "rb") as image_file:
                        content = image_file.read()
                embedding = self._encode_image(content)
                if embedding is None:
                    logger.warning(
                        "Image %s of project %s is skipped because it cannot be encoded",
                        i,
                        project_id,
                    )
                    continue
            else:
                logger.warning("Unknown content type %r is treated as text", content_type)
                modality = ModalityType.TEXT
                embedding = self._encode_text(str(content))

            node = MultiModalNode(
                node_id=f"{project_id}_n{i}",
                modality=modality,
                content=content,
                embedding=embedding,
                metadata=metadata,
            )

            nodes.append(node)

        self.remove_project(project_id)
        self.nodes.update((node.node_id, node) for node in nodes)
        graph = nx.Graph()

        for i, node_i in enumerate(nodes):
            graph.add_node(node_i.node_id, modality=node_i.modality.value)

            for j in range(i + 1, len(nodes)):
                node_j = nodes[j]
                similarity = self._similarity(node_i.embedding, node_j.embedding)

                if similarity > similarity_threshold:
                    graph.add_edge(
                        node_i.node_id,
                        node_j.node_id,
                        weight=float(similarity),
                        connection_type=f"{node_i.modality.value}-{node_j.modality.value}",
                    )

        if len(graph.nodes) > 0:
            pagerank = compute_pagerank(graph)
            for node_id, score in pagerank.items():
                if node_id in self.nodes:
                    self.nodes[node_id].importance = score

        self.graphs[project_id] = graph

        edge_types: dict[str, int] = {}
        for _u, _v, data in graph.edges(data=True):
            conn_type = data.get("connection_type", "unknown")
            edge_types[conn_type] = edge_types.get(conn_type, 0) + 1

        stats = {
            "project_id": project_id,
            "total_nodes": len(nodes),
            "nodes_by_modality": {
                "text": sum(1 for n in nodes if n.modality == ModalityType.TEXT),
                "code": sum(1 for n in nodes if n.modality == ModalityType.CODE),
                "image": sum(1 for n in nodes if n.modality == ModalityType.IMAGE),
            },
            "graph_edges": graph.number_of_edges(),
            "cross_modal_connections": edge_types,
        }

        logger.info(
            "Created multimodal graph for %s with %s nodes and %s edges",
            project_id,
            stats["total_nodes"],
            stats["graph_edges"],
        )

        return stats

    def remove_project(self, project_id: str) -> None:
        """Remove the graph and the nodes of a project. An unknown project is ignored."""
        for node_id in self.graphs.pop(project_id, ()):
            self.nodes.pop(node_id, None)

    def search_cross_modal(
        self,
        query: str | bytes,
        query_type: str = "text",
        project_id: str | None = None,
        top_k: int = 5,
        filter_modality: str | None = None,
    ) -> list[tuple[str, float, str]]:
        """Search the nodes by similarity to a query.

        Args:
            query: Text or code, or the bytes of an image
            query_type: 'text', 'code' or 'image'. Other types are treated as text
            project_id: Search only this project
            top_k: Maximum number of results
            filter_modality: Return only nodes of this type

        Returns:
            List of (node_id, score, modality) tuples with the most similar node first

        Example:
            # Find the documentation of a function.
            search_cross_modal("def train_model():", query_type='code', filter_modality='text')
        """
        query_embedding: np.ndarray | None
        if query_type == "image":
            query_embedding = self._encode_image(_as_bytes(query))
            if query_embedding is None:
                return []
        elif query_type == "code":
            query_embedding = self._encode_code(_as_text(query))
        else:
            if query_type != "text":
                logger.warning("Unknown query type %r is treated as text", query_type)
            query_embedding = self._encode_text(_as_text(query))

        project_nodes = self.graphs.get(project_id, ()) if project_id else None
        candidates = []
        for node_id, node in self.nodes.items():
            if project_nodes is not None and node_id not in project_nodes:
                continue

            if filter_modality and node.modality.value != filter_modality:
                continue

            if len(query_embedding) != len(node.embedding):
                continue
            similarity = self._similarity(query_embedding, node.embedding)

            candidates.append((node_id, float(similarity), node.modality.value))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def get_node_content(self, node_id: str) -> dict:
        """Return the content, type, importance and metadata of a node.

        The content of an image is encoded as base64. An unknown ID returns a dictionary with the
        key "error".
        """
        node = self.nodes.get(node_id)
        if not node:
            return {"error": f"Node {node_id} not found"}

        result: dict[str, Any] = {
            "node_id": node_id,
            "modality": node.modality.value,
            "importance": node.importance,
            "metadata": node.metadata,
        }

        if node.modality == ModalityType.IMAGE:
            result["content"] = base64.b64encode(_as_bytes(node.content)).decode("utf-8")
            result["content_type"] = "base64"
        else:
            result["content"] = node.content
            result["content_type"] = "text"

        return result

    def generate_multimodal_summary(self, project_id: str) -> str:
        """Return a text with the most important nodes of each type in a project.

        The text also lists the strongest connections between nodes of different types.
        """
        graph = self.graphs.get(project_id)
        if not graph:
            return f"Project {project_id} not found"

        project_nodes = [(nid, self.nodes[nid]) for nid in graph.nodes()]

        text_nodes = [(nid, n) for nid, n in project_nodes if n.modality == ModalityType.TEXT]
        code_nodes = [(nid, n) for nid, n in project_nodes if n.modality == ModalityType.CODE]
        image_nodes = [(nid, n) for nid, n in project_nodes if n.modality == ModalityType.IMAGE]

        lines = []
        lines.append(f"=== MULTI-MODAL PROJECT: {project_id} ===")
        lines.append(f"Total items: {len(project_nodes)}")
        lines.append("")

        if text_nodes:
            lines.append(f"TEXT DOCUMENTS ({len(text_nodes)}):")
            text_nodes.sort(key=lambda x: x[1].importance, reverse=True)
            for nid, node in text_nodes[:3]:
                preview = _as_text(node.content)[:80].replace("\n", " ")
                lines.append(f"  {nid}: {preview}... (importance: {node.importance:.3f})")
            if len(text_nodes) > 3:
                lines.append(f"  ... and {len(text_nodes) - 3} more")
            lines.append("")

        if code_nodes:
            lines.append(f"CODE FILES ({len(code_nodes)}):")
            code_nodes.sort(key=lambda x: x[1].importance, reverse=True)
            for nid, node in code_nodes[:3]:
                file_name = node.metadata.get("file", "unknown")
                preview = _as_text(node.content)[:60].replace("\n", " ")
                lines.append(
                    f"  {nid} ({file_name}): {preview}... (importance: {node.importance:.3f})"
                )
            if len(code_nodes) > 3:
                lines.append(f"  ... and {len(code_nodes) - 3} more")
            lines.append("")

        if image_nodes:
            lines.append(f"IMAGES ({len(image_nodes)}):")
            image_nodes.sort(key=lambda x: x[1].importance, reverse=True)
            for nid, node in image_nodes[:3]:
                file_name = node.metadata.get("file", "unknown")
                size_kb = len(node.content) / 1024
                lines.append(
                    f"  {nid} ({file_name}): {size_kb:.1f}KB (importance: {node.importance:.3f})"
                )
            if len(image_nodes) > 3:
                lines.append(f"  ... and {len(image_nodes) - 3} more")
            lines.append("")

        cross_modal = []
        for u, v, data in graph.edges(data=True):
            conn_type = data.get("connection_type", "")
            if "-" in conn_type and conn_type.split("-")[0] != conn_type.split("-")[1]:
                cross_modal.append((u, v, data["weight"]))

        if cross_modal:
            cross_modal.sort(key=lambda x: x[2], reverse=True)
            lines.append("STRONGEST CONNECTIONS BETWEEN DIFFERENT TYPES:")
            for u, v, weight in cross_modal[:5]:
                u_mod = self.nodes[u].modality.value
                v_mod = self.nodes[v].modality.value
                lines.append(f"  {u} ({u_mod}) <-> {v} ({v_mod}): {weight:.3f}")

        return "\n".join(lines)
