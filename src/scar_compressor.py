"""Compress embeddings and rank search results with small neural networks.

The methods are adapted from SCAR (arXiv:2511.14063v1). The networks start with random weights.
Train them with training_utils.py, or load trained weights, before you rely on the results.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import embedding_dimension
from .node_identity import extract_file_id_from_node
from .similarity import cosine_similarity

_UNTRAINED_WARNING_EMITTED = False
logger = logging.getLogger(__name__)


@dataclass
class CompressionStats:
    """Sizes and quality of an embedding compression."""

    original_dim: int
    compressed_dim: int
    compression_ratio: float
    reconstruction_loss: float
    semantic_preservation: float  # From 0 to 1. A higher value is better.


class LearnableSemanticCompressor(nn.Module):
    """Network that reduces the dimension of embeddings.

    Two parallel branches produce the compressed embedding (Equation 3 of the paper). A third
    network reconstructs the original. It is needed only for training.
    """

    def __init__(
        self,
        input_dim: int = 384,
        compressed_dim: int = 96,
        hidden_dim: int = 256,
    ):
        """Create the network with random weights.

        Args:
            input_dim: Dimension of the embeddings, such as 384 for all-MiniLM-L6-v2
            compressed_dim: Dimension of the compressed embeddings
            hidden_dim: Dimension of the hidden layers
        """
        super().__init__()

        self.input_dim = input_dim
        self.compressed_dim = compressed_dim
        self.compression_ratio = input_dim / compressed_dim

        self.compress_branch1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, compressed_dim),
        )

        self.compress_branch2 = nn.Sequential(
            nn.Linear(input_dim, compressed_dim),
        )

        # Used only for training
        self.reconstruct = nn.Sequential(
            nn.Linear(compressed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(
        self, embeddings: torch.Tensor, return_reconstruction: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compress embeddings and optionally reconstruct them.

        Args:
            embeddings: Embeddings [N, input_dim]
            return_reconstruction: Whether to return the reconstructed embeddings for the loss

        Returns:
            Compressed embeddings [N, compressed_dim], and the reconstructed embeddings or None
        """
        branch1 = self.compress_branch1(embeddings)
        branch2 = self.compress_branch2(embeddings)
        compressed = branch1 + branch2

        if return_reconstruction:
            reconstructed = self.reconstruct(compressed)
            return compressed, reconstructed

        return compressed, None

    def compute_preservation_loss(
        self, original: torch.Tensor, reconstructed: torch.Tensor
    ) -> torch.Tensor:
        """Return the mean squared difference of the original and reconstructed embeddings."""
        return F.mse_loss(reconstructed, original)

    def compress_batch(self, embeddings: np.ndarray) -> np.ndarray:
        """Compress the embeddings [N, input_dim] in a NumPy array."""
        self.eval()
        with torch.no_grad():
            embeddings_tensor = torch.from_numpy(embeddings).float()
            compressed, _ = self.forward(embeddings_tensor, return_reconstruction=False)
            return compressed.numpy()


class SemanticAlignmentModule(nn.Module):
    """Network that compares the embeddings of nodes and queries.

    An optional projection transforms the node embedding before the comparison.
    """

    def __init__(self, embedding_dim: int = 384):
        """Create the network with random weights."""
        super().__init__()
        self.embedding_dim = embedding_dim

        self.alignment_projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(
        self,
        source_embedding: torch.Tensor,
        target_embedding: torch.Tensor,
        use_projection: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return the alignment loss and metrics for two embeddings or two batches of them.

        Args:
            source_embedding: Embedding of a node [embedding_dim] or a batch [N, embedding_dim]
            target_embedding: Embedding of the query, or a batch, in the same shape
            use_projection: Whether to apply the projection

        Returns:
            Mean squared difference, and a dictionary with the mean similarities and distance
        """
        if use_projection:
            source_projected = self.alignment_projection(source_embedding)
        else:
            source_projected = source_embedding

        alignment_loss = F.mse_loss(source_projected, target_embedding)

        with torch.no_grad():
            cosine_sim_original = (
                F.cosine_similarity(source_embedding, target_embedding, dim=-1).mean().item()
            )

            if use_projection:
                cosine_sim_projected = (
                    F.cosine_similarity(source_projected, target_embedding, dim=-1).mean().item()
                )
            else:
                cosine_sim_projected = cosine_sim_original

            l2_distance = torch.norm(source_projected - target_embedding, dim=-1).mean().item()

        metrics = {
            "cosine_similarity_original": cosine_sim_original,
            "cosine_similarity_projected": cosine_sim_projected,
            "l2_distance": l2_distance,
            "alignment_loss": alignment_loss.item(),
        }

        return alignment_loss, metrics

    def compute_alignment_score(
        self,
        source_embeddings: np.ndarray,
        query_embedding: np.ndarray,
        use_projection: bool = False,
    ) -> np.ndarray:
        """Return the cosine similarity of each node with a query.

        Args:
            source_embeddings: Embeddings of the nodes [N, embedding_dim]
            query_embedding: Embedding of the query [embedding_dim]
            use_projection: Whether to apply the projection to the nodes

        Returns:
            One value for each node [N]. A higher value means a better match.
        """
        self.eval()
        with torch.no_grad():
            source_tensor = torch.from_numpy(source_embeddings).float()
            query_tensor = torch.from_numpy(query_embedding).float()

            query_batch = query_tensor.unsqueeze(0).expand(source_tensor.shape[0], -1)

            if use_projection:
                source_projected = self.alignment_projection(source_tensor)
            else:
                source_projected = source_tensor

            cosine_scores = F.cosine_similarity(source_projected, query_batch)

            return cosine_scores.numpy()


class SCAREnhancedCompressor:
    """Adds embedding compression and alignment scores to a SemanticCompressor."""

    def __init__(
        self,
        base_compressor,
        use_learnable_compression: bool = True,
        use_alignment_guidance: bool = True,
        compression_ratio: float = 4.0,
        compressed_dim: Optional[int] = None,
    ):
        """Create the networks for the embedding dimension of the compressor.

        Args:
            base_compressor: SemanticCompressor that holds the documents
            use_learnable_compression: Whether to create the compression network
            use_alignment_guidance: Whether to create the alignment network
            compression_ratio: Factor by which the dimension of the embeddings is reduced
            compressed_dim: Dimension of the compressed embeddings, used instead of the factor

        Raises:
            ValueError: If ``compressed_dim`` is not between 1 and the embedding dimension
        """
        self.base_compressor = base_compressor
        self.use_learnable_compression = use_learnable_compression
        self.use_alignment_guidance = use_alignment_guidance

        embedding_dim = embedding_dimension(base_compressor.model)
        if compressed_dim is None:
            compressed_dim = int(embedding_dim / compression_ratio)
        elif not 1 <= compressed_dim <= embedding_dim:
            raise ValueError(
                f"The compressed dimension must be between 1 and {embedding_dim}, "
                f"got {compressed_dim}"
            )

        if use_learnable_compression:
            self.learnable_compressor = LearnableSemanticCompressor(
                input_dim=embedding_dim,
                compressed_dim=compressed_dim,
            )
            logger.info(
                "SCAR compresses embeddings from %d to %d dimensions", embedding_dim, compressed_dim
            )
            # New weights are random, so this is a random projection until weights that
            # training_utils.py produced are loaded with load_state_dict.
            global _UNTRAINED_WARNING_EMITTED
            if not _UNTRAINED_WARNING_EMITTED:
                logger.warning(
                    "SCAR uses untrained random weights. Train the compressor with "
                    "training_utils.py before you rely on its results."
                )
                _UNTRAINED_WARNING_EMITTED = True

        if use_alignment_guidance:
            self.alignment_module = SemanticAlignmentModule(embedding_dim=embedding_dim)

    def compress_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Compress the embeddings [N, D], or return them unchanged if compression is off."""
        if not self.use_learnable_compression:
            return embeddings

        return self.learnable_compressor.compress_batch(embeddings)

    def search_with_alignment(
        self,
        query: str,
        file_id: Optional[str] = None,
        top_k: int = 5,
        alignment_weight: float = 0.5,
    ) -> List[Tuple[str, float]]:
        """Search by cosine similarity and alignment score.

        Args:
            query: Search query
            file_id: Optional document to search
            top_k: Maximum number of results
            alignment_weight: Weight of the alignment score from 0 (only cosine similarity) to
                1 (only alignment score)

        Returns:
            Pairs of node ID and score from 0 to 1, best first

        Raises:
            ValueError: If alignment_weight is not between 0 and 1
        """
        if not 0.0 <= alignment_weight <= 1.0:
            raise ValueError(
                f"alignment_weight must be between 0.0 and 1.0, got {alignment_weight}"
            )

        query_embedding = self.base_compressor.model.encode([query])[0]

        candidates = []
        for node_id, node in self.base_compressor.chunks.items():
            # Node IDs of other documents can start with the same text, so compare the file ID.
            if file_id and extract_file_id_from_node(node_id) != file_id:
                continue

            cosine_sim = cosine_similarity([query_embedding], [node.embedding])[0][0]

            if self.use_alignment_guidance:
                alignment_score = self.alignment_module.compute_alignment_score(
                    source_embeddings=node.embedding.reshape(1, -1),
                    query_embedding=query_embedding,
                    use_projection=True,
                )[0]
            else:
                alignment_score = cosine_sim

            # Both values are between -1 and 1. Map them to the range from 0 to 1.
            combined_raw = (1 - alignment_weight) * cosine_sim + alignment_weight * alignment_score
            combined_score = (combined_raw + 1.0) / 2.0
            combined_score = float(np.clip(combined_score, 0.0, 1.0))

            candidates.append((node_id, combined_score))

        candidates.sort(key=lambda x: x[1], reverse=True)

        return candidates[:top_k]

    def adaptive_modulate(
        self, query: str, file_id: str, top_k: int = 3, alignment_threshold: float = 0.7
    ) -> str:
        """Return the best matches of a query, with more detail for higher scores.

        Nodes with a score of at least alignment_threshold are returned as RAW, nodes with a
        score of at least 0.5 as STRUCTURE, and all others as ABSTRACT.

        Args:
            query: Search query
            file_id: Document to search
            top_k: Maximum number of nodes
            alignment_threshold: Lowest score for RAW
        """
        results = self.search_with_alignment(
            query=query,
            file_id=file_id,
            top_k=top_k,
            alignment_weight=0.5,
        )

        from .semantic_compressor import FidelityLevel

        output_lines = []
        output_lines.append("=== SCAR ADAPTIVE MODULATION ===")
        output_lines.append(f"Query: {query}")
        output_lines.append(f"Retrieved {len(results)} nodes with adaptive fidelity\n")

        for node_id, score in results:
            if score >= alignment_threshold:
                fidelity = FidelityLevel.RAW
            elif score >= 0.5:
                fidelity = FidelityLevel.STRUCTURE
            else:
                fidelity = FidelityLevel.ABSTRACT

            content = self.base_compressor.modulate_region(
                node_ids=[node_id], fidelity_level=fidelity
            )

            output_lines.append(f"Alignment score: {score:.3f}, fidelity: {fidelity.name}")
            output_lines.append(content)
            output_lines.append("")

        return "\n".join(output_lines)

    def get_compression_stats(self) -> Dict:
        """Return which networks are active and the dimensions of the compression."""
        stats = {
            "learnable_compression_enabled": self.use_learnable_compression,
            "alignment_guidance_enabled": self.use_alignment_guidance,
        }

        if self.use_learnable_compression:
            stats["compression_ratio"] = self.learnable_compressor.compression_ratio
            stats["input_dim"] = self.learnable_compressor.input_dim
            stats["compressed_dim"] = self.learnable_compressor.compressed_dim

        return stats
