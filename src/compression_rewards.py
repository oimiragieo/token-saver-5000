"""Quality score of a compression, calculated from five components.

The components are schema validity, semantic preservation, fidelity adherence, graph consistency and
context growth. Each one is a number from 0.0 to 1.0, so that a low total can be traced to its
cause.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# Expected ratio of original to compressed tokens by fidelity level.
FIDELITY_TARGET_RATIOS = {
    "ABSTRACT": 20.0,
    "OUTLINE": 10.0,
    "STRUCTURE": 5.0,
    "DETAILED": 2.5,
    "RAW": 1.0,
}

# Maximum number of tokens in the output by fidelity level.
FIDELITY_TOKEN_BUDGETS = {
    "ABSTRACT": 50,
    "OUTLINE": 100,
    "STRUCTURE": 200,
    "DETAILED": 500,
    "RAW": float("inf"),
}


class RewardComponent(Enum):
    """Components of the total score."""

    SCHEMA = "schema"
    SEMANTIC = "semantic"
    FIDELITY = "fidelity"
    COMPOSITION = "composition"
    MEMORY = "memory"


@dataclass
class SchemaValidationResult:
    """Result of the input and output checks."""

    input_valid: bool = True
    input_errors: List[str] = field(default_factory=list)
    output_valid: bool = True
    output_errors: List[str] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return self.input_valid and self.output_valid

    @property
    def score(self) -> float:
        """Score from 0.0 to 1.0."""
        input_score = 1.0 if self.input_valid else 0.0
        output_score = 1.0 if self.output_valid else 0.0
        return (input_score + output_score) / 2.0


@dataclass
class SemanticPreservationResult:
    """Result of the semantic preservation checks."""

    ssim_score: float = 0.0
    embedding_similarity: float = 0.0
    structure_preservation: float = 0.0
    keyword_retention: float = 0.0

    @property
    def score(self) -> float:
        """Weighted score from 0.0 to 1.0."""
        weights = [0.35, 0.30, 0.20, 0.15]
        scores = [
            self.ssim_score,
            self.embedding_similarity,
            self.structure_preservation,
            self.keyword_retention,
        ]
        return sum(w * s for w, s in zip(weights, scores))


@dataclass
class FidelityAdherenceResult:
    """Result of the comparison with the target of the fidelity level."""

    target_fidelity: str = "BALANCED"
    achieved_ratio: float = 1.0
    target_ratio: float = 1.0
    within_budget: bool = True
    budget_utilization: float = 1.0

    @property
    def ratio_score(self) -> float:
        """Score that falls with the relative distance from the target ratio."""
        if self.target_ratio == 0:
            return 0.0
        ratio_diff = abs(self.achieved_ratio - self.target_ratio) / self.target_ratio
        return max(0.0, 1.0 - ratio_diff)

    @property
    def score(self) -> float:
        """Mean of the ratio score and the budget score."""
        budget_score = 1.0 if self.within_budget else 0.5
        return (self.ratio_score + budget_score) / 2.0


@dataclass
class CompositionIntegrityResult:
    """Result of the graph consistency checks."""

    node_consistency: bool = True
    edge_consistency: bool = True
    node_id_valid: bool = True
    graph_connected: bool = True
    orphan_nodes: int = 0

    @property
    def score(self) -> float:
        """Mean score of the checks. Each orphan node costs 0.1."""
        scores = [
            1.0 if self.node_consistency else 0.0,
            1.0 if self.edge_consistency else 0.0,
            1.0 if self.node_id_valid else 0.0,
            1.0 if self.graph_connected else 0.5,
            max(0.0, 1.0 - self.orphan_nodes * 0.1),
        ]
        return sum(scores) / len(scores)


@dataclass
class MemoryDisciplineResult:
    """Result of the context growth and memory checks."""

    context_growth_rate: float = 0.0  # New tokens / total tokens
    eviction_efficiency: float = 1.0
    peak_memory_mb: float = 0.0
    memory_budget_mb: float = 100.0

    @property
    def growth_score(self) -> float:
        """Score that falls with context growth and reaches 0.0 at 50%."""
        return max(0.0, 1.0 - self.context_growth_rate * 2)

    @property
    def memory_score(self) -> float:
        """Score that falls when more than 80% of the memory budget is used."""
        if self.memory_budget_mb == 0:
            return 0.0
        utilization = self.peak_memory_mb / self.memory_budget_mb
        return max(0.0, 1.0 - max(0, utilization - 0.8) * 5)

    @property
    def score(self) -> float:
        """Weighted score from 0.0 to 1.0."""
        return self.growth_score * 0.4 + self.eviction_efficiency * 0.3 + self.memory_score * 0.3


@dataclass
class CompressionReward:
    """Component results and weights of one compression."""

    schema: SchemaValidationResult = field(default_factory=SchemaValidationResult)
    semantic: SemanticPreservationResult = field(default_factory=SemanticPreservationResult)
    fidelity: FidelityAdherenceResult = field(default_factory=FidelityAdherenceResult)
    composition: CompositionIntegrityResult = field(default_factory=CompositionIntegrityResult)
    memory: MemoryDisciplineResult = field(default_factory=MemoryDisciplineResult)

    # The weights must add up to 1.0.
    weights: Dict[RewardComponent, float] = field(
        default_factory=lambda: {
            RewardComponent.SCHEMA: 0.15,
            RewardComponent.SEMANTIC: 0.35,
            RewardComponent.FIDELITY: 0.20,
            RewardComponent.COMPOSITION: 0.15,
            RewardComponent.MEMORY: 0.15,
        }
    )

    @property
    def schema_score(self) -> float:
        return self.schema.score

    @property
    def semantic_score(self) -> float:
        return self.semantic.score

    @property
    def fidelity_score(self) -> float:
        return self.fidelity.score

    @property
    def composition_score(self) -> float:
        return self.composition.score

    @property
    def memory_score(self) -> float:
        return self.memory.score

    @property
    def component_scores(self) -> Dict[RewardComponent, float]:
        """Return the score of each component."""
        return {
            RewardComponent.SCHEMA: self.schema_score,
            RewardComponent.SEMANTIC: self.semantic_score,
            RewardComponent.FIDELITY: self.fidelity_score,
            RewardComponent.COMPOSITION: self.composition_score,
            RewardComponent.MEMORY: self.memory_score,
        }

    @property
    def total_reward(self) -> float:
        """Weighted sum of the component scores."""
        total = 0.0
        for component, weight in self.weights.items():
            total += weight * self.component_scores[component]
        return total

    @property
    def weakest_component(self) -> Tuple[RewardComponent, float]:
        """Return the component with the lowest score."""
        scores = self.component_scores
        weakest = min(scores.items(), key=lambda x: x[1])
        return weakest

    def passes_threshold(self, threshold: float = 0.7) -> bool:
        """Check whether the total reaches the threshold."""
        return self.total_reward >= threshold

    def to_dict(self) -> Dict[str, Any]:
        """Return all scores and details as a dictionary."""
        return {
            "total_reward": self.total_reward,
            "component_scores": {k.value: v for k, v in self.component_scores.items()},
            "passes_threshold": self.passes_threshold(),
            "weakest_component": self.weakest_component[0].value,
            "schema": {
                "input_valid": self.schema.input_valid,
                "output_valid": self.schema.output_valid,
                "score": self.schema_score,
            },
            "semantic": {
                "ssim_score": self.semantic.ssim_score,
                "embedding_similarity": self.semantic.embedding_similarity,
                "structure_preservation": self.semantic.structure_preservation,
                "keyword_retention": self.semantic.keyword_retention,
                "score": self.semantic_score,
            },
            "fidelity": {
                "target_fidelity": self.fidelity.target_fidelity,
                "achieved_ratio": self.fidelity.achieved_ratio,
                "within_budget": self.fidelity.within_budget,
                "score": self.fidelity_score,
            },
            "composition": {
                "node_consistency": self.composition.node_consistency,
                "edge_consistency": self.composition.edge_consistency,
                "orphan_nodes": self.composition.orphan_nodes,
                "score": self.composition_score,
            },
            "memory": {
                "context_growth_rate": self.memory.context_growth_rate,
                "eviction_efficiency": self.memory.eviction_efficiency,
                "score": self.memory_score,
            },
        }


class CompressionRewardCalculator:
    """Calculates a CompressionReward for a compression."""

    def __init__(
        self,
        weights: Optional[Dict[RewardComponent, float]] = None,
        memory_budget_mb: float = 100.0,
    ):
        """Create a calculator.

        Args:
            weights: Weights by component (default: the weights of CompressionReward)
            memory_budget_mb: Memory in MB that a compression may use
        """
        self.weights = weights or {
            RewardComponent.SCHEMA: 0.15,
            RewardComponent.SEMANTIC: 0.35,
            RewardComponent.FIDELITY: 0.20,
            RewardComponent.COMPOSITION: 0.15,
            RewardComponent.MEMORY: 0.15,
        }
        self.memory_budget_mb = memory_budget_mb

    def calculate(
        self,
        input_text: str,
        output_text: str,
        input_tokens: int,
        output_tokens: int,
        fidelity_level: str = "BALANCED",
        node_map: Optional[Dict[str, str]] = None,
        graph_edges: Optional[List[Tuple[str, str]]] = None,
        input_embedding: Optional[np.ndarray] = None,
        output_embedding: Optional[np.ndarray] = None,
        ssim_score: Optional[float] = None,
        context_growth_rate: float = 0.0,
        eviction_efficiency: float = 1.0,
        peak_memory_mb: float = 0.0,
    ) -> CompressionReward:
        """Calculate the score of a compression.

        Args:
            input_text: Original document
            output_text: Skeleton of the document
            input_tokens: Number of tokens of the document
            output_tokens: Number of tokens of the skeleton
            fidelity_level: Fidelity level that sets the target ratio and the token budget
            node_map: Descriptions by node ID
            graph_edges: Edges as (source, target)
            input_embedding: Embedding of the document
            output_embedding: Embedding of the skeleton
            ssim_score: SSIM score, if the caller has calculated one
            context_growth_rate: New tokens as a share of all tokens
            eviction_efficiency: Efficiency of the cache eviction, from 0.0 to 1.0
            peak_memory_mb: Highest memory use in MB

        Returns:
            CompressionReward with the results of all components
        """
        schema = self._validate_schema(input_text, output_text, node_map)

        semantic = self._calculate_semantic(
            input_text, output_text, input_embedding, output_embedding, ssim_score
        )

        fidelity = self._calculate_fidelity(input_tokens, output_tokens, fidelity_level)

        composition = self._calculate_composition(node_map, graph_edges)

        memory = MemoryDisciplineResult(
            context_growth_rate=context_growth_rate,
            eviction_efficiency=eviction_efficiency,
            peak_memory_mb=peak_memory_mb,
            memory_budget_mb=self.memory_budget_mb,
        )

        return CompressionReward(
            schema=schema,
            semantic=semantic,
            fidelity=fidelity,
            composition=composition,
            memory=memory,
            weights=self.weights,
        )

    def _validate_schema(
        self, input_text: str, output_text: str, node_map: Optional[Dict[str, str]]
    ) -> SchemaValidationResult:
        """Check that the texts and the node map have the expected types."""
        result = SchemaValidationResult()

        if not input_text:
            result.input_valid = False
            result.input_errors.append("The input text is empty")
        if not isinstance(input_text, str):
            result.input_valid = False
            result.input_errors.append("The input must be a string")

        if not output_text:
            result.output_valid = False
            result.output_errors.append("The output text is empty")
        if not isinstance(output_text, str):
            result.output_valid = False
            result.output_errors.append("The output must be a string")
        if node_map is not None and not isinstance(node_map, dict):
            result.output_valid = False
            result.output_errors.append("The node map must be a dictionary")

        return result

    def _calculate_semantic(
        self,
        input_text: str,
        output_text: str,
        input_embedding: Optional[np.ndarray],
        output_embedding: Optional[np.ndarray],
        ssim_score: Optional[float],
    ) -> SemanticPreservationResult:
        """Compare the meaning, words and length of both texts."""
        result = SemanticPreservationResult()

        if ssim_score is not None:
            result.ssim_score = max(0.0, min(1.0, ssim_score))
        else:
            result.ssim_score = 0.5  # Neutral value

        if input_embedding is not None and output_embedding is not None:
            try:
                in_norm = input_embedding / (np.linalg.norm(input_embedding) + 1e-8)
                out_norm = output_embedding / (np.linalg.norm(output_embedding) + 1e-8)
                similarity = float(np.dot(in_norm, out_norm))
                result.embedding_similarity = max(0.0, min(1.0, similarity))
            except Exception:
                result.embedding_similarity = 0.5
        else:
            result.embedding_similarity = 0.5

        input_words = set(input_text.lower().split())
        output_words = set(output_text.lower().split())
        if input_words:
            retention = len(input_words & output_words) / len(input_words)
            result.keyword_retention = retention
        else:
            result.keyword_retention = 0.0

        # The length of the output stands in for the preserved structure.
        if len(input_text) > 0:
            length_ratio = len(output_text) / len(input_text)
            result.structure_preservation = min(1.0, length_ratio * 2)
        else:
            result.structure_preservation = 0.0

        return result

    def _calculate_fidelity(
        self, input_tokens: int, output_tokens: int, fidelity_level: str
    ) -> FidelityAdherenceResult:
        """Compare the achieved ratio and size with the fidelity level."""
        result = FidelityAdherenceResult(target_fidelity=fidelity_level)

        target_ratio = FIDELITY_TARGET_RATIOS.get(fidelity_level, 5.0)
        result.target_ratio = target_ratio

        if output_tokens > 0:
            result.achieved_ratio = input_tokens / output_tokens
        else:
            result.achieved_ratio = float("inf")

        budget = FIDELITY_TOKEN_BUDGETS.get(fidelity_level, float("inf"))
        result.within_budget = output_tokens <= budget
        if budget > 0 and budget != float("inf"):
            result.budget_utilization = output_tokens / budget
        else:
            result.budget_utilization = 0.0

        return result

    def _calculate_composition(
        self, node_map: Optional[Dict[str, str]], graph_edges: Optional[List[Tuple[str, str]]]
    ) -> CompositionIntegrityResult:
        """Check the node IDs and that every edge connects nodes of the node map."""
        result = CompositionIntegrityResult()

        if node_map is None:
            # Without a node map there is nothing to check.
            return result

        node_ids = set(node_map.keys())

        result.node_id_valid = all(isinstance(nid, str) and len(nid) > 0 for nid in node_ids)

        if graph_edges:
            orphan_nodes = set()
            for src, tgt in graph_edges:
                if src not in node_ids:
                    result.edge_consistency = False
                    orphan_nodes.add(src)
                if tgt not in node_ids:
                    result.edge_consistency = False
                    orphan_nodes.add(tgt)
            result.orphan_nodes = len(orphan_nodes)
        else:
            result.edge_consistency = True

        # Approximation: a graph with edges counts as connected.
        result.graph_connected = bool(graph_edges) or len(node_map) <= 1

        return result

    def calculate_batch(self, operations: List[Dict[str, Any]]) -> List[CompressionReward]:
        """Calculate the scores of several compressions."""
        return [self.calculate(**op) for op in operations]

    def aggregate_rewards(self, rewards: List[CompressionReward]) -> Dict[str, Any]:
        """Return statistics for a list of results."""
        if not rewards:
            return {"count": 0}

        total_rewards = [r.total_reward for r in rewards]
        component_scores = {
            comp: [r.component_scores[comp] for r in rewards] for comp in RewardComponent
        }

        return {
            "count": len(rewards),
            "total_reward": {
                "mean": np.mean(total_rewards),
                "std": np.std(total_rewards),
                "min": min(total_rewards),
                "max": max(total_rewards),
            },
            "component_means": {
                comp.value: np.mean(scores) for comp, scores in component_scores.items()
            },
            "pass_rate": sum(1 for r in rewards if r.passes_threshold()) / len(rewards),
            "weakest_components": self._count_weakest(rewards),
        }

    def _count_weakest(self, rewards: List[CompressionReward]) -> Dict[str, int]:
        """Count how often each component has the lowest score."""
        counts = {comp.value: 0 for comp in RewardComponent}
        for reward in rewards:
            weakest, _ = reward.weakest_component
            counts[weakest.value] += 1
        return counts


class ProgressiveRewardShaper:
    """Changes the component weights in phases.

    Early phases emphasize valid input and output. Later phases emphasize meaning and efficiency.
    """

    def __init__(self, total_phases: int = 4):
        self.total_phases = total_phases
        self.current_phase = 0

    def get_weights_for_phase(self, phase: int) -> Dict[RewardComponent, float]:
        """Return the component weights of a phase. Phases are numbered from 0."""
        phase_weights = [
            {
                RewardComponent.SCHEMA: 0.40,
                RewardComponent.SEMANTIC: 0.20,
                RewardComponent.FIDELITY: 0.15,
                RewardComponent.COMPOSITION: 0.15,
                RewardComponent.MEMORY: 0.10,
            },
            {
                RewardComponent.SCHEMA: 0.25,
                RewardComponent.SEMANTIC: 0.30,
                RewardComponent.FIDELITY: 0.20,
                RewardComponent.COMPOSITION: 0.15,
                RewardComponent.MEMORY: 0.10,
            },
            {
                RewardComponent.SCHEMA: 0.15,
                RewardComponent.SEMANTIC: 0.35,
                RewardComponent.FIDELITY: 0.20,
                RewardComponent.COMPOSITION: 0.15,
                RewardComponent.MEMORY: 0.15,
            },
            {
                RewardComponent.SCHEMA: 0.10,
                RewardComponent.SEMANTIC: 0.30,
                RewardComponent.FIDELITY: 0.25,
                RewardComponent.COMPOSITION: 0.15,
                RewardComponent.MEMORY: 0.20,
            },
        ]

        phase = min(phase, len(phase_weights) - 1)
        return phase_weights[phase]

    def advance_phase(self) -> None:
        """Move to the next phase, if there is one."""
        if self.current_phase < self.total_phases - 1:
            self.current_phase += 1

    def get_current_calculator(self) -> CompressionRewardCalculator:
        """Return a calculator with the weights of the current phase."""
        weights = self.get_weights_for_phase(self.current_phase)
        return CompressionRewardCalculator(weights=weights)
