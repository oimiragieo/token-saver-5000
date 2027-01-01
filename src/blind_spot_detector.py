"""
Detection of relevant passages that an AI response did not take into account.

The detector compares the embedding of a response with the nodes of the document. Nodes that are
similar to the response but were not retrieved are reported as blind spots.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .constants import get_evidence_similarity_threshold
from .similarity import cosine_similarity

from .semantic_compressor import SemanticCompressor


@dataclass
class BlindSpot:
    """A node that is relevant to the response."""

    node_id: str
    similarity_to_response: float
    was_retrieved: bool
    urgency: str  # "low", "medium", "high", "critical"
    reason: str


@dataclass
class BlindSpotReport:
    """Result of a blind spot analysis."""

    response_analyzed: str
    total_blind_spots: int
    critical_blind_spots: int
    blind_spots: List[BlindSpot]
    recommendations: List[str]
    auto_inject: List[str]  # IDs of critical nodes that should be retrieved


class BlindSpotDetector:
    """
    Finds relevant nodes that an AI response did not use.

    A node is a blind spot when it is similar to the response and was not retrieved. Its urgency
    is the product of this similarity and the importance of the node in the document.
    """

    def __init__(
        self,
        compressor: SemanticCompressor,
        similarity_threshold: float = 0.70,
        urgency_threshold: float = 0.50,
    ):
        """
        Args:
            compressor: The semantic compressor with document graphs
            similarity_threshold: Minimum similarity to consider a node relevant
            urgency_threshold: Stored on the instance. The analysis does not use it.
        """
        self.compressor = compressor
        self.similarity_threshold = similarity_threshold
        self.urgency_threshold = urgency_threshold

    def _calculate_urgency(self, similarity: float, importance: float) -> Tuple[str, float]:
        """
        Calculate the urgency of a node as similarity times importance.

        Args:
            similarity: Similarity of the node to the response
            importance: Importance of the node in the document

        Returns:
            (urgency_level, urgency_score)
        """
        urgency_score = similarity * importance

        if urgency_score >= 0.6:
            return "critical", urgency_score
        elif urgency_score >= 0.4:
            return "high", urgency_score
        elif urgency_score >= 0.25:
            return "medium", urgency_score
        else:
            return "low", urgency_score

    def analyze_response(
        self,
        ai_response: str,
        file_id: str,
        retrieved_node_ids: List[str],
        auto_inject_threshold: float = 0.6,
    ) -> BlindSpotReport:
        """
        Find the relevant nodes that an AI response did not use.

        Args:
            ai_response: The AI's generated response
            file_id: Document that the response is about
            retrieved_node_ids: Nodes that the AI received
            auto_inject_threshold: Not used. Nodes of critical urgency are suggested.

        Returns:
            BlindSpotReport with the missed nodes and recommendations

        Raises:
            ValueError: If the document does not exist
        """
        response_embedding = self.compressor.model.encode([ai_response])[0]

        graph = self.compressor.graphs.get(file_id)
        if not graph:
            raise ValueError(f"File {file_id} not found")

        file_nodes = [nid for nid in graph.nodes() if nid.startswith(file_id)]

        blind_spots = []
        retrieved_set = set(retrieved_node_ids)

        for node_id in file_nodes:
            node = self.compressor.chunks[node_id]

            similarity = cosine_similarity([response_embedding], [node.embedding])[0][0]

            if similarity >= self.similarity_threshold:
                was_retrieved = node_id in retrieved_set
                urgency_level, urgency_score = self._calculate_urgency(similarity, node.importance)

                if not was_retrieved and urgency_level in ["critical", "high"]:
                    reason = "High-relevance content not retrieved"
                elif not was_retrieved:
                    reason = "Potentially relevant context missed"
                elif urgency_level == "critical":
                    reason = "Critical content was retrieved"
                else:
                    reason = "Relevant content was retrieved"

                blind_spot = BlindSpot(
                    node_id=node_id,
                    similarity_to_response=similarity,
                    was_retrieved=was_retrieved,
                    urgency=urgency_level,
                    reason=reason,
                )

                if not was_retrieved and urgency_level != "low":
                    blind_spots.append(blind_spot)

        blind_spots.sort(key=lambda x: x.similarity_to_response, reverse=True)

        recommendations = []
        auto_inject = []

        critical_spots = [bs for bs in blind_spots if bs.urgency == "critical"]
        high_spots = [bs for bs in blind_spots if bs.urgency == "high"]

        if critical_spots:
            recommendations.append(
                f"Critical: {len(critical_spots)} highly relevant nodes were not retrieved"
            )
            for spot in critical_spots:
                node = self.compressor.chunks[spot.node_id]
                summary = self.compressor._generate_summary(node.text, max_length=60)
                recommendations.append(
                    f"  - [{spot.node_id}] similarity={spot.similarity_to_response:.2f}, "
                    f"importance={node.importance:.2f}: {summary}"
                )
                auto_inject.append(spot.node_id)

        if high_spots:
            recommendations.append(
                f"High: {len(high_spots)} relevant nodes might improve the answer"
            )
            for spot in high_spots[:3]:
                node = self.compressor.chunks[spot.node_id]
                summary = self.compressor._generate_summary(node.text, max_length=60)
                recommendations.append(
                    f"  - [{spot.node_id}] similarity={spot.similarity_to_response:.2f}: {summary}"
                )

        if not blind_spots:
            recommendations.append("No significant blind spots detected.")

        return BlindSpotReport(
            response_analyzed=(
                ai_response[:200] + "..." if len(ai_response) > 200 else ai_response
            ),
            total_blind_spots=len(blind_spots),
            critical_blind_spots=len(critical_spots),
            blind_spots=blind_spots,
            recommendations=recommendations,
            auto_inject=auto_inject,
        )

    def check_blind_spots(self, ai_response: str, file_id: str, retrieved_nodes: List[str]) -> dict:
        """
        Run analyze_response and return the result as a dictionary.

        Args:
            ai_response: The AI's generated response
            file_id: Document that the response is about
            retrieved_nodes: Nodes that the AI received

        Returns:
            Dictionary with the counts, the missed nodes and the recommendations
        """
        report = self.analyze_response(ai_response, file_id, retrieved_nodes)

        return {
            "total_blind_spots": report.total_blind_spots,
            "critical_blind_spots": report.critical_blind_spots,
            "blind_spot_nodes": [bs.node_id for bs in report.blind_spots if not bs.was_retrieved],
            "recommendations": report.recommendations,
            "auto_inject": report.auto_inject,
        }

    def detect_hallucination(
        self, ai_response: str, file_id: str, confidence_threshold: Optional[float] = None
    ) -> dict:
        """
        Check a response with HaloEffectDetector and return the result as a dictionary.

        Args:
            ai_response: The AI's generated response
            file_id: Document that the response is about
            confidence_threshold: Minimum similarity to at least one node. Depends on the
                embedding model by default.

        Returns:
            Dictionary with is_grounded, hallucination_score (0.0 or 1.0) and suspicious_claims
        """
        from .blind_spot_detector import HaloEffectDetector

        detector = HaloEffectDetector(self.compressor)
        is_hallucinating, suspicious_claims = detector.detect_hallucination(
            ai_response, file_id, confidence_threshold
        )

        return {
            "is_grounded": not is_hallucinating,
            "hallucination_score": 1.0 if is_hallucinating else 0.0,
            "suspicious_claims": suspicious_claims,
        }

    def format_report(self, report: BlindSpotReport) -> str:
        """Format a blind spot report for display."""
        lines = []
        lines.append("=" * 60)
        lines.append("BLIND SPOT ANALYSIS REPORT")
        lines.append("=" * 60)
        lines.append(f"\nAnalyzed Response: {report.response_analyzed}\n")

        lines.append("Summary:")
        lines.append(f"  - Total blind spots: {report.total_blind_spots}")
        lines.append(f"  - Critical blind spots: {report.critical_blind_spots}")

        if report.auto_inject:
            lines.append(f"  - Critical nodes to retrieve: {len(report.auto_inject)}\n")

        lines.append("\nRecommendations:")
        for rec in report.recommendations:
            lines.append(rec)

        if report.auto_inject:
            lines.append("\nRetrieve these nodes:")
            for node_id in report.auto_inject:
                lines.append(f"  - {node_id}")
            lines.append(f"\nUse: modulate_region({report.auto_inject}, fidelity_level='RAW')")

        lines.append("\n" + "=" * 60)

        return "\n".join(lines)

    def validate_response_fidelity(
        self,
        ai_response: str,
        file_id: str,
        retrieved_node_ids: List[str],
    ) -> Tuple[bool, Optional[str]]:
        """
        Check whether a response missed critical nodes.

        Returns:
            (is_valid, correction_message). The message is None for a valid response.
        """
        report = self.analyze_response(ai_response, file_id, retrieved_node_ids)

        if report.critical_blind_spots > 0:
            correction = "The response may be incomplete or inaccurate.\n"
            correction += f"Found {report.critical_blind_spots} critical blind spots.\n"
            correction += f"Retrieve these nodes: {report.auto_inject}\n"
            return False, correction

        return True, None


class HaloEffectDetector:
    """
    Flags responses that are not similar to any node of the document.

    The check compares the embedding of the whole response. It does not extract single claims and
    does not detect contradictions.
    """

    def __init__(self, compressor: SemanticCompressor):
        self.compressor = compressor

    def detect_hallucination(
        self,
        ai_response: str,
        file_id: str,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[bool, List[str]]:
        """
        Check whether a response is similar to at least one node of the document.

        Args:
            ai_response: The AI's generated response
            file_id: Document that the response is about
            confidence_threshold: Similarity below which the response is flagged

        Returns:
            (is_hallucinating, reasons). An unknown document is never flagged.
        """
        if confidence_threshold is None:
            confidence_threshold = get_evidence_similarity_threshold(
                getattr(self.compressor, "embedding_model", None)
            )
        response_embedding = self.compressor.model.encode([ai_response])[0]

        graph = self.compressor.graphs.get(file_id)
        if not graph:
            return False, []

        file_nodes = [nid for nid in graph.nodes() if nid.startswith(file_id)]

        max_similarities = []
        for node_id in file_nodes:
            node = self.compressor.chunks[node_id]
            similarity = cosine_similarity([response_embedding], [node.embedding])[0][0]
            max_similarities.append(similarity)

        max_sim = max(max_similarities) if max_similarities else 0

        if max_sim < confidence_threshold:
            return True, [
                f"Response has low similarity to all document nodes (max: {max_sim:.2f})",
                "The response may contain content that is not in the source document",
            ]

        return False, []
