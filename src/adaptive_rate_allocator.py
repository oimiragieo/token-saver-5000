"""Choose how much of a document the skeleton shows, based on the free context window.

``ContextWindowAdapter`` chooses the skeleton ratio with a fixed formula, so equal inputs give equal
ratios. ``AdaptiveRateAllocator`` is an untrained PyTorch network for the same purpose. The server
does not use it.

The ideas are adapted from JSCCM (arXiv:2511.15699v1).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import numpy as np
import networkx as nx

from .pagerank_numpy import compute_pagerank
from .token_estimation import TokenEstimator

# This module must be importable without torch. types.py imports two of its classes, and all
# handlers import types.py. Only AdaptiveRateAllocator needs torch, so it is created on first use.
if TYPE_CHECKING:
    import torch


def _load_torch() -> tuple[Any, Any, Any]:
    """Import torch on first use and keep its modules in the globals of this module."""
    g = globals()
    if "torch" in g and "nn" in g and "F" in g:
        return g["torch"], g["nn"], g["F"]
    if ("nn" in g and g["nn"] is None) or ("torch" in g and g["torch"] is None):
        return g.get("torch"), None, g.get("F")
    for name, module in (("torch", "torch"), ("nn", "torch.nn"), ("F", "torch.nn.functional")):
        try:
            g.setdefault(name, importlib.import_module(module))
        except ImportError:  # pragma: no cover - only without torch
            g.setdefault(name, None)
    return g["torch"], g["nn"], g["F"]


class _NumpyRateAllocator:
    """Chooses a skeleton ratio with a fixed formula.

    The ratio is higher for dense graphs, for more free context and for a higher query priority.
    The levels are the same as those of AdaptiveRateAllocator, which this class also replaces when
    PyTorch is not installed.
    """

    def __init__(self, num_rate_levels: int = 5, temperature: float = 1.0):
        self.num_rate_levels = num_rate_levels
        self.temperature = temperature
        self.rate_levels = np.linspace(0.10, 0.30, num_rate_levels)

    def calculate_complexity_score(self, graph) -> float:
        """Return the density of the graph, from 0.0 to 1.0."""
        n_nodes = graph.number_of_nodes()
        n_edges = graph.number_of_edges()
        if n_nodes <= 1:
            return 0.0
        max_edges = n_nodes * (n_nodes - 1) / 2
        density = (n_edges / max_edges) if max_edges > 0 else 0.0
        return float(min(1.0, max(0.0, density)))

    def __call__(
        self,
        graph,
        available_context_tokens: int,
        max_context_tokens: int = 100000,
        query_priority: float = 0.5,
    ):
        complexity = self.calculate_complexity_score(graph)
        context_availability = (
            available_context_tokens / max_context_tokens if max_context_tokens else 0.0
        )
        context_availability = float(min(1.0, max(0.0, context_availability)))
        query_priority = float(min(1.0, max(0.0, query_priority)))

        score = (complexity + context_availability + query_priority) / 3.0

        idx = int(round(score * (self.num_rate_levels - 1)))
        idx = max(0, min(self.num_rate_levels - 1, idx))
        skeleton_ratio = float(self.rate_levels[idx])

        return skeleton_ratio, {
            "complexity": complexity,
            "context_availability": context_availability,
            "selected_level": idx,
            "skeleton_ratio": skeleton_ratio,
            "allocator": "numpy_deterministic",
            "note": (
                "A fixed formula selected the ratio from the density of the graph, the free share "
                "of the context window and the query priority."
            ),
        }


def _build_adaptive_rate_allocator_cls():
    """Define AdaptiveRateAllocator, or return the class with the fixed formula without torch.

    A subclass of nn.Module cannot be defined at module level, because torch may be missing.
    """
    _torch, _nn, _F = _load_torch()
    if _nn is None or _torch is None or _F is None:
        return _NumpyRateAllocator

    class AdaptiveRateAllocator(_nn.Module):  # type: ignore[name-defined]
        """Network that chooses a skeleton ratio for a document.

        The inputs are the complexity of the document, the free part of the context window and
        the priority of the query. The repository contains no trained weights, and the choice is
        sampled, so equal inputs can give different ratios.
        """

        def __init__(
            self,
            num_rate_levels: int = 5,
            temperature: float = 1.5,
        ):
            """Create a network with random weights.

            Args:
                num_rate_levels: Number of skeleton ratios between 0.10 and 0.30
                temperature: Gumbel-Softmax temperature. A lower value gives probabilities that
                    are closer to a choice of one level.
            """
            super().__init__()

            self.num_rate_levels = num_rate_levels
            self.temperature = temperature

            self.rate_levels = _nn.Parameter(
                _torch.linspace(0.10, 0.30, num_rate_levels), requires_grad=False
            )

            self.rate_predictor = _nn.Sequential(
                _nn.Linear(3, 64),
                _nn.ReLU(),
                _nn.Linear(64, 64),
                _nn.ReLU(),
                _nn.Linear(64, num_rate_levels),
            )

        def calculate_complexity_score(self, graph: nx.Graph) -> float:
            """Return the complexity of a document from 0 to 1.

            The value combines the density of the graph, its clustering and how evenly the
            importance is distributed.
            """
            n_nodes = graph.number_of_nodes()
            n_edges = graph.number_of_edges()

            if n_nodes <= 1:
                return 0.0

            max_edges = n_nodes * (n_nodes - 1) / 2
            density = n_edges / max_edges if max_edges > 0 else 0

            clustering = nx.average_clustering(graph) if n_nodes > 2 else 0

            # Entropy of the PageRank values, relative to its maximum
            pagerank = compute_pagerank(graph)
            pr_values = np.array(list(pagerank.values()))
            pr_values = pr_values / pr_values.sum()
            entropy = -np.sum(pr_values * np.log(pr_values + 1e-10))
            entropy_normalized = entropy / np.log(n_nodes)

            complexity = 0.3 * density + 0.3 * clustering + 0.4 * entropy_normalized

            return complexity

        def gumbel_softmax_rate_selection(
            self, logits: torch.Tensor, hard: bool = False
        ) -> tuple[torch.Tensor, int]:
            """Sample a level with the Gumbel-Softmax method.

            Args:
                logits: Scores of the levels [num_rate_levels]
                hard: Whether to return a one-hot vector that keeps the gradients of the
                    probabilities

            Returns:
                The probabilities or the one-hot vector, and the index of the level
            """
            gumbel_noise = -_torch.log(-_torch.log(_torch.rand_like(logits) + 1e-10) + 1e-10)

            noisy_logits = (logits + gumbel_noise) / self.temperature

            soft_selection = _F.softmax(noisy_logits, dim=-1)

            if hard:
                selected_level = _torch.argmax(soft_selection).item()

                hard_selection = _torch.zeros_like(soft_selection)
                hard_selection[selected_level] = 1.0

                # Straight-through estimator: one-hot values with the gradients of the
                # probabilities
                selection = hard_selection - soft_selection.detach() + soft_selection
            else:
                selected_level = _torch.argmax(soft_selection).item()
                selection = soft_selection

            return selection, selected_level

        def forward(
            self,
            graph: nx.Graph,
            available_context_tokens: int,
            max_context_tokens: int = 100000,
            query_priority: float = 0.5,
        ) -> tuple[float, dict]:
            """Choose a skeleton ratio.

            Args:
                graph: Graph of the document
                available_context_tokens: Number of free tokens in the context window
                max_context_tokens: Size of the context window in tokens
                query_priority: Priority of the query from 0 to 1

            Returns:
                The ratio from 0.1 to 0.3, and a dictionary with the inputs and the scores
            """
            complexity = self.calculate_complexity_score(graph)

            context_availability = available_context_tokens / max_context_tokens

            features = _torch.tensor(
                [complexity, context_availability, query_priority], dtype=_torch.float32
            )

            logits = self.rate_predictor(features)

            selection, selected_level = self.gumbel_softmax_rate_selection(logits, hard=True)

            skeleton_ratio = self.rate_levels[selected_level].item()

            diagnostics = {
                "complexity": complexity,
                "context_availability": context_availability,
                "selected_level": selected_level,
                "skeleton_ratio": skeleton_ratio,
                "logits": logits.detach().numpy(),
                "selection_probs": _F.softmax(logits, dim=-1).detach().numpy(),
            }

            return skeleton_ratio, diagnostics

    return AdaptiveRateAllocator


class ContextWindowAdapter:
    """Creates skeletons with a ratio that depends on the free context window."""

    def __init__(self, compressor):
        self.compressor = compressor
        self.rate_allocator = _NumpyRateAllocator()
        self._token_estimator = TokenEstimator()

    def adapt_to_context_window(
        self,
        file_id: str,
        available_tokens: int,
        max_tokens: int = 100000,
        query_priority: float = 0.5,
    ) -> str:
        """Return a skeleton whose size depends on the free context window.

        The ratio grows with the free share of the window, the priority of the query and the
        density of the document graph. It is then lowered until the skeleton fits into
        available_tokens or the lowest level is reached. The ratio applies to this call only.

        Args:
            file_id: Document ID
            available_tokens: Number of free tokens in the context window
            max_tokens: Size of the context window in tokens
            query_priority: Priority of the query from 0 to 1

        Returns:
            A header with the chosen ratio, followed by the skeleton
        """
        graph = self.compressor.graphs.get(file_id)
        if not graph:
            raise ValueError(f"File {file_id} not found")

        ratio, diagnostics = self.rate_allocator(
            graph=graph,
            available_context_tokens=available_tokens,
            max_context_tokens=max_tokens,
            query_priority=query_priority,
        )
        # Use the next smaller level while the skeleton does not fit.
        smaller = [level for level in self.rate_allocator.rate_levels if level < ratio]
        skeleton_text = self.compressor.read_skeleton(file_id, skeleton_ratio=ratio)
        size = self._token_estimator.count_tokens(skeleton_text)
        while size > available_tokens and smaller:
            ratio = float(smaller.pop())
            skeleton_text = self.compressor.read_skeleton(file_id, skeleton_ratio=ratio)
            size = self._token_estimator.count_tokens(skeleton_text)

        header = f"""
[CONTEXT WINDOW ADAPTATION]
Available tokens: {available_tokens:,} / {max_tokens:,} ({diagnostics['context_availability']:.1%})
Document complexity: {diagnostics['complexity']:.3f}
Selected skeleton ratio: {ratio:.1%}
Skeleton size: about {size:,} tokens{'' if size <= available_tokens else ' (more than available)'}

---
"""

        return header + skeleton_text


class MultiLevelSemanticEncoder:
    """Creates skeletons from the importance of the nodes and the free context window."""

    def __init__(self, compressor):
        self.compressor = compressor

    def encode_multilevel(self, file_id: str, available_tokens: int):
        """Group the nodes of a document by importance.

        Returns:
            A dictionary with lists of node IDs: 'main' (the most important 15%), 'auxiliary'
            (the next 25%) and 'detail' (the rest)
        """
        graph = self.compressor.graphs[file_id]
        file_nodes = [
            (nid, self.compressor.chunks[nid]) for nid in graph.nodes() if nid.startswith(file_id)
        ]

        file_nodes.sort(key=lambda x: x[1].importance, reverse=True)

        total_nodes = len(file_nodes)

        main_count = max(1, int(total_nodes * 0.15))
        auxiliary_count = int(total_nodes * 0.25)

        main_nodes = [nid for nid, _ in file_nodes[:main_count]]
        auxiliary_nodes = [nid for nid, _ in file_nodes[main_count : main_count + auxiliary_count]]
        detail_nodes = [nid for nid, _ in file_nodes[main_count + auxiliary_count :]]

        return {
            "main": main_nodes,
            "auxiliary": auxiliary_nodes,
            "detail": detail_nodes,
            "available_tokens": available_tokens,
        }

    def generate_adaptive_skeleton(self, file_id: str, available_tokens: int) -> str:
        """Return summaries of the nodes that fit into the free context window.

        The main nodes are always included. The other groups are added while enough tokens
        remain. The calculation assumes 50 tokens for each node.
        """
        levels = self.encode_multilevel(file_id, available_tokens)

        included_nodes = list(levels["main"])

        main_token_estimate = len(levels["main"]) * 50

        if available_tokens - main_token_estimate > 2000:
            included_nodes.extend(levels["auxiliary"])

            auxiliary_token_estimate = len(levels["auxiliary"]) * 50

            if available_tokens - main_token_estimate - auxiliary_token_estimate > 5000:
                included_nodes.extend(levels["detail"])

        skeleton_lines = []
        skeleton_lines.append(f"=== MULTI-LEVEL SEMANTIC SKELETON: {file_id} ===")
        skeleton_lines.append(f"Context budget: {available_tokens:,} tokens")
        skeleton_lines.append(
            f"Included: {len(included_nodes)} / {len(levels['main']) + len(levels['auxiliary']) + len(levels['detail'])} nodes"
        )
        skeleton_lines.append("")

        for node_id in included_nodes:
            node = self.compressor.chunks[node_id]

            if node_id in levels["main"]:
                level = "MAIN"
                marker = "[MAIN]"
            elif node_id in levels["auxiliary"]:
                level = "AUX"
                marker = "[AUX]"
            else:
                level = "DETAIL"
                marker = "[DETAIL]"

            summary = self.compressor._generate_summary(node.text, max_length=100)
            skeleton_lines.append(
                f"[{node_id}] {marker} {level} (importance: {node.importance:.3f})"
            )
            skeleton_lines.append(f"  {summary}\n")

        return "\n".join(skeleton_lines)


def __getattr__(name):
    """Create AdaptiveRateAllocator and import torch on first access.

    The results are stored in the globals of the module, so that tests can replace them.
    """
    if name == "AdaptiveRateAllocator":
        cls = _build_adaptive_rate_allocator_cls()
        globals()["AdaptiveRateAllocator"] = cls
        return cls
    if name in ("torch", "nn", "F"):
        _torch, _nn, _F = _load_torch()
        return {"torch": _torch, "nn": _nn, "F": _F}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
