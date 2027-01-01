"""The selection of skeleton nodes uses the redundancy weight of MIGScorer (COMI).

With a query, ``_generate_skeleton`` passes ``lambda_redundancy`` (0.5 by default, arXiv
2602.01719) to the vectorized ``_select_skeleton_nodes``. ``CompressionPreset`` can change it.
Without a query, nodes are selected by PageRank and the weight is not used.
"""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.compression_presets import CompressionPreset, get_preset, list_presets
from src.semantic_compressor import SemanticCompressor
from src.token_refiner import MIGConfig

_DOC = (
    "Gradient descent optimizes the loss function by following the negative gradient. "
    "Stochastic gradient descent uses a random mini-batch at each optimization step. "
    "Neural networks learn hierarchical feature representations from raw input data. "
    "Convolutional neural networks apply learnable filters to detect local image patterns. "
    "Recurrent neural networks maintain hidden state across sequential time steps. "
    "Transformers use self-attention to model long-range dependencies in token sequences. "
    "Regularization techniques such as dropout and weight decay prevent model overfitting. "
    "Cross-validation provides unbiased estimates of generalization performance on held-out folds."
)
_QUERY = "What optimization algorithm trains the model?"


def _build_compressor_with_doc(file_id="mig_doc"):
    c = SemanticCompressor()
    c.ingest_file(_DOC, file_id=file_id)
    return c


# ---------------------------------------------------------------------------
# 1. CompressionPreset exposes lambda_redundancy (COMI default 0.5)
# ---------------------------------------------------------------------------


class TestPresetExposesLambdaRedundancy:
    def test_preset_dataclass_has_lambda_redundancy_field(self):
        p = CompressionPreset(name="t", description="d", skeleton_ratio=0.3, fidelity="OUTLINE")
        # COMI default
        assert p.lambda_redundancy == 0.5

    def test_to_dict_includes_lambda_redundancy(self):
        p = CompressionPreset(
            name="t",
            description="d",
            skeleton_ratio=0.3,
            fidelity="OUTLINE",
            lambda_redundancy=0.7,
        )
        d = p.to_dict()
        assert d["lambda_redundancy"] == 0.7

    def test_all_builtin_presets_expose_lambda_redundancy_in_range(self):
        for preset in list_presets():
            assert 0.0 <= preset.lambda_redundancy <= 1.0

    def test_aggressive_penalises_redundancy_more_than_code_review(self):
        # Aggressive keeps very few nodes -> diversity matters most.
        assert (
            get_preset("aggressive").lambda_redundancy > get_preset("code-review").lambda_redundancy
        )


# ---------------------------------------------------------------------------
# 2. Skeletons for a query use the weight of MIGScorer
# ---------------------------------------------------------------------------


class TestGenerateSkeletonUsesMigLambdaOnQuery:
    def test_query_guided_passes_weight_of_mig_scorer(self):
        """With a query, MIGConfig.lambda_redundancy is passed to _select_skeleton_nodes."""
        compressor = _build_compressor_with_doc()
        captured = {}

        real = compressor._select_skeleton_nodes

        def _spy(*args, **kwargs):
            captured["redundancy_penalty"] = kwargs.get("redundancy_penalty")
            return real(*args, **kwargs)

        with patch.object(compressor, "_select_skeleton_nodes", side_effect=_spy):
            compressor._generate_skeleton("mig_doc", query=_QUERY, selection_strategy="auto")

        assert captured.get("redundancy_penalty") == MIGConfig().lambda_redundancy
        assert captured["redundancy_penalty"] == 0.5
        # 0.2 is the default of the selector itself.
        assert captured["redundancy_penalty"] != 0.2

    def test_no_query_does_not_force_mig_lambda(self):
        """Without a query the weight of MIGScorer is not passed on."""
        compressor = _build_compressor_with_doc()
        captured = {}

        real = compressor._select_skeleton_nodes

        def _spy(*args, **kwargs):
            captured["redundancy_penalty"] = kwargs.get("redundancy_penalty")
            return real(*args, **kwargs)

        with patch.object(compressor, "_select_skeleton_nodes", side_effect=_spy):
            compressor._generate_skeleton("mig_doc", query=None, selection_strategy="auto")

        # No-query path keeps the engine default (0.2) — the redundancy term is
        # never applied because the selector short-circuits to importance sort.
        assert captured.get("redundancy_penalty") == 0.2


# ---------------------------------------------------------------------------
# 3. The selection is vectorized
# ---------------------------------------------------------------------------


class TestA2VectorizedPathPreserved:
    def test_select_skeleton_nodes_ordered_does_not_call_sklearn_cosine(self):
        """The selection does not call sklearn.cosine_similarity for each pair."""
        compressor = _build_compressor_with_doc()

        import src.semantic_compressor as sc

        with patch.object(
            sc, "cosine_similarity", side_effect=AssertionError("per-pair cosine loop reintroduced")
        ):
            # Query-guided selection must complete using only numpy matmuls.
            skel = compressor._generate_skeleton("mig_doc", query=_QUERY, selection_strategy="auto")
        assert skel.skeleton_tokens > 0
        assert skel.total_nodes > 0
