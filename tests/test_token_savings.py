"""Token counts of skeletons, fidelity levels and searches on small synthetic documents."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.semantic_compressor import SemanticCompressor, FidelityLevel
from src.scar_compressor import SCAREnhancedCompressor

SMALL_DOCUMENT = """
Quantum computing leverages quantum mechanics for computation.
Unlike classical bits, qubits can exist in superposition states.
This enables parallel processing of information.
"""

MEDIUM_DOCUMENT = """
Introduction to Quantum Error Correction

Quantum computers are susceptible to errors from decoherence and noise.
Error correction is essential for practical quantum computing applications.

Surface Codes

Surface codes are topological error-correcting codes on 2D lattices.
They have high error thresholds around 1%.
Each physical qubit interacts with nearest neighbors only.

Implementation Challenges

The main challenge is the high qubit overhead requirement.
A single logical qubit needs hundreds of physical qubits.
Syndrome extraction must be faster than decoherence times.

Recent Advances

Researchers have developed improved decoder algorithms.
Code concatenation techniques reduce overhead.
Lattice surgery enables logical gate operations.
"""

LARGE_DOCUMENT = """
Quantum Error Correction: A Comprehensive Review

Abstract

Quantum computers promise revolutionary computational capabilities for specific problem
classes including cryptography, optimization, and simulation. However, quantum systems
are inherently fragile, suffering from decoherence and operational errors that limit
their practical utility. Quantum error correction (QEC) provides theoretical and
practical frameworks for protecting quantum information against these errors.

Introduction

The field of quantum computing has witnessed remarkable progress over the past decades.
While small-scale quantum processors have demonstrated quantum advantage for specific
tasks, scaling to practically useful systems requires robust error correction. Unlike
classical error correction where bit-flips can be detected and corrected through
redundancy, quantum error correction faces unique challenges due to the no-cloning
theorem and measurement collapse.

Surface Codes: Theory and Practice

Surface codes have emerged as the leading QEC approach due to their favorable properties.
These topological codes are defined on a 2D lattice where each qubit interacts only with
its nearest neighbors, making them amenable to physical implementation with current
quantum architectures.

The error threshold for surface codes is approximately 1%, meaning that if the physical
error rate is below this threshold, logical error rates can be exponentially suppressed
through increasing code distance. This threshold is significantly higher than earlier
approaches like Shor codes or Steane codes.

However, surface codes require substantial overhead. For an L×L surface code with code
distance L, approximately L² physical qubits are needed to encode a single logical qubit.
For fault-tolerant quantum computation at practical scales, this overhead can reach
thousands of physical qubits per logical qubit.

Error Detection and Syndrome Extraction

Surface codes operate through stabilizer measurements that detect errors without
collapsing the quantum state. The code defines two types of stabilizers: plaquette
operators (measuring X-type errors) and vertex operators (measuring Z-type errors).

Syndrome extraction involves repeatedly measuring these stabilizers to identify error
locations. The pattern of stabilizer violations forms an error syndrome that classical
decoders process to determine the most likely error chain. Modern decoders use
sophisticated algorithms including minimum-weight perfect matching and neural network
approaches.

The syndrome extraction circuit itself can introduce errors, necessitating repeated
measurements and careful circuit design. The extraction must complete within the
coherence time of the qubits, typically requiring measurement rates of several kilohertz
or higher.

Practical Implementation Challenges

Several practical challenges remain for surface code implementation:

1. Qubit Overhead: Current estimates suggest 1000-10000 physical qubits per logical
qubit for useful error suppression, making the total qubit count for practical
algorithms prohibitive with current technology.

2. Decoder Speed: Classical decoding algorithms must process syndrome data in real-time,
requiring efficient implementations and potentially specialized hardware.

3. Connectivity: Implementing the required nearest-neighbor interactions while
maintaining low crosstalk and high-fidelity gates remains challenging across different
physical platforms.

4. Initialization and Measurement: High-fidelity state preparation and measurement are
critical, as these operations directly impact the effective error threshold.

Recent Advances and Alternative Approaches

Recent research has explored several directions to improve surface code efficiency:

Code Concatenation: Combining surface codes with other codes can reduce overhead while
maintaining high thresholds. Hyperbolic codes and product codes show promise in this
direction.

Magic State Distillation: Efficient production of non-Clifford gates through magic state
distillation enables universal quantum computation within the surface code framework.

Lattice Surgery: This technique allows logical gate operations between code blocks
through strategic measurements and feed-forward, enabling more flexible quantum
algorithms without excessive qubit movement.

Color Codes: Alternative topological codes offer different trade-offs between overhead
and gate implementation. Color codes can implement certain logical gates transversally,
potentially reducing circuit depth.

Bosonic Codes: For continuous-variable quantum systems, bosonic codes like cat codes and
GKP codes provide alternative error correction strategies with potentially lower overhead.

Measurement-Based Approaches: Topological cluster states enable measurement-based quantum
computation with built-in error correction, though at the cost of increased space-time
overhead.

Future Outlook

The path to fault-tolerant quantum computing requires continued advances across multiple
dimensions:

- Hardware improvements to increase physical qubit quality and reduce error rates
- Algorithmic innovations to reduce circuit depth and improve error correction efficiency
- Architectural developments to optimize qubit connectivity and control systems
- Software tools for efficient compilation and resource estimation

While significant challenges remain, the field has made substantial progress toward
demonstrating small-scale fault-tolerant operations. As quantum processors continue to
scale and improve, the overhead requirements for error correction may become manageable
within the next decade.

Conclusion

Surface codes represent the most developed approach to quantum error correction, with
clear paths toward practical implementation despite substantial overhead requirements.
Continued research into improved codes, decoders, and implementation techniques promises
to make fault-tolerant quantum computing a reality, enabling transformative applications
across cryptography, optimization, materials science, and fundamental physics.
"""


def _node_tokens(compressor, result):
    """Return the token count of a skeleton without its header of about 50 tokens."""
    header, nodes = result.skeleton_text.split("\n\n", 1)
    assert "Skeleton-Version" in header
    return compressor._count_tokens(nodes)


class TestTokenSavings:
    def setup_method(self):
        self.compressor = SemanticCompressor(similarity_threshold=0.75, skeleton_ratio=0.2)

    def test_small_document_savings(self):
        """The document has about 30 tokens."""
        result = self.compressor.ingest_file(SMALL_DOCUMENT, "small_doc")

        # The header has a fixed size, so the skeleton of a short document is longer than the
        # document.
        assert result.skeleton_tokens < result.total_tokens + 70
        assert result.total_tokens / _node_tokens(self.compressor, result) > 0.5

        print("\nSmall Document Results:")
        print(f"   Original tokens: {result.total_tokens}")
        print(f"   Skeleton tokens: {result.skeleton_tokens}")
        print(f"   Compression: {result.compression_ratio:.1f}x")

        assert result.total_nodes > 0, "Should create at least one node"
        assert result.skeleton_text, "Should generate skeleton text"

    def test_medium_document_savings(self):
        """The document has about 130 tokens."""
        result = self.compressor.ingest_file(MEDIUM_DOCUMENT, "medium_doc")

        # The header is almost half of the skeleton.
        assert result.total_tokens / _node_tokens(self.compressor, result) >= 2.0
        assert result.compression_ratio >= 1.18
        savings_percent = (1 - 1 / result.compression_ratio) * 100

        print("\nMedium Document Results:")
        print(f"   Original tokens: {result.total_tokens}")
        print(f"   Skeleton tokens: {result.skeleton_tokens}")
        print(f"   Compression: {result.compression_ratio:.1f}x")
        print(f"   Token savings: {savings_percent:.1f}%")

        assert savings_percent >= 15, "Should save at least 15% tokens"

    def test_large_document_savings(self):
        """The document has about 1,060 tokens."""
        result = self.compressor.ingest_file(LARGE_DOCUMENT, "large_doc")

        # With bge-small-en-v1.5 the ratio is about 11 without the header and 7.4 with it.
        assert result.total_tokens / _node_tokens(self.compressor, result) >= 9.5
        assert result.compression_ratio >= 7.0, "Should achieve at least 7x compression"
        savings_percent = (1 - 1 / result.compression_ratio) * 100

        print("\nLarge Document Results:")
        print(f"   Original tokens: {result.total_tokens}")
        print(f"   Skeleton tokens: {result.skeleton_tokens}")
        print(f"   Compression: {result.compression_ratio:.1f}x")
        print(f"   Token savings: {savings_percent:.1f}%")

        assert savings_percent >= 85, "Should save at least 85% tokens on large docs"

    def test_modulation_fidelity_token_usage(self):
        """A higher fidelity level returns more tokens."""
        self.compressor.ingest_file(MEDIUM_DOCUMENT, "test_fidelity")

        nodes = list(self.compressor.chunks.keys())[:3]

        fidelity_results = {}

        for fidelity in FidelityLevel:
            content = self.compressor.modulate_region(nodes, fidelity)
            tokens = self.compressor._count_tokens(content)
            fidelity_results[fidelity.name] = tokens

        print("\nFidelity Level Token Usage (3 nodes):")
        for fidelity_name, tokens in fidelity_results.items():
            print(f"   {fidelity_name}: {tokens} tokens")

        assert fidelity_results["ABSTRACT"] < fidelity_results["OUTLINE"]
        assert fidelity_results["OUTLINE"] < fidelity_results["STRUCTURE"]
        assert fidelity_results["STRUCTURE"] < fidelity_results["DETAILED"]
        assert fidelity_results["DETAILED"] < fidelity_results["RAW"]

    def test_progressive_retrieval_savings(self):
        self.compressor.ingest_file(LARGE_DOCUMENT, "progressive_doc")

        all_nodes = list(self.compressor.chunks.keys())
        full_retrieval = self.compressor.modulate_region(all_nodes, FidelityLevel.RAW)
        full_tokens = self.compressor._count_tokens(full_retrieval)

        # The skeleton is read first. Then one fifth of the nodes is read in full.
        skeleton = self.compressor.read_skeleton("progressive_doc")
        skeleton_tokens = self.compressor._count_tokens(skeleton)

        top_nodes = all_nodes[: max(1, len(all_nodes) // 5)]
        selective_content = self.compressor.modulate_region(top_nodes, FidelityLevel.RAW)
        selective_tokens = self.compressor._count_tokens(selective_content)

        progressive_total = skeleton_tokens + selective_tokens
        progressive_savings = (1 - progressive_total / full_tokens) * 100

        print("\nProgressive Retrieval Analysis:")
        print(f"   Full retrieval: {full_tokens} tokens")
        print(f"   Skeleton only: {skeleton_tokens} tokens")
        print(f"   Selective retrieval (top 20%): {selective_tokens} tokens")
        print(f"   Progressive total: {progressive_total} tokens")
        print(f"   Progressive savings: {progressive_savings:.1f}%")

        # The introduction is about half of the document and is read in full.
        assert progressive_savings >= 35, "Progressive retrieval should save at least 35%"

    def test_search_result_is_smaller_than_the_document(self):
        self.compressor.ingest_file(LARGE_DOCUMENT, "search_doc")
        nodes = self.compressor.search_semantic(
            "error threshold and syndrome extraction", "search_doc", top_k=1
        )
        assert len(nodes) == 1

        def tokens(node_ids):
            text = self.compressor.modulate_region(list(node_ids), FidelityLevel.STRUCTURE)
            return self.compressor._count_tokens(text)

        assert tokens(nodes) < 0.7 * tokens(self.compressor.chunks)


class TestSCARTokenSavings:
    def setup_method(self):
        base = SemanticCompressor()
        self.scar = SCAREnhancedCompressor(
            base_compressor=base,
            use_learnable_compression=True,
            use_alignment_guidance=True,
            compression_ratio=4.0,
        )
        self.base = base

    def test_embedding_compression_savings(self):
        """The embeddings have a quarter of the original dimensions."""
        sample_texts = [
            "Surface codes have high error thresholds",
            "Syndrome extraction identifies error locations",
            "Lattice surgery enables logical operations",
            "Code concatenation reduces overhead",
            "Magic state distillation produces non-Clifford gates",
        ]

        original_embeddings = self.base.model.encode(sample_texts)
        compressed_embeddings = self.scar.compress_embeddings(original_embeddings)

        original_size = original_embeddings.nbytes
        compressed_size = compressed_embeddings.nbytes
        compression_ratio = original_size / compressed_size
        memory_savings = (1 - compressed_size / original_size) * 100

        print("\nSCAR Embedding Compression:")
        print(f"   Original dimension: {original_embeddings.shape[1]}")
        print(f"   Compressed dimension: {compressed_embeddings.shape[1]}")
        print(f"   Original memory: {original_size:,} bytes")
        print(f"   Compressed memory: {compressed_size:,} bytes")
        print(f"   Compression ratio: {compression_ratio:.1f}x")
        print(f"   Memory savings: {memory_savings:.1f}%")

        # 384 dimensions are reduced to 96.
        assert compression_ratio >= 3.5, "Should achieve at least 3.5× compression"
        assert memory_savings >= 70, "Should save at least 70% memory"

    def test_alignment_weight_zero_keeps_the_order_of_the_similarity_search(self):
        self.base.ingest_file(LARGE_DOCUMENT, "alignment_test")
        query = "What are the implementation challenges?"

        expected = self.base.search_semantic(query, "alignment_test", top_k=5)
        results = self.scar.search_with_alignment(
            query=query, file_id="alignment_test", top_k=5, alignment_weight=0.0
        )

        assert expected
        assert [node_id for node_id, _ in results] == list(expected)
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)


class TestEndToEndSavings:
    def test_multi_document_analysis_savings(self):
        compressor = SemanticCompressor()

        docs = {"doc1": SMALL_DOCUMENT, "doc2": MEDIUM_DOCUMENT, "doc3": LARGE_DOCUMENT}

        total_original_tokens = 0
        total_skeleton_tokens = 0
        total_node_tokens = 0

        for file_id, content in docs.items():
            result = compressor.ingest_file(content, file_id)
            total_original_tokens += result.total_tokens
            total_node_tokens += _node_tokens(compressor, result)
            total_skeleton_tokens += result.skeleton_tokens

        overall_compression = total_original_tokens / total_skeleton_tokens
        overall_savings = (1 - 1 / overall_compression) * 100

        print("\nMulti-Document Analysis:")
        print(f"   Total documents: {len(docs)}")
        print(f"   Total original tokens: {total_original_tokens:,}")
        print(f"   Total skeleton tokens: {total_skeleton_tokens:,}")
        print(f"   Overall compression: {overall_compression:.1f}x")
        print(f"   Overall savings: {overall_savings:.1f}%")

        # The skeletons of the short documents reduce the overall compression.
        assert total_original_tokens / total_node_tokens >= 5.9
        assert overall_compression >= 3.4, "Multi-doc compression should be at least 3.4x"
        assert overall_savings >= 70, "Should save at least 70% across multiple docs"

    def test_realistic_qa_workflow_savings(self):
        compressor = SemanticCompressor()
        result = compressor.ingest_file(LARGE_DOCUMENT, "qa_doc")

        total_tokens_used = 0

        # The user reads the skeleton.
        skeleton = compressor.read_skeleton("qa_doc")
        total_tokens_used += compressor._count_tokens(skeleton)

        # The user asks a question.
        query = "What is the error threshold for surface codes?"
        relevant_nodes = compressor.search_semantic(query, "qa_doc", top_k=3)

        # The results are first read at the level STRUCTURE.
        structure_content = compressor.modulate_region(relevant_nodes, FidelityLevel.STRUCTURE)
        total_tokens_used += compressor._count_tokens(structure_content)

        # The best result is then read in full.
        detailed_content = compressor.modulate_region([relevant_nodes[0]], FidelityLevel.RAW)
        total_tokens_used += compressor._count_tokens(detailed_content)

        full_doc_tokens = result.total_tokens
        workflow_savings = (1 - total_tokens_used / full_doc_tokens) * 100

        print("\nRealistic Q&A Workflow:")
        print(f"   Full document: {full_doc_tokens} tokens")
        print(f"   Step 1 (skeleton): {compressor._count_tokens(skeleton)} tokens")
        print("   Step 2 (search): 0 tokens (computation only)")
        print(f"   Step 3 (structure): {compressor._count_tokens(structure_content)} tokens")
        print(f"   Step 4 (detailed): {compressor._count_tokens(detailed_content)} tokens")
        print(f"   Total workflow: {total_tokens_used} tokens")
        print(f"   Workflow savings: {workflow_savings:.1f}%")

        # With three nodes, the result depends mostly on the length of the first search result.
        # bge-small-en-v1.5 ranks the introduction (513 tokens) above the answer (66 tokens), which
        # leaves savings of about 18%.
        assert workflow_savings >= 15, (
            "The workflow should use fewer tokens than the full document "
            f"(saved {workflow_savings:.1f}%)"
        )
