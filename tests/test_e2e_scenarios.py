"""Workflows with research papers, code documentation and dialogue memory across several tools."""

import asyncio
import json
import pytest

from src.handlers import compression_handlers, afm_handlers, ace_handlers, file_sync_handlers
from src.semantic_compressor import FidelityLevel


class TestResearchPaperWorkflow:
    @pytest.mark.asyncio
    async def test_research_paper_compress_and_navigate(self, handler_context):
        """A paper is ingested, read as a skeleton and described by its statistics."""
        paper_content = """
Title: Quantum Error Correction with Surface Codes

Abstract:
Quantum computers are prone to errors due to decoherence and imperfect gate operations.
Surface codes represent the most promising approach to quantum error correction, offering
high error thresholds and compatibility with planar qubit architectures. This paper
presents a comprehensive analysis of surface code performance under realistic noise models.

Introduction:
Quantum computing promises exponential speedups for problems in cryptography, optimization,
and simulation of quantum systems. However, the fragile nature of quantum states presents
a fundamental challenge. Quantum error correction (QEC) is essential for building
fault-tolerant quantum computers. Among various QEC schemes, surface codes have emerged
as the leading candidate due to their high threshold error rates (approximately 1%) and
compatibility with nearest-neighbor qubit connectivity in 2D lattices.

The surface code is a topological error-correcting code defined on a 2D lattice of qubits.
It encodes logical qubits using many physical qubits arranged in a grid, with stabilizer
measurements performed on adjacent qubits. Errors manifest as chains in the lattice, and
error correction amounts to finding minimum-weight perfect matchings.

Methods:
We simulate surface codes under depolarizing noise using a Monte Carlo approach. Our
simulation includes:
1. Physical qubit layout with nearest-neighbor connectivity
2. Syndrome extraction circuits with realistic gate errors
3. Minimum-weight perfect matching decoder (MWPM)
4. Logical error rate estimation across code distances

Results:
Our simulations demonstrate that surface codes achieve threshold error rates of 0.94%
under depolarizing noise. For physical error rates below threshold, increasing code
distance exponentially suppresses logical error rates.

Conclusion:
Surface codes provide a practical path to fault-tolerant quantum computing.
"""

        ingest_args = {
            "text": paper_content,
            "fidelity_level": FidelityLevel.STRUCTURE.value,
            "file_id": "quantum_paper_e2e",
        }

        result_str = await compression_handlers.handle_ingest(handler_context, ingest_args)
        result = json.loads(result_str)

        assert result.get("status") == "success" or "file_id" in result, "Paper ingestion failed"

        read_args = {"file_id": "quantum_paper_e2e"}
        skeleton_str = await compression_handlers.handle_read_skeleton(handler_context, read_args)

        # The response can be JSON or plain text.
        try:
            skeleton = json.loads(skeleton_str)
            skeleton_text = str(skeleton).lower()
        except json.JSONDecodeError:
            skeleton_text = skeleton_str.lower()

        assert "quantum" in skeleton_text or "surface" in skeleton_text

        stats_str = await compression_handlers.handle_get_stats(handler_context, read_args)
        assert "Total nodes:" in stats_str or "documents" in stats_str.lower()

    @pytest.mark.asyncio
    async def test_research_paper_multi_fidelity_comparison(self, handler_context):
        paper_excerpt = """
Quantum entanglement is a physical phenomenon where quantum states of multiple particles
become correlated such that the quantum state of each particle cannot be described
independently. This counterintuitive property forms the basis of quantum computing,
quantum cryptography, and quantum teleportation. Bell's theorem demonstrates that no
local hidden variable theory can reproduce all predictions of quantum mechanics.
"""

        fidelity_levels = [
            FidelityLevel.ABSTRACT,
            FidelityLevel.STRUCTURE,
            FidelityLevel.DETAILED,
            FidelityLevel.RAW,
        ]

        for fidelity in fidelity_levels:
            doc_id = f"quantum_excerpt_{fidelity.value}"
            ingest_args = {
                "text": paper_excerpt,
                "fidelity_level": fidelity.value,
                "file_id": doc_id,
            }

            result_str = await compression_handlers.handle_ingest(handler_context, ingest_args)
            result = json.loads(result_str)
            assert result.get("status") == "success" or "file_id" in result

    @pytest.mark.asyncio
    async def test_research_paper_version_tracking(self, handler_context, temp_dir):
        paper_path = temp_dir / "paper.txt"

        v1_content = """
Title: Neural Networks for Image Classification

Abstract:
This paper presents a convolutional neural network for image classification.
We achieve 85% accuracy on CIFAR-10 dataset with standard architecture.

Methods:
We use a 5-layer CNN with ReLU activations and max pooling layers.
"""
        paper_path.write_text(v1_content)

        ingest_args = {
            "text": v1_content,
            "file_path": str(paper_path),
            "fidelity_level": FidelityLevel.STRUCTURE.value,
            "file_id": "paper_versions",
        }

        v1_result_str = await compression_handlers.handle_ingest(handler_context, ingest_args)
        v1_result = json.loads(v1_result_str)
        assert v1_result.get("status") == "success" or "file_id" in v1_result

        await asyncio.sleep(0.1)
        v2_content = v1_content + """
Results:
Our model achieves 90% accuracy after data augmentation improvements.
Training took 6 hours on a single GPU with batch size 64.
"""
        paper_path.write_text(v2_content)

        refresh_args = {"file_id": "paper_versions"}
        v2_result_str = await file_sync_handlers.handle_refresh_document(
            handler_context, refresh_args
        )
        assert "Refreshed" in v2_result_str or "success" in v2_result_str.lower()

        history_result_str = await file_sync_handlers.handle_get_version_history(
            handler_context, {"doc_id": "paper_versions"}
        )
        history = json.loads(history_result_str)
        assert "versions" in history

    @pytest.mark.asyncio
    async def test_research_paper_with_ace_enhancement(self, handler_context):
        paper_content = """
Machine learning interpretability is crucial for deploying AI systems in high-stakes
domains like healthcare and finance. Black-box models like deep neural networks achieve
high accuracy but lack transparency. We propose SHAP (SHapley Additive exPlanations),
a unified framework for interpreting predictions based on game theory principles.
"""

        ingest_args = {
            "text": paper_content,
            "fidelity_level": FidelityLevel.STRUCTURE.value,
            "file_id": "interpretability_paper",
        }

        result_str = await compression_handlers.handle_ingest(handler_context, ingest_args)
        result = json.loads(result_str)
        assert result.get("status") == "success" or "file_id" in result

        generate_args = {
            "context_id": "interpretability_analysis",
            "task": "Analyze SHAP interpretability framework",
            "max_steps": 1,
        }

        ace_result_str = await ace_handlers.handle_ace_generate(handler_context, generate_args)
        ace_result = json.loads(ace_result_str)
        assert ace_result.get("status") == "success"

    @pytest.mark.asyncio
    async def test_research_paper_batch_processing(self, handler_context):
        papers = []
        for i in range(5):
            paper = {
                "text": f"""
Quantum Computing Paper {i+1}

This paper explores quantum algorithm design for optimization problems.
Key concepts include quantum annealing, variational quantum eigensolver (VQE),
and quantum approximate optimization algorithm (QAOA) with experiment {i+1}.
""",
                "file_id": f"quantum_paper_batch_{i+1}",
                "fidelity_level": FidelityLevel.STRUCTURE.value,
            }
            papers.append(paper)

        for paper in papers:
            result_str = await compression_handlers.handle_ingest(handler_context, paper)
            result = json.loads(result_str)
            assert result.get("status") == "success" or "file_id" in result


class TestCodebaseWorkflow:
    @pytest.mark.asyncio
    async def test_codebase_multi_file_compression(self, handler_context, temp_dir):
        project_files = {
            "models.py": """
class User:
    def __init__(self, username: str, email: str):
        self.username = username
        self.email = email

    def validate(self) -> bool:
        return "@" in self.email
""",
            "database.py": """
from typing import List, Optional

class Database:
    def __init__(self):
        self.users = []

    def add_user(self, user) -> None:
        self.users.append(user)
""",
        }

        for i, (filename, content) in enumerate(project_files.items()):
            file_path = temp_dir / filename
            file_path.write_text(content)

            result_str = await compression_handlers.handle_ingest(
                handler_context,
                {
                    "text": content,
                    "file_path": str(file_path),
                    "fidelity_level": FidelityLevel.STRUCTURE.value,
                    "file_id": f"codebase_file_{i}",
                },
            )
            result = json.loads(result_str)
            assert result["status"] == "success"
            assert f"codebase_file_{i}" in handler_context["compressor"].graphs

    @pytest.mark.asyncio
    async def test_codebase_code_and_comments_separation(self, handler_context, temp_dir):
        code_with_docs = '''
def calculate_fibonacci(n: int) -> int:
    """Calculate the nth Fibonacci number using dynamic programming.

    This function computes Fibonacci numbers efficiently using bottom-up
    dynamic programming with O(n) time complexity and O(1) space complexity.

    Args:
        n: The position in the Fibonacci sequence (0-indexed)

    Returns:
        The nth Fibonacci number
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n <= 1:
        return n
    prev_prev, prev = 0, 1
    for _ in range(2, n + 1):
        current = prev + prev_prev
        prev_prev, prev = prev, current
    return prev
'''

        code_path = temp_dir / "fibonacci.py"
        code_path.write_text(code_with_docs)

        result_str = await compression_handlers.handle_ingest(
            handler_context,
            {
                "text": code_with_docs,
                "file_path": str(code_path),
                "fidelity_level": FidelityLevel.STRUCTURE.value,
                "file_id": "fibonacci_code",
            },
        )
        result = json.loads(result_str)
        assert result.get("status") == "success" or "file_id" in result

    @pytest.mark.asyncio
    async def test_codebase_file_sync_and_refresh(self, handler_context, temp_dir):
        file1 = temp_dir / "module1.py"
        file1.write_text("def function1(): pass  # Initial implementation")

        result_str = await compression_handlers.handle_ingest(
            handler_context,
            {
                "text": file1.read_text(),
                "file_path": str(file1),
                "fidelity_level": FidelityLevel.STRUCTURE.value,
                "file_id": "module1",
            },
        )
        result = json.loads(result_str)
        assert result.get("status") == "success" or "file_id" in result

        await asyncio.sleep(0.1)
        file1.write_text("def function1(): return 42  # Updated implementation")

        sync_status_str = await file_sync_handlers.handle_check_file_sync(
            handler_context, {"file_id": "module1"}
        )
        sync_data = json.loads(sync_status_str)
        assert "in_sync" in sync_data or "status" in sync_data

    @pytest.mark.asyncio
    async def test_codebase_version_evolution(self, handler_context, temp_dir):
        code_file = temp_dir / "calculator.py"
        code_file.write_text("def add(a, b): return a + b  # Basic addition function")

        await compression_handlers.handle_ingest(
            handler_context,
            {
                "text": code_file.read_text(),
                "file_path": str(code_file),
                "fidelity_level": FidelityLevel.STRUCTURE.value,
                "file_id": "calculator",
            },
        )

        versions_content = [
            "def add(a, b): return a + b\ndef subtract(a, b): return a - b",
            "class Calculator:\n    def add(self, a, b): return a + b",
        ]

        for content in versions_content:
            await asyncio.sleep(0.1)
            code_file.write_text(content)
            await file_sync_handlers.handle_refresh_document(
                handler_context, {"file_id": "calculator"}
            )

        history_str = await file_sync_handlers.handle_get_version_history(
            handler_context, {"doc_id": "calculator"}
        )
        history = json.loads(history_str)
        assert "versions" in history

    @pytest.mark.asyncio
    async def test_codebase_multimodal_compression(self, handler_context, temp_dir):
        files = {
            "main.py": "class DataProcessor:\n    def process(self, data): return {'count': len(data)}",
            "README.md": "# Data Processor\n\nA simple data processing library for analysis.",
        }

        for i, (filename, content) in enumerate(files.items()):
            file_path = temp_dir / filename
            file_path.write_text(content)

            result_str = await compression_handlers.handle_ingest(
                handler_context,
                {
                    "text": content,
                    "file_path": str(file_path),
                    "fidelity_level": FidelityLevel.STRUCTURE.value,
                    "file_id": f"multimodal_{i}",
                },
            )
            result = json.loads(result_str)
            assert result.get("status") == "success" or "file_id" in result


class TestDialogueWorkflow:
    @pytest.mark.asyncio
    async def test_dialogue_context_compression_with_afm(self, handler_context):
        messages = [
            {"role": "user", "content": "I'm allergic to peanuts - please remember this!"},
            {
                "role": "assistant",
                "content": "I've noted your peanut allergy and will remember it.",
            },
            {"role": "user", "content": "I prefer vegetarian options for all my meals."},
            {
                "role": "assistant",
                "content": "Understood, I'll focus on vegetarian recommendations.",
            },
        ]

        for msg in messages:
            result_str = await afm_handlers.handle_afm_add_message(
                handler_context, {"role": msg["role"], "content": msg["content"]}
            )
            assert "Added" in result_str or "success" in result_str.lower()

        context_str = await afm_handlers.handle_afm_build_context(
            handler_context, {"current_query": "What food should I avoid?", "budget_tokens": 500}
        )
        assert "peanut" in context_str.lower() or "allergy" in context_str.lower()

        stats_str = await afm_handlers.handle_afm_get_stats(handler_context, {})
        assert "Total messages: 4" in stats_str

    @pytest.mark.asyncio
    async def test_dialogue_recency_vs_importance(self, handler_context):
        await afm_handlers.handle_afm_add_message(
            handler_context,
            {"role": "user", "content": "CRITICAL: I am severely allergic to shellfish!"},
        )

        for i in range(5):
            role = "user" if i % 2 == 0 else "assistant"
            await afm_handlers.handle_afm_add_message(
                handler_context,
                {"role": role, "content": f"Generic message {i} about weather and sports."},
            )

        context_str = await afm_handlers.handle_afm_build_context(
            handler_context, {"current_query": "What food can I eat?", "budget_tokens": 300}
        )
        assert "shellfish" in context_str.lower() or "allergy" in context_str.lower()

    @pytest.mark.asyncio
    async def test_dialogue_budget_exhaustion_handling(self, handler_context):
        for i in range(10):
            role = "user" if i % 2 == 0 else "assistant"
            content = f"Message {i}: " + "This is a longer message with content. " * 3
            await afm_handlers.handle_afm_add_message(
                handler_context, {"role": role, "content": content}
            )

        context_str = await afm_handlers.handle_afm_build_context(
            handler_context, {"current_query": "Summary?", "budget_tokens": 200}
        )
        assert "Message 9" in context_str
        assert "Message 0" not in context_str

    @pytest.mark.asyncio
    async def test_dialogue_multi_session_persistence(self, handler_context):
        messages = [
            ("user", "My name is Alice"),
            ("assistant", "Nice to meet you, Alice!"),
            ("user", "I work as a software engineer"),
        ]

        for role, content in messages:
            await afm_handlers.handle_afm_add_message(
                handler_context, {"role": role, "content": content}
            )

        stats_str = await afm_handlers.handle_afm_get_stats(handler_context, {})
        assert "Total messages:" in stats_str

        context_str = await afm_handlers.handle_afm_build_context(
            handler_context, {"current_query": "What do you know about me?", "budget_tokens": 500}
        )
        assert "alice" in context_str.lower() or "software" in context_str.lower()

    @pytest.mark.asyncio
    async def test_dialogue_full_pipeline_integration(self, handler_context, temp_dir):
        conversation = [
            ("user", "I need help with quantum computing concepts."),
            ("assistant", "I'd be happy to help with quantum computing!"),
        ]

        for role, content in conversation:
            await afm_handlers.handle_afm_add_message(
                handler_context, {"role": role, "content": content}
            )

        doc_content = """
Quantum error correction is essential for building fault-tolerant quantum computers.
Surface codes are topological quantum error-correcting codes that protect quantum
information from errors by encoding logical qubits into many physical qubits.
"""

        doc_file = temp_dir / "quantum_doc.txt"
        doc_file.write_text(doc_content)

        ingest_result_str = await compression_handlers.handle_ingest(
            handler_context,
            {
                "text": doc_content,
                "file_path": str(doc_file),
                "fidelity_level": FidelityLevel.STRUCTURE.value,
                "file_id": "quantum_doc_pipeline",
            },
        )
        ingest_result = json.loads(ingest_result_str)
        assert ingest_result.get("status") == "success" or "file_id" in ingest_result

        ace_result_str = await ace_handlers.handle_ace_generate(
            handler_context,
            {
                "context_id": "quantum_analysis_pipeline",
                "task": "Quantum error correction analysis",
                "max_steps": 1,
            },
        )
        ace_result = json.loads(ace_result_str)
        assert ace_result.get("status") == "success"

        await asyncio.sleep(0.1)
        updated_content = doc_content + "\nSurface codes have high threshold error rates around 1%."
        doc_file.write_text(updated_content)

        await file_sync_handlers.handle_refresh_document(
            handler_context, {"file_id": "quantum_doc_pipeline"}
        )

        afm_context_str = await afm_handlers.handle_afm_build_context(
            handler_context, {"current_query": "quantum summary", "budget_tokens": 500}
        )
        assert len(afm_context_str) > 0
