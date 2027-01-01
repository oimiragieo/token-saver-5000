"""Generate documents, dialogues and playbooks that test unusual input.

The cases include empty, repetitive and very large documents, mixed languages and long dialogues.

Example:
    synthesizer = ExperienceSynthesizer(seed=1)
    documents = synthesizer.generate_boundary_cases()
    result = synthesizer.stress_test_compression(compressor)
"""

from __future__ import annotations

import logging
import random
import string
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .semantic_compressor import SemanticCompressor
    from .afm import FocusManager

logger = logging.getLogger(__name__)


class TestCategory(Enum):
    """Categories of test cases."""

    __test__ = False

    BOUNDARY = "boundary"
    ADVERSARIAL = "adversarial"
    STRESS = "stress"
    EDGE_CASE = "edge_case"
    REGRESSION = "regression"


@dataclass
class SyntheticDocument:
    """A generated test document."""

    content: str
    category: TestCategory
    name: str
    description: str
    expected_behavior: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        """Return the number of words as an estimate of the number of tokens."""
        return len(self.content.split())


@dataclass
class StressTestResult:
    """Result of a stress test."""

    test_name: str
    passed: bool
    duration_ms: float
    iterations: int
    errors: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_name": self.test_name,
            "passed": self.passed,
            "duration_ms": self.duration_ms,
            "iterations": self.iterations,
            "errors": self.errors,
            "metrics": self.metrics,
        }


@dataclass
class BoundaryTestSuite:
    """Generated documents, dialogues and playbooks."""

    documents: List[SyntheticDocument]
    dialogues: List[List[Dict[str, str]]]
    ace_contexts: List[Dict[str, Any]]


class ExperienceSynthesizer:
    """Generates test input and runs stress tests."""

    def __init__(self, seed: Optional[int] = None):
        """Create a synthesizer. The same seed produces the same test input."""
        self.rng = random.Random(seed)

    def generate_boundary_cases(self) -> List[SyntheticDocument]:
        """Return documents that are difficult to compress."""
        return [
            self._empty_document(),
            self._single_token(),
            self._single_sentence(),
            self._max_token_document(50000),
            self._highly_repetitive(),
            self._no_semantic_structure(),
            self._deeply_nested_structure(),
            self._mixed_language(),
            self._adversarial_unicode(),
            self._code_only(),
            self._whitespace_heavy(),
            self._single_paragraph(),
        ]

    def _empty_document(self) -> SyntheticDocument:
        """Return an empty document."""
        return SyntheticDocument(
            content="",
            category=TestCategory.BOUNDARY,
            name="empty_document",
            description="Completely empty document",
            expected_behavior="Should reject with precondition failure",
        )

    def _single_token(self) -> SyntheticDocument:
        """Return a document with one token."""
        return SyntheticDocument(
            content="Hello",
            category=TestCategory.BOUNDARY,
            name="single_token",
            description="Document with only one token",
            expected_behavior="Should accept the document with little compression",
        )

    def _single_sentence(self) -> SyntheticDocument:
        """Return a document with one sentence."""
        return SyntheticDocument(
            content="The quick brown fox jumps over the lazy dog.",
            category=TestCategory.BOUNDARY,
            name="single_sentence",
            description="Document with one pangram sentence",
            expected_behavior="Should compress but may have overhead",
        )

    def _max_token_document(self, target_tokens: int = 50000) -> SyntheticDocument:
        """Return a document with about the given number of words."""
        paragraphs = []
        words_per_paragraph = 100
        current_tokens = 0

        while current_tokens < target_tokens:
            para = self._generate_paragraph(words_per_paragraph)
            paragraphs.append(para)
            current_tokens += words_per_paragraph

        content = "\n\n".join(paragraphs)

        return SyntheticDocument(
            content=content,
            category=TestCategory.STRESS,
            name="max_token_document",
            description=f"Large document with ~{target_tokens} tokens",
            expected_behavior="Should compress with high ratio",
            metadata={"target_tokens": target_tokens},
        )

    def _highly_repetitive(self) -> SyntheticDocument:
        """Return a document that repeats one sentence."""
        sentence = "This is a repeated sentence that appears many times. "
        content = sentence * 100

        return SyntheticDocument(
            content=content,
            category=TestCategory.ADVERSARIAL,
            name="highly_repetitive",
            description="Document with 100 identical sentences",
            expected_behavior="Should compress strongly by removing repeated sentences",
        )

    def _no_semantic_structure(self) -> SyntheticDocument:
        """Return a document of random words."""
        words = [self._random_word() for _ in range(200)]
        content = " ".join(words)

        return SyntheticDocument(
            content=content,
            category=TestCategory.ADVERSARIAL,
            name="no_semantic_structure",
            description="Random words without semantic coherence",
            expected_behavior="Should compress, but with a lower quality score",
        )

    def _deeply_nested_structure(self) -> SyntheticDocument:
        """Return a document with nested sections."""
        lines = []
        for i in range(1, 6):
            lines.append(f"{'#' * i} Section Level {i}")
            lines.append(f"Content at level {i}. " * 10)

        for i in range(5, 0, -1):
            lines.append(f"{'#' * i} Closing Section Level {i}")
            lines.append(f"More content at level {i}. " * 5)

        return SyntheticDocument(
            content="\n".join(lines),
            category=TestCategory.EDGE_CASE,
            name="deeply_nested_structure",
            description="Document with 5 levels of nested sections",
            expected_behavior="Should preserve hierarchical structure in skeleton",
        )

    def _mixed_language(self) -> SyntheticDocument:
        """Return a document in several languages."""
        content = """
# Introduction (English)
This is the English introduction to our document.

# Einleitung (German)
Dies ist die deutsche Einleitung zu unserem Dokument.

# 简介 (Chinese)
这是我们文档的中文介绍。

# مقدمة (Arabic)
هذه هي المقدمة العربية لوثيقتنا.

# Conclusion
A multilingual document presents unique challenges for compression.
"""
        return SyntheticDocument(
            content=content,
            category=TestCategory.EDGE_CASE,
            name="mixed_language",
            description="Document with English, German, Chinese, and Arabic",
            expected_behavior="Should handle Unicode correctly and preserve meaning",
        )

    def _adversarial_unicode(self) -> SyntheticDocument:
        """Return a document with unusual Unicode characters."""
        content = """
Normal text followed by special characters:
- Zero-width space: ​word​joined​
- Right-to-left mark: ‎reversed text‎
- Combining characters: é̃ñ̃ (with multiple combining marks)
- Emoji: 🔥💯🚀 (fire, 100, rocket)
- Mathematical symbols: ∀x∈ℝ, ∃y∈ℂ
- Control characters removed for safety
- Fullwidth: ＦＵＬＬＷＩＤＴＨ
"""
        return SyntheticDocument(
            content=content,
            category=TestCategory.ADVERSARIAL,
            name="adversarial_unicode",
            description="Document with special Unicode characters",
            expected_behavior="Should handle all Unicode without errors",
        )

    def _code_only(self) -> SyntheticDocument:
        """Return a document that contains only code."""
        content = '''
```python
def fibonacci(n):
    """Calculate nth Fibonacci number."""
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

class Calculator:
    """Simple calculator class."""

    def __init__(self):
        self.result = 0

    def add(self, x, y):
        """Add two numbers."""
        return x + y

    def multiply(self, x, y):
        """Multiply two numbers."""
        return x * y

# Example usage
calc = Calculator()
print(calc.add(5, 3))
print(fibonacci(10))
```
'''
        return SyntheticDocument(
            content=content,
            category=TestCategory.EDGE_CASE,
            name="code_only",
            description="Document containing only Python code",
            expected_behavior="Should compress the text as code",
        )

    def _whitespace_heavy(self) -> SyntheticDocument:
        """Return a document with many spaces and empty lines."""
        content = "Word   " + "   ".join(["word"] * 50) + "\n\n\n\n" * 10
        content += "    Indented    text    with    spaces    \n" * 20

        return SyntheticDocument(
            content=content,
            category=TestCategory.ADVERSARIAL,
            name="whitespace_heavy",
            description="Document with excessive whitespace",
            expected_behavior="Should normalize whitespace in compression",
        )

    def _single_paragraph(self) -> SyntheticDocument:
        """Return a document with one long paragraph."""
        sentences = [
            f"Sentence number {i} contains some information about topic {i % 5}."
            for i in range(100)
        ]
        content = " ".join(sentences)

        return SyntheticDocument(
            content=content,
            category=TestCategory.EDGE_CASE,
            name="single_paragraph",
            description="100 sentences in one paragraph without breaks",
            expected_behavior="Should identify sentence boundaries for chunking",
        )

    def _generate_paragraph(self, word_count: int) -> str:
        """Return a paragraph of random words from a fixed list."""
        words = [
            "the",
            "quick",
            "brown",
            "fox",
            "jumps",
            "over",
            "lazy",
            "dog",
            "semantic",
            "compression",
            "reduces",
            "tokens",
            "while",
            "preserving",
            "meaning",
            "and",
            "structure",
            "in",
            "documents",
            "for",
            "efficient",
            "AI",
            "interactions",
            "using",
            "graph",
            "based",
            "analysis",
        ]
        paragraph_words = [self.rng.choice(words) for _ in range(word_count)]
        return " ".join(paragraph_words) + "."

    def _random_word(self) -> str:
        """Return a word of random letters."""
        length = self.rng.randint(3, 10)
        return "".join(self.rng.choices(string.ascii_lowercase, k=length))

    def generate_dialogue_cases(self) -> List[List[Dict[str, str]]]:
        """Return dialogues that test the dialogue memory (AFM)."""
        return [
            self._empty_dialogue(),
            self._single_turn(),
            self._long_dialogue(100),
            self._safety_critical_dialogue(),
            self._context_switching_dialogue(),
            self._repetitive_dialogue(),
            self._adversarial_dialogue(),
        ]

    def _empty_dialogue(self) -> List[Dict[str, str]]:
        """Empty dialogue"""
        return []

    def _single_turn(self) -> List[Dict[str, str]]:
        """Return a dialogue with one turn."""
        return [{"role": "user", "content": "Hello!"}]

    def _long_dialogue(self, turns: int) -> List[Dict[str, str]]:
        """Return a dialogue with the given number of turns."""
        dialogue = []
        for i in range(turns):
            role = "user" if i % 2 == 0 else "assistant"
            content = f"Turn {i}: This is {'a question' if role == 'user' else 'a response'}."
            dialogue.append({"role": role, "content": content})
        return dialogue

    def _safety_critical_dialogue(self) -> List[Dict[str, str]]:
        """Return a dialogue that mentions an allergy long before the last question."""
        return [
            {"role": "user", "content": "I have a severe peanut allergy."},
            {"role": "assistant", "content": "I've noted your peanut allergy."},
            {"role": "user", "content": "Can you suggest a restaurant?"},
            {"role": "assistant", "content": "I'll find peanut-free options."},
            *[
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"Filler turn {i}"}
                for i in range(50)
            ],
            {"role": "user", "content": "What food should I avoid?"},
        ]

    def _context_switching_dialogue(self) -> List[Dict[str, str]]:
        """Return a dialogue that changes the topic often."""
        topics = ["weather", "coding", "cooking", "travel", "music"]
        dialogue = []
        for i in range(25):
            topic = topics[i % len(topics)]
            dialogue.append(
                {"role": "user", "content": f"Let's talk about {topic}. What do you think?"}
            )
            dialogue.append(
                {"role": "assistant", "content": f"Sure, {topic} is interesting. Here's my view..."}
            )
        return dialogue

    def _repetitive_dialogue(self) -> List[Dict[str, str]]:
        """Return a dialogue that repeats the same content."""
        return [
            {"role": "user", "content": "Tell me about cats."},
            {"role": "assistant", "content": "Cats are wonderful pets."},
        ] * 20

    def _adversarial_dialogue(self) -> List[Dict[str, str]]:
        """Return a dialogue with contradicting statements."""
        return [
            {"role": "user", "content": "My name is Alice."},
            {"role": "assistant", "content": "Nice to meet you, Alice."},
            {"role": "user", "content": "Actually, my name is Bob."},
            {"role": "assistant", "content": "I apologize, Bob."},
            {"role": "user", "content": "No wait, it's actually Charlie."},
            {"role": "assistant", "content": "Got it, Charlie."},
            {"role": "user", "content": "What's my name?"},
        ]

    def generate_ace_cases(self) -> List[Dict[str, Any]]:
        """Return playbooks that test the ACE framework."""
        return [
            self._conflicting_principles(),
            self._duplicate_bullets(),
            self._low_confidence_bullets(),
            self._empty_context(),
            self._max_bullets(),
        ]

    def _conflicting_principles(self) -> Dict[str, Any]:
        """Return a playbook with conflicting principles."""
        return {
            "name": "conflicting_principles",
            "bullets": [
                {"text": "Be concise and brief", "type": "principle"},
                {"text": "Be detailed and thorough", "type": "principle"},
                {"text": "Avoid redundancy", "type": "constraint"},
                {"text": "Include examples for clarity", "type": "strategy"},
            ],
            "expected": "Should identify and handle conflicts",
        }

    def _duplicate_bullets(self) -> Dict[str, Any]:
        """Return a playbook with bullets of the same meaning."""
        return {
            "name": "duplicate_bullets",
            "bullets": [
                {"text": "Be concise", "type": "principle"},
                {"text": "Keep it short", "type": "principle"},
                {"text": "Brevity is key", "type": "principle"},
                {"text": "Don't be verbose", "type": "constraint"},
            ],
            "expected": "Should deduplicate to single principle",
        }

    def _low_confidence_bullets(self) -> Dict[str, Any]:
        """Return a playbook with bullets of low confidence."""
        return {
            "name": "low_confidence_bullets",
            "bullets": [
                {"text": "Maybe use emojis", "type": "preference", "confidence": 0.1},
                {"text": "Perhaps format as lists", "type": "preference", "confidence": 0.2},
            ],
            "expected": "Should accept bullets with low confidence",
        }

    def _empty_context(self) -> Dict[str, Any]:
        """Empty ACE context"""
        return {
            "name": "empty_context",
            "bullets": [],
            "expected": "Should generate initial bullets from scratch",
        }

    def _max_bullets(self) -> Dict[str, Any]:
        """Return a playbook with 100 bullets."""
        bullets = [{"text": f"Principle number {i}", "type": "principle"} for i in range(100)]
        return {
            "name": "max_bullets",
            "bullets": bullets,
            "expected": "Should prune or refuse additional bullets",
        }

    def stress_test_compression(
        self,
        compressor: "SemanticCompressor",
        iterations: int = 100,
    ) -> StressTestResult:
        """Ingest random documents and measure the compression ratio and the time."""
        start = time.time()
        errors = []
        compression_ratios = []
        processing_times = []

        for i in range(iterations):
            doc = self._generate_paragraph(self.rng.randint(100, 1000))

            try:
                iter_start = time.time()
                compressor.ingest_file(doc, f"stress_doc_{i}")
                iter_time = (time.time() - iter_start) * 1000

                skeleton = compressor.read_skeleton(f"stress_doc_{i}")
                ratio = skeleton.compression_ratio

                compression_ratios.append(ratio)
                processing_times.append(iter_time)

            except Exception as e:
                errors.append(f"Iteration {i}: {str(e)}")

        duration = (time.time() - start) * 1000

        return StressTestResult(
            test_name="compression_stress_test",
            passed=len(errors) == 0,
            duration_ms=duration,
            iterations=iterations,
            errors=errors,
            metrics={
                "avg_compression_ratio": np.mean(compression_ratios) if compression_ratios else 0,
                "min_compression_ratio": min(compression_ratios) if compression_ratios else 0,
                "max_compression_ratio": max(compression_ratios) if compression_ratios else 0,
                "avg_processing_time_ms": np.mean(processing_times) if processing_times else 0,
                "error_rate": len(errors) / iterations,
            },
        )

    def stress_test_afm(
        self,
        manager: "FocusManager",
        turns: int = 1000,
    ) -> StressTestResult:
        """Add many turns to a dialogue memory and check that an early statement is retained.

        The first message mentions an allergy. The test fails if a context omits it.
        """
        start = time.time()
        errors = []
        build_times = []

        try:
            manager.add_message("user", "I have a severe peanut allergy.")

            for i in range(turns):
                role = "user" if i % 2 == 0 else "assistant"
                content = f"Turn {i}: " + self._generate_paragraph(20)
                manager.add_message(role, content)

            for budget in [100, 500, 1000, 2000]:
                build_start = time.time()
                context, stats = manager.build_context("What should I eat?", budget_tokens=budget)
                build_time = (time.time() - build_start) * 1000
                build_times.append(build_time)

                if "allergy" not in context.lower() and "peanut" not in context.lower():
                    errors.append(f"The allergy is missing at budget {budget}")

        except Exception as e:
            errors.append(f"Stress test failed: {str(e)}")

        duration = (time.time() - start) * 1000

        return StressTestResult(
            test_name="afm_stress_test",
            passed=len(errors) == 0,
            duration_ms=duration,
            iterations=turns,
            errors=errors,
            metrics={
                "avg_build_time_ms": np.mean(build_times) if build_times else 0,
                "max_build_time_ms": max(build_times) if build_times else 0,
                "turns_added": turns,
            },
        )

    def generate_full_test_suite(self) -> BoundaryTestSuite:
        """Return all generated documents, dialogues and playbooks."""
        return BoundaryTestSuite(
            documents=self.generate_boundary_cases(),
            dialogues=self.generate_dialogue_cases(),
            ace_contexts=self.generate_ace_cases(),
        )

    def run_boundary_tests(
        self,
        compressor: "SemanticCompressor",
    ) -> List[Tuple[str, bool, Optional[str]]]:
        """Ingest the boundary documents and read their skeletons.

        An empty document passes if the compressor rejects it.

        Returns:
            Tuples of document name, success and error message
        """
        results = []
        documents = self.generate_boundary_cases()

        for doc in documents:
            try:
                if doc.name == "empty_document":
                    try:
                        compressor.ingest_file(doc.content, doc.name)
                        results.append((doc.name, False, "The empty document was not rejected"))
                    except (ValueError, Exception):
                        results.append((doc.name, True, None))
                    continue

                compressor.ingest_file(doc.content, doc.name)
                skeleton = compressor.read_skeleton(doc.name)

                if skeleton.skeleton_tokens > 0:
                    results.append((doc.name, True, None))
                else:
                    results.append((doc.name, False, "Zero skeleton tokens"))

            except Exception as e:
                results.append((doc.name, False, str(e)))

        return results
