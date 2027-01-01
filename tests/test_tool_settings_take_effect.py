"""Settings that a tool accepts must change what the server does."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src import embeddings
from src.adaptive_rate_allocator import ContextWindowAdapter
from src.blind_spot_detector import HaloEffectDetector
from src.code_compression_adapter import CodeCompressionAdapter
from src.connectors.github_connector import GitHubConnector
from src.connectors.s3_connector import S3Connector
from src.connectors.web_connector import WebConnector
from src.constants import get_evidence_similarity_threshold
from src.filter_rules import FilterRuleEngine
from src.handlers import compression_handlers_ingest as ingest_handlers
from src.handlers import compression_handlers_read as read_handlers
from src.handlers import token_optimization_handlers as option_handlers
from src.handlers.experimental_handlers import handle_multimodal_ingest

DOCUMENT = "\n\n".join(
    f"## Section {i}\n\n"
    + " ".join(
        f"Topic {i} item {j} covers {['caching', 'routing', 'billing', 'search'][(i + j) % 4]} "
        f"details number {i * j}."
        for j in range(12)
    )
    for i in range(20)
)


@pytest.fixture(scope="module")
def compressor():
    instance = CodeCompressionAdapter(skeleton_ratio="auto")
    instance.ingest_file(DOCUMENT, "plan")
    return instance


def _anchors(text: str) -> int:
    return text.count("[ANCHOR]")


class TestContextWindowAdaptation:
    def _adapt(self, compressor, available, maximum=100_000, priority=0.5):
        return ContextWindowAdapter(compressor).adapt_to_context_window(
            "plan", available_tokens=available, max_tokens=maximum, query_priority=priority
        )

    def test_more_room_gives_a_larger_skeleton(self, compressor):
        small = self._adapt(compressor, 10_000, priority=0.0)
        large = self._adapt(compressor, 100_000, priority=1.0)

        assert 0 < _anchors(small) < _anchors(large)
        for text in (small, large):
            percent = float(re.search(r"Selected skeleton ratio: ([\d.]+)%", text).group(1))
            assert _anchors(text) == max(1, int(20 * percent / 100))

    def test_the_same_call_gives_the_same_result(self, compressor):
        assert len({self._adapt(compressor, 50_000) for _ in range(6)}) == 1

    def test_the_result_is_reduced_until_it_fits(self, compressor):
        roomy = self._adapt(compressor, 90_000, priority=1.0)
        tight = self._adapt(compressor, 300, maximum=330, priority=1.0)

        assert _anchors(tight) < _anchors(roomy)

    def test_other_requests_keep_their_ratio(self, compressor):
        before = compressor.read_skeleton("plan")
        self._adapt(compressor, 1_000)

        assert compressor.skeleton_ratio == "auto"
        assert compressor.read_skeleton("plan") == before


class TestCompressionProfile:
    async def _ingest(self, context, file_id, **extra):
        result = await ingest_handlers.handle_ingest(
            context, {"file_id": file_id, "text": DOCUMENT, **extra}
        )
        assert json.loads(result)["status"] == "success"
        return _anchors(
            context["compressor"].read_skeleton(
                ingest_handlers._scoped_file_id(file_id, {"session_id": extra.get("session_id")})
            )
        )

    @pytest.mark.asyncio
    async def test_profile_sets_the_ratio_of_new_documents(self, handler_context):
        scope = {"session_id": "profile-ratio"}
        await option_handlers.handle_set_compression_profile(
            handler_context, {"profile_name": "minimal", **scope}
        )

        assert await self._ingest(handler_context, "small", **scope) == 1
        assert await self._ingest(handler_context, "explicit", skeleton_ratio=0.5, **scope) == 10
        assert await self._ingest(handler_context, "other", session_id="no-profile") == 16

    @pytest.mark.asyncio
    async def test_profile_sets_the_default_fidelity(self, handler_context):
        scope = {"session_id": "profile-fidelity"}
        await self._ingest(handler_context, "text", skeleton_ratio=0.5, **scope)
        node = next(
            key
            for key in handler_context["compressor"].chunks
            if "profile-fidelity" in key and key.endswith("_n3")
        )
        call = {"node_ids": [node], **scope}

        raw = await read_handlers.handle_modulate_region(handler_context, call)
        await option_handlers.handle_set_compression_profile(
            handler_context, {"profile_name": "minimal", **scope}
        )
        short = await read_handlers.handle_modulate_region(handler_context, call)
        explicit = await read_handlers.handle_modulate_region(
            handler_context, {**call, "fidelity_level": "RAW"}
        )

        assert len(short) < len(raw)
        assert "item 11" in explicit and "item 11" not in short

    @pytest.mark.asyncio
    async def test_no_profile_is_reported_as_such(self, handler_context):
        result = json.loads(
            await option_handlers.handle_get_compression_profile(
                handler_context, {"session_id": "never-configured"}
            )
        )

        assert result["active_profile"] is None
        assert "minimal" in result["available_profiles"]


@pytest.mark.parametrize(
    ("connector", "config", "item"),
    [
        (
            WebConnector(),
            {"pages": [{"url": "https://example.com/docs"}]},
            "https://example.com/docs",
        ),
        (S3Connector(), {"bucket": "team-files", "objects": [{"key": "a/b.md"}]}, "a/b.md"),
        (GitHubConnector(), {"repo": "octo/demo", "files": [{"path": "README.md"}]}, "README.md"),
    ],
)
def test_connectors_refuse_items_without_content(connector, config, item):
    with pytest.raises(ValueError, match="content") as error:
        connector.validate_config(config)

    assert item in str(error.value)


def test_scorer_settings_are_applied(monkeypatch):
    from src import constants
    from src.token_refiner import MIGConfig

    monkeypatch.setattr(constants, "MIG_DEFAULT_LAMBDA", 0.9)

    assert MIGConfig().lambda_redundancy == 0.9


@pytest.mark.asyncio
async def test_multimodal_ingest_refuses_images(handler_context):
    result = json.loads(
        await handle_multimodal_ingest(
            handler_context, {"doc_id": "d", "text_content": "text", "image_paths": ["a.png"]}
        )
    )

    assert "ingest_multimodal" in result["error"]


class TestEvidenceThreshold:
    """A check that accepts every text cannot warn about an unsupported one."""

    UNRELATED = [
        "How long should I boil eggs?",
        "Who painted the Night Watch?",
        "How do I prune a rose bush in winter?",
    ]

    @pytest.fixture(scope="class")
    def document(self):
        instance = CodeCompressionAdapter()
        instance.ingest_file(
            "## Retries\n\nA failed delivery is retried four times, and the delay doubles after "
            "each attempt.\n\n## Access\n\nRequests carry an API key that the gateway verifies "
            "before it forwards them.\n\n## Storage\n\nUploaded files are deleted after ninety "
            "days unless a customer extends the period.",
            "service",
        )
        return instance

    @pytest.mark.parametrize("query", UNRELATED)
    def test_unrelated_questions_have_no_evidence(self, document, query):
        assert not document.retrieve_evidence(query, file_id="service").sufficient

    @pytest.mark.parametrize(
        "query",
        [
            "How often is a failed delivery retried?",
            "How long are uploaded files kept?",
            "How does the gateway check who sends a request?",
        ],
    )
    def test_answered_questions_have_evidence(self, document, query):
        assert document.retrieve_evidence(query, file_id="service").sufficient

    def test_answers_are_compared_with_the_document(self, document):
        detector = HaloEffectDetector(document)

        assert detector.detect_hallucination("Boil the eggs for eight minutes.", "service")[0]
        assert not detector.detect_hallucination(
            "The service retries a failed delivery four times with a growing delay.", "service"
        )[0]

    def test_the_limit_depends_on_the_model(self):
        assert get_evidence_similarity_threshold("BAAI/bge-small-en-v1.5") == 0.60
        assert get_evidence_similarity_threshold("all-MiniLM-L6-v2") == 0.35
        assert get_evidence_similarity_threshold(None) == 0.60


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("[filters.build\n", "are not used"),
        ('[filters.build]\nmatch_command = "make"\nhead_lines = "ten"\n', "wrong type"),
        (
            '[filters.build]\nmatch_command = "make"\nkeep_lines_matching = ["(error"]\n',
            "not a valid regular expression",
        ),
    ],
)
def test_mistakes_in_filter_rules_are_reported(tmp_path, caplog, config, message):
    (tmp_path / ".gotcontext.toml").write_text(config, encoding="utf-8")

    with caplog.at_level("WARNING", logger="src.filter_rules"):
        FilterRuleEngine().load_project_rules(str(tmp_path))

    assert message in caplog.text and ".gotcontext.toml" in caplog.text


class TestEmbeddingTier:
    @pytest.fixture(autouse=True)
    def _separate_manager(self, monkeypatch):
        monkeypatch.setattr(embeddings.EmbeddingManager, "_instance", None)

    def test_onnx_is_used_for_documents_although_torch_is_installed(self, monkeypatch):
        monkeypatch.setenv("EMBEDDING_TIER", "onnx")
        monkeypatch.setattr(embeddings, "ONNX_AVAILABLE", True)
        monkeypatch.setattr(
            embeddings,
            "ONNXEmbeddingManager",
            lambda: SimpleNamespace(
                encode=lambda texts, normalize: np.full((len(texts), 3), 7.0, dtype=np.float32)
            ),
        )

        vectors = embeddings.EmbeddingManager().get_text_embedder().encode(["a", "b"])

        assert vectors.tolist() == [[7.0] * 3] * 2

    def test_torch_replaces_an_onnx_model_that_cannot_be_loaded(self, monkeypatch):
        def unavailable():
            raise OSError("no model")

        monkeypatch.setenv("EMBEDDING_TIER", "onnx")
        monkeypatch.setattr(embeddings, "ONNX_AVAILABLE", True)
        monkeypatch.setattr(embeddings, "ONNXEmbeddingManager", unavailable)

        assert embeddings.EmbeddingManager().get_text_embedder().encode(["a"]).shape == (1, 384)

    def test_word_statistics_are_refused_for_documents(self, monkeypatch, caplog):
        monkeypatch.setenv("EMBEDDING_TIER", "tfidf")

        with caplog.at_level("WARNING"):
            manager = embeddings.EmbeddingManager()

        assert manager.get_tier() is embeddings.EmbeddingTier.STANDARD
        assert "EMBEDDING_TIER" in caplog.text
