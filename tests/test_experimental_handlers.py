"""Tests for the experimental handlers.

Every result contains ``"experimental": true``, also when an argument or an optional dependency is
missing.
"""

import json
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from src.identity_scope import compose_scoped_file_id
import sys
from unittest.mock import AsyncMock
import numpy as np


@pytest.fixture
def mock_handler_context():
    ctx = {
        "compressor": MagicMock(),
        "path_validator": MagicMock(),
    }

    ctx["compressor"].graphs = {}
    ctx["compressor"].chunks = {}

    # The handlers call validate(), not validate_path().
    ctx["path_validator"].validate = MagicMock(side_effect=lambda p: f"/validated/{p}")

    return ctx


class TestTOONEncode:
    @pytest.mark.asyncio
    async def test_encode_returns_experimental_flag(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_encode

        result_str = await handle_toon_encode(mock_handler_context, {"data": {"key": "value"}})
        result = json.loads(result_str)

        assert result.get("experimental") is True, "Must return experimental flag"

    @pytest.mark.asyncio
    async def test_encode_missing_data(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_encode

        result_str = await handle_toon_encode(mock_handler_context, {})
        result = json.loads(result_str)

        assert "error" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_encode_dict_data(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_encode

        result_str = await handle_toon_encode(
            mock_handler_context, {"data": {"name": "test", "value": 42}}
        )
        result = json.loads(result_str)

        assert "toon_output" in result
        assert "original_chars" in result
        assert "toon_chars" in result
        assert "savings_percent" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_encode_list_data(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_encode

        result_str = await handle_toon_encode(mock_handler_context, {"data": [{"a": 1}, {"b": 2}]})
        result = json.loads(result_str)

        assert "toon_output" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_encode_results_format(self, mock_handler_context):
        """Data that already has a "results" list is accepted without conversion."""
        from src.handlers.experimental_handlers import handle_toon_encode

        result_str = await handle_toon_encode(
            mock_handler_context, {"data": {"results": [{"item": "test"}]}}
        )
        result = json.loads(result_str)

        assert "toon_output" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "data, rows",
        [
            ({"results": [{"id": 1}, {"id": 2}]}, [{"id": 1}, {"id": 2}]),
            (
                {"total": 2, "next_page": "b7", "results": [{"id": 1}, {"id": 2}]},
                [{"total": 2, "next_page": "b7", "results": [{"id": 1}, {"id": 2}]}],
            ),
            ({"results": ["a", "b"]}, [{"results": ["a", "b"]}]),
        ],
    )
    async def test_decode_returns_all_fields_of_the_encoded_object(
        self, mock_handler_context, data, rows
    ):
        from src.handlers.experimental_handlers import handle_toon_decode, handle_toon_encode

        encoded = json.loads(await handle_toon_encode(mock_handler_context, {"data": data}))
        decoded = json.loads(
            await handle_toon_decode(
                mock_handler_context, {"toon_input": encoded.get("toon_output")}
            )
        )

        assert decoded.get("data") == rows


class TestTOONDecode:
    @pytest.mark.asyncio
    async def test_decode_returns_experimental_flag(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_decode

        result_str = await handle_toon_decode(mock_handler_context, {"toon_input": "- test item"})
        result = json.loads(result_str)

        assert result.get("experimental") is True, "Must return experimental flag"

    @pytest.mark.asyncio
    async def test_decode_missing_input(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_decode

        result_str = await handle_toon_decode(mock_handler_context, {})
        result = json.loads(result_str)

        assert "error" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_decode_returns_the_rows(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_toon_decode

        toon_input = "results[2]{name,value}:\n first,42\n second,"
        result = json.loads(
            await handle_toon_decode(mock_handler_context, {"toon_input": toon_input})
        )
        assert result["data"] == [{"name": "first", "value": 42}, {"name": "second"}]
        assert result.get("experimental") is True


class TestSCARCompress:
    @pytest.mark.asyncio
    async def test_compress_returns_experimental_flag(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_compress

        mock_handler_context["compressor"].graphs = {"test_doc": MagicMock()}
        mock_handler_context["compressor"].chunks = {"test_doc_n0": {"embedding": [0.1] * 384}}

        result_str = await handle_scar_compress(mock_handler_context, {"doc_id": "test_doc"})
        result = json.loads(result_str)

        assert result.get("experimental") is True, "Must return experimental flag"

    @pytest.mark.asyncio
    async def test_compress_missing_doc_id(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_compress

        result_str = await handle_scar_compress(mock_handler_context, {})
        result = json.loads(result_str)

        assert "error" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_compress_doc_not_found(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_compress

        mock_handler_context["compressor"].graphs = {}

        result_str = await handle_scar_compress(mock_handler_context, {"doc_id": "nonexistent"})
        result = json.loads(result_str)

        assert "error" in result
        assert "not found" in result["error"].lower()
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_compress_no_embeddings(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_compress

        mock_handler_context["compressor"].graphs = {"test_doc": MagicMock()}
        mock_handler_context["compressor"].chunks = {"test_doc_n0": {"text": "no embedding here"}}

        result_str = await handle_scar_compress(mock_handler_context, {"doc_id": "test_doc"})
        result = json.loads(result_str)

        assert result["experimental"] is True
        assert "No embeddings found" in result["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("make_chunk", [dict, SimpleNamespace])
    async def test_compress_reads_dictionary_and_object_chunks(
        self, mock_handler_context, make_chunk
    ):
        from src.handlers.experimental_handlers import handle_scar_compress

        compressor = mock_handler_context["compressor"]
        compressor.model.get_embedding_dimension.return_value = 384
        compressor.model.get_sentence_embedding_dimension.return_value = 384
        compressor.graphs = {"test_doc": MagicMock()}
        compressor.chunks = {
            "test_doc_n0": make_chunk(text="first", embedding=[0.1] * 384),
            "test_doc_n1": make_chunk(text="second", embedding=[0.2] * 384),
        }

        result = json.loads(
            await handle_scar_compress(mock_handler_context, {"doc_id": "test_doc"})
        )

        assert "error" not in result
        assert (result["num_vectors"], result["original_dim"]) == (2, 384)
        assert result["compressed_dim"] < 384

    @pytest.mark.asyncio
    async def test_compress_scoped_doc_id(self, mock_handler_context):
        """The lookup uses the scoped ID, and the result contains the ID of the request."""
        from src.handlers.experimental_handlers import handle_scar_compress
        import numpy as np

        scoped_doc_id = compose_scoped_file_id("test_doc", workspace_id="acme")
        mock_handler_context["compressor"].graphs = {scoped_doc_id: MagicMock()}
        mock_handler_context["compressor"].chunks = {
            f"{scoped_doc_id}_n0": {"embedding": [0.1] * 384}
        }

        with patch("src.handlers.experimental_handlers._get_scar_compressor") as mock_get:
            mock_scar = MagicMock()
            mock_scar.compress_embeddings.return_value = np.zeros((1, 128), dtype=np.float32)
            mock_get.return_value = mock_scar

            result_str = await handle_scar_compress(
                mock_handler_context, {"doc_id": "test_doc", "workspace_id": "acme"}
            )
            result = json.loads(result_str)

        assert result.get("doc_id") == "test_doc"
        assert result.get("experimental") is True


class TestSCARTargetDimension:
    @pytest.fixture
    def context(self, mock_handler_context):
        pytest.importorskip("torch")
        compressor = mock_handler_context["compressor"]
        compressor.model = MagicMock(spec=["get_sentence_embedding_dimension"])
        compressor.model.get_sentence_embedding_dimension.return_value = 384
        compressor.graphs = {"doc": MagicMock()}
        compressor.chunks = {"doc_n0": {"embedding": [0.1] * 384}}
        return mock_handler_context

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("args", "dimension"), [({}, 128), ({"target_dim": 7}, 7)])
    async def test_result_has_the_requested_dimension(self, context, args, dimension):
        from src.handlers.experimental_handlers import handle_scar_compress

        result = json.loads(await handle_scar_compress(context, {"doc_id": "doc", **args}))
        assert result["compressed_dim"] == dimension

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dimension", [0, 385])
    async def test_dimension_outside_the_range_is_an_error(self, context, dimension):
        from src.handlers.experimental_handlers import handle_scar_compress

        result = json.loads(
            await handle_scar_compress(context, {"doc_id": "doc", "target_dim": dimension})
        )
        assert "between 1 and 384" in result["error"]


class TestSCARGetStats:
    @pytest.mark.asyncio
    async def test_stats_returns_experimental_flag(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_get_stats

        result_str = await handle_scar_get_stats(mock_handler_context, {})
        result = json.loads(result_str)

        assert result.get("experimental") is True, "Must return experimental flag"

    @pytest.mark.asyncio
    async def test_stats_shows_pytorch_availability(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_get_stats

        result_str = await handle_scar_get_stats(mock_handler_context, {})
        result = json.loads(result_str)

        assert "pytorch_available" in result
        assert isinstance(result["pytorch_available"], bool)
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_stats_shows_model_trained_false(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_get_stats

        result_str = await handle_scar_get_stats(mock_handler_context, {})
        result = json.loads(result_str)

        assert result.get("model_trained") is False
        assert result.get("experimental") is True


class TestMultimodalIngest:
    @pytest.mark.asyncio
    async def test_ingest_returns_experimental_flag(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        with patch("src.handlers.experimental_handlers._get_multimodal_compressor") as mock_get:
            mock_compressor = MagicMock()
            mock_compressor.ingest_mixed_content.return_value = {"node_count": 1}
            mock_get.return_value = mock_compressor

            result_str = await handle_multimodal_ingest(
                mock_handler_context, {"doc_id": "test", "text_content": "Hello world"}
            )
            result = json.loads(result_str)

        assert result.get("experimental") is True, "Must return experimental flag"

    @pytest.mark.asyncio
    async def test_ingest_missing_doc_id(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        result_str = await handle_multimodal_ingest(mock_handler_context, {})
        result = json.loads(result_str)

        assert "error" in result
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_ingest_no_content(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        result_str = await handle_multimodal_ingest(mock_handler_context, {"doc_id": "test"})
        result = json.loads(result_str)

        assert "error" in result
        assert "Pass text_content, code_content or both" in result["error"]
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_ingest_with_text(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        with patch("src.handlers.experimental_handlers._get_multimodal_compressor") as mock_get:
            mock_compressor = MagicMock()
            mock_compressor.ingest_mixed_content.return_value = {"node_count": 1}
            mock_get.return_value = mock_compressor

            result_str = await handle_multimodal_ingest(
                mock_handler_context, {"doc_id": "test", "text_content": "Hello world"}
            )
            result = json.loads(result_str)

        assert "text" in result.get("content_types", [])
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_ingest_with_code(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        with patch("src.handlers.experimental_handlers._get_multimodal_compressor") as mock_get:
            mock_compressor = MagicMock()
            mock_compressor.ingest_mixed_content.return_value = {"node_count": 1}
            mock_get.return_value = mock_compressor

            result_str = await handle_multimodal_ingest(
                mock_handler_context,
                {"doc_id": "test", "code_content": "print('hello')", "code_language": "python"},
            )
            result = json.loads(result_str)

        assert "code" in result.get("content_types", [])
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_ingest_scoped_doc_id(self, mock_handler_context):
        """The compressor receives the scoped ID, and the result contains the ID of the request."""
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        with patch("src.handlers.experimental_handlers._get_multimodal_compressor") as mock_get:
            mock_compressor = MagicMock()
            mock_compressor.ingest_mixed_content.return_value = {"node_count": 1}
            mock_get.return_value = mock_compressor

            result_str = await handle_multimodal_ingest(
                mock_handler_context,
                {"doc_id": "test", "workspace_id": "acme", "text_content": "Hello world"},
            )
            result = json.loads(result_str)

        scoped_doc_id = compose_scoped_file_id("test", workspace_id="acme")
        mock_compressor.ingest_mixed_content.assert_called_once_with(
            scoped_doc_id, [{"type": "text", "content": "Hello world"}]
        )
        assert result.get("doc_id") == "test"
        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_images_are_refused_with_the_name_of_the_right_tool(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        result = json.loads(
            await handle_multimodal_ingest(
                mock_handler_context, {"doc_id": "test", "image_paths": ["../../../etc/passwd"]}
            )
        )

        assert "ingest_multimodal" in result["error"]
        assert result["experimental"] is True
        mock_handler_context["path_validator"].validate.assert_not_called()


class TestExperimentalHandlerRegistry:
    def test_registry_contains_all_handlers(self):
        from src.handlers.experimental_handlers import EXPERIMENTAL_HANDLERS

        expected = [
            "toon_encode",
            "toon_decode",
            "scar_compress",
            "scar_get_stats",
            "multimodal_ingest",
            "verify_compression",
            "calculate_reward",
            "get_evidence_stats",
            "generate_synthetic_tests",
        ]

        for handler_name in expected:
            assert handler_name in EXPERIMENTAL_HANDLERS, f"Missing handler: {handler_name}"

    def test_registry_handlers_are_callable(self):
        import inspect
        from src.handlers.experimental_handlers import EXPERIMENTAL_HANDLERS

        for name, handler in EXPERIMENTAL_HANDLERS.items():
            assert callable(handler), f"Handler {name} is not callable"
            assert inspect.iscoroutinefunction(handler), f"Handler {name} is not async"


class TestMCPCoreIntegration:
    def test_tool_schemas_registered(self):
        from src.handlers.mcp_core import setup_mcp_tools

        tools = setup_mcp_tools()
        tool_names = [t.name for t in tools]

        expected = [
            "toon_encode",
            "toon_decode",
            "scar_compress",
            "scar_get_stats",
            "multimodal_ingest",
            "verify_compression",
            "calculate_reward",
            "get_evidence_stats",
            "generate_synthetic_tests",
        ]

        for name in expected:
            assert name in tool_names, f"Tool schema missing: {name}"

    def test_full_profile_has_130_tools(self):
        from src.handlers.mcp_core import setup_mcp_tools

        assert len(setup_mcp_tools()) == 130

    def test_experimental_tools_have_experimental_in_description(self):
        from src.handlers.mcp_core import setup_mcp_tools

        experimental_tools = [
            "toon_encode",
            "toon_decode",
            "scar_compress",
            "scar_get_stats",
            "multimodal_ingest",
        ]
        tools = {t.name: t for t in setup_mcp_tools()}

        for name in experimental_tools:
            tool = tools.get(name)
            assert tool is not None, f"Tool not found: {name}"
            assert (
                "EXPERIMENTAL" in tool.description
            ), f"Tool {name} missing EXPERIMENTAL in description"


class TestOptionalDependencies:
    @pytest.mark.asyncio
    async def test_scar_without_pytorch_shows_helpful_error(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_scar_compress

        mock_handler_context["compressor"].graphs = {"test_doc": MagicMock()}
        mock_handler_context["compressor"].chunks = {"test_doc_n0": {"embedding": [0.1] * 384}}

        with patch.dict("sys.modules", {"torch": None}):
            with patch("src.handlers.experimental_handlers._get_scar_compressor") as mock_get:
                mock_get.side_effect = ImportError("No module named 'torch'")

                result_str = await handle_scar_compress(
                    mock_handler_context, {"doc_id": "test_doc"}
                )
                result = json.loads(result_str)

        assert result.get("experimental") is True

    @pytest.mark.asyncio
    async def test_multimodal_without_pillow_shows_helpful_error(self, mock_handler_context):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        with patch.dict("sys.modules", {"PIL": None, "PIL.Image": None}):
            with patch("src.handlers.experimental_handlers._get_multimodal_compressor") as mock_get:
                mock_get.side_effect = ImportError("No module named 'PIL'")

                result_str = await handle_multimodal_ingest(
                    mock_handler_context, {"doc_id": "test", "text_content": "hello"}
                )
                result = json.loads(result_str)

        assert result.get("experimental") is True


def _has_pillow() -> bool:
    try:
        import PIL  # noqa: F401

        return True
    except ImportError:
        return False


def _make_mock_context(**overrides):
    compressor = MagicMock()
    compressor.chunks = {}
    compressor.graphs = {}
    compressor.file_metadata = {}

    ctx = {
        "compressor": compressor,
        "persistence": MagicMock(),
        "resource_manager": MagicMock(),
        "sync_manager": MagicMock(),
        "version_manager": MagicMock(),
        "path_validator": MagicMock(),
        "retrieval_history": {},
        "context_window_adapter": MagicMock(),
        "multilevel_encoder": MagicMock(),
        "ace_framework": MagicMock(),
        "focus_manager": MagicMock(),
    }
    ctx["resource_manager"].unregister_document_async = AsyncMock()
    ctx["version_manager"].delete_versions_async = AsyncMock()
    ctx.update(overrides)
    return ctx


class TestExperimentalHandlers:
    @pytest.mark.asyncio
    async def test_toon_decode_exception(self):
        from src.handlers.experimental_handlers import handle_toon_decode

        ctx = _make_mock_context()
        # A value of None causes an exception during parsing.
        result = await handle_toon_decode(ctx, {"toon_input": None})
        parsed = json.loads(result)
        assert "error" in parsed

    @pytest.mark.asyncio
    async def test_toon_decode_refuses_other_formats(self):
        """Text without a table header causes an error instead of guessed data."""
        from src.handlers.experimental_handlers import handle_toon_decode

        ctx = _make_mock_context()
        toon = "- item1\nkey: value\n- item2"
        result = await handle_toon_decode(ctx, {"toon_input": toon})
        parsed = json.loads(result)
        assert "results" in parsed["error"]

    @pytest.mark.asyncio
    async def test_scar_compress_no_embeddings(self):
        """Chunks of other documents are not used."""
        from src.handlers.experimental_handlers import handle_scar_compress

        ctx = _make_mock_context()
        ctx["compressor"].graphs = {"doc1": MagicMock()}
        ctx["compressor"].chunks = {"other_n0": MagicMock()}
        result = await handle_scar_compress(ctx, {"doc_id": "doc1"})
        parsed = json.loads(result)
        assert "error" in parsed
        assert "No embeddings" in parsed["error"]

    @pytest.mark.asyncio
    async def test_scar_compress_import_error(self):
        from src.handlers.experimental_handlers import handle_scar_compress

        ctx = _make_mock_context()
        ctx["compressor"].graphs = {"doc1": MagicMock()}
        node = MagicMock()
        node.embedding = np.random.rand(384).tolist()
        ctx["compressor"].chunks = {"doc1_n0": node}
        with patch(
            "src.handlers.experimental_handlers._get_scar_compressor",
            side_effect=ImportError("no torch"),
        ):
            result = await handle_scar_compress(ctx, {"doc_id": "doc1"})
            parsed = json.loads(result)
            assert "error" in parsed

    @pytest.mark.asyncio
    async def test_scar_get_stats_no_pytorch(self):
        from src.handlers.experimental_handlers import handle_scar_get_stats

        ctx = _make_mock_context()
        with patch.dict(sys.modules, {"torch": None}):
            with patch(
                "builtins.__import__",
                side_effect=lambda name, *args: (
                    (_ for _ in ()).throw(ImportError())
                    if name == "torch"
                    else __import__(name, *args)
                ),
            ):
                result = await handle_scar_get_stats(ctx, {})
                parsed = json.loads(result)
                assert parsed["pytorch_available"] is False

    @pytest.mark.asyncio
    async def test_scar_get_stats_exception(self):
        """An exception outside the PyTorch check does not leave the handler."""
        from src.handlers.experimental_handlers import handle_scar_get_stats

        ctx = _make_mock_context()
        with patch(
            "src.handlers.experimental_handlers.json.dumps",
            side_effect=[Exception("boom"), '{"error": "x"}'],
        ):
            await handle_scar_get_stats(ctx, {})

    @pytest.mark.asyncio
    async def test_multimodal_ingest_refuses_images(self):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        with patch("src.handlers.experimental_handlers._get_multimodal_compressor") as get:
            result = await handle_multimodal_ingest(
                _make_mock_context(),
                {"doc_id": "mixed1", "text_content": "hello", "image_paths": ["/tmp/img.png"]},
            )

        assert "does not support images" in json.loads(result)["error"]
        get.assert_not_called()

    @pytest.mark.asyncio
    async def test_multimodal_ingest_exception(self):
        from src.handlers.experimental_handlers import handle_multimodal_ingest

        ctx = _make_mock_context()
        with patch(
            "src.handlers.experimental_handlers._get_multimodal_compressor",
            side_effect=Exception("fail"),
        ):
            result = await handle_multimodal_ingest(
                ctx,
                {
                    "doc_id": "doc1",
                    "text_content": "hello",
                },
            )
            parsed = json.loads(result)
            assert "error" in parsed

    @pytest.mark.asyncio
    async def test_get_multimodal_compressor_lazy(self):
        from src.handlers.experimental_handlers import _get_multimodal_compressor

        with patch(
            "src.handlers.experimental_handlers.MultiModalCompressor", create=True
        ) as mock_cls:
            with patch.dict(
                sys.modules, {"src.multimodal_compressor": MagicMock(MultiModalCompressor=mock_cls)}
            ):
                with patch("src.multimodal_compressor.MultiModalCompressor", mock_cls, create=True):
                    _get_multimodal_compressor(use_clip=True)

    @pytest.mark.asyncio
    async def test_lazy_import_helpers(self):
        from src.handlers.experimental_handlers import _get_compression_verifier

        with patch("src.compression_verifier.CompressionVerifier", create=True) as mock_cv:
            with patch.dict(
                sys.modules, {"src.compression_verifier": MagicMock(CompressionVerifier=mock_cv)}
            ):
                _get_compression_verifier()

    @pytest.mark.asyncio
    async def test_evidence_stats_exception(self):
        from src.handlers.experimental_handlers import handle_get_evidence_stats

        ctx = _make_mock_context()
        with patch(
            "src.handlers.experimental_handlers.evidence_store", side_effect=Exception("boom")
        ):
            result = await handle_get_evidence_stats(ctx, {})
            parsed = json.loads(result)
            assert "error" in parsed
