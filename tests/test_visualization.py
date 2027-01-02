"""Output of graphs as text, JSON, GraphML and HTML, and explanations of compression decisions."""

import asyncio
import itertools
import json
import os
import tempfile
from types import SimpleNamespace

import networkx as nx
import pytest
from src.identity_scope import compose_scoped_file_id
from src.graph_visualizer import GraphVisualizer, VisualizationConfig
from src.semantic_compressor import SemanticCompressor
from src.handlers import visualization_handlers


@pytest.fixture
def compressor():
    return SemanticCompressor()


@pytest.fixture
def sample_document():
    return """
    Quantum computing uses qubits instead of classical bits for computation.

    Superposition allows qubits to exist in multiple states simultaneously,
    enabling parallel computation at a fundamental level.

    Entanglement creates correlations between qubits that classical systems cannot replicate.
    This property is essential for quantum algorithms like Shor's and Grover's.

    Quantum gates manipulate qubit states through unitary transformations.
    Common gates include Hadamard, CNOT, and Pauli gates.

    Decoherence is the main challenge in quantum computing, as qubits lose their quantum properties
    when interacting with the environment. Error correction codes help mitigate this issue.
    """.strip()


@pytest.fixture
async def ingested_document(compressor, sample_document):
    result = await compressor.ingest_file_async(
        text=sample_document,
        file_id="quantum_doc",
        metadata={"topic": "quantum_computing"},
    )
    return result


@pytest.fixture
def visualizer(compressor):
    return GraphVisualizer(compressor)


class TestASCIIRendering:
    @pytest.mark.asyncio
    async def test_render_ascii_basic(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        ascii_output = visualizer.render_ascii("test_doc")

        assert "Semantic Graph: test_doc" in ascii_output
        assert "Top Nodes by Importance:" in ascii_output
        assert "Edge Connections" in ascii_output
        assert "nodes" in ascii_output.lower()
        assert "edges" in ascii_output.lower()

    @pytest.mark.asyncio
    async def test_render_ascii_shows_node_previews(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        ascii_output = visualizer.render_ascii("test_doc")

        assert "quantum" in ascii_output.lower() or "qubit" in ascii_output.lower()

    @pytest.mark.asyncio
    async def test_render_ascii_with_custom_config(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        config = VisualizationConfig(max_nodes=3, min_importance=0.0)
        ascii_output = visualizer.render_ascii("test_doc", config)

        assert "Semantic Graph: test_doc" in ascii_output

    @pytest.mark.asyncio
    async def test_render_ascii_nonexistent_file(self, visualizer):
        with pytest.raises(ValueError, match="No graph found"):
            visualizer.render_ascii("nonexistent_file")


class TestJSONExport:
    @pytest.mark.asyncio
    async def test_export_json_basic(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        json_output = visualizer.export_json("test_doc")
        data = json.loads(json_output)

        assert "file_id" in data
        assert "nodes" in data
        assert "edges" in data
        assert "stats" in data
        assert data["file_id"] == "test_doc"

    @pytest.mark.asyncio
    async def test_export_json_node_structure(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        json_output = visualizer.export_json("test_doc")
        data = json.loads(json_output)

        assert len(data["nodes"]) > 0
        first_node = data["nodes"][0]
        assert "id" in first_node
        assert "text" in first_node
        assert "importance" in first_node
        assert "tokens" in first_node
        assert "position" in first_node

    @pytest.mark.asyncio
    async def test_export_json_edge_structure(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        json_output = visualizer.export_json("test_doc")
        data = json.loads(json_output)

        if len(data["edges"]) > 0:
            first_edge = data["edges"][0]
            assert "source" in first_edge
            assert "target" in first_edge
            assert "weight" in first_edge
            assert 0 <= first_edge["weight"] <= 1.0

    @pytest.mark.asyncio
    async def test_export_json_stats(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        json_output = visualizer.export_json("test_doc")
        data = json.loads(json_output)

        stats = data["stats"]
        assert "total_nodes" in stats
        assert "total_edges" in stats
        assert "avg_importance" in stats
        assert "max_importance" in stats
        assert "min_importance" in stats
        assert stats["total_nodes"] == len(data["nodes"])
        assert stats["total_edges"] == len(data["edges"])


class TestGraphMLExport:
    @pytest.mark.asyncio
    async def test_export_graphml_basic(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".graphml", delete=False) as f:
            output_path = f.name

        try:
            result = visualizer.export_graphml("test_doc", output_path)

            assert os.path.exists(output_path)
            assert "Exported graph" in result
            assert output_path in result

            with open(output_path) as f:
                content = f.read()
                assert "<?xml" in content
                assert "graphml" in content.lower()
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    @pytest.mark.asyncio
    async def test_export_graphml_nonexistent_file(self, visualizer):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".graphml", delete=False) as f:
            output_path = f.name

        try:
            with pytest.raises(ValueError, match="No graph found"):
                visualizer.export_graphml("nonexistent_file", output_path)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestHTMLVisualization:
    @pytest.mark.asyncio
    async def test_visualize_html_basic(self, compressor, visualizer, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            output_path = f.name

        try:
            result = visualizer.visualize_html("test_doc", output_path)

            assert os.path.exists(output_path)
            assert "Generated interactive visualization" in result
            assert output_path in result

            with open(output_path, encoding="utf-8") as f:
                content = f.read()
                assert "<html" in content.lower()
                assert "<script" in content.lower()
        except ImportError:
            pytest.skip("pyvis not installed")
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestCompressionDecisionExplanation:
    @pytest.mark.asyncio
    async def test_explain_compression_decision_basic(
        self, compressor, visualizer, sample_document
    ):
        await compressor.ingest_file_async(sample_document, "test_doc")

        graph = compressor.graphs["test_doc"]
        node_id = list(graph.nodes)[0]

        explanation = visualizer.explain_compression_decision("test_doc", node_id)

        assert f"Node: {node_id}" in explanation
        assert "Status:" in explanation
        assert "Reasons:" in explanation
        assert "Importance score:" in explanation

    @pytest.mark.asyncio
    async def test_explain_compression_includes_connectivity(
        self, compressor, visualizer, sample_document
    ):
        await compressor.ingest_file_async(sample_document, "test_doc")

        graph = compressor.graphs["test_doc"]
        node_id = list(graph.nodes)[0]

        explanation = visualizer.explain_compression_decision("test_doc", node_id)

        assert "Connectivity:" in explanation or "edges" in explanation.lower()

    @pytest.mark.asyncio
    async def test_explain_compression_nonexistent_node(
        self, compressor, visualizer, sample_document
    ):
        await compressor.ingest_file_async(sample_document, "test_doc")

        with pytest.raises(ValueError, match="not found in chunks"):
            visualizer.explain_compression_decision("test_doc", "nonexistent_node_99")


class TestMCPToolIntegration:
    @pytest.fixture
    def handler_context(self, compressor):
        return {"compressor": compressor}

    @pytest.mark.asyncio
    async def test_handle_export_graph_json(self, compressor, handler_context, sample_document):
        await compressor.ingest_file_async(sample_document, "test_doc")

        args = {"file_id": "test_doc"}
        result = await visualization_handlers.handle_export_graph_json(handler_context, args)

        data = json.loads(result)
        assert data["file_id"] == "test_doc"
        assert "nodes" in data
        assert "edges" in data

    @pytest.mark.asyncio
    async def test_handle_explain_compression_decision(
        self, compressor, handler_context, sample_document
    ):
        await compressor.ingest_file_async(sample_document, "test_doc")

        graph = compressor.graphs["test_doc"]
        node_id = list(graph.nodes)[0]

        args = {"file_id": "test_doc", "node_id": node_id}
        result = await visualization_handlers.handle_explain_compression_decision(
            handler_context, args
        )

        assert "Node:" in result
        assert "Status:" in result
        assert "Reasons:" in result

    @pytest.mark.asyncio
    async def test_handle_export_graph_json_scoped_file_id(
        self, compressor, handler_context, sample_document
    ):
        scoped_file_id = compose_scoped_file_id("test_doc", workspace_id="acme")
        await compressor.ingest_file_async(sample_document, scoped_file_id)

        result = await visualization_handlers.handle_export_graph_json(
            handler_context,
            {"file_id": "test_doc", "workspace_id": "acme"},
        )

        data = json.loads(result)
        assert data["file_id"] == "test_doc"


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("export_graph_json", {}),
        ("visualize_graph_html", {"output_path": "graph.html"}),
        ("export_graph_graphml", {"output_path": "graph.graphml"}),
        ("explain_compression_decision", {"node_id": "report_n0"}),
    ],
)
def test_unknown_document_is_reported_with_a_suggestion(tool, arguments, handler_context):
    from src.handlers import visualization_handlers

    compressor = handler_context["compressor"]
    compressor.graphs = {"report": nx.Graph(), "scope__s=other__f=reports": nx.Graph()}
    handler = getattr(visualization_handlers, f"handle_{tool}")
    with pytest.raises(ValueError, match="reprot.*not found") as error:
        asyncio.run(handler(handler_context, {"file_id": "reprot", **arguments}))
    assert "report" in str(error.value)
    assert "reports" not in str(error.value)


def test_invalid_graph_options_are_not_reported_as_a_missing_document(handler_context, monkeypatch):
    from src.handlers import visualization_handlers

    handler_context["compressor"].graphs = {"report": nx.Graph()}

    def fail(*_):
        raise ValueError("max_nodes must be positive")

    monkeypatch.setattr(visualization_handlers.GraphVisualizer, "export_json", fail)
    with pytest.raises(ValueError, match="max_nodes must be positive"):
        asyncio.run(
            visualization_handlers.handle_export_graph_json(handler_context, {"file_id": "report"})
        )


def test_omitted_edges_are_those_of_the_listed_nodes():
    """The list covers the ten most important nodes, so the count must not include other edges."""
    graph = nx.Graph()
    names = [f"doc_n{i}" for i in range(40)]
    for i, name in enumerate(names):
        graph.add_node(name, importance=1.0 - i / 40)
    graph.add_edges_from(itertools.combinations(names[:10], 2))  # 45 edges
    graph.add_edges_from(itertools.combinations(names[20:], 2))  # not listed
    chunks = {n: SimpleNamespace(text=n, importance=graph.nodes[n]["importance"]) for n in names}
    compressor = SimpleNamespace(graphs={"doc": graph}, chunks=chunks)
    assert "(25 more edges)" in GraphVisualizer(compressor).render_ascii("doc")


def test_exports_of_a_document_with_control_characters_and_markup(tmp_path):
    texts = ["\x1b[31mred\x1b[0m \x0b log", "</script><script>alert(1)</script>"]
    file_id = "d<img src=x>"
    chunks = {
        f"{file_id}_n{i}": SimpleNamespace(text=text, importance=0.5, metadata={})
        for i, text in enumerate(texts)
    }
    graph = nx.Graph()
    graph.add_nodes_from(chunks)
    visualizer = GraphVisualizer(SimpleNamespace(graphs={file_id: graph}, chunks=chunks))

    visualizer.export_graphml(file_id, str(tmp_path / "graph.graphml"))
    exported = nx.read_graphml(tmp_path / "graph.graphml")
    assert exported.nodes[f"{file_id}_n0"]["text"] == "\ufffd[31mred\ufffd[0m \ufffd log"

    visualizer.visualize_html(file_id, str(tmp_path / "graph.html"))
    page = (tmp_path / "graph.html").read_text(encoding="utf-8")
    assert "<script>alert(1)" not in page and "<img src=x>" not in page
