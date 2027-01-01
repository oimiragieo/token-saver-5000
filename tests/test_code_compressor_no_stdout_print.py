"""Code ingestion writes nothing to stdout.

CodeCompressionAdapter calls CodeSemanticCompressor.ingest_code_file, and output from print() would
corrupt the JSON-RPC stream that an MCP server sends over stdout.
"""

from unittest.mock import patch

import numpy as np

from src.code_compressor import CodeSemanticCompressor

SAMPLE_PYTHON_CODE = '''
import os


def add(a, b):
    """Add two numbers."""
    return a + b


class Greeter:
    """Greets people."""

    def greet(self, name):
        return f"Hello, {name}!"
'''


@patch("src.code_compressor.EmbeddingManager")
class TestIngestCodeFileNeverPrintsToStdout:
    def _make_compressor(self, mock_embedding_manager_class):
        mock_model = type(
            "MockModel",
            (),
            {
                "encode": lambda self, texts, show_progress_bar=False: np.random.rand(
                    len(texts), 384
                )
            },
        )()
        mock_manager = type(
            "MockManager", (), {"get_code_embedder": lambda self, *a, **kw: mock_model}
        )()
        mock_embedding_manager_class.return_value = mock_manager
        return CodeSemanticCompressor()

    def test_python_ingest_writes_nothing_to_stdout(self, mock_embedding_manager_class, capsys):
        compressor = self._make_compressor(mock_embedding_manager_class)

        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="stdio_safety_py", filepath="thing.py"
        )

        captured = capsys.readouterr()
        assert captured.out == "", (
            "ingest_code_file() wrote to stdout — this corrupts the MCP stdio "
            f"JSON-RPC transport. Captured stdout: {captured.out!r}"
        )

    def test_unknown_language_ingest_writes_nothing_to_stdout(
        self, mock_embedding_manager_class, capsys
    ):
        """A file without a known language is chunked by line in another branch of the function."""
        compressor = self._make_compressor(mock_embedding_manager_class)

        compressor.ingest_code_file(
            code="some plain text\nmore text\nyet more\n",
            file_id="stdio_safety_unknown",
            filepath=None,
        )

        captured = capsys.readouterr()
        assert captured.out == ""


def test_no_bare_print_calls_left_in_ingest_code_file():
    import inspect

    from src.code_compressor import CodeSemanticCompressor

    source = inspect.getsource(CodeSemanticCompressor.ingest_code_file)
    assert "print(" not in source, (
        "ingest_code_file() contains a bare print( call — this corrupts the "
        "MCP stdio JSON-RPC transport. Use logger.info/debug instead."
    )
