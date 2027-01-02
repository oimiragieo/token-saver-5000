"""The ONNX embedder works without torch and returns the same vectors.

`optimum.onnxruntime` and `transformers.AutoTokenizer` import torch when the first text is
encoded. For a cached model the embedder therefore uses `onnxruntime.InferenceSession` and the
`tokenizers` package.

BGE and granite models use the CLS token, MiniLM models the mean of all tokens. Both paths must
follow `_uses_cls_pooling`: the wrong choice returns vectors of the same shape.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.embeddings_onnx import ONNXEmbeddingManager, _uses_cls_pooling

REPO_ROOT = Path(__file__).resolve().parents[1]


def _model_is_cached() -> bool:
    """Return whether the exported model file exists.

    The check does not use the code under test. If the model is there and the tokenizer is not
    found, the tests must fail and not be skipped.
    """
    m = ONNXEmbeddingManager()
    d = m.cache_dir / m.model_name.replace("/", "_")
    return (d / "model.onnx").is_file() or (d / "onnx" / "model.onnx").is_file()


class _StubSession:
    """Stands for an InferenceSession and returns a given hidden state."""

    def __init__(self, hidden: np.ndarray, input_names=("input_ids", "attention_mask")):
        self._hidden = hidden
        self._names = input_names
        self.last_feed: dict | None = None

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in self._names]

    def run(self, _outputs, feed):
        self.last_feed = feed
        return [self._hidden]


class _StubTokenizer:
    def __init__(self, n_tokens: int = 3):
        self._n = n_tokens

    def encode_batch(self, texts):
        out = []
        for _ in texts:
            out.append(
                type(
                    "E",
                    (),
                    {
                        "ids": list(range(self._n)),
                        "attention_mask": [1] * self._n,
                        "type_ids": [0] * self._n,
                    },
                )()
            )
        return out


def _manager_with_stubs(
    model_name: str, hidden: np.ndarray, input_names=("input_ids", "attention_mask")
):
    m = ONNXEmbeddingManager(model_name=model_name)
    m._tokenizer = _StubTokenizer(n_tokens=hidden.shape[1])
    m._session = _StubSession(hidden, input_names)
    m._session_input_names = set(input_names)
    m._raw_ort = True
    m._initialized = True
    return m


def test_raw_path_honours_the_per_model_pooling_selector() -> None:
    """BGE and granite models use the CLS token, MiniLM models the mean.

    Token 0 is all ones and the others are zeros, so the result is 1.0 for CLS and 1/3 for the mean.
    """
    hidden = np.zeros((1, 3, 4), dtype=np.float32)
    hidden[0, 0, :] = 1.0

    granite = _manager_with_stubs("onnx-community/granite-embedding-small-english-r2-ONNX", hidden)
    bge = _manager_with_stubs("BAAI/bge-small-en-v1.5", hidden)

    minilm = _manager_with_stubs("sentence-transformers/all-MiniLM-L6-v2", hidden)

    for model in (granite, bge):
        assert _uses_cls_pooling(model.model_name) is True
        assert np.allclose(model._encode_raw(["x"]), 1.0)
    assert _uses_cls_pooling(minilm.model_name) is False
    assert np.allclose(minilm._encode_raw(["x"]), 1.0 / 3.0)


def test_token_type_ids_are_sent_only_when_the_session_declares_them() -> None:
    """A session of onnxruntime refuses undeclared inputs and requires the declared ones."""
    hidden = np.ones((1, 2, 4), dtype=np.float32)

    without = _manager_with_stubs("BAAI/bge-small-en-v1.5", hidden)
    without._encode_raw(["x"])
    assert "token_type_ids" not in without._session.last_feed

    with_tt = _manager_with_stubs(
        "BAAI/bge-small-en-v1.5",
        hidden,
        input_names=("input_ids", "attention_mask", "token_type_ids"),
    )
    with_tt._encode_raw(["x"])
    assert "token_type_ids" in with_tt._session.last_feed


def test_an_all_padding_row_does_not_become_nan() -> None:
    """A row without tokens does not cause a division by zero.

    NaN values would change the order of search results without an error.
    """
    hidden = np.ones((1, 2, 4), dtype=np.float32)
    m = _manager_with_stubs("BAAI/bge-small-en-v1.5", hidden)

    class _AllPad(_StubTokenizer):
        def encode_batch(self, texts):
            encs = super().encode_batch(texts)
            for e in encs:
                e.attention_mask = [0] * len(e.ids)
            return encs

    m._tokenizer = _AllPad(n_tokens=2)
    out = m._encode_raw(["x"])
    assert not np.isnan(out).any(), f"all-padding row produced NaN: {out}"


def test_a_cold_model_routes_to_the_export_path(tmp_path: Path) -> None:
    """`_find_onnx_file` returns None if there is no model file, and the model is then exported.

    A path that does not exist would cause an unclear error in InferenceSession.
    """
    m = ONNXEmbeddingManager(cache_dir=str(tmp_path))
    assert m._find_onnx_file(tmp_path / "not-there") is None

    d = tmp_path / "model"
    d.mkdir()
    assert m._find_onnx_file(d) is None, "an empty dir is not an exported model"

    (d / "model.onnx").write_bytes(b"stub")
    assert m._find_onnx_file(d) == d / "model.onnx"

    nested = tmp_path / "community"
    (nested / "onnx").mkdir(parents=True)
    (nested / "onnx" / "model.onnx").write_bytes(b"stub")
    assert m._find_onnx_file(nested) == nested / "onnx" / "model.onnx"


@pytest.mark.skipif(not _model_is_cached(), reason="ONNX model not in the local cache")
def test_a_real_encode_does_not_load_torch() -> None:
    """Encoding a text in a new process does not import torch.

    In this process another test may already have imported it.
    """
    code = (
        "import sys; "
        "from src.embeddings_onnx import ONNXEmbeddingManager as M; "
        "m=M(); v=m.encode(['hello world']); "
        "print('RESULT', m._raw_ort, v.shape[1], 'torch' in sys.modules)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=600,
        check=False,
    )
    line = next((x for x in proc.stdout.splitlines() if x.startswith("RESULT")), None)
    assert line, f"probe produced no result; stderr tail: {proc.stderr.strip()[-400:]}"

    _, raw_ort, dim, torch_loaded = line.split()
    assert raw_ort == "True", "cached model did not take the torch-free path"
    assert dim == "384", f"unexpected embedding dim {dim}"
    assert torch_loaded == "False", (
        "a real encode still loaded torch -- the runtime image cannot drop it. "
        "Most likely the tokenizer.json beside the model is missing, so "
        "_initialize fell back to the optimum export path."
    )
