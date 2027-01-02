"""The cross-encoder scorer works without torch when its model is cached.

The tests that check the absence of torch run in a subprocess that blocks the import, because
torch is already loaded in the pytest process. The other tests check the input arrays, batching
and output of the scorer and run in this process.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.cross_encoder_scorer import DEFAULT_RERANK_MODEL, CrossEncoderScorer, _LoadedState

REPO_ROOT = Path(__file__).resolve().parents[1]

# Equal to the block in test_mcp_chain_imports_without_torch.py
_BLOCK_TORCH = """
import sys

class _BlockTorch:
    def find_module(self, name, path=None):
        return self if name == "torch" or name.startswith("torch.") else None
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"No module named {name!r} (blocked by the test)")
        return None

sys.meta_path.insert(0, _BlockTorch())
assert "torch" not in sys.modules, "torch was already imported - the block is too late"
"""

# Part of the message that the import blocker raises. Checking for it shows that the subprocess
# failed because of the blocker and not for another reason.
_BLOCK_SIGNATURE = "(blocked by the test)"


def _run(body: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_TORCH + body],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=600,
        check=False,
    )


def _cached_file(repo_id: str, relative_path: str) -> bool:
    """True only if *relative_path* is a file in the local cache.

    ``try_to_load_from_cache`` can also return a marker object for a file that is known not to
    exist, so a check for ``None`` is not enough.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    from src.constants import get_model_revision

    resolved = try_to_load_from_cache(repo_id, relative_path, revision=get_model_revision(repo_id))
    # The marker object is truthy and is not a path, so only strings are accepted.
    if not isinstance(resolved, str):
        return False
    return Path(resolved).is_file()


def _default_artifacts_cached() -> bool:
    """Whether the ONNX file and the tokenizer that the torch-free path reads are cached.

    config.json alone is not enough, because the path through optimum downloads it as well.
    """
    from src.cross_encoder_scorer import DEFAULT_ONNX_FILE, DEFAULT_ONNX_SUBFOLDER

    onnx_rel = f"{DEFAULT_ONNX_SUBFOLDER}/{DEFAULT_ONNX_FILE}"
    return _cached_file(DEFAULT_RERANK_MODEL, onnx_rel) and _cached_file(
        DEFAULT_RERANK_MODEL, "tokenizer.json"
    )


def test_the_block_itself_works() -> None:
    """Importing torch fails in the subprocess, and it fails because of the blocker."""
    proc = _run("\nimport torch\nprint('IMPORTED')\n")
    assert "IMPORTED" not in proc.stdout, "torch was imported in the subprocess"
    assert (
        _BLOCK_SIGNATURE in proc.stderr
    ), f"torch import failed for another reason than the blocker.\nstderr tail: {proc.stderr.strip()[-500:]}"
    assert (
        "ImportError" in proc.stderr
    ), f"expected an ImportError, got:\n{proc.stderr.strip()[-500:]}"


def test_cross_encoder_scores_one_pair_torch_free() -> None:
    """A pair of texts is scored without importing torch.

    Skipped if the model files are not in the local cache.
    """
    if not _default_artifacts_cached():
        pytest.skip("raw ONNX artifact + tokenizer.json not cached locally")

    proc = _run(
        "\n"
        "from src.cross_encoder_scorer import CrossEncoderScorer\n"
        "scorer = CrossEncoderScorer()\n"
        "scores = scorer('a query', ['a document'])\n"
        "import math\n"
        "assert isinstance(scores, list), f'expected list, got {type(scores)}'\n"
        "assert len(scores) == 1, f'expected 1 score, got {len(scores)}'\n"
        "assert isinstance(scores[0], float), f'expected float, got {type(scores[0])}'\n"
        "assert math.isfinite(scores[0]), f'non-finite score: {scores[0]}'\n"
        "assert scorer._raw_ort is True, 'expected the raw path, got the optimum fallback'\n"
        "assert 'torch' not in sys.modules, 'torch entered sys.modules during scoring'\n"
        "print('OK', scores[0])\n"
    )
    assert "OK" in proc.stdout, (
        "CrossEncoderScorer could not construct+score without torch.\n"
        f"stdout: {proc.stdout.strip()[-800:]}\n"
        f"stderr tail: {proc.stderr.strip()[-800:]}"
    )


# ---------------------------------------------------------------------------
# Input and output of the ONNX session
# ---------------------------------------------------------------------------


def _real_scorer_or_skip(**kwargs) -> CrossEncoderScorer:
    if not _default_artifacts_cached():
        pytest.skip("raw ONNX artifact + tokenizer.json not cached locally")
    scorer = CrossEncoderScorer(**kwargs)
    scorer._ensure_loaded()
    if not scorer._raw_ort:
        pytest.skip("cached files present but the raw path was not selected")
    return scorer


def test_token_type_ids_populated_for_document_segment() -> None:
    """Tokens of the document have type ID 1 in the arrays passed to the session.

    The test captures the input of ``session.run``, because the tokenizer could produce the IDs
    without ``_score_raw`` passing them on.
    """
    scorer = _real_scorer_or_skip()
    assert (
        "token_type_ids" in scorer._session_input_names
    ), "this test needs a model with the input token_type_ids"

    captured: dict = {}
    original_run = scorer._model.run

    def _capturing_run(output_names, feed, *a, **kw):
        captured.update(feed)
        return original_run(output_names, feed, *a, **kw)

    scorer._model.run = _capturing_run
    try:
        scorer("a query", ["a document"])
    finally:
        scorer._model.run = original_run

    assert "token_type_ids" in captured, "_score_raw did not pass token_type_ids to the session"
    tids = captured["token_type_ids"]
    doc_segment_count = int((tids == 1).sum())
    assert (
        doc_segment_count > 0
    ), f"expected at least one type id 1 in the input, got {tids.tolist()}"

    # An empty document still has one token of segment 1, the trailing separator. A real
    # document must have more.
    captured.clear()
    scorer._model.run = _capturing_run
    try:
        # An empty document is encoded as a pair as well, with only the separator in segment 1.
        scorer._score_raw(scorer._state, "a query", [""])
    finally:
        scorer._model.run = original_run
    tids_empty_doc = captured["token_type_ids"]
    empty_doc_segment_count = int((tids_empty_doc == 1).sum())
    assert empty_doc_segment_count == 1, (
        f"an empty document must have one token of segment 1, got {empty_doc_segment_count}: "
        f"{tids_empty_doc.tolist()}"
    )
    assert doc_segment_count > empty_doc_segment_count, (
        f"a document must have more tokens of segment 1 ({doc_segment_count}) than an empty one "
        f"({empty_doc_segment_count})"
    )


def test_feed_arrays_are_int64() -> None:
    """ONNX Runtime needs input_ids, attention_mask and token_type_ids as int64."""
    scorer = _real_scorer_or_skip()
    captured: dict = {}
    original_run = scorer._model.run

    def _capturing_run(output_names, feed, *a, **kw):
        captured.update(feed)
        return original_run(output_names, feed, *a, **kw)

    scorer._model.run = _capturing_run
    try:
        scorer("a query", ["doc one", "doc two"])
    finally:
        scorer._model.run = original_run

    assert captured, "the session's run() was never called"
    for name, arr in captured.items():
        assert isinstance(arr, np.ndarray), f"{name} is not a numpy array: {type(arr)}"
        assert arr.dtype == np.int64, f"{name} has dtype {arr.dtype}, expected int64"


def test_batching_matches_singleton_on_fp32_artifact() -> None:
    """Scores of a batch equal the scores of single documents.

    This uses the FP32 model, because padding changes the scores of the quantized models by up
    to about 0.3. The test is skipped if ``model.onnx`` is not cached.
    """
    fp32_rel = "onnx/model.onnx"
    if not (
        _cached_file(DEFAULT_RERANK_MODEL, fp32_rel)
        and _cached_file(DEFAULT_RERANK_MODEL, "tokenizer.json")
    ):
        pytest.skip("FP32 onnx/model.onnx (or tokenizer.json) not cached locally")

    scorer = CrossEncoderScorer(onnx_file_name="model.onnx")
    scorer._ensure_loaded()
    if not scorer._raw_ort:
        pytest.skip("model.onnx cached but the raw path was not selected")

    query = "a somewhat longer query about semantic compression pipelines"
    docs = ["short doc", "x" * 800, "d"]

    batched = scorer(query, docs)
    singleton = [scorer(query, [d])[0] for d in docs]

    assert len(batched) == len(singleton) == len(docs)
    for i, (b, s) in enumerate(zip(batched, singleton, strict=True)):
        assert abs(b - s) < 1e-4, (
            f"doc {i}: batched={b} singleton={s} delta={abs(b - s):.3e} -- "
            "correct attention-mask padding should make these agree on the "
            "FP32 artifact; a divergence here indicates a real feed/padding "
            "bug, not quantization noise"
        )


def test_logits_shape_n2_is_rejected() -> None:
    """Logits with two columns raise an error, because the right column is not known.

    The session is a stand-in, so no model is needed.
    """

    class _FakeSessionN2:
        def get_inputs(self):
            return []

        def run(self, output_names, feed):
            n = feed["input_ids"].shape[0]
            return [np.zeros((n, 2), dtype=np.float32)]

    scorer = CrossEncoderScorer()
    state = _LoadedState(
        tokenizer=_RealTokenizerStub(),
        model=_FakeSessionN2(),
        session_input_names=frozenset(),
        raw_ort=True,
    )
    scorer._state = state

    with pytest.raises(ValueError, match=r"\[N,1\]"):
        scorer._score_raw(state, "q", ["d1", "d2"])


def test_logits_shape_n1_squeezes_to_flat_list() -> None:
    """Logits of the shape [N, 1] become a list of N floats."""

    class _FakeSessionN1:
        def get_inputs(self):
            return []

        def run(self, output_names, feed):
            n = feed["input_ids"].shape[0]
            return [np.arange(n, dtype=np.float32).reshape(n, 1)]

    scorer = CrossEncoderScorer()
    state = _LoadedState(
        tokenizer=_RealTokenizerStub(),
        model=_FakeSessionN1(),
        session_input_names=frozenset(),
        raw_ort=True,
    )
    scorer._state = state

    out = scorer._score_raw(state, "q", ["d1", "d2", "d3"])
    assert out == [0.0, 1.0, 2.0]
    assert all(isinstance(x, float) for x in out)


def test_is_loaded_requires_the_single_state_object() -> None:
    """is_loaded depends on a single attribute that is set once loading is complete."""
    scorer = CrossEncoderScorer()
    assert scorer.is_loaded is False

    state = _LoadedState(
        tokenizer=_RealTokenizerStub(),
        model=object(),
        session_input_names=frozenset({"token_type_ids"}),
        raw_ort=True,
    )
    scorer._state = state
    assert scorer.is_loaded is True
    assert scorer._raw_ort is True
    assert scorer._session_input_names == frozenset({"token_type_ids"})


class _RealTokenizerStub:
    """Stand-in for encode_batch. Only the sizes of the arrays matter here."""

    class _Enc:
        def __init__(self, n: int) -> None:
            self.ids = [0] * n
            self.attention_mask = [1] * n
            self.type_ids = [0] * n

    def encode_batch(self, pairs):
        return [self._Enc(4) for _ in pairs]


def test_the_default_model_is_loaded_in_a_fixed_version(monkeypatch):
    from src.cross_encoder_scorer import CrossEncoderScorer

    transformers, optimum, hub = MagicMock(), MagicMock(), MagicMock()
    hub.try_to_load_from_cache.return_value = None
    for name, module in (
        ("transformers", transformers),
        ("optimum", MagicMock()),
        ("optimum.onnxruntime", optimum),
        ("huggingface_hub", hub),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    CrossEncoderScorer()._ensure_loaded()

    for load in (
        hub.try_to_load_from_cache,
        transformers.AutoTokenizer.from_pretrained,
        optimum.ORTModelForSequenceClassification.from_pretrained,
    ):
        assert re.fullmatch(r"[0-9a-f]{40}", load.call_args.kwargs["revision"])
