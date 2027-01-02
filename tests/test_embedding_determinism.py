"""The same text gives the same embedding bytes, also in another process.

Providers cache a prompt prefix only if its bytes do not change (arXiv 2607.15516), and a
skeleton depends on the embeddings. ``InferenceSession`` chooses the number of threads itself,
which could change the order of additions and therefore the last bits of a result.

The tests compare exact bytes within one process and between two processes. They also check
that the embeddings have the expected size and that different texts have different embeddings.
They are skipped if the ONNX model is not cached; CI downloads it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.embeddings_onnx import ONNXEmbeddingManager

from tests.test_onnx_torch_free_path import _model_is_cached

REPO_ROOT = Path(__file__).resolve().parents[1]

_TEXT_A = (
    "Semantic compression separates a query-agnostic cache_stable_prefix from "
    "a query-conditioned skeleton_text so that provider prefix caching can hit "
    "on repeated calls against the same document."
)
_TEXT_B = (
    "A completely different sentence about token-saver-5000's ranking and "
    "chunking pipeline, chosen to be lexically and semantically distinct from "
    "the other fixture string used in this determinism test."
)


def _assert_valid_embedding(vec: np.ndarray, *, expected_dim: int = 384) -> None:
    """The embedding has the expected size and is not zero."""
    assert vec is not None, "embedding must not be None"
    arr = np.asarray(vec)
    assert arr.size > 0, "embedding must be non-empty"
    assert arr.shape[-1] == expected_dim, f"unexpected embedding dim: {arr.shape}"
    assert not np.all(arr == 0), "all values of the embedding are zero"


@pytest.mark.skipif(not _model_is_cached(), reason="ONNX model not in the local cache")
def test_same_process_embedding_is_byte_identical() -> None:
    """The same input gives the same bytes twice in one process."""
    m = ONNXEmbeddingManager()

    vec1 = np.asarray(m.encode([_TEXT_A])[0])
    vec2 = np.asarray(m.encode([_TEXT_A])[0])
    _assert_valid_embedding(vec1)
    _assert_valid_embedding(vec2)

    b1, b2 = vec1.tobytes(), vec2.tobytes()
    if b1 != b2:
        first_diff = next(i for i in range(min(len(b1), len(b2))) if b1[i] != b2[i])
        delta = float(np.max(np.abs(vec1 - vec2)))
        pytest.fail(
            "the embedding differs between two calls in one process: "
            f"first differing byte offset={first_diff}, max abs float delta={delta:.3e}"
        )

    # A constant embedding would pass the comparison, so another text must differ.
    vec_other = np.asarray(m.encode([_TEXT_B])[0])
    _assert_valid_embedding(vec_other)
    assert vec_other.tobytes() != b1, "different texts have the same embedding"


@pytest.mark.skipif(not _model_is_cached(), reason="ONNX model not in the local cache")
def test_cross_process_embedding_is_byte_identical() -> None:
    """A new process gives the same bytes.

    The number of threads, the import order and the environment can differ between processes.
    """
    code = (
        "import sys, numpy as np; "
        "from src.embeddings_onnx import ONNXEmbeddingManager as M; "
        "m = M(); "
        "v = np.asarray(m.encode([" + repr(_TEXT_A) + "])[0]); "
        "sys.stdout.buffer.write(b'RESULT_BYTES_BEGIN'); "
        "sys.stdout.buffer.write(v.tobytes()); "
        "sys.stdout.buffer.write(b'RESULT_BYTES_END'); "
        "sys.stdout.buffer.write(('RESULT_SHAPE ' + str(v.shape[-1])).encode()); "
    )

    def _run_once() -> tuple[bytes, int]:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            cwd=str(REPO_ROOT),
            timeout=600,
            check=False,
        )
        out = proc.stdout
        begin = out.find(b"RESULT_BYTES_BEGIN")
        end = out.find(b"RESULT_BYTES_END")
        assert begin != -1 and end != -1, (
            f"subprocess produced no parsable result; stderr tail: "
            f"{proc.stderr[-800:].decode(errors='replace')}"
        )
        payload = out[begin + len(b"RESULT_BYTES_BEGIN") : end]
        shape_marker = out[end + len(b"RESULT_BYTES_END") :].decode(errors="replace")
        dim = int(shape_marker.strip().split()[-1])
        return payload, dim

    b1, dim1 = _run_once()
    b2, dim2 = _run_once()

    assert len(b1) > 0 and len(b2) > 0, "cross-process embedding bytes must be non-empty"
    assert dim1 == 384 and dim2 == 384, f"unexpected embedding dim: {dim1}, {dim2}"
    assert not all(b == 0 for b in b1), "cross-process embedding is all-zero bytes"

    if b1 != b2:
        n = min(len(b1), len(b2))
        first_diff = next((i for i in range(n) if b1[i] != b2[i]), n)
        v1 = np.frombuffer(b1, dtype=np.float32)
        v2 = np.frombuffer(b2, dtype=np.float32)
        delta = float(np.max(np.abs(v1 - v2))) if len(v1) == len(v2) else float("nan")
        pytest.fail(
            "the embedding differs between two processes: "
            f"first differing byte offset={first_diff}, max abs float delta={delta:.3e}"
        )
