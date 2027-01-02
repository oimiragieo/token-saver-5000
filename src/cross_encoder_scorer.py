"""Cross-encoder that scores the relevance of documents to a query, for reranking.

:class:`CrossEncoderScorer` implements the ``reranker_gate.RerankScorer`` protocol with a
quantized ONNX model that runs on the CPU. The model is loaded on the first use, so a
server without reranking does not load it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any
from pathlib import Path
from collections.abc import Sequence

from .constants import get_model_revision

# Defaults of the constructor arguments.
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_ONNX_SUBFOLDER = "onnx"
DEFAULT_ONNX_FILE = "model_quint8_avx2.onnx"


@dataclass(frozen=True)
class _LoadedState:
    """The parts of a loaded scorer.

    They are assigned together as one object. A thread that reads the state without the lock can
    therefore never see a partly loaded scorer.
    """

    tokenizer: Any
    model: Any
    session_input_names: frozenset
    raw_ort: bool


class CrossEncoderScorer:
    """Score documents with an ONNX cross-encoder.

    A call returns one number per document, and a higher number means more relevant. The model and
    the tokenizer are loaded by the first call with documents.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_RERANK_MODEL,
        *,
        onnx_subfolder: str = DEFAULT_ONNX_SUBFOLDER,
        onnx_file_name: str = DEFAULT_ONNX_FILE,
        max_length: int = 512,
    ) -> None:
        self._model_id = model_id
        self._onnx_subfolder = onnx_subfolder
        self._onnx_file_name = onnx_file_name
        self._max_length = max_length
        self._state: _LoadedState | None = None
        # Prevents two threads from loading the model at the same time.
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Whether the model and the tokenizer are loaded."""
        return self._state is not None

    # Read-only access to the parts of the state.
    @property
    def _tokenizer(self):
        return self._state.tokenizer if self._state is not None else None

    @property
    def _model(self):
        return self._state.model if self._state is not None else None

    @property
    def _session_input_names(self) -> frozenset:
        return self._state.session_input_names if self._state is not None else frozenset()

    @property
    def _raw_ort(self) -> bool:
        return self._state.raw_ort if self._state is not None else False

    def _find_cached_raw_files(self) -> tuple[Path, Path] | None:
        """Return the cached ONNX model and tokenizer.json, or None if one of them is missing."""
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return None

        revision = get_model_revision(self._model_id)
        onnx_rel = (
            f"{self._onnx_subfolder}/{self._onnx_file_name}"
            if self._onnx_subfolder
            else self._onnx_file_name
        )
        onnx_path = try_to_load_from_cache(self._model_id, onnx_rel, revision=revision)
        tok_path = try_to_load_from_cache(self._model_id, "tokenizer.json", revision=revision)
        # For a file that the repository does not have, the cache lookup returns a marker object
        # instead of a path.
        if not isinstance(onnx_path, str) or not isinstance(tok_path, str):
            return None
        onnx_path, tok_path = Path(onnx_path), Path(tok_path)
        if not onnx_path.is_file() or not tok_path.is_file():
            return None
        return onnx_path, tok_path

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return

        with self._load_lock:
            # Another thread may have loaded the model while this one waited for the lock.
            if self.is_loaded:
                return

            # If loading fails, the state stays empty and the next call tries again.
            raw_ort: bool
            tokenizer_local: Any
            model_local: Any
            session_input_names: frozenset = frozenset()

            # onnxruntime and tokenizers do not import torch, which optimum and transformers do.
            cached = self._find_cached_raw_files()
            if cached is not None:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                onnx_path, tok_path = cached
                tok = Tokenizer.from_file(str(tok_path))
                # The same truncation and padding as in the transformers path below.
                tok.enable_truncation(max_length=self._max_length, strategy="longest_first")
                tok.enable_padding()
                session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                tokenizer_local = tok
                model_local = session
                session_input_names = frozenset(i.name for i in session.get_inputs())
                raw_ort = True
            else:
                # The files are not cached. optimum downloads the model, and needs torch.
                from optimum.onnxruntime import ORTModelForSequenceClassification
                from transformers import AutoTokenizer

                revision = get_model_revision(self._model_id)
                tokenizer_local = AutoTokenizer.from_pretrained(self._model_id, revision=revision)
                model_local = ORTModelForSequenceClassification.from_pretrained(
                    self._model_id,
                    revision=revision,
                    subfolder=self._onnx_subfolder,
                    file_name=self._onnx_file_name,
                )
                raw_ort = False

            self._state = _LoadedState(
                tokenizer=tokenizer_local,
                model=model_local,
                session_input_names=session_input_names,
                raw_ort=raw_ort,
            )

    def __call__(self, query: str, documents: Sequence[str]) -> list[float]:
        docs = list(documents)
        if not docs:
            return []
        self._ensure_loaded()
        state = self._state
        assert state is not None

        if state.raw_ort:
            return self._score_raw(state, query, docs)

        import torch

        encoded = state.tokenizer(
            [[query, doc] for doc in docs],
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = state.model(**dict(encoded))
        logits = output.logits
        # The model returns one score per pair, with the shape [N, 1].
        if logits.ndim == 2 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        return [float(x) for x in logits.tolist()]

    def _score_raw(self, state: _LoadedState, query: str, docs: list[str]) -> list[float]:
        """Score the documents with onnxruntime.

        All documents are scored in one batch. The padding of a batch changes the scores of a
        quantized model, so scores from different batches are not comparable.
        """
        import numpy as np

        encodings = state.tokenizer.encode_batch([[query, doc] for doc in docs])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in state.session_input_names:
            # Without this input, the model would read the document as part of the query.
            feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

        out = state.model.run(None, feed)[0]
        if out.ndim != 2 or out.shape[-1] != 1:
            raise ValueError(
                f"{self._model_id}/{self._onnx_file_name} returned scores with the shape "
                f"{out.shape}. Only models with one score per pair, shape [N,1], are supported."
            )
        return [float(x) for x in out[:, 0].tolist()]
