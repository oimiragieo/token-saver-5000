"""Text embeddings with ONNX Runtime on the CPU.

A model that is already exported to ONNX is used without importing torch. The first use of another
model exports it with optimum, which needs torch.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .constants import DEFAULT_TEXT_MODEL, get_model_revision

logger = logging.getLogger(__name__)

# BGE and granite-r2 use CLS pooling: their 1_Pooling/config.json sets
# pooling_mode_cls_token=true. MiniLM uses mean pooling. The wrong choice still
# returns plausible vectors, which differ from those of sentence-transformers.
# An entry matches every model name that contains it.
_CLS_POOLING_SUBSTRINGS = frozenset(["granite-embedding", "baai/bge-"])


def _uses_cls_pooling(model_name: str) -> bool:
    """Return whether the model uses CLS pooling."""
    name_lower = model_name.lower()
    return any(sub in name_lower for sub in _CLS_POOLING_SUBSTRINGS)


class ONNXEmbeddingManager:
    """Load one embedding model on the first use and encode texts with it."""

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        cache_dir: str | None = None,
        quantized: bool = True,
    ):
        """Prepare the manager. The model is loaded on the first use.

        Args:
            model_name: Hugging Face model identifier
            cache_dir: Directory for exported models (default: ~/.cache/token-saver-5000)
            quantized: Stored, but has no effect on the model that is loaded
        """
        self.model_name = model_name
        self.quantized = quantized
        self.cache_dir = Path(cache_dir or os.path.expanduser("~/.cache/token-saver-5000"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._session: Any = None
        self._tokenizer: Any = None
        self._initialized = False
        # True when the model runs without optimum. _initialize() sets it.
        self._raw_ort = False
        self._session_input_names: set = set()
        self._inferred_embedding_dim: int | None = None
        self._init_lock = threading.Lock()

    def _initialize(self):
        """Load the model and the tokenizer once. The method is thread-safe."""
        if self._initialized:
            return

        with self._init_lock:
            # Another thread may have finished while this one waited for the lock.
            if self._initialized:
                return

            try:
                import onnxruntime as ort

                logger.info(f"Initializing ONNX embedding manager: {self.model_name}")

                model_path = self.cache_dir / self.model_name.replace("/", "_")

                # onnxruntime and tokenizers do not import torch, which optimum and transformers do.
                onnx_file = self._find_onnx_file(model_path)
                tok_file = self._find_tokenizer_file(model_path)
                if onnx_file is not None and tok_file is not None:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(tok_file))
                    tok.enable_truncation(max_length=512)
                    tok.enable_padding()
                    self._tokenizer = tok
                    self._session = ort.InferenceSession(
                        str(onnx_file), providers=["CPUExecutionProvider"]
                    )
                    self._session_input_names = {i.name for i in self._session.get_inputs()}
                    self._inferred_embedding_dim = self._read_config_hidden_size(model_path)
                    self._raw_ort = True
                    self._initialized = True
                    logger.info("ONNX embedding manager initialized without torch")
                    return

                # The model is not exported yet, or its tokenizer file is missing.
                from transformers import AutoTokenizer
                from optimum.onnxruntime import ORTModelForFeatureExtraction

                self._raw_ort = False
                revision = get_model_revision(self.model_name)
                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, revision=revision, cache_dir=str(self.cache_dir)
                )
                self._tokenizer = tokenizer

                if not model_path.exists():
                    logger.info(
                        "Downloading the model and exporting it to ONNX. This happens once per model."
                    )

                    # Repositories of onnx-community contain an exported model in the folder onnx.
                    if "onnx-community" in self.model_name.lower():
                        ort_model = ORTModelForFeatureExtraction.from_pretrained(
                            self.model_name,
                            revision=revision,
                            subfolder="onnx",
                            file_name="model.onnx",
                            cache_dir=str(self.cache_dir),
                        )
                    else:
                        ort_model = ORTModelForFeatureExtraction.from_pretrained(
                            self.model_name,
                            revision=revision,
                            export=True,
                            cache_dir=str(self.cache_dir),
                        )

                    # Without the tokenizer file, later starts would need torch again.
                    ort_model.save_pretrained(str(model_path))
                    try:
                        tokenizer.save_pretrained(str(model_path))
                    except Exception as exc:  # pragma: no cover - best effort
                        logger.warning(
                            f"Could not save the tokenizer next to the ONNX model: {exc}"
                        )
                    logger.info(f"ONNX model cached to {model_path}")
                else:
                    if "onnx-community" in self.model_name.lower():
                        ort_model = ORTModelForFeatureExtraction.from_pretrained(
                            str(model_path),
                            subfolder="onnx",
                            file_name="model.onnx",
                        )
                    else:
                        ort_model = ORTModelForFeatureExtraction.from_pretrained(str(model_path))

                self._session = ort_model

                self._initialized = True
                logger.info("ONNX embedding manager initialized with optimum")

            except ImportError as e:
                logger.error(
                    f"The ONNX packages are not installed: {e}. "
                    "Install them with pip install 'gotcontext-server[onnx]'."
                )
                raise
            except Exception as e:
                logger.error(f"Cannot load the ONNX embedding model: {e}")
                raise

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Return the embeddings of one or more texts.

        Args:
            texts: Single text or list of texts to encode
            batch_size: Number of texts per call of the model
            normalize: Scale each embedding to unit length

        Returns:
            Array with the shape [num_texts, embedding_dim]
        """
        self._initialize()

        if isinstance(texts, str):
            texts = [texts]

        try:
            effective_batch_size = max(1, int(batch_size))
            if self._raw_ort:
                embeddings = self._encode_raw(texts, batch_size=effective_batch_size)
            else:
                embeddings = self._encode_batched(
                    list(texts), effective_batch_size, self._encode_optimum_batch
                )

            # Keep a row of zeros. Dividing it by its norm would give NaN and corrupt the ranking.
            if normalize:
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                embeddings = embeddings / norms

            return embeddings

        except Exception as e:
            logger.error(f"Cannot encode the texts with the ONNX model: {e}")
            raise

    @staticmethod
    def _find_onnx_file(model_path):
        """Return the path of the exported model, or None when the model is not exported yet.

        ``save_pretrained`` writes the file to the model folder. Repositories of onnx-community
        keep it in the subfolder ``onnx``.
        """
        if not model_path.exists():
            return None
        for candidate in (model_path / "model.onnx", model_path / "onnx" / "model.onnx"):
            if candidate.is_file():
                return candidate
        return None

    def _find_tokenizer_file(self, model_path):
        """Return the path of tokenizer.json, or None.

        The file is next to the exported model or in the download cache of Hugging Face.
        """
        if model_path.exists():
            direct = model_path / "tokenizer.json"
            if direct.is_file():
                return direct

        hub_dir = self.cache_dir / f"models--{self.model_name.replace('/', '--')}"
        if hub_dir.is_dir():
            matches = sorted(hub_dir.rglob("tokenizer.json"))
            if matches:
                return matches[-1]
        return None

    @staticmethod
    def _read_config_hidden_size(model_path: Path) -> int | None:
        """Return ``hidden_size`` from the saved ``config.json``, or None."""
        config_file = model_path / "config.json"
        if not config_file.is_file():
            return None
        try:
            import json

            data = json.loads(config_file.read_text(encoding="utf-8"))
            hidden_size = data.get("hidden_size")
            if (
                isinstance(hidden_size, int)
                and not isinstance(hidden_size, bool)
                and hidden_size > 0
            ):
                return hidden_size
        except (OSError, ValueError, AttributeError) as error:
            logger.warning("Cannot read %s: %s", config_file, error)
        return None

    def _resolve_empty_embedding_dim(self) -> int:
        """Return the embedding dimension for an empty result, or 384 when it is unknown."""
        explicit = getattr(self, "embedding_dim", None)
        if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
            return explicit

        session = getattr(self, "_session", None)
        if session is not None:
            cfg = getattr(session, "config", None)
            hidden_size = getattr(cfg, "hidden_size", None)
            if (
                isinstance(hidden_size, int)
                and not isinstance(hidden_size, bool)
                and hidden_size > 0
            ):
                return hidden_size

            if hasattr(session, "get_outputs"):
                try:
                    outputs = session.get_outputs()
                    if outputs:
                        shape = getattr(outputs[0], "shape", None)
                        if (
                            isinstance(shape, (list, tuple))
                            and shape
                            and isinstance(shape[-1], int)
                            and not isinstance(shape[-1], bool)
                            and shape[-1] > 0
                        ):
                            return shape[-1]
                except Exception as error:
                    logger.warning("Cannot read the output shape of the model: %s", error)

        inferred = getattr(self, "_inferred_embedding_dim", None)
        if isinstance(inferred, int) and not isinstance(inferred, bool) and inferred > 0:
            return inferred

        return 384

    def _encode_batched(self, texts: list[str], batch_size: int, batch_fn) -> np.ndarray:
        """Encode *texts* in batches of *batch_size* and return the rows in the original order."""
        n = len(texts)
        if n == 0:
            return np.empty((0, self._resolve_empty_embedding_dim()), dtype=np.float32)

        bs = max(1, int(batch_size))
        if n <= bs:
            return batch_fn(list(texts))

        # A batch is padded to its longest text, so texts of similar length go together.
        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        ordered_texts = [texts[idx] for idx in order]
        batches = [batch_fn(ordered_texts[start : start + bs]) for start in range(0, n, bs)]
        stacked = np.vstack(batches)
        inv = np.empty(n, dtype=np.intp)
        inv[order] = np.arange(n)
        return stacked[inv]

    def _encode_optimum_batch(self, batch_texts: list[str]) -> np.ndarray:
        """Encode one batch with optimum and torch."""
        encoded = self._tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        outputs = self._session(**encoded)
        # encode() normalizes the result, so the pooling must not.
        if _uses_cls_pooling(self.model_name):
            embeddings = self._cls_pooling(outputs.last_hidden_state)
        else:
            embeddings = self._mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
        return embeddings.detach().cpu().numpy()

    def _encode_raw_batch(self, batch_texts: list[str]) -> np.ndarray:
        """Encode one batch with tokenizers and onnxruntime, without torch."""
        encodings = self._tokenizer.encode_batch(list(batch_texts))
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._session_input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

        hidden = self._session.run(None, feed)[0]

        if _uses_cls_pooling(self.model_name):
            return hidden[:, 0, :]

        # Mean of the tokens without padding. The lower bound prevents a division by zero for a
        # row that contains only padding.
        m3 = mask[:, :, None].astype(np.float32)
        summed = (hidden * m3).sum(axis=1)
        counts = np.clip(m3.sum(axis=1), 1e-9, None)
        return summed / counts

    def _encode_raw(self, texts, batch_size: int = 32):
        """Encode all texts with tokenizers and onnxruntime, without torch."""
        return self._encode_batched(list(texts), batch_size, self._encode_raw_batch)

    def _cls_pooling(self, token_embeddings):
        """Return the embedding of the first token, [CLS], for each text.

        Args:
            token_embeddings: Tensor of shape (batch, seq_len, hidden_size)

        Returns:
            Tensor of shape (batch, hidden_size)
        """
        return token_embeddings[:, 0, :]

    def _mean_pooling(self, token_embeddings, attention_mask):
        """Return the mean of the token embeddings of each text, without the padding.

        Args:
            token_embeddings: Tensor of shape (batch, seq_len, hidden_size)
            attention_mask: Tensor of shape (batch, seq_len), 0 for padding

        Returns:
            Tensor of shape (batch, hidden_size)
        """
        import torch

        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)

        return sum_embeddings / sum_mask

    def get_embedding_dim(self) -> int:
        """Return the embedding dimension of the model."""
        return self.encode([]).shape[1]

    def get_memory_usage(self) -> dict:
        """Return the memory use of the process in MB and in percent of the system memory.

        ``model_size_mb`` is the size of the Python object that holds the model. It does not include
        the memory of the model itself.
        """
        import psutil
        import sys

        process = psutil.Process()
        memory_info = process.memory_info()

        return {
            "rss_mb": memory_info.rss / 1024 / 1024,
            "vms_mb": memory_info.vms / 1024 / 1024,
            "percent": process.memory_percent(),
            "model_size_mb": (sys.getsizeof(self._session) / 1024 / 1024 if self._session else 0),
        }


_onnx_manager_instance: ONNXEmbeddingManager | None = None
_onnx_singleton_lock = threading.Lock()


def get_onnx_embedding_manager(
    model_name: str = DEFAULT_TEXT_MODEL,
    cache_dir: str | None = None,
    quantized: bool = True,
) -> ONNXEmbeddingManager:
    """Return the shared manager of the process.

    The arguments are those of ONNXEmbeddingManager. They apply only to the first call, which
    creates the manager.
    """
    global _onnx_manager_instance

    if _onnx_manager_instance is None:
        with _onnx_singleton_lock:
            if _onnx_manager_instance is None:
                _onnx_manager_instance = ONNXEmbeddingManager(
                    model_name=model_name,
                    cache_dir=cache_dir,
                    quantized=quantized,
                )

    return _onnx_manager_instance
