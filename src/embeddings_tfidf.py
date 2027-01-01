"""
TF-IDF vectors from scikit-learn as an alternative to neural embeddings.

No model is downloaded. The vectors compare words, not meaning, and ignore words that are not in the
fitted vocabulary. They cannot be compared with vectors of a neural model.
"""

import logging
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class TFIDFEmbeddingManager:
    """
    Encode texts with a TfidfVectorizer.

    The vocabulary comes from the texts passed to fit, fit_transform or the first call of encode.
    """

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple = (1, 2),
        min_df: int = 1,
        max_df: float = 0.95,
    ):
        """
        Create a vectorizer that is not fitted.

        Args:
            max_features: Maximum number of terms in the vocabulary
            ngram_range: Minimum and maximum number of words in a term
            min_df: Ignore terms that occur in fewer texts than this number
            max_df: Ignore terms that occur in a larger fraction of the texts
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df

        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
            norm="l2",
        )

        self._fitted = False
        self._embedding_dim = max_features

    def fit(self, texts: List[str]):
        """
        Build the vocabulary from texts. An earlier vocabulary is replaced.

        Args:
            texts: The texts

        Example:
            ```python
            manager = TFIDFEmbeddingManager()
            manager.fit(["hello world", "foo bar", "hello foo"])
            ```
        """
        logger.info(f"Fitting the TF-IDF vectorizer with {len(texts)} texts")

        # With one text, every term occurs in all texts and max_df would leave no term.
        self.vectorizer.set_params(max_df=self.max_df if len(texts) > 1 else 1.0)
        self.vectorizer.fit(texts)
        self._fitted = True
        self._embedding_dim = len(self.vectorizer.vocabulary_)

        logger.info(
            f"Fitted the TF-IDF vectorizer. "
            f"Vector size: {self._embedding_dim}, "
            f"terms: {len(self.vectorizer.vocabulary_)}"
        )

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Return the TF-IDF vectors of texts.

        If the vectorizer is not fitted, it is fitted with these texts first.

        Args:
            texts: One text or a list of texts
            normalize: Ignored. The vectors always have length 1, or 0 without a known term

        Returns:
            Array of the shape (number of texts, vocabulary size)

        Example:
            ```python
            manager = TFIDFEmbeddingManager()
            manager.fit(["hello world", "foo bar"])
            embeddings = manager.encode(["hello world", "new text"])
            ```
        """
        if isinstance(texts, str):
            texts = [texts]

        if not self._fitted:
            logger.warning(
                "The TF-IDF vectorizer is not fitted. Fitting it with the texts to encode"
            )
            self.fit(texts)

        try:
            embeddings = self.vectorizer.transform(texts)

            embeddings = embeddings.toarray()

            return embeddings

        except Exception as e:
            logger.error(f"TF-IDF encoding failed: {e}")
            raise

    def fit_transform(
        self,
        texts: List[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Build the vocabulary from texts and return their TF-IDF vectors.

        Args:
            texts: The texts
            normalize: Ignored. The vectors always have length 1, or 0 without a known term

        Returns:
            Array of the shape (number of texts, vocabulary size)
        """
        logger.info(f"Fitting the TF-IDF vectorizer and encoding {len(texts)} texts")

        embeddings = self.vectorizer.fit_transform(texts)
        self._fitted = True

        self._embedding_dim = len(self.vectorizer.vocabulary_)

        embeddings = embeddings.toarray()

        logger.info(
            f"Encoded {embeddings.shape[0]} texts with the TF-IDF vectorizer. "
            f"Vector size: {embeddings.shape[1]}"
        )

        return embeddings

    def get_embedding_dim(self) -> int:
        """
        Return the size of the vectors, or max_features before the vectorizer is fitted.
        """
        return self._embedding_dim

    def get_vocabulary_size(self) -> int:
        """
        Return the number of terms in the vocabulary, or 0 before the vectorizer is fitted.
        """
        if not self._fitted:
            return 0

        return len(self.vectorizer.vocabulary_)

    def get_memory_usage(self) -> dict:
        """
        Return the size in MB of the vocabulary dictionary and the IDF weights.

        The size of the terms themselves is not included.
        """
        import sys

        vocab_size = sys.getsizeof(self.vectorizer.vocabulary_) if self._fitted else 0
        idf_size = sys.getsizeof(self.vectorizer.idf_) if hasattr(self.vectorizer, "idf_") else 0

        return {
            "vocabulary_mb": vocab_size / 1024 / 1024,
            "idf_weights_mb": idf_size / 1024 / 1024,
            "total_mb": (vocab_size + idf_size) / 1024 / 1024,
            "fitted": self._fitted,
            "vocabulary_size": self.get_vocabulary_size(),
        }

    def get_feature_names(self) -> List[str]:
        """
        Return the terms of the vocabulary.

        Raises:
            ValueError: If the vectorizer is not fitted
        """
        if not self._fitted:
            raise ValueError("The TF-IDF vectorizer is not fitted. Call fit() first.")

        return self.vectorizer.get_feature_names_out().tolist()


_tfidf_manager_instance: Optional[TFIDFEmbeddingManager] = None


def get_tfidf_embedding_manager(
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
    min_df: int = 1,
    max_df: float = 0.95,
) -> TFIDFEmbeddingManager:
    """
    Return the shared TFIDFEmbeddingManager.

    The arguments are used only by the first call, which creates the instance.
    """
    global _tfidf_manager_instance

    if _tfidf_manager_instance is None:
        _tfidf_manager_instance = TFIDFEmbeddingManager(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
        )

    return _tfidf_manager_instance
