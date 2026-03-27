from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from amazon_reviews_recommender.config import RuntimeConfig, TextModelConfig

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None


class TextEmbeddingEncoder:
    def __init__(self, text_config: TextModelConfig, runtime_config: RuntimeConfig) -> None:
        self.text_config = text_config
        self.runtime_config = runtime_config
        self.vectorizer = TfidfVectorizer(
            max_features=text_config.max_features,
            min_df=text_config.min_df,
            ngram_range=(1, text_config.ngram_max),
            stop_words="english",
        )
        self.count_vectorizer = CountVectorizer(
            max_features=text_config.max_features,
            min_df=text_config.min_df,
            ngram_range=(1, text_config.ngram_max),
            stop_words="english",
        )
        self.transformer = None
        self.svd = None

    def fit_tfidf(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)
        self.count_vectorizer.fit(texts)

    def tfidf(self, texts: list[str]):
        return self.vectorizer.transform(texts)

    def counts(self, texts: list[str]):
        return self.count_vectorizer.transform(texts)

    def dense_embeddings(self, texts: list[str]) -> np.ndarray:
        sparse_matrix = self.tfidf(texts)
        sparse_embeddings = self._dense_tfidf_projection(sparse_matrix)
        if self.runtime_config.use_sentence_transformer and SentenceTransformer is not None:
            if self.transformer is None:
                self.transformer = SentenceTransformer(self.text_config.embedding_model_name)
            transformer_embeddings = np.asarray(
                self.transformer.encode(
                    texts,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
            )
            blended = np.hstack(
                [
                    transformer_embeddings,
                    sparse_embeddings * float(self.text_config.hybrid_tfidf_weight),
                ]
            )
            return normalize(blended)
        return sparse_embeddings

    def _dense_tfidf_projection(self, sparse_matrix) -> np.ndarray:
        n_rows, n_cols = sparse_matrix.shape
        max_components = min(
            self.text_config.tfidf_svd_components,
            max(1, n_rows - 1),
            max(1, n_cols - 1),
        )
        if max_components < 2:
            dense = sparse_matrix.toarray()
            return normalize(dense) if dense.size else dense
        if self.svd is None or getattr(self.svd, "n_components", None) != max_components:
            self.svd = TruncatedSVD(n_components=max_components, random_state=42)
            reduced = self.svd.fit_transform(sparse_matrix)
        else:
            reduced = self.svd.transform(sparse_matrix)
        return normalize(reduced)
