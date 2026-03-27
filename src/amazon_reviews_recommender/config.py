from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class DatasetConfig:
    reviews_dataset: str = "McAuley-Lab/Amazon-Reviews-2023"
    products_dataset: str = "McAuley-Lab/Amazon-Reviews-2023"
    review_config: str = "raw_review_All_Beauty"
    meta_config: str = "raw_meta_All_Beauty"
    review_configs: list[str] | None = None
    meta_configs: list[str] | None = None
    split: str = "full"
    max_reviews: int | None = 5000
    max_products: int | None = 2000


@dataclass(slots=True)
class TextModelConfig:
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_features: int = 12000
    min_df: int = 2
    ngram_max: int = 2
    tfidf_svd_components: int = 256
    hybrid_tfidf_weight: float = 0.35
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


@dataclass(slots=True)
class RecommenderConfig:
    source_profile: str = "bm25_baseline"
    positive_rating_threshold: int = 4
    neutral_rating: int = 3
    top_k_similarity: int = 20
    top_k_candidates: int = 100
    top_k_recommendations: int = 10
    n_user_segments: int = 4
    recency_window_days: int = 365
    evaluation_holdout_fraction: float = 0.2
    min_user_interactions: int = 2
    min_item_interactions: int = 2
    min_review_length: int = 4
    negatives_per_user: int = 30
    top_k_cointeraction: int = 20
    top_k_popular_per_category: int = 20
    collaborative_factors: int = 16
    top_k_embedding_nn: int = 30
    top_k_sequence: int = 20
    top_k_session: int = 20
    top_k_store_affinity: int = 20
    top_k_price_affinity: int = 20
    top_k_segment_popularity: int = 20
    top_k_graph_neighbors: int = 12
    top_k_graph_expansion: int = 12
    top_k_exact_attribute: int = 12
    top_k_lexical: int = 20
    top_k_bm25: int = 20
    top_k_brand_family: int = 16
    top_k_two_tower: int = 20
    session_gap_hours: int = 24
    recent_sequence_length: int = 3
    hard_negatives_per_user: int = 18
    sparse_user_max_reviews: int = 3
    quota_content_similarity: int = 28
    quota_embedding_nearest_neighbor: int = 24
    quota_cointeraction: int = 18
    quota_history_category_popularity: int = 10
    quota_category_constrained: int = 8
    quota_store_affinity: int = 10
    quota_graph_bought_together: int = 10
    quota_graph_expansion: int = 0
    quota_exact_attribute: int = 10
    quota_lexical: int = 12
    quota_bm25_lexical: int = 12
    quota_brand_family: int = 0
    quota_two_tower: int = 12
    quota_price_affinity: int = 4
    quota_segment_popularity: int = 4
    quota_global_popularity: int = 2


@dataclass(slots=True)
class RuntimeConfig:
    output_dir: Path = Path("artifacts/run")
    random_state: int = 42
    use_sentence_transformer: bool = True
    save_intermediate_artifacts: bool = True
    rerank_user_batch_size: int = 500


@dataclass(slots=True)
class AppConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    text: TextModelConfig = field(default_factory=TextModelConfig)
    recommender: RecommenderConfig = field(default_factory=RecommenderConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
