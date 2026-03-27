from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ndcg_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass(slots=True)
class RankerArtifacts:
    pipeline: Pipeline
    metrics: dict[str, float]
    scored_candidates: pd.DataFrame


def engineer_pairwise_features(
    candidates: pd.DataFrame,
    user_profiles: pd.DataFrame,
    item_profiles: pd.DataFrame,
) -> pd.DataFrame:
    item_profiles = item_profiles.copy()
    if "source_category" not in item_profiles.columns:
        fallback_category = None
        for candidate in ["interaction_category", "categories_text"]:
            if candidate in item_profiles.columns:
                fallback_category = candidate
                break
        item_profiles["source_category"] = (
            item_profiles[fallback_category] if fallback_category is not None else "unknown"
        )
    candidate_item_profiles = item_profiles[
        [
            "parent_asin",
            "product_title",
            "store",
            "categories_text",
            "price_bucket",
            "quality_tier",
            "average_rating",
            "rating_number",
            "price",
            "source_category",
        ]
    ].rename(columns={"parent_asin": "candidate_parent_asin", "source_category": "candidate_category"})
    feature_frame = candidates.merge(user_profiles, on="user_id", how="left").merge(
        candidate_item_profiles,
        on="candidate_parent_asin",
        how="left",
    )
    feature_frame["category_match"] = (
        (feature_frame["top_category"].fillna("") != "")
        & (feature_frame["top_category"].fillna("") == feature_frame["categories_text"].fillna(""))
    ).astype(int)
    feature_frame["sentiment_alignment"] = feature_frame["positive_ratio"].fillna(0) * feature_frame[
        "candidate_popularity_score"
    ].fillna(0)
    feature_frame["price_distance"] = (
        feature_frame["avg_price_seen"].fillna(feature_frame["price"].fillna(0))
        - feature_frame["price"].fillna(feature_frame["avg_price_seen"].fillna(0))
    ).abs()
    feature_frame["preferred_store_match"] = (
        (feature_frame["top_store"].fillna("") != "")
        & (feature_frame["top_store"].fillna("") == feature_frame["store"].fillna(""))
    ).astype(int)
    feature_frame["recent_category_match"] = (
        (feature_frame["recent_top_category"].fillna("") != "")
        & (feature_frame["recent_top_category"].fillna("") == feature_frame["categories_text"].fillna(""))
    ).astype(int)
    feature_frame["recent_store_match"] = (
        (feature_frame["recent_top_store"].fillna("") != "")
        & (feature_frame["recent_top_store"].fillna("") == feature_frame["store"].fillna(""))
    ).astype(int)
    feature_frame["category_preference_strength"] = feature_frame["category_match"] * feature_frame[
        "positive_ratio"
    ].fillna(0)
    feature_frame["store_preference_strength"] = feature_frame["preferred_store_match"] * feature_frame[
        "top_store_positive_ratio"
    ].fillna(feature_frame["positive_ratio"].fillna(0))
    feature_frame["recent_preference_alignment"] = (
        0.5 * feature_frame["recent_candidate_category_positive_rate"].fillna(0)
        + 0.5 * feature_frame["recent_candidate_store_positive_rate"].fillna(0)
    )
    feature_frame["source_support_strength"] = feature_frame["source_count"].fillna(1) * (
        feature_frame["similarity_score"].fillna(0)
        + feature_frame["lexical_score"].fillna(0)
        + feature_frame["bm25_score"].fillna(0)
        + feature_frame["two_tower_score"].fillna(0)
        + feature_frame["graph_score"].fillna(0)
        + feature_frame["exact_attribute_score"].fillna(0)
        + feature_frame["brand_family_score"].fillna(0)
        + feature_frame["cointeraction_score"].fillna(0)
        + feature_frame["history_collaborative_score"].fillna(0)
    )
    source_tokens = feature_frame["candidate_source"].fillna("unknown").astype(str)
    feature_frame["has_content_source"] = source_tokens.str.contains("content_similarity|embedding_nearest_neighbor").astype(int)
    feature_frame["has_lexical_source"] = source_tokens.str.contains("lexical_retrieval").astype(int)
    feature_frame["has_bm25_source"] = source_tokens.str.contains("bm25_lexical").astype(int)
    feature_frame["has_two_tower_source"] = source_tokens.str.contains("two_tower_retrieval").astype(int)
    feature_frame["has_graph_source"] = source_tokens.str.contains("graph_bought_together|graph_expansion").astype(int)
    feature_frame["has_exact_attribute_source"] = source_tokens.str.contains("exact_attribute").astype(int)
    feature_frame["has_brand_family_source"] = source_tokens.str.contains("brand_family").astype(int)
    feature_frame["has_collaborative_source"] = source_tokens.str.contains("cointeraction").astype(int)
    feature_frame["has_store_source"] = source_tokens.str.contains("store_affinity").astype(int)
    feature_frame["has_category_source"] = source_tokens.str.contains("category_constrained|history_category_popularity").astype(int)
    feature_frame["has_fallback_source"] = source_tokens.str.contains("global_popularity|segment_popularity|price_affinity").astype(int)
    return feature_frame


def _build_ranker_pipeline(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_columns),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08)),
        ]
    )


def _feature_columns() -> tuple[list[str], list[str]]:
    numeric_columns = [
        "similarity_score",
        "lexical_score",
        "bm25_score",
        "two_tower_score",
        "graph_score",
        "exact_attribute_score",
        "brand_family_score",
        "candidate_popularity_score",
        "avg_rating",
        "review_count",
        "positive_ratio",
        "avg_helpful_vote",
        "verified_purchase_ratio",
        "avg_review_length",
        "interaction_span_days",
        "average_rating",
        "rating_number",
        "category_match",
        "sentiment_alignment",
        "cointeraction_score",
        "history_collaborative_score",
        "sequence_score",
        "session_score",
        "category_popularity_score",
        "store_popularity_score",
        "price_popularity_score",
        "segment_popularity_score",
        "global_popularity_score",
        "collaborative_score",
        "source_count",
        "price_distance",
        "preferred_store_match",
        "recent_category_match",
        "recent_store_match",
        "category_preference_strength",
        "avg_price_seen",
        "avg_item_rating_seen",
        "category_diversity",
        "store_diversity",
        "price_bucket_diversity",
        "user_candidate_category_positive_rate",
        "user_candidate_store_positive_rate",
        "user_candidate_category_count",
        "user_candidate_store_count",
        "recent_candidate_category_positive_rate",
        "recent_candidate_store_positive_rate",
        "recent_positive_ratio",
        "top_category_positive_ratio",
        "top_store_positive_ratio",
        "store_preference_strength",
        "recent_preference_alignment",
        "source_support_strength",
        "has_content_source",
        "has_lexical_source",
        "has_bm25_source",
        "has_two_tower_source",
        "has_graph_source",
        "has_exact_attribute_source",
        "has_brand_family_source",
        "has_collaborative_source",
        "has_store_source",
        "has_category_source",
        "has_fallback_source",
    ]
    categorical_columns = [
        "top_category",
        "preferred_price_bucket",
        "top_store",
        "recent_top_category",
        "recent_top_store",
        "store",
        "categories_text",
        "quality_tier",
        "candidate_source",
    ]
    return numeric_columns, categorical_columns


def _ensure_feature_columns(feature_frame: pd.DataFrame) -> pd.DataFrame:
    numeric_columns, categorical_columns = _feature_columns()
    prepared = feature_frame.copy()
    numeric_defaults = {
        "cointeraction_score": 0.0,
        "graph_score": 0.0,
        "lexical_score": 0.0,
        "bm25_score": 0.0,
        "two_tower_score": 0.0,
        "exact_attribute_score": 0.0,
        "brand_family_score": 0.0,
        "history_collaborative_score": 0.0,
        "sequence_score": 0.0,
        "session_score": 0.0,
        "category_popularity_score": 0.0,
        "store_popularity_score": 0.0,
        "price_popularity_score": 0.0,
        "segment_popularity_score": 0.0,
        "global_popularity_score": 0.0,
        "collaborative_score": 0.0,
        "source_count": 1.0,
        "price_distance": 0.0,
        "preferred_store_match": 0.0,
        "category_preference_strength": 0.0,
        "avg_price_seen": 0.0,
        "avg_item_rating_seen": 0.0,
        "category_diversity": 1.0,
        "store_diversity": 1.0,
        "price_bucket_diversity": 1.0,
        "user_candidate_category_positive_rate": 0.0,
        "user_candidate_store_positive_rate": 0.0,
        "user_candidate_category_count": 0.0,
        "user_candidate_store_count": 0.0,
        "recent_candidate_category_positive_rate": 0.0,
        "recent_candidate_store_positive_rate": 0.0,
        "recent_positive_ratio": 0.0,
        "top_category_positive_ratio": 0.0,
        "top_store_positive_ratio": 0.0,
        "store_preference_strength": 0.0,
        "recent_preference_alignment": 0.0,
        "source_support_strength": 0.0,
        "has_content_source": 0.0,
        "has_lexical_source": 0.0,
        "has_bm25_source": 0.0,
        "has_two_tower_source": 0.0,
        "has_graph_source": 0.0,
        "has_exact_attribute_source": 0.0,
        "has_brand_family_source": 0.0,
        "has_collaborative_source": 0.0,
        "has_store_source": 0.0,
        "has_category_source": 0.0,
        "has_fallback_source": 0.0,
    }
    categorical_defaults = {
        "top_store": "unknown",
        "recent_top_category": "unknown",
        "recent_top_store": "unknown",
        "candidate_source": "unknown",
        "top_category": "unknown",
        "preferred_price_bucket": "unknown",
        "store": "unknown",
        "categories_text": "unknown",
        "quality_tier": "unknown",
    }
    for column in numeric_columns:
        if column not in prepared.columns:
            prepared[column] = numeric_defaults.get(column, 0.0)
    for column in categorical_columns:
        if column not in prepared.columns:
            prepared[column] = categorical_defaults.get(column, "unknown")
    return prepared


def train_ranker(
    candidates: pd.DataFrame,
    user_profiles: pd.DataFrame,
    item_profiles: pd.DataFrame,
) -> RankerArtifacts:
    feature_frame = _ensure_feature_columns(engineer_pairwise_features(candidates, user_profiles, item_profiles))
    if feature_frame.empty:
        numeric_columns, categorical_columns = _feature_columns()
        placeholder = _ensure_feature_columns(pd.DataFrame([{}]))
        pipeline = Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
        pipeline.fit(placeholder[numeric_columns + categorical_columns], [0])
        feature_frame = feature_frame.copy()
        feature_frame["ranking_score"] = []
        feature_frame["explanation"] = []
        return RankerArtifacts(
            pipeline=pipeline,
            metrics={"ranker_roc_auc": 0.0, "ranker_ndcg_proxy": 0.0},
            scored_candidates=feature_frame,
        )
    label = feature_frame["label"].fillna(0).astype(int)
    numeric_columns, categorical_columns = _feature_columns()
    if label.nunique() < 2:
        pipeline = Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
        pipeline.fit(feature_frame[numeric_columns + categorical_columns], label)
    else:
        pipeline = _build_ranker_pipeline(numeric_columns, categorical_columns)
        pipeline.fit(feature_frame[numeric_columns + categorical_columns], label)
    scored = score_ranker(feature_frame, pipeline)
    metrics = {
        "ranker_roc_auc": float(roc_auc_score(label, scored["ranking_score"])) if label.nunique() > 1 else 0.0,
        "ranker_ndcg_proxy": float(ndcg_score([label.tolist()], [scored["ranking_score"].tolist()])),
    }
    return RankerArtifacts(pipeline=pipeline, metrics=metrics, scored_candidates=scored)


def score_ranker(feature_frame: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    numeric_columns, categorical_columns = _feature_columns()
    scored = _ensure_feature_columns(feature_frame)
    if scored.empty:
        scored = scored.copy()
        scored["ranking_score"] = []
        scored["explanation"] = []
        return scored
    probabilities = pipeline.predict_proba(scored[numeric_columns + categorical_columns])
    if probabilities.shape[1] == 1:
        positive_class_score = 1.0 if int(getattr(pipeline, "classes_", [1])[0]) == 1 else 0.0
        scored["ranking_score"] = positive_class_score
    else:
        positive_index = list(getattr(pipeline, "classes_", [0, 1])).index(1)
        scored["ranking_score"] = probabilities[:, positive_index]
    scored["explanation"] = scored.apply(_build_explanation, axis=1)
    return scored


def _build_explanation(row: pd.Series) -> str:
    reasons: list[str] = []
    if row.get("category_match", 0) == 1:
        reasons.append("matches the user's strongest category preference")
    if float(row.get("similarity_score", 0) or 0) >= 0.6:
        reasons.append("is highly similar to products the user already liked")
    if float(row.get("candidate_popularity_score", 0) or 0) >= 0.75:
        reasons.append("has strong positive interaction history")
    if float(row.get("user_candidate_store_positive_rate", 0) or 0) >= 0.7:
        reasons.append("matches a store the user consistently responds well to")
    if float(row.get("history_collaborative_score", 0) or 0) >= 0.35:
        reasons.append("aligns with collaborative patterns from the user's past likes")
    if float(row.get("graph_score", 0) or 0) >= 0.7:
        reasons.append("is strongly linked through product co-purchase graph signals")
    if float(row.get("lexical_score", 0) or 0) >= 0.6:
        reasons.append("shares strong exact-term overlap with products the user liked")
    if float(row.get("bm25_score", 0) or 0) >= 0.6:
        reasons.append("matches strongly under BM25-style lexical retrieval")
    if float(row.get("two_tower_score", 0) or 0) >= 0.6:
        reasons.append("matches the user's learned embedding profile directly")
    if float(row.get("exact_attribute_score", 0) or 0) >= 0.75:
        reasons.append("matches highly specific product attributes the user has liked before")
    if float(row.get("brand_family_score", 0) or 0) >= 0.7:
        reasons.append("comes from a strong brand-family cluster the user has responded well to")
    if float(row.get("average_rating", 0) or 0) >= 4.2:
        reasons.append("is highly rated overall")
    if not reasons:
        reasons.append("fits the user's historical interaction pattern")
    return "; ".join(reasons[:3])
