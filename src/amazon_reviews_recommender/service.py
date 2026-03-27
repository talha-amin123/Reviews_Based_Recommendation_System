from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(slots=True)
class RecommendationService:
    artifact_dir: Path

    def _read_parquet(self, name: str) -> pd.DataFrame:
        path = self.artifact_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Expected artifact at {path}")
        return pd.read_parquet(path)

    def recommend_for_user(self, user_id: str, top_k: int = 10) -> pd.DataFrame:
        recommendations = self._read_parquet("top_recommendations.parquet")
        subset = recommendations[recommendations["user_id"] == user_id].head(top_k)
        if subset.empty:
            raise ValueError(f"No recommendations found for user_id={user_id}")
        preferred_columns = [
            "user_id",
            "rank",
            "candidate_parent_asin",
            "product_title",
            "store",
            "categories_text",
            "price_bucket",
            "quality_tier",
            "similarity_score",
            "candidate_popularity_score",
            "ranking_score",
            "explanation",
        ]
        available_columns = [column for column in preferred_columns if column in subset.columns]
        return subset[available_columns]

    def similar_items(self, parent_asin: str, top_k: int = 10) -> pd.DataFrame:
        similarity = self._read_parquet("item_similarity.parquet")
        products = self._read_parquet("products.parquet")[["parent_asin", "product_title", "store", "categories_text"]]
        subset = similarity[similarity["parent_asin"] == parent_asin].sort_values(
            "similarity_score", ascending=False
        ).head(top_k)
        subset = subset.merge(
            products.rename(columns={"parent_asin": "candidate_parent_asin", "product_title": "candidate_title"}),
            on="candidate_parent_asin",
            how="left",
        )
        if subset.empty:
            raise ValueError(f"No similar items found for parent_asin={parent_asin}")
        return subset
