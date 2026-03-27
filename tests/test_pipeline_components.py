from __future__ import annotations

import unittest

import pandas as pd

from amazon_reviews_recommender.config import RecommenderConfig
from amazon_reviews_recommender.evaluation import ndcg_at_k
from amazon_reviews_recommender.features.preprocess import normalize_products, normalize_reviews
from amazon_reviews_recommender.features.profiles import build_user_profiles
from amazon_reviews_recommender.models.ranker import score_ranker
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline


class PipelineComponentTests(unittest.TestCase):
    def test_normalize_reviews_creates_sentiment_and_interaction_labels(self) -> None:
        reviews = pd.DataFrame(
            {
                "user_id": ["u1", "u2", "u3"],
                "parent_asin": ["p1", "p1", "p2"],
                "rating": [5, 3, 1],
                "title": ["Great", "Okay", "Bad"],
                "text": ["Loved it", "Fine", "Hated it"],
                "helpful_vote": [2, 0, 1],
                "verified_purchase": [True, False, True],
                "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )
        normalized = normalize_reviews(reviews, RecommenderConfig())
        self.assertEqual(normalized["sentiment_label"].tolist(), ["positive", "neutral", "negative"])
        self.assertEqual(normalized["interaction_label"].tolist(), [1, 0, 0])

    def test_normalize_products_adds_text_fields_and_embedding_placeholders(self) -> None:
        products = pd.DataFrame(
            {
                "parent_asin": ["p1"],
                "product_title": ["Widget"],
                "description": [["soft", "cotton"]],
                "features": [["lightweight"]],
                "details": [{"size": "M"}],
                "price": ["19.99"],
                "average_rating": [4.5],
                "rating_number": [10],
                "store": ["Brand"],
                "categories": [["Clothing"]],
            }
        )
        normalized = normalize_products(products)
        self.assertIn("item_text", normalized.columns)
        self.assertEqual(normalized.loc[0, "price_bucket"], "mid")
        self.assertIsNone(normalized.loc[0, "image_embedding"])

    def test_build_user_profiles_aggregates_behavior(self) -> None:
        interactions = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u2"],
                "parent_asin": ["p1", "p2", "p3"],
                "rating": [5, 4, 2],
                "helpful_vote": [1, 3, 0],
                "verified_purchase": [1, 1, 0],
                "review_length": [20, 10, 5],
                "interaction_label": [1, 1, 0],
                "timestamp": pd.to_datetime(["2024-01-01", "2024-01-06", "2024-01-03"]),
                "categories_text": ["Beauty", "Beauty", "Electronics"],
                "price_bucket": ["budget", "mid", "premium"],
                "sentiment_label": ["positive", "positive", "negative"],
            }
        )
        profiles = build_user_profiles(interactions)
        self.assertTrue(
            {"user_id", "avg_rating", "top_category", "preferred_price_bucket"}.issubset(
                profiles.columns
            )
        )
        self.assertEqual(profiles.loc[profiles["user_id"] == "u1", "top_category"].item(), "Beauty")

    def test_ndcg_at_k_returns_positive_for_ranked_hits(self) -> None:
        scored = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u2", "u2"],
                "label": [1, 0, 0, 1],
                "ranking_score": [0.9, 0.1, 0.2, 0.8],
            }
        )
        self.assertGreater(ndcg_at_k(scored, 2), 0)

    def test_score_ranker_adds_explanations(self) -> None:
        frame = pd.DataFrame(
            {
                "similarity_score": [0.8],
                "candidate_popularity_score": [0.9],
                "avg_rating": [4.6],
                "review_count": [5],
                "positive_ratio": [0.8],
                "avg_helpful_vote": [1.0],
                "verified_purchase_ratio": [1.0],
                "avg_review_length": [12.0],
                "interaction_span_days": [30],
                "average_rating": [4.7],
                "rating_number": [100],
                "category_match": [1],
                "sentiment_alignment": [0.72],
                "top_category": ["Beauty"],
                "preferred_price_bucket": ["mid"],
                "store": ["Brand"],
                "categories_text": ["Beauty"],
                "quality_tier": ["elite"],
            }
        )
        pipeline = Pipeline([("model", DummyClassifier(strategy="constant", constant=1))])
        pipeline.fit(frame, [1])
        scored = score_ranker(frame, pipeline)
        self.assertIn("explanation", scored.columns)
        self.assertTrue(scored.loc[0, "explanation"])


if __name__ == "__main__":
    unittest.main()
