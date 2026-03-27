from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import joblib

from amazon_reviews_recommender.config import AppConfig
from amazon_reviews_recommender.data.hf_loader import load_huggingface_tables
from amazon_reviews_recommender.evaluation import hit_rate_at_k, ndcg_at_k, recall_at_k, summarize_metrics
from amazon_reviews_recommender.features.preprocess import normalize_products, normalize_reviews
from amazon_reviews_recommender.features.profiles import build_item_profiles, build_user_profiles
from amazon_reviews_recommender.features.text import TextEmbeddingEncoder
from amazon_reviews_recommender.models.collaborative import (
    add_collaborative_scores,
    add_history_collaborative_signal,
    build_cointeraction_similarity,
    build_sequence_transitions,
    build_session_cooccurrence,
    train_collaborative_factors,
)
from amazon_reviews_recommender.models.ranker import engineer_pairwise_features, score_ranker, train_ranker
from amazon_reviews_recommender.models.segments import train_user_segments
from amazon_reviews_recommender.models.sentiment import score_sentiment_probabilities, train_sentiment_model
from amazon_reviews_recommender.models.similarity import (
    build_bm25_similarity_table,
    build_item_similarity_table,
    build_similarity_table_from_matrix,
    build_two_tower_user_item_table,
)


class AmazonReviewsPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.output_dir = config.runtime.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict[str, float]:
        self.build_cache()
        return self.run_from_cache(self.output_dir)

    def build_cache(self) -> dict[str, float]:
        stage_timings: dict[str, float] = {}

        start = perf_counter()
        loaded = load_huggingface_tables(self.config.dataset)
        reviews = normalize_reviews(loaded.reviews, self.config.recommender)
        products = normalize_products(loaded.products)
        interactions = reviews.merge(products, on="parent_asin", how="inner", suffixes=("_review", "_product"))
        interactions["interaction_category"] = (
            interactions.get("source_category_product", pd.Series(index=interactions.index, dtype="object"))
            .fillna(interactions.get("source_category_review", pd.Series(index=interactions.index, dtype="object")))
            .fillna("unknown")
        )
        interactions = interactions.sort_values("timestamp").dropna(subset=["user_id", "parent_asin", "rating"])
        raw_interactions = interactions.copy()
        interactions = self._filter_interactions(interactions)
        interactions = self._annotate_temporal_context(interactions)
        if interactions.empty:
            raise ValueError("No interactions remain after joining reviews and products on parent_asin.")
        train_interactions, test_interactions = self._temporal_split(interactions)
        if train_interactions.empty:
            raise ValueError("Training interactions are empty after temporal split and filtering.")
        stage_timings["load_and_prepare"] = perf_counter() - start

        start = perf_counter()
        encoder = TextEmbeddingEncoder(self.config.text, self.config.runtime)
        sentiment_artifacts = train_sentiment_model(
            train_interactions,
            encoder=encoder,
            random_state=self.config.runtime.random_state,
        )
        train_interactions = score_sentiment_probabilities(train_interactions, encoder, sentiment_artifacts.model)
        test_interactions = score_sentiment_probabilities(test_interactions, encoder, sentiment_artifacts.model)
        interactions = pd.concat([train_interactions, test_interactions], ignore_index=True)
        stage_timings["sentiment"] = perf_counter() - start

        start = perf_counter()
        product_texts = products["item_text"].fillna("").tolist()
        encoder.fit_tfidf(product_texts)
        lexical_matrix = encoder.tfidf(product_texts)
        count_matrix = encoder.counts(product_texts)
        item_embeddings = encoder.dense_embeddings(product_texts)
        item_profiles = build_item_profiles(products, item_embeddings)
        similarity_table = build_item_similarity_table(item_profiles, self.config.recommender.top_k_similarity)
        embedding_nn_table = build_item_similarity_table(item_profiles, self.config.recommender.top_k_embedding_nn)
        lexical_table = build_similarity_table_from_matrix(
            item_ids=item_profiles["parent_asin"].tolist(),
            similarity_input=lexical_matrix,
            top_k=self.config.recommender.top_k_lexical,
            score_name="lexical_score",
        )
        bm25_table = build_bm25_similarity_table(
            item_ids=item_profiles["parent_asin"].tolist(),
            count_matrix=count_matrix,
            top_k=self.config.recommender.top_k_bm25,
            k1=self.config.text.bm25_k1,
            b=self.config.text.bm25_b,
            score_name="bm25_score",
        )
        graph_table = self._build_graph_retrieval_table(products, train_interactions)
        exact_attribute_table = self._build_exact_attribute_table(products)
        brand_family_table = self._build_brand_family_table(products)
        cointeraction_table = build_cointeraction_similarity(
            train_interactions,
            self.config.recommender.top_k_cointeraction,
        )
        graph_expansion_table = self._build_graph_expansion_table(
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            exact_attribute_table=exact_attribute_table,
            cointeraction_table=cointeraction_table,
        )
        two_tower_table = build_two_tower_user_item_table(
            item_profiles=item_profiles,
            interactions=train_interactions,
            top_k=self.config.recommender.top_k_two_tower,
            recency_length=self.config.recommender.recent_sequence_length,
            score_name="two_tower_score",
        )
        sequence_table = build_sequence_transitions(train_interactions, self.config.recommender.top_k_sequence)
        session_table = build_session_cooccurrence(train_interactions, self.config.recommender.top_k_session)
        collaborative_artifacts = train_collaborative_factors(
            train_interactions,
            self.config.recommender.collaborative_factors,
        )
        user_profiles = build_user_profiles(train_interactions)
        segment_artifacts = train_user_segments(
            user_profiles,
            n_segments=self.config.recommender.n_user_segments,
            random_state=self.config.runtime.random_state,
        )
        user_profiles["segment_id"] = segment_artifacts.labels
        stage_timings["representations"] = perf_counter() - start

        self._save_cache_artifacts(
            raw_interactions=raw_interactions,
            interactions=interactions,
            products=products,
            train_interactions=train_interactions,
            test_interactions=test_interactions,
            user_profiles=user_profiles,
            item_profiles=item_profiles,
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            graph_table=graph_table,
            graph_expansion_table=graph_expansion_table,
            two_tower_table=two_tower_table,
            exact_attribute_table=exact_attribute_table,
            brand_family_table=brand_family_table,
            cointeraction_table=cointeraction_table,
            sequence_table=sequence_table,
            session_table=session_table,
            collaborative_artifacts=collaborative_artifacts,
            sentiment_report=sentiment_artifacts.report,
            stage_timings=stage_timings,
        )
        return stage_timings

    def run_from_cache(self, cache_dir: Path | None = None) -> dict[str, float]:
        overall_start = perf_counter()
        stage_timings: dict[str, float] = {}
        cache = self._load_cache_artifacts(cache_dir or self.output_dir)

        raw_interactions = cache["raw_interactions"]
        interactions = cache["interactions"]
        products = cache["products"]
        train_interactions = cache["train_interactions"]
        test_interactions = cache["test_interactions"]
        user_profiles = cache["user_profiles"]
        item_profiles = cache["item_profiles"]
        similarity_table = cache["similarity_table"]
        embedding_nn_table = cache["embedding_nn_table"]
        lexical_table = cache["lexical_table"]
        bm25_table = cache["bm25_table"]
        graph_table = cache["graph_table"]
        graph_expansion_table = cache["graph_expansion_table"]
        two_tower_table = cache["two_tower_table"]
        exact_attribute_table = cache["exact_attribute_table"]
        brand_family_table = cache["brand_family_table"]
        cointeraction_table = cache["cointeraction_table"]
        sequence_table = cache["sequence_table"]
        session_table = cache["session_table"]
        collaborative_artifacts = cache["collaborative_artifacts"]
        sentiment_report = cache["sentiment_report"]
        cached_stage_timings = cache["stage_timings"]

        start = perf_counter()
        train_candidates = self._build_candidates_in_batches(
            train_interactions=train_interactions,
            test_interactions=None,
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            graph_table=graph_table,
            graph_expansion_table=graph_expansion_table,
            two_tower_table=two_tower_table,
            exact_attribute_table=exact_attribute_table,
            brand_family_table=brand_family_table,
            cointeraction_table=cointeraction_table,
            sequence_table=sequence_table,
            session_table=session_table,
            user_profiles=user_profiles,
            for_test=False,
        )
        train_candidates = add_collaborative_scores(train_candidates, collaborative_artifacts)
        train_candidates = add_history_collaborative_signal(train_candidates, train_interactions, cointeraction_table)
        ranker_artifacts = train_ranker(train_candidates, user_profiles, item_profiles)
        del train_candidates
        test_candidates = self._build_candidates_in_batches(
            train_interactions=train_interactions,
            test_interactions=test_interactions,
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            graph_table=graph_table,
            graph_expansion_table=graph_expansion_table,
            two_tower_table=two_tower_table,
            exact_attribute_table=exact_attribute_table,
            brand_family_table=brand_family_table,
            cointeraction_table=cointeraction_table,
            sequence_table=sequence_table,
            session_table=session_table,
            user_profiles=user_profiles,
            for_test=True,
        )
        test_candidates = add_collaborative_scores(test_candidates, collaborative_artifacts)
        test_candidates = add_history_collaborative_signal(test_candidates, train_interactions, cointeraction_table)
        stage_timings["candidate_generation"] = perf_counter() - start

        start = perf_counter()
        scored_test_candidates = self._score_candidates_in_batches(
            candidates=test_candidates,
            user_profiles=user_profiles,
            item_profiles=item_profiles,
            ranker_pipeline=ranker_artifacts.pipeline,
        )
        top_recommendations = self._build_top_recommendations(scored_test_candidates, item_profiles)
        segment_metrics = self._segment_metrics(scored_test_candidates, user_profiles)
        category_retention_metrics = self._category_retention_metrics(
            raw_interactions=raw_interactions,
            filtered_interactions=interactions,
            train_interactions=train_interactions,
            test_interactions=test_interactions,
        )
        category_performance_metrics = self._category_performance_metrics(
            scored_candidates=scored_test_candidates,
            test_interactions=test_interactions,
        )
        candidate_source_metrics = self._candidate_source_metrics(
            scored_candidates=scored_test_candidates,
            test_interactions=test_interactions,
        )
        category_source_metrics = self._category_source_metrics(
            scored_candidates=scored_test_candidates,
            test_interactions=test_interactions,
        )
        source_ablation_metrics = self._source_ablation_metrics(
            scored_candidates=scored_test_candidates,
            test_interactions=test_interactions,
        )
        stage_timings["ranking_and_evaluation"] = perf_counter() - start
        stage_timings["total"] = perf_counter() - overall_start

        metrics = summarize_metrics(
            [
                ("sentiment_macro_f1", sentiment_report["macro avg"]["f1-score"]),
                ("train_ranker_roc_auc", ranker_artifacts.metrics["ranker_roc_auc"]),
                ("recall_at_10", recall_at_k(scored_test_candidates, 10)),
                ("hit_rate_at_10", hit_rate_at_k(scored_test_candidates, 10)),
                ("ndcg_at_10", ndcg_at_k(scored_test_candidates, 10)),
                ("candidate_coverage", self._candidate_coverage(test_candidates, test_interactions)),
                ("n_users", user_profiles["user_id"].nunique()),
                ("n_items", item_profiles["parent_asin"].nunique()),
                ("n_interactions", len(interactions)),
                ("n_train_interactions", len(train_interactions)),
                ("n_test_interactions", len(test_interactions)),
            ]
        )
        combined_stage_timings = {**cached_stage_timings, **stage_timings}
        combined_stage_timings["total"] = sum(
            value for key, value in combined_stage_timings.items() if key != "total"
        )
        self._save_artifacts(
            reviews=interactions,
            products=products,
            user_profiles=user_profiles,
            item_profiles=item_profiles,
            similarity_table=similarity_table,
            recommendations=scored_test_candidates,
            top_recommendations=top_recommendations,
            metrics=metrics,
            ranker_pipeline=ranker_artifacts.pipeline,
            segment_metrics=segment_metrics,
            category_retention_metrics=category_retention_metrics,
            category_performance_metrics=category_performance_metrics,
            candidate_source_metrics=candidate_source_metrics,
            category_source_metrics=category_source_metrics,
            source_ablation_metrics=source_ablation_metrics,
            stage_timings=combined_stage_timings,
        )
        return metrics

    def candidate_only_from_cache(self, cache_dir: Path | None = None) -> dict[str, float]:
        overall_start = perf_counter()
        stage_timings: dict[str, float] = {}
        cache = self._load_cache_artifacts(cache_dir or self.output_dir)

        train_interactions = cache["train_interactions"]
        test_interactions = cache["test_interactions"]
        user_profiles = cache["user_profiles"]
        similarity_table = cache["similarity_table"]
        embedding_nn_table = cache["embedding_nn_table"]
        lexical_table = cache["lexical_table"]
        bm25_table = cache["bm25_table"]
        graph_table = cache["graph_table"]
        graph_expansion_table = cache["graph_expansion_table"]
        two_tower_table = cache["two_tower_table"]
        exact_attribute_table = cache["exact_attribute_table"]
        brand_family_table = cache["brand_family_table"]
        cointeraction_table = cache["cointeraction_table"]
        sequence_table = cache["sequence_table"]
        session_table = cache["session_table"]
        collaborative_artifacts = cache["collaborative_artifacts"]
        cached_stage_timings = cache["stage_timings"]

        start = perf_counter()
        test_candidates = self._build_candidates_in_batches(
            train_interactions=train_interactions,
            test_interactions=test_interactions,
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            graph_table=graph_table,
            graph_expansion_table=graph_expansion_table,
            two_tower_table=two_tower_table,
            exact_attribute_table=exact_attribute_table,
            brand_family_table=brand_family_table,
            cointeraction_table=cointeraction_table,
            sequence_table=sequence_table,
            session_table=session_table,
            user_profiles=user_profiles,
            for_test=True,
        )
        test_candidates = add_collaborative_scores(test_candidates, collaborative_artifacts)
        test_candidates = add_history_collaborative_signal(test_candidates, train_interactions, cointeraction_table)
        stage_timings["candidate_generation"] = perf_counter() - start
        stage_timings["total"] = perf_counter() - overall_start

        metrics = summarize_metrics(
            [
                ("candidate_coverage", self._candidate_coverage(test_candidates, test_interactions)),
                ("n_candidate_rows", len(test_candidates)),
                ("n_candidate_users", test_candidates["user_id"].nunique() if not test_candidates.empty else 0),
                ("n_test_interactions", len(test_interactions)),
            ]
        )
        candidate_source_metrics = self._candidate_source_metrics_no_ranking(test_candidates, test_interactions)
        combined_stage_timings = {**cached_stage_timings, **stage_timings}
        combined_stage_timings["total"] = sum(
            value for key, value in combined_stage_timings.items() if key != "total"
        )
        self._save_candidate_only_artifacts(
            candidates=test_candidates,
            candidate_source_metrics=candidate_source_metrics,
            metrics=metrics,
            stage_timings=combined_stage_timings,
        )
        return metrics

    def _build_candidates_in_batches(
        self,
        train_interactions: pd.DataFrame,
        test_interactions: pd.DataFrame | None,
        similarity_table: pd.DataFrame,
        embedding_nn_table: pd.DataFrame,
        lexical_table: pd.DataFrame,
        bm25_table: pd.DataFrame,
        graph_table: pd.DataFrame,
        graph_expansion_table: pd.DataFrame,
        two_tower_table: pd.DataFrame,
        exact_attribute_table: pd.DataFrame,
        brand_family_table: pd.DataFrame,
        cointeraction_table: pd.DataFrame,
        sequence_table: pd.DataFrame,
        session_table: pd.DataFrame,
        user_profiles: pd.DataFrame,
        for_test: bool,
    ) -> pd.DataFrame:
        user_ids = user_profiles["user_id"].drop_duplicates().tolist()
        batch_size = max(1, int(self.config.runtime.rerank_user_batch_size))
        frames: list[pd.DataFrame] = []
        for start_idx in range(0, len(user_ids), batch_size):
            batch_user_ids = user_ids[start_idx : start_idx + batch_size]
            if for_test:
                batch_frame = self._build_test_candidates(
                    train_interactions,
                    test_interactions if test_interactions is not None else train_interactions.iloc[0:0],
                    similarity_table,
                    embedding_nn_table,
                    lexical_table,
                    bm25_table,
                    graph_table,
                    graph_expansion_table,
                    two_tower_table,
                    exact_attribute_table,
                    brand_family_table,
                    cointeraction_table,
                    sequence_table,
                    session_table,
                    user_profiles,
                    target_user_ids=batch_user_ids,
                )
            else:
                batch_frame = self._build_train_candidates(
                    train_interactions,
                    similarity_table,
                    embedding_nn_table,
                    lexical_table,
                    bm25_table,
                    graph_table,
                    graph_expansion_table,
                    two_tower_table,
                    exact_attribute_table,
                    brand_family_table,
                    cointeraction_table,
                    sequence_table,
                    session_table,
                    user_profiles,
                    target_user_ids=batch_user_ids,
                )
            if not batch_frame.empty:
                frames.append(self._downcast_candidate_frame(batch_frame))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _downcast_candidate_frame(frame: pd.DataFrame) -> pd.DataFrame:
        reduced = frame.copy()
        float_columns = reduced.select_dtypes(include=["float64"]).columns
        int_columns = reduced.select_dtypes(include=["int64"]).columns
        for column in float_columns:
            reduced[column] = pd.to_numeric(reduced[column], downcast="float")
        for column in int_columns:
            reduced[column] = pd.to_numeric(reduced[column], downcast="integer")
        return reduced

    def _candidate_source_metrics_no_ranking(
        self,
        candidates: pd.DataFrame,
        test_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        positives = (
            test_interactions[test_interactions["interaction_label"] == 1][["user_id", "parent_asin"]]
            .drop_duplicates()
            .rename(columns={"parent_asin": "candidate_parent_asin"})
        )
        if candidates.empty:
            return pd.DataFrame()
        exploded = candidates.copy()
        exploded["candidate_source"] = exploded["candidate_source"].fillna("unknown").astype(str)
        exploded = exploded.assign(candidate_source=exploded["candidate_source"].str.split("|")).explode("candidate_source")
        exploded["candidate_source"] = exploded["candidate_source"].fillna("unknown")
        positive_pairs = exploded.merge(positives, on=["user_id", "candidate_parent_asin"], how="inner")
        rows: list[dict[str, float | int | str]] = []
        for source, group in exploded.groupby("candidate_source"):
            source_positive_pairs = positive_pairs[positive_pairs["candidate_source"] == source]
            rows.append(
                {
                    "candidate_source": source,
                    "candidate_rows": int(len(group)),
                    "positive_rows": int(len(source_positive_pairs)),
                    "positive_rate": float(len(source_positive_pairs) / len(group)) if len(group) else 0.0,
                    "covered_positive_users": int(source_positive_pairs["user_id"].nunique()),
                }
            )
        return pd.DataFrame(rows).sort_values(["positive_rows", "candidate_rows"], ascending=[False, False])

    def _score_candidates_in_batches(
        self,
        candidates: pd.DataFrame,
        user_profiles: pd.DataFrame,
        item_profiles: pd.DataFrame,
        ranker_pipeline,
    ) -> pd.DataFrame:
        if candidates.empty:
            return candidates
        user_ids = candidates["user_id"].drop_duplicates().tolist()
        batch_size = max(1, int(self.config.runtime.rerank_user_batch_size))
        scored_frames: list[pd.DataFrame] = []
        for start_idx in range(0, len(user_ids), batch_size):
            batch_user_ids = user_ids[start_idx : start_idx + batch_size]
            batch_candidates = candidates[candidates["user_id"].isin(batch_user_ids)].copy()
            batch_feature_frame = engineer_pairwise_features(batch_candidates, user_profiles, item_profiles)
            batch_scored = score_ranker(batch_feature_frame, ranker_pipeline)
            scored_frames.append(self._downcast_candidate_frame(batch_scored))
        return pd.concat(scored_frames, ignore_index=True) if scored_frames else candidates.iloc[0:0].copy()

    def _build_train_candidates(
        self,
        interactions: pd.DataFrame,
        similarity_table: pd.DataFrame,
        embedding_nn_table: pd.DataFrame,
        lexical_table: pd.DataFrame,
        bm25_table: pd.DataFrame,
        graph_table: pd.DataFrame,
        graph_expansion_table: pd.DataFrame,
        two_tower_table: pd.DataFrame,
        exact_attribute_table: pd.DataFrame,
        brand_family_table: pd.DataFrame,
        cointeraction_table: pd.DataFrame,
        sequence_table: pd.DataFrame,
        session_table: pd.DataFrame,
        user_profiles: pd.DataFrame,
        target_user_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        candidates = self._build_candidate_pool(
            history_interactions=interactions,
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            graph_table=graph_table,
            graph_expansion_table=graph_expansion_table,
            two_tower_table=two_tower_table,
            exact_attribute_table=exact_attribute_table,
            brand_family_table=brand_family_table,
            cointeraction_table=cointeraction_table,
            sequence_table=sequence_table,
            session_table=session_table,
            user_profiles=user_profiles,
            exclude_seen_candidates=False,
            target_user_ids=target_user_ids,
        )
        candidates = self._attach_preference_context(candidates, interactions)
        user_history = interactions[["user_id", "parent_asin", "interaction_label"]].drop_duplicates()
        if target_user_ids is not None:
            user_history = user_history[user_history["user_id"].isin(target_user_ids)]
        labels = user_history.rename(
            columns={
                "parent_asin": "candidate_parent_asin",
                "interaction_label": "label",
            }
        )
        candidates = candidates.merge(labels, on=["user_id", "candidate_parent_asin"], how="left")
        candidates["label"] = candidates["label"].fillna(0).astype(int)
        candidates = self._augment_hard_negatives(candidates, interactions)
        candidates["history_collaborative_score"] = 0.0
        candidates = candidates[candidates["parent_asin"] != candidates["candidate_parent_asin"]]
        return candidates[
            [
                "user_id",
                "parent_asin",
                "candidate_parent_asin",
                "similarity_score",
                "graph_score",
                "lexical_score",
                "bm25_score",
                "two_tower_score",
                "exact_attribute_score",
                "brand_family_score",
                "cointeraction_score",
                "history_collaborative_score",
                "sequence_score",
                "session_score",
                "candidate_popularity_score",
                "category_popularity_score",
                "store_popularity_score",
                "price_popularity_score",
                "segment_popularity_score",
                "global_popularity_score",
                "user_candidate_category_positive_rate",
                "user_candidate_store_positive_rate",
                "user_candidate_category_count",
                "user_candidate_store_count",
                "recent_candidate_category_positive_rate",
                "recent_candidate_store_positive_rate",
                "candidate_source",
                "source_count",
                "label",
            ]
        ]

    def _build_test_candidates(
        self,
        train_interactions: pd.DataFrame,
        test_interactions: pd.DataFrame,
        similarity_table: pd.DataFrame,
        embedding_nn_table: pd.DataFrame,
        lexical_table: pd.DataFrame,
        bm25_table: pd.DataFrame,
        graph_table: pd.DataFrame,
        graph_expansion_table: pd.DataFrame,
        two_tower_table: pd.DataFrame,
        exact_attribute_table: pd.DataFrame,
        brand_family_table: pd.DataFrame,
        cointeraction_table: pd.DataFrame,
        sequence_table: pd.DataFrame,
        session_table: pd.DataFrame,
        user_profiles: pd.DataFrame,
        target_user_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        candidates = self._build_candidate_pool(
            history_interactions=train_interactions,
            similarity_table=similarity_table,
            embedding_nn_table=embedding_nn_table,
            lexical_table=lexical_table,
            bm25_table=bm25_table,
            graph_table=graph_table,
            graph_expansion_table=graph_expansion_table,
            two_tower_table=two_tower_table,
            exact_attribute_table=exact_attribute_table,
            brand_family_table=brand_family_table,
            cointeraction_table=cointeraction_table,
            sequence_table=sequence_table,
            session_table=session_table,
            user_profiles=user_profiles,
            exclude_seen_candidates=True,
            target_user_ids=target_user_ids,
        )
        candidates = self._attach_preference_context(candidates, train_interactions)
        test_labels = (
            test_interactions[test_interactions["interaction_label"] == 1][["user_id", "parent_asin"]]
            .drop_duplicates()
            .rename(columns={"parent_asin": "candidate_parent_asin"})
        )
        if target_user_ids is not None:
            test_labels = test_labels[test_labels["user_id"].isin(target_user_ids)]
        test_labels["label"] = 1
        candidates = candidates.merge(test_labels, on=["user_id", "candidate_parent_asin"], how="left")
        candidates["label"] = candidates["label"].fillna(0).astype(int)
        candidates["history_collaborative_score"] = 0.0
        candidates = candidates[candidates["parent_asin"] != candidates["candidate_parent_asin"]]
        return candidates[
            [
                "user_id",
                "parent_asin",
                "candidate_parent_asin",
                "similarity_score",
                "graph_score",
                "lexical_score",
                "bm25_score",
                "two_tower_score",
                "exact_attribute_score",
                "brand_family_score",
                "cointeraction_score",
                "history_collaborative_score",
                "sequence_score",
                "session_score",
                "candidate_popularity_score",
                "category_popularity_score",
                "store_popularity_score",
                "price_popularity_score",
                "segment_popularity_score",
                "global_popularity_score",
                "user_candidate_category_positive_rate",
                "user_candidate_store_positive_rate",
                "user_candidate_category_count",
                "user_candidate_store_count",
                "recent_candidate_category_positive_rate",
                "recent_candidate_store_positive_rate",
                "candidate_source",
                "source_count",
                "label",
            ]
        ]

    def _build_candidate_pool(
        self,
        history_interactions: pd.DataFrame,
        similarity_table: pd.DataFrame,
        embedding_nn_table: pd.DataFrame,
        lexical_table: pd.DataFrame,
        bm25_table: pd.DataFrame,
        graph_table: pd.DataFrame,
        graph_expansion_table: pd.DataFrame,
        two_tower_table: pd.DataFrame,
        exact_attribute_table: pd.DataFrame,
        brand_family_table: pd.DataFrame,
        cointeraction_table: pd.DataFrame,
        sequence_table: pd.DataFrame,
        session_table: pd.DataFrame,
        user_profiles: pd.DataFrame,
        exclude_seen_candidates: bool,
        target_user_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        def _top_k_per_group(
            frame: pd.DataFrame,
            group_column: str,
            score_column: str,
            top_k: int,
        ) -> pd.DataFrame:
            if frame.empty or top_k <= 0:
                return frame.iloc[0:0].copy()
            ranked = frame.copy()
            ranked["rank"] = ranked.groupby(group_column)[score_column].rank(method="first", ascending=False)
            return ranked[ranked["rank"] <= top_k].drop(columns="rank")

        popularity = (
            history_interactions.groupby("parent_asin")["interaction_label"]
            .agg(candidate_popularity_score="mean")
            .reset_index()
        )
        item_lookup = history_interactions[
            ["parent_asin", "categories_text", "store", "price_bucket", "interaction_category"]
        ].drop_duplicates("parent_asin")
        global_popularity = (
            history_interactions.groupby("parent_asin")["interaction_label"]
            .agg(global_popularity_score="mean")
            .reset_index()
            .sort_values("global_popularity_score", ascending=False)
        )
        global_popularity = global_popularity.merge(item_lookup, on="parent_asin", how="left")
        category_popularity = (
            history_interactions.groupby(["categories_text", "parent_asin"])["interaction_label"]
            .agg(category_popularity_score="mean")
            .reset_index()
            .sort_values(["categories_text", "category_popularity_score"], ascending=[True, False])
        )
        category_popularity = _top_k_per_group(
            category_popularity,
            "categories_text",
            "category_popularity_score",
            self.config.recommender.top_k_popular_per_category,
        )
        store_popularity = (
            history_interactions.groupby(["store", "parent_asin"])["interaction_label"]
            .agg(store_popularity_score="mean")
            .reset_index()
            .sort_values(["store", "store_popularity_score"], ascending=[True, False])
        )
        store_popularity = _top_k_per_group(
            store_popularity,
            "store",
            "store_popularity_score",
            self.config.recommender.top_k_store_affinity,
        )
        price_popularity = (
            history_interactions.groupby(["price_bucket", "parent_asin"])["interaction_label"]
            .agg(price_popularity_score="mean")
            .reset_index()
            .sort_values(["price_bucket", "price_popularity_score"], ascending=[True, False])
        )
        price_popularity = _top_k_per_group(
            price_popularity,
            "price_bucket",
            "price_popularity_score",
            self.config.recommender.top_k_price_affinity,
        )
        segment_seed = history_interactions.merge(user_profiles[["user_id", "segment_id"]], on="user_id", how="left")
        segment_popularity = (
            segment_seed.groupby(["segment_id", "parent_asin"])["interaction_label"]
            .agg(segment_popularity_score="mean")
            .reset_index()
            .sort_values(["segment_id", "segment_popularity_score"], ascending=[True, False])
        )
        segment_popularity = _top_k_per_group(
            segment_popularity,
            "segment_id",
            "segment_popularity_score",
            self.config.recommender.top_k_segment_popularity,
        )
        if target_user_ids is not None:
            user_profiles = user_profiles[user_profiles["user_id"].isin(target_user_ids)]
        sparse_users = set(
            user_profiles[user_profiles["review_count"] <= self.config.recommender.sparse_user_max_reviews]["user_id"]
        )
        user_history = history_interactions[["user_id", "parent_asin", "interaction_label", "categories_text"]].drop_duplicates()
        positive_history = user_history[user_history["interaction_label"] == 1]
        if target_user_ids is not None:
            positive_history = positive_history[positive_history["user_id"].isin(target_user_ids)]
        positive_history = positive_history.merge(
            history_interactions[["user_id", "parent_asin", "timestamp", "session_id"]].drop_duplicates(),
            on=["user_id", "parent_asin"],
            how="left",
        )
        recent_positive_history = (
            positive_history.sort_values(["user_id", "timestamp"])
            .groupby("user_id")
            .tail(self.config.recommender.recent_sequence_length)
        )
        recent_seed_history = recent_positive_history[["user_id", "parent_asin"]].drop_duplicates()
        similarity_candidates = positive_history.merge(similarity_table, on="parent_asin", how="left")
        similarity_candidates["candidate_source"] = "content_similarity"
        embedding_candidates = positive_history.merge(embedding_nn_table, on="parent_asin", how="left")
        embedding_candidates["candidate_source"] = "embedding_nearest_neighbor"
        lexical_candidates = positive_history.merge(lexical_table, on="parent_asin", how="left")
        lexical_candidates["candidate_source"] = "lexical_retrieval"
        bm25_candidates = positive_history.merge(bm25_table, on="parent_asin", how="left")
        bm25_candidates["candidate_source"] = "bm25_lexical"
        two_tower_candidates = recent_seed_history.merge(two_tower_table, on="user_id", how="left")
        two_tower_candidates["candidate_source"] = "two_tower_retrieval"
        graph_candidates = positive_history.merge(graph_table, on="parent_asin", how="left")
        graph_candidates["candidate_source"] = "graph_bought_together"
        graph_expansion_candidates = positive_history.merge(graph_expansion_table, on="parent_asin", how="left")
        graph_expansion_candidates["candidate_source"] = "graph_expansion"
        exact_attribute_candidates = positive_history.merge(exact_attribute_table, on="parent_asin", how="left")
        exact_attribute_candidates["candidate_source"] = "exact_attribute"
        brand_family_candidates = positive_history.merge(brand_family_table, on="parent_asin", how="left")
        brand_family_candidates["candidate_source"] = "brand_family"
        cointeraction_candidates = positive_history.merge(cointeraction_table, on="parent_asin", how="left")
        cointeraction_candidates["candidate_source"] = "cointeraction"
        sequence_candidates = recent_positive_history.merge(sequence_table, on="parent_asin", how="left")
        sequence_candidates["candidate_source"] = "sequence_transition"
        session_candidates = recent_positive_history.merge(session_table, on="parent_asin", how="left")
        session_candidates["candidate_source"] = "session_cooccurrence"
        category_seed = user_profiles[["user_id", "top_category", "recent_top_category"]].copy()
        category_seed["categories_text"] = category_seed["recent_top_category"].where(
            category_seed["recent_top_category"] != "unknown",
            category_seed["top_category"],
        )
        category_seed = category_seed[category_seed["categories_text"].notna() & (category_seed["categories_text"] != "unknown")]
        category_seed = recent_seed_history.merge(category_seed[["user_id", "categories_text"]], on="user_id", how="inner")
        category_candidates = category_seed.merge(category_popularity, on="categories_text", how="left")
        category_candidates = category_candidates.rename(columns={"parent_asin_y": "candidate_parent_asin"})
        category_candidates = category_candidates.rename(columns={"parent_asin_x": "parent_asin"})
        category_candidates["candidate_source"] = "category_constrained"
        history_category_seed = positive_history[["user_id", "parent_asin", "categories_text"]].drop_duplicates()
        history_category_seed = history_category_seed[
            history_category_seed["categories_text"].notna() & (history_category_seed["categories_text"] != "unknown")
        ]
        history_category_candidates = history_category_seed.merge(category_popularity, on="categories_text", how="left")
        history_category_candidates = history_category_candidates.rename(columns={"parent_asin_y": "candidate_parent_asin"})
        history_category_candidates = history_category_candidates.rename(columns={"parent_asin_x": "parent_asin"})
        history_category_candidates["candidate_source"] = "history_category_popularity"
        store_seed = user_profiles[["user_id", "top_store", "recent_top_store"]].copy()
        store_seed["store"] = store_seed["recent_top_store"].where(
            store_seed["recent_top_store"] != "unknown",
            store_seed["top_store"],
        )
        store_seed = store_seed[store_seed["store"].notna() & (store_seed["store"] != "unknown")]
        store_seed = recent_seed_history.merge(store_seed[["user_id", "store"]], on="user_id", how="inner")
        store_candidates = store_seed.merge(store_popularity, on="store", how="left")
        store_candidates = store_candidates.rename(columns={"parent_asin_y": "candidate_parent_asin"})
        store_candidates = store_candidates.rename(columns={"parent_asin_x": "parent_asin"})
        store_candidates["candidate_source"] = "store_affinity"
        price_seed = user_profiles[["user_id", "preferred_price_bucket"]].rename(
            columns={"preferred_price_bucket": "price_bucket"}
        )
        price_seed = price_seed[price_seed["price_bucket"].notna() & (price_seed["price_bucket"] != "unknown")]
        price_seed = recent_seed_history.merge(price_seed, on="user_id", how="inner")
        price_candidates = price_seed.merge(price_popularity, on="price_bucket", how="left")
        price_candidates = price_candidates.rename(columns={"parent_asin_y": "candidate_parent_asin"})
        price_candidates = price_candidates.rename(columns={"parent_asin_x": "parent_asin"})
        price_candidates["candidate_source"] = "price_affinity"
        segment_seed = recent_seed_history.merge(user_profiles[["user_id", "segment_id"]], on="user_id", how="inner")
        segment_candidates = segment_seed.merge(segment_popularity, on="segment_id", how="left")
        segment_candidates = segment_candidates.rename(columns={"parent_asin_y": "candidate_parent_asin"})
        segment_candidates = segment_candidates.rename(columns={"parent_asin_x": "parent_asin"})
        segment_candidates["candidate_source"] = "segment_popularity"
        global_seed = recent_seed_history.copy()
        global_seed["merge_key"] = 1
        global_candidates = global_seed.merge(
            global_popularity.head(self.config.recommender.top_k_popular_per_category)
            .rename(columns={"parent_asin": "candidate_parent_asin"})
            .assign(merge_key=1),
            on="merge_key",
            how="left",
        ).drop(columns="merge_key")
        global_candidates["candidate_source"] = "global_popularity"
        price_candidates = price_candidates[price_candidates["user_id"].isin(sparse_users)]
        segment_candidates = segment_candidates[segment_candidates["user_id"].isin(sparse_users)]
        global_candidates = global_candidates[global_candidates["user_id"].isin(sparse_users)]

        candidates = pd.concat(
            [
                similarity_candidates,
                embedding_candidates,
                lexical_candidates,
                bm25_candidates,
                two_tower_candidates,
                graph_candidates,
                graph_expansion_candidates,
                exact_attribute_candidates,
                brand_family_candidates,
                cointeraction_candidates,
                sequence_candidates,
                session_candidates,
                category_candidates,
                history_category_candidates,
                store_candidates,
                price_candidates,
                segment_candidates,
                global_candidates,
            ],
            ignore_index=True,
            sort=False,
        )
        candidates = candidates.dropna(subset=["candidate_parent_asin"])
        candidates = candidates.merge(
            popularity,
            left_on="candidate_parent_asin",
            right_on="parent_asin",
            how="left",
            suffixes=("", "_candidate"),
        )
        candidates["similarity_score"] = candidates["similarity_score"].fillna(0.0)
        candidates["graph_score"] = candidates.get("graph_score", 0.0)
        candidates["lexical_score"] = candidates.get("lexical_score", 0.0)
        candidates["bm25_score"] = candidates.get("bm25_score", 0.0)
        candidates["two_tower_score"] = candidates.get("two_tower_score", 0.0)
        candidates["exact_attribute_score"] = candidates.get("exact_attribute_score", 0.0)
        candidates["brand_family_score"] = candidates.get("brand_family_score", 0.0)
        candidates["cointeraction_score"] = candidates["cointeraction_score"].fillna(0.0)
        candidates["graph_score"] = pd.Series(candidates["graph_score"], index=candidates.index).fillna(0.0)
        candidates["lexical_score"] = pd.Series(candidates["lexical_score"], index=candidates.index).fillna(0.0)
        candidates["bm25_score"] = pd.Series(candidates["bm25_score"], index=candidates.index).fillna(0.0)
        candidates["two_tower_score"] = pd.Series(candidates["two_tower_score"], index=candidates.index).fillna(0.0)
        candidates["exact_attribute_score"] = pd.Series(
            candidates["exact_attribute_score"],
            index=candidates.index,
        ).fillna(0.0)
        candidates["brand_family_score"] = pd.Series(
            candidates["brand_family_score"],
            index=candidates.index,
        ).fillna(0.0)
        candidates["sequence_score"] = candidates.get("sequence_score", 0.0)
        candidates["session_score"] = candidates.get("session_score", 0.0)
        candidates["store_popularity_score"] = candidates.get("store_popularity_score", 0.0)
        candidates["price_popularity_score"] = candidates.get("price_popularity_score", 0.0)
        candidates["segment_popularity_score"] = candidates.get("segment_popularity_score", 0.0)
        candidates["sequence_score"] = pd.Series(candidates["sequence_score"], index=candidates.index).fillna(0.0)
        candidates["session_score"] = pd.Series(candidates["session_score"], index=candidates.index).fillna(0.0)
        candidates["store_popularity_score"] = pd.Series(
            candidates["store_popularity_score"],
            index=candidates.index,
        ).fillna(0.0)
        candidates["price_popularity_score"] = pd.Series(
            candidates["price_popularity_score"],
            index=candidates.index,
        ).fillna(0.0)
        candidates["segment_popularity_score"] = pd.Series(
            candidates["segment_popularity_score"],
            index=candidates.index,
        ).fillna(0.0)
        candidates["category_popularity_score"] = candidates["category_popularity_score"].fillna(0.0)
        candidates["candidate_popularity_score"] = candidates["candidate_popularity_score"].fillna(0.0)
        candidates["global_popularity_score"] = candidates["global_popularity_score"].fillna(
            candidates["candidate_popularity_score"].fillna(0.0)
        )
        candidates = candidates[candidates["parent_asin"] != candidates["candidate_parent_asin"]]
        if exclude_seen_candidates:
            history_pairs = set(zip(history_interactions["user_id"], history_interactions["parent_asin"], strict=False))
            candidates["already_seen"] = [
                int((user_id, candidate_item) in history_pairs)
                for user_id, candidate_item in zip(candidates["user_id"], candidates["candidate_parent_asin"], strict=False)
            ]
            candidates = candidates[candidates["already_seen"] == 0]
        candidates = self._apply_source_quotas(candidates)
        aggregated = (
            candidates.groupby(["user_id", "parent_asin", "candidate_parent_asin"], as_index=False)
            .agg(
                similarity_score=("similarity_score", "max"),
                graph_score=("graph_score", "max"),
                lexical_score=("lexical_score", "max"),
                bm25_score=("bm25_score", "max"),
                two_tower_score=("two_tower_score", "max"),
                exact_attribute_score=("exact_attribute_score", "max"),
                brand_family_score=("brand_family_score", "max"),
                cointeraction_score=("cointeraction_score", "max"),
                sequence_score=("sequence_score", "max"),
                session_score=("session_score", "max"),
                candidate_popularity_score=("candidate_popularity_score", "max"),
                category_popularity_score=("category_popularity_score", "max"),
                store_popularity_score=("store_popularity_score", "max"),
                price_popularity_score=("price_popularity_score", "max"),
                segment_popularity_score=("segment_popularity_score", "max"),
                global_popularity_score=("global_popularity_score", "max"),
                source_count=("candidate_source", "nunique"),
                candidate_source=("candidate_source", lambda values: "|".join(sorted(set(v for v in values if isinstance(v, str))))),
            )
        )
        aggregated["source_count_score"] = aggregated["source_count"].clip(upper=4) / 4.0
        weights = self._candidate_priority_weights()
        aggregated["candidate_priority"] = (
            weights["similarity_score"] * aggregated["similarity_score"]
            + weights["lexical_score"] * aggregated["lexical_score"]
            + weights["bm25_score"] * aggregated["bm25_score"]
            + weights["two_tower_score"] * aggregated["two_tower_score"]
            + weights["graph_score"] * aggregated["graph_score"]
            + weights["exact_attribute_score"] * aggregated["exact_attribute_score"]
            + weights["brand_family_score"] * aggregated["brand_family_score"]
            + weights["cointeraction_score"] * aggregated["cointeraction_score"]
            + weights["sequence_score"] * aggregated["sequence_score"]
            + weights["session_score"] * aggregated["session_score"]
            + weights["category_popularity_score"] * aggregated["category_popularity_score"]
            + weights["store_popularity_score"] * aggregated["store_popularity_score"]
            + weights["price_popularity_score"] * aggregated["price_popularity_score"]
            + weights["segment_popularity_score"] * aggregated["segment_popularity_score"]
            + weights["candidate_popularity_score"] * aggregated["candidate_popularity_score"]
            + weights["global_popularity_score"] * aggregated["global_popularity_score"]
            + weights["source_count_score"] * aggregated["source_count_score"]
        )
        aggregated["candidate_rank"] = aggregated.groupby("user_id")["candidate_priority"].rank(
            method="first",
            ascending=False,
        )
        return aggregated[aggregated["candidate_rank"] <= self.config.recommender.top_k_candidates].drop(
            columns=["candidate_rank", "source_count_score"]
        )

    def _source_quota_map(self) -> dict[str, int]:
        default_map = {
            "content_similarity": self.config.recommender.quota_content_similarity,
            "embedding_nearest_neighbor": self.config.recommender.quota_embedding_nearest_neighbor,
            "lexical_retrieval": self.config.recommender.quota_lexical,
            "bm25_lexical": self.config.recommender.quota_bm25_lexical,
            "two_tower_retrieval": self.config.recommender.quota_two_tower,
            "graph_bought_together": self.config.recommender.quota_graph_bought_together,
            "graph_expansion": self.config.recommender.quota_graph_expansion,
            "exact_attribute": self.config.recommender.quota_exact_attribute,
            "brand_family": self.config.recommender.quota_brand_family,
            "cointeraction": self.config.recommender.quota_cointeraction,
            "history_category_popularity": self.config.recommender.quota_history_category_popularity,
            "category_constrained": self.config.recommender.quota_category_constrained,
            "store_affinity": self.config.recommender.quota_store_affinity,
            "price_affinity": self.config.recommender.quota_price_affinity,
            "segment_popularity": self.config.recommender.quota_segment_popularity,
            "global_popularity": self.config.recommender.quota_global_popularity,
            "sequence_transition": 0,
            "session_cooccurrence": 0,
        }
        profile = self.config.recommender.source_profile
        if profile == "two_tower_primary":
            profile_map = default_map.copy()
            profile_map.update(
                {
                    "two_tower_retrieval": 22,
                    "bm25_lexical": 16,
                    "lexical_retrieval": 8,
                    "content_similarity": 16,
                    "embedding_nearest_neighbor": 12,
                    "cointeraction": 12,
                    "store_affinity": 8,
                    "history_category_popularity": 6,
                    "category_constrained": 4,
                    "exact_attribute": 6,
                    "graph_bought_together": 0,
                    "graph_expansion": 0,
                    "brand_family": 0,
                    "price_affinity": 0,
                    "segment_popularity": 0,
                    "global_popularity": 0,
                }
            )
            return profile_map
        if profile == "bm25_two_tower_only":
            return {
                "content_similarity": 0,
                "embedding_nearest_neighbor": 0,
                "lexical_retrieval": 0,
                "bm25_lexical": 24,
                "two_tower_retrieval": 24,
                "graph_bought_together": 0,
                "graph_expansion": 0,
                "exact_attribute": 0,
                "brand_family": 0,
                "cointeraction": 0,
                "history_category_popularity": 0,
                "category_constrained": 0,
                "store_affinity": 0,
                "price_affinity": 0,
                "segment_popularity": 0,
                "global_popularity": 0,
                "sequence_transition": 0,
                "session_cooccurrence": 0,
            }
        return default_map

    def _candidate_priority_weights(self) -> dict[str, float]:
        profile = self.config.recommender.source_profile
        if profile == "two_tower_primary":
            return {
                "similarity_score": 0.14,
                "lexical_score": 0.08,
                "bm25_score": 0.16,
                "two_tower_score": 0.26,
                "graph_score": 0.06,
                "exact_attribute_score": 0.08,
                "brand_family_score": 0.0,
                "cointeraction_score": 0.12,
                "sequence_score": 0.0,
                "session_score": 0.0,
                "category_popularity_score": 0.04,
                "store_popularity_score": 0.04,
                "price_popularity_score": 0.0,
                "segment_popularity_score": 0.0,
                "candidate_popularity_score": 0.01,
                "global_popularity_score": 0.0,
                "source_count_score": 0.01,
            }
        if profile == "bm25_two_tower_only":
            return {
                "similarity_score": 0.0,
                "lexical_score": 0.0,
                "bm25_score": 0.42,
                "two_tower_score": 0.50,
                "graph_score": 0.0,
                "exact_attribute_score": 0.0,
                "brand_family_score": 0.0,
                "cointeraction_score": 0.0,
                "sequence_score": 0.0,
                "session_score": 0.0,
                "category_popularity_score": 0.0,
                "store_popularity_score": 0.0,
                "price_popularity_score": 0.0,
                "segment_popularity_score": 0.0,
                "candidate_popularity_score": 0.02,
                "global_popularity_score": 0.0,
                "source_count_score": 0.02,
            }
        return {
            "similarity_score": 0.24,
            "lexical_score": 0.14,
            "bm25_score": 0.14,
            "two_tower_score": 0.16,
            "graph_score": 0.16,
            "exact_attribute_score": 0.12,
            "brand_family_score": 0.12,
            "cointeraction_score": 0.16,
            "sequence_score": 0.04,
            "session_score": 0.03,
            "category_popularity_score": 0.12,
            "store_popularity_score": 0.10,
            "price_popularity_score": 0.03,
            "segment_popularity_score": 0.03,
            "candidate_popularity_score": 0.07,
            "global_popularity_score": 0.01,
            "source_count_score": 0.02,
        }

    def _source_priority_weights(self) -> dict[str, float]:
        profile = self.config.recommender.source_profile
        if profile == "two_tower_primary":
            return {
                "similarity_score": 0.24,
                "lexical_score": 0.18,
                "bm25_score": 0.32,
                "two_tower_score": 0.40,
                "graph_score": 0.10,
                "exact_attribute_score": 0.18,
                "brand_family_score": 0.0,
                "cointeraction_score": 0.20,
                "category_popularity_score": 0.08,
                "store_popularity_score": 0.10,
                "price_popularity_score": 0.0,
                "segment_popularity_score": 0.0,
                "global_popularity_score": 0.0,
                "candidate_popularity_score": 0.03,
            }
        if profile == "bm25_two_tower_only":
            return {
                "similarity_score": 0.0,
                "lexical_score": 0.0,
                "bm25_score": 0.48,
                "two_tower_score": 0.52,
                "graph_score": 0.0,
                "exact_attribute_score": 0.0,
                "brand_family_score": 0.0,
                "cointeraction_score": 0.0,
                "category_popularity_score": 0.0,
                "store_popularity_score": 0.0,
                "price_popularity_score": 0.0,
                "segment_popularity_score": 0.0,
                "global_popularity_score": 0.0,
                "candidate_popularity_score": 0.02,
            }
        return {
            "similarity_score": 0.45,
            "lexical_score": 0.34,
            "bm25_score": 0.34,
            "two_tower_score": 0.36,
            "graph_score": 0.35,
            "exact_attribute_score": 0.32,
            "brand_family_score": 0.24,
            "cointeraction_score": 0.28,
            "category_popularity_score": 0.18,
            "store_popularity_score": 0.15,
            "price_popularity_score": 0.10,
            "segment_popularity_score": 0.10,
            "global_popularity_score": 0.05,
            "candidate_popularity_score": 0.05,
        }

    def _apply_source_quotas(self, candidates: pd.DataFrame) -> pd.DataFrame:
        if candidates.empty:
            return candidates
        quota_map = self._source_quota_map()
        weights = self._source_priority_weights()
        ranked = candidates.copy()
        ranked["source_priority_score"] = (
            weights["similarity_score"] * ranked.get("similarity_score", 0.0).fillna(0.0)
            + weights["lexical_score"] * ranked.get("lexical_score", 0.0).fillna(0.0)
            + weights["bm25_score"] * ranked.get("bm25_score", 0.0).fillna(0.0)
            + weights["two_tower_score"] * ranked.get("two_tower_score", 0.0).fillna(0.0)
            + weights["graph_score"] * ranked.get("graph_score", 0.0).fillna(0.0)
            + weights["exact_attribute_score"] * ranked.get("exact_attribute_score", 0.0).fillna(0.0)
            + weights["brand_family_score"] * ranked.get("brand_family_score", 0.0).fillna(0.0)
            + weights["cointeraction_score"] * ranked.get("cointeraction_score", 0.0).fillna(0.0)
            + weights["category_popularity_score"] * ranked.get("category_popularity_score", 0.0).fillna(0.0)
            + weights["store_popularity_score"] * ranked.get("store_popularity_score", 0.0).fillna(0.0)
            + weights["price_popularity_score"] * ranked.get("price_popularity_score", 0.0).fillna(0.0)
            + weights["segment_popularity_score"] * ranked.get("segment_popularity_score", 0.0).fillna(0.0)
            + weights["global_popularity_score"] * ranked.get("global_popularity_score", 0.0).fillna(0.0)
            + weights["candidate_popularity_score"] * ranked.get("candidate_popularity_score", 0.0).fillna(0.0)
        )
        ranked["source_quota"] = ranked["candidate_source"].map(quota_map).fillna(
            max(1, self.config.recommender.top_k_candidates // 6)
        )
        ranked = ranked[ranked["source_quota"] > 0]
        ranked["source_rank"] = ranked.groupby(["user_id", "candidate_source"])["source_priority_score"].rank(
            method="first",
            ascending=False,
        )
        filtered = ranked[ranked["source_rank"] <= ranked["source_quota"]].drop(
            columns=["source_priority_score", "source_quota", "source_rank"]
        )
        return filtered

    def _build_graph_retrieval_table(
        self,
        products: pd.DataFrame,
        history_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        def _extract_neighbors(value) -> list[str]:
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return []
            if isinstance(value, str):
                value = value.strip()
                if not value:
                    return []
                if value.startswith("["):
                    try:
                        parsed = json.loads(value)
                        if isinstance(parsed, list):
                            return [str(item).strip() for item in parsed if str(item).strip()]
                    except json.JSONDecodeError:
                        return []
                return [value]
            if isinstance(value, (list, tuple, set)):
                return [str(item).strip() for item in value if str(item).strip()]
            return []

        if products.empty:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "graph_score"])
        known_items = set(products["parent_asin"].dropna().astype(str))
        rows: list[dict[str, str]] = []
        for parent_asin, neighbors in products[["parent_asin", "bought_together"]].itertuples(index=False):
            source_asin = str(parent_asin)
            for candidate_asin in _extract_neighbors(neighbors):
                if candidate_asin not in known_items or candidate_asin == source_asin:
                    continue
                rows.append({"parent_asin": source_asin, "candidate_parent_asin": candidate_asin})
                rows.append({"parent_asin": candidate_asin, "candidate_parent_asin": source_asin})
        if not rows:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "graph_score"])
        graph = pd.DataFrame(rows).drop_duplicates()
        item_quality = products[["parent_asin", "average_rating", "rating_number"]].copy()
        item_quality["average_rating"] = pd.to_numeric(item_quality["average_rating"], errors="coerce").fillna(0.0)
        item_quality["rating_number"] = pd.to_numeric(item_quality["rating_number"], errors="coerce").fillna(0.0)
        item_quality["graph_score"] = (
            0.5
            + 0.3 * (item_quality["average_rating"] / 5.0).clip(lower=0.0, upper=1.0)
            + 0.2 * (item_quality["rating_number"].map(lambda value: min(1.0, np.log1p(value) / 8.0)))
        )
        graph = graph.merge(
            item_quality[["parent_asin", "graph_score"]].rename(columns={"parent_asin": "candidate_parent_asin"}),
            on="candidate_parent_asin",
            how="left",
        )
        graph["graph_score"] = graph["graph_score"].fillna(0.5)
        graph["rank"] = graph.groupby("parent_asin")["graph_score"].rank(method="first", ascending=False)
        return graph[graph["rank"] <= self.config.recommender.top_k_graph_neighbors].drop(columns="rank")

    def _build_graph_expansion_table(
        self,
        similarity_table: pd.DataFrame,
        embedding_nn_table: pd.DataFrame,
        lexical_table: pd.DataFrame,
        bm25_table: pd.DataFrame,
        exact_attribute_table: pd.DataFrame,
        cointeraction_table: pd.DataFrame,
    ) -> pd.DataFrame:
        edge_frames: list[pd.DataFrame] = []
        for frame, score_column, weight in [
            (similarity_table, "similarity_score", 1.0),
            (embedding_nn_table, "similarity_score", 0.9),
            (lexical_table, "lexical_score", 0.8),
            (bm25_table, "bm25_score", 1.1),
            (exact_attribute_table, "exact_attribute_score", 0.7),
            (cointeraction_table, "cointeraction_score", 0.9),
        ]:
            if frame is None or frame.empty or score_column not in frame.columns:
                continue
            edge_frame = frame[["parent_asin", "candidate_parent_asin", score_column]].copy()
            edge_frame["edge_weight"] = pd.to_numeric(edge_frame[score_column], errors="coerce").fillna(0.0) * weight
            edge_frames.append(edge_frame[["parent_asin", "candidate_parent_asin", "edge_weight"]])
        if not edge_frames:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "graph_score"])

        combined = pd.concat(edge_frames, ignore_index=True)
        combined = (
            combined.groupby(["parent_asin", "candidate_parent_asin"], as_index=False)["edge_weight"]
            .max()
        )
        combined["rank"] = combined.groupby("parent_asin")["edge_weight"].rank(method="first", ascending=False)
        top_edges = combined[combined["rank"] <= 8].drop(columns="rank")
        if top_edges.empty:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "graph_score"])

        adjacency: dict[str, list[tuple[str, float]]] = {}
        for parent_asin, candidate_parent_asin, edge_weight in top_edges.itertuples(index=False):
            adjacency.setdefault(str(parent_asin), []).append((str(candidate_parent_asin), float(edge_weight)))

        rows: list[dict[str, str | float]] = []
        for source_asin, neighbors in adjacency.items():
            direct_ids = {candidate for candidate, _ in neighbors}
            candidate_scores: dict[str, float] = {}
            for mid_asin, first_weight in neighbors:
                for candidate_asin, second_weight in adjacency.get(mid_asin, []):
                    if candidate_asin == source_asin or candidate_asin in direct_ids:
                        continue
                    score = first_weight * second_weight
                    if score > candidate_scores.get(candidate_asin, 0.0):
                        candidate_scores[candidate_asin] = score
            if not candidate_scores:
                continue
            ranked_candidates = sorted(candidate_scores.items(), key=lambda item: item[1], reverse=True)[
                : self.config.recommender.top_k_graph_expansion
            ]
            for candidate_asin, score in ranked_candidates:
                rows.append(
                    {
                        "parent_asin": source_asin,
                        "candidate_parent_asin": candidate_asin,
                        "graph_score": float(score),
                    }
                )
        return pd.DataFrame(rows)

    def _build_exact_attribute_table(self, products: pd.DataFrame) -> pd.DataFrame:
        if products.empty:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "exact_attribute_score"])

        scored_products = products[["parent_asin", "attribute_signature", "store_form_key", "average_rating", "rating_number"]].copy()
        scored_products["average_rating"] = pd.to_numeric(scored_products["average_rating"], errors="coerce").fillna(0.0)
        scored_products["rating_number"] = pd.to_numeric(scored_products["rating_number"], errors="coerce").fillna(0.0)
        scored_products["candidate_quality_score"] = (
            0.45
            + 0.35 * (scored_products["average_rating"] / 5.0).clip(lower=0.0, upper=1.0)
            + 0.20 * scored_products["rating_number"].map(lambda value: min(1.0, np.log1p(value) / 8.0))
        )

        rows: list[dict[str, str | float]] = []
        for key_column, base_weight in [("attribute_signature", 1.0), ("store_form_key", 0.75)]:
            grouped = scored_products[scored_products[key_column].notna() & (scored_products[key_column] != "unknown")]
            for _, group in grouped.groupby(key_column):
                if len(group) < 2:
                    continue
                ranked_group = group.sort_values("candidate_quality_score", ascending=False)
                top_candidates = ranked_group.head(self.config.recommender.top_k_exact_attribute + 1)
                candidate_rows = top_candidates[["parent_asin", "candidate_quality_score"]].to_dict("records")
                for source_asin in ranked_group["parent_asin"].astype(str):
                    for candidate in candidate_rows:
                        candidate_asin = str(candidate["parent_asin"])
                        if candidate_asin == source_asin:
                            continue
                        rows.append(
                            {
                                "parent_asin": source_asin,
                                "candidate_parent_asin": candidate_asin,
                                "exact_attribute_score": float(candidate["candidate_quality_score"]) * base_weight,
                            }
                        )
        if not rows:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "exact_attribute_score"])
        exact = pd.DataFrame(rows)
        exact = (
            exact.groupby(["parent_asin", "candidate_parent_asin"], as_index=False)["exact_attribute_score"]
            .max()
        )
        exact["rank"] = exact.groupby("parent_asin")["exact_attribute_score"].rank(method="first", ascending=False)
        return exact[exact["rank"] <= self.config.recommender.top_k_exact_attribute].drop(columns="rank")

    def _build_brand_family_table(self, products: pd.DataFrame) -> pd.DataFrame:
        if products.empty:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "brand_family_score"])

        scored_products = products[
            [
                "parent_asin",
                "store",
                "categories_text",
                "form_token",
                "price_bucket",
                "average_rating",
                "rating_number",
            ]
        ].copy()
        scored_products["store"] = scored_products["store"].fillna("unknown").astype(str).str.strip().str.lower()
        scored_products["categories_text"] = (
            scored_products["categories_text"].fillna("unknown").astype(str).str.strip().str.lower()
        )
        scored_products["form_token"] = scored_products["form_token"].fillna("unknown").astype(str).str.strip().str.lower()
        scored_products["price_bucket"] = scored_products["price_bucket"].fillna("unknown").astype(str).str.strip().str.lower()
        scored_products["average_rating"] = pd.to_numeric(scored_products["average_rating"], errors="coerce").fillna(0.0)
        scored_products["rating_number"] = pd.to_numeric(scored_products["rating_number"], errors="coerce").fillna(0.0)
        scored_products["candidate_quality_score"] = (
            0.45
            + 0.35 * (scored_products["average_rating"] / 5.0).clip(lower=0.0, upper=1.0)
            + 0.20 * scored_products["rating_number"].map(lambda value: min(1.0, np.log1p(value) / 8.0))
        )
        rows: list[dict[str, str | float]] = []
        grouped = scored_products[
            (scored_products["store"] != "unknown") & (scored_products["categories_text"] != "unknown")
        ]
        for (store, category), group in grouped.groupby(["store", "categories_text"]):
            if len(group) < 2:
                continue
            ranked_group = group.sort_values("candidate_quality_score", ascending=False)
            top_candidates = ranked_group.head(self.config.recommender.top_k_brand_family + 2)
            candidate_rows = top_candidates.to_dict("records")
            for _, source_row in ranked_group.iterrows():
                source_asin = str(source_row["parent_asin"])
                for candidate in candidate_rows:
                    candidate_asin = str(candidate["parent_asin"])
                    if candidate_asin == source_asin:
                        continue
                    score = float(candidate["candidate_quality_score"])
                    if source_row["form_token"] != "unknown" and source_row["form_token"] == candidate["form_token"]:
                        score += 0.10
                    if source_row["price_bucket"] != "unknown" and source_row["price_bucket"] == candidate["price_bucket"]:
                        score += 0.06
                    rows.append(
                        {
                            "parent_asin": source_asin,
                            "candidate_parent_asin": candidate_asin,
                            "brand_family_score": min(score, 1.4),
                        }
                    )
        if not rows:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "brand_family_score"])
        brand_family = pd.DataFrame(rows)
        brand_family = (
            brand_family.groupby(["parent_asin", "candidate_parent_asin"], as_index=False)["brand_family_score"]
            .max()
        )
        brand_family["rank"] = brand_family.groupby("parent_asin")["brand_family_score"].rank(
            method="first",
            ascending=False,
        )
        return brand_family[brand_family["rank"] <= self.config.recommender.top_k_brand_family].drop(columns="rank")

    def _build_compatibility_table(self, products: pd.DataFrame) -> pd.DataFrame:
        if products.empty:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "compatibility_score"])

        scored_products = products[
            [
                "parent_asin",
                "categories_text",
                "form_token",
                "size_token",
                "price_bucket",
                "quality_tier",
                "average_rating",
                "rating_number",
            ]
        ].copy()
        scored_products["average_rating"] = pd.to_numeric(scored_products["average_rating"], errors="coerce").fillna(0.0)
        scored_products["rating_number"] = pd.to_numeric(scored_products["rating_number"], errors="coerce").fillna(0.0)
        scored_products["candidate_quality_score"] = (
            0.40
            + 0.35 * (scored_products["average_rating"] / 5.0).clip(lower=0.0, upper=1.0)
            + 0.25 * scored_products["rating_number"].map(lambda value: min(1.0, np.log1p(value) / 8.0))
        )
        scored_products["category_form_key"] = (
            scored_products["categories_text"].fillna("unknown").astype(str).str.lower().str.strip()
            + "|"
            + scored_products["form_token"].fillna("unknown").astype(str).str.lower().str.strip()
        )
        scored_products["category_size_key"] = (
            scored_products["categories_text"].fillna("unknown").astype(str).str.lower().str.strip()
            + "|"
            + scored_products["size_token"].fillna("unknown").astype(str).str.lower().str.strip()
        )

        rows: list[dict[str, str | float]] = []
        for key_column, base_weight in [("category_form_key", 1.0), ("category_size_key", 0.8)]:
            grouped = scored_products[
                scored_products[key_column].notna()
                & ~scored_products[key_column].astype(str).str.contains("unknown", regex=False)
            ]
            for _, group in grouped.groupby(key_column):
                if len(group) < 2:
                    continue
                ranked_group = group.sort_values("candidate_quality_score", ascending=False)
                top_candidates = ranked_group.head(self.config.recommender.top_k_compatibility + 1)
                candidate_rows = top_candidates.to_dict("records")
                for _, source_row in ranked_group.iterrows():
                    source_asin = str(source_row["parent_asin"])
                    for candidate in candidate_rows:
                        candidate_asin = str(candidate["parent_asin"])
                        if candidate_asin == source_asin:
                            continue
                        score = float(candidate["candidate_quality_score"]) * base_weight
                        if str(source_row.get("price_bucket", "unknown")) == str(candidate.get("price_bucket", "missing")):
                            score += 0.08
                        if str(source_row.get("quality_tier", "unknown")) == str(candidate.get("quality_tier", "missing")):
                            score += 0.06
                        rows.append(
                            {
                                "parent_asin": source_asin,
                                "candidate_parent_asin": candidate_asin,
                                "compatibility_score": min(score, 1.5),
                            }
                        )
        if not rows:
            return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "compatibility_score"])
        compatibility = pd.DataFrame(rows)
        compatibility = (
            compatibility.groupby(["parent_asin", "candidate_parent_asin"], as_index=False)["compatibility_score"]
            .max()
        )
        compatibility["rank"] = compatibility.groupby("parent_asin")["compatibility_score"].rank(
            method="first",
            ascending=False,
        )
        return compatibility[compatibility["rank"] <= self.config.recommender.top_k_compatibility].drop(columns="rank")

    def _attach_preference_context(
        self,
        candidates: pd.DataFrame,
        history_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        if candidates.empty:
            return candidates
        item_context = history_interactions[
            ["parent_asin", "categories_text", "store"]
        ].drop_duplicates("parent_asin").rename(columns={"parent_asin": "candidate_parent_asin"})
        enriched = candidates.merge(item_context, on="candidate_parent_asin", how="left")
        category_stats = (
            history_interactions.groupby(["user_id", "categories_text"])["interaction_label"]
            .agg(
                user_candidate_category_positive_rate="mean",
                user_candidate_category_count="count",
            )
            .reset_index()
        )
        store_stats = (
            history_interactions.groupby(["user_id", "store"])["interaction_label"]
            .agg(
                user_candidate_store_positive_rate="mean",
                user_candidate_store_count="count",
            )
            .reset_index()
        )
        recent_history = history_interactions.sort_values(["user_id", "timestamp"]).groupby("user_id").tail(3)
        recent_category_stats = (
            recent_history.groupby(["user_id", "categories_text"])["interaction_label"]
            .mean()
            .rename("recent_candidate_category_positive_rate")
            .reset_index()
        )
        recent_store_stats = (
            recent_history.groupby(["user_id", "store"])["interaction_label"]
            .mean()
            .rename("recent_candidate_store_positive_rate")
            .reset_index()
        )
        enriched = enriched.merge(category_stats, on=["user_id", "categories_text"], how="left")
        enriched = enriched.merge(store_stats, on=["user_id", "store"], how="left")
        enriched = enriched.merge(recent_category_stats, on=["user_id", "categories_text"], how="left")
        enriched = enriched.merge(recent_store_stats, on=["user_id", "store"], how="left")
        for column in [
            "user_candidate_category_positive_rate",
            "user_candidate_store_positive_rate",
            "recent_candidate_category_positive_rate",
            "recent_candidate_store_positive_rate",
        ]:
            enriched[column] = enriched[column].fillna(0.0)
        for column in ["user_candidate_category_count", "user_candidate_store_count"]:
            enriched[column] = enriched[column].fillna(0).astype(int)
        return enriched

    def _augment_hard_negatives(
        self,
        candidates: pd.DataFrame,
        interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        if candidates.empty or self.config.recommender.hard_negatives_per_user <= 0:
            return candidates
        history_pairs = set(zip(interactions["user_id"], interactions["parent_asin"], strict=False))
        item_lookup = interactions[
            ["parent_asin", "categories_text", "store", "price_bucket", "interaction_label"]
        ].drop_duplicates("parent_asin")
        category_pool = (
            interactions.groupby(["categories_text", "parent_asin"])["interaction_label"]
            .mean()
            .rename("category_popularity_score")
            .reset_index()
            .sort_values(["categories_text", "category_popularity_score"], ascending=[True, False])
        )
        store_pool = (
            interactions.groupby(["store", "parent_asin"])["interaction_label"]
            .mean()
            .rename("store_popularity_score")
            .reset_index()
            .sort_values(["store", "store_popularity_score"], ascending=[True, False])
        )
        user_pref = (
            interactions.sort_values(["user_id", "timestamp"])
            .groupby("user_id")
            .agg(
                parent_asin=("parent_asin", "last"),
                categories_text=("categories_text", lambda values: values.mode().iloc[0] if not values.mode().empty else "unknown"),
                store=("store", lambda values: values.mode().iloc[0] if not values.mode().empty else "unknown"),
            )
            .reset_index()
        )
        category_negatives = user_pref.merge(category_pool, on="categories_text", how="left")
        category_negatives = category_negatives.rename(columns={"parent_asin_x": "parent_asin", "parent_asin_y": "candidate_parent_asin"})
        category_negatives["candidate_source"] = "hard_negative_category"
        store_negatives = user_pref.merge(store_pool, on="store", how="left")
        store_negatives = store_negatives.rename(columns={"parent_asin_x": "parent_asin", "parent_asin_y": "candidate_parent_asin"})
        store_negatives["candidate_source"] = "hard_negative_store"
        hard_negatives = pd.concat([category_negatives, store_negatives], ignore_index=True, sort=False)
        hard_negatives = hard_negatives.dropna(subset=["candidate_parent_asin"])
        hard_negatives = hard_negatives[hard_negatives["parent_asin"] != hard_negatives["candidate_parent_asin"]]
        hard_negatives = hard_negatives[
            [
                "user_id",
                "parent_asin",
                "candidate_parent_asin",
                "category_popularity_score",
                "store_popularity_score",
                "candidate_source",
            ]
        ].drop_duplicates(["user_id", "candidate_parent_asin", "candidate_source"])
        hard_negatives = hard_negatives[
            [
                (user_id, candidate_parent_asin) not in history_pairs
                for user_id, candidate_parent_asin in zip(
                    hard_negatives["user_id"],
                    hard_negatives["candidate_parent_asin"],
                    strict=False,
                )
            ]
        ]
        if hard_negatives.empty:
            return candidates
        hard_negatives = self._attach_preference_context(hard_negatives, interactions)
        defaults = {column: 0.0 for column in candidates.columns if column not in hard_negatives.columns}
        for column, value in defaults.items():
            hard_negatives[column] = value
        hard_negatives["source_count"] = 1
        hard_negatives["label"] = 0
        ranked = hard_negatives.copy()
        ranked["negative_rank"] = (
            0.6 * ranked.get("category_popularity_score", 0.0).fillna(0.0)
            + 0.4 * ranked.get("store_popularity_score", 0.0).fillna(0.0)
        )
        ranked["negative_rank"] = ranked.groupby("user_id")["negative_rank"].rank(method="first", ascending=False)
        ranked = ranked[ranked["negative_rank"] <= self.config.recommender.hard_negatives_per_user].drop(
            columns="negative_rank"
        )
        return pd.concat([candidates, ranked[candidates.columns]], ignore_index=True, sort=False)

    def _annotate_temporal_context(self, interactions: pd.DataFrame) -> pd.DataFrame:
        annotated = interactions.sort_values(["user_id", "timestamp"]).copy()
        time_gap = annotated.groupby("user_id")["timestamp"].diff()
        gap_hours = time_gap.dt.total_seconds().div(3600).fillna(0)
        new_session = (gap_hours > self.config.recommender.session_gap_hours).astype(int)
        annotated["session_index"] = new_session.groupby(annotated["user_id"]).cumsum()
        annotated["session_id"] = annotated["user_id"].astype(str) + "_s" + annotated["session_index"].astype(str)
        annotated["sequence_position"] = annotated.groupby("user_id").cumcount() + 1
        return annotated

    def _temporal_split(self, interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        holdout_fraction = self.config.recommender.evaluation_holdout_fraction
        train_parts: list[pd.DataFrame] = []
        test_parts: list[pd.DataFrame] = []
        for _, group in interactions.groupby("user_id", sort=False):
            group = group.sort_values("timestamp")
            if len(group) < self.config.recommender.min_user_interactions:
                train_parts.append(group)
                continue
            split_index = max(1, int(len(group) * (1 - holdout_fraction)))
            split_index = min(split_index, len(group) - 1)
            train_parts.append(group.iloc[:split_index])
            test_parts.append(group.iloc[split_index:])
        train_interactions = pd.concat(train_parts, ignore_index=True) if train_parts else interactions.iloc[0:0].copy()
        test_interactions = pd.concat(test_parts, ignore_index=True) if test_parts else interactions.iloc[0:0].copy()
        return train_interactions, test_interactions

    def _filter_interactions(self, interactions: pd.DataFrame) -> pd.DataFrame:
        filtered = interactions.copy()
        filtered = filtered[filtered["review_length"] >= self.config.recommender.min_review_length]
        filtered = filtered[filtered["item_text"].str.len() > 0]
        changed = True
        while changed and not filtered.empty:
            before = len(filtered)
            user_counts = filtered.groupby("user_id")["parent_asin"].transform("count")
            item_counts = filtered.groupby("parent_asin")["user_id"].transform("count")
            filtered = filtered[
                (user_counts >= self.config.recommender.min_user_interactions)
                & (item_counts >= self.config.recommender.min_item_interactions)
            ]
            changed = len(filtered) != before
        return filtered

    def _candidate_coverage(self, candidates: pd.DataFrame, test_interactions: pd.DataFrame) -> float:
        positives = (
            test_interactions[test_interactions["interaction_label"] == 1][["user_id", "parent_asin"]]
            .drop_duplicates()
            .rename(columns={"parent_asin": "candidate_parent_asin"})
        )
        if positives.empty:
            return 0.0
        candidate_pairs = candidates[["user_id", "candidate_parent_asin"]].drop_duplicates()
        covered_pairs = positives.merge(candidate_pairs, on=["user_id", "candidate_parent_asin"], how="inner")
        return len(covered_pairs) / len(positives)

    def _segment_metrics(self, scored_candidates: pd.DataFrame, user_profiles: pd.DataFrame) -> pd.DataFrame:
        if "segment_id" in scored_candidates.columns:
            merged = scored_candidates.copy()
        else:
            merged = scored_candidates.merge(user_profiles[["user_id", "segment_id"]], on="user_id", how="left")
        rows: list[dict[str, float | int]] = []
        for segment_id, group in merged.groupby("segment_id"):
            rows.append(
                {
                    "segment_id": int(segment_id),
                    "users": int(group["user_id"].nunique()),
                    "recall_at_10": recall_at_k(group, 10),
                    "hit_rate_at_10": hit_rate_at_k(group, 10),
                    "ndcg_at_10": ndcg_at_k(group, 10),
                }
            )
        return pd.DataFrame(rows)

    def _category_retention_metrics(
        self,
        raw_interactions: pd.DataFrame,
        filtered_interactions: pd.DataFrame,
        train_interactions: pd.DataFrame,
        test_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        categories = sorted(
            set(raw_interactions["interaction_category"].dropna().astype(str))
            | set(filtered_interactions["interaction_category"].dropna().astype(str))
        )
        rows: list[dict[str, float | int | str]] = []
        for category in categories:
            raw_subset = raw_interactions[raw_interactions["interaction_category"] == category]
            filtered_subset = filtered_interactions[filtered_interactions["interaction_category"] == category]
            train_subset = train_interactions[train_interactions["interaction_category"] == category]
            test_subset = test_interactions[test_interactions["interaction_category"] == category]
            raw_count = len(raw_subset)
            filtered_count = len(filtered_subset)
            rows.append(
                {
                    "category": category,
                    "raw_interactions": raw_count,
                    "filtered_interactions": filtered_count,
                    "train_interactions": len(train_subset),
                    "test_interactions": len(test_subset),
                    "retention_rate": (filtered_count / raw_count) if raw_count else 0.0,
                    "users_after_filter": int(filtered_subset["user_id"].nunique()),
                    "items_after_filter": int(filtered_subset["parent_asin"].nunique()),
                }
            )
        return pd.DataFrame(rows).sort_values("filtered_interactions", ascending=False)

    def _category_performance_metrics(
        self,
        scored_candidates: pd.DataFrame,
        test_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        positives = (
            test_interactions[test_interactions["interaction_label"] == 1][["user_id", "parent_asin", "interaction_category"]]
            .drop_duplicates()
            .rename(columns={"parent_asin": "candidate_parent_asin"})
        )
        if positives.empty:
            return pd.DataFrame()
        candidate_pairs = scored_candidates[["user_id", "candidate_parent_asin"]].drop_duplicates()
        covered_pairs = positives.merge(candidate_pairs, on=["user_id", "candidate_parent_asin"], how="inner")
        topk_pairs = (
            scored_candidates.sort_values(["user_id", "ranking_score"], ascending=[True, False])
            .groupby("user_id")
            .head(10)[["user_id", "candidate_parent_asin"]]
            .drop_duplicates()
        )
        hit_pairs = positives.merge(topk_pairs, on=["user_id", "candidate_parent_asin"], how="inner")
        rows: list[dict[str, float | int | str]] = []
        for category, group in positives.groupby("interaction_category"):
            covered_group = covered_pairs[covered_pairs["interaction_category"] == category]
            hit_group = hit_pairs[hit_pairs["interaction_category"] == category]
            category_candidates = scored_candidates[scored_candidates["candidate_category"] == category]
            users_with_positives = group["user_id"].nunique()
            hit_users = hit_group["user_id"].nunique()
            rows.append(
                {
                    "category": category,
                    "heldout_positive_pairs": len(group),
                    "covered_positive_pairs": len(covered_group),
                    "top10_hit_pairs": len(hit_group),
                    "candidate_coverage": (len(covered_group) / len(group)) if len(group) else 0.0,
                    "recall_at_10": (len(hit_group) / len(group)) if len(group) else 0.0,
                    "hit_rate_at_10": (hit_users / users_with_positives) if users_with_positives else 0.0,
                    "ndcg_at_10": ndcg_at_k(category_candidates, 10) if not category_candidates.empty else 0.0,
                }
            )
        return pd.DataFrame(rows).sort_values("heldout_positive_pairs", ascending=False)

    def _candidate_source_metrics(
        self,
        scored_candidates: pd.DataFrame,
        test_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        if scored_candidates.empty:
            return pd.DataFrame()
        positives = (
            test_interactions[test_interactions["interaction_label"] == 1][["user_id", "parent_asin"]]
            .drop_duplicates()
            .rename(columns={"parent_asin": "candidate_parent_asin"})
        )
        topk = (
            scored_candidates.sort_values(["user_id", "ranking_score"], ascending=[True, False])
            .groupby("user_id")
            .head(10)
            .copy()
        )
        exploded = scored_candidates.copy()
        exploded["candidate_source"] = exploded["candidate_source"].fillna("unknown")
        exploded = exploded.assign(candidate_source=exploded["candidate_source"].str.split("|")).explode(
            "candidate_source"
        )
        topk_exploded = topk.copy()
        topk_exploded["candidate_source"] = topk_exploded["candidate_source"].fillna("unknown")
        topk_exploded = topk_exploded.assign(candidate_source=topk_exploded["candidate_source"].str.split("|")).explode(
            "candidate_source"
        )
        overall_positive_users = positives["user_id"].nunique()
        rows: list[dict[str, float | int | str]] = []
        for source, group in exploded.groupby("candidate_source"):
            positive_group = group[group["label"] == 1]
            topk_group = topk_exploded[topk_exploded["candidate_source"] == source]
            topk_positive_pairs = topk_group[topk_group["label"] == 1][["user_id", "candidate_parent_asin"]].drop_duplicates()
            rows.append(
                {
                    "candidate_source": source,
                    "candidate_rows": len(group),
                    "positive_rows": int(group["label"].sum()),
                    "positive_rate": float(group["label"].mean()) if len(group) else 0.0,
                    "avg_ranking_score": float(group["ranking_score"].mean()) if len(group) else 0.0,
                    "avg_similarity_score": float(group["similarity_score"].mean()) if len(group) else 0.0,
                    "avg_collaborative_score": float(group["collaborative_score"].mean()) if len(group) else 0.0,
                    "covered_positive_users": positive_group["user_id"].nunique(),
                    "positive_user_coverage": (
                        positive_group["user_id"].nunique() / overall_positive_users if overall_positive_users else 0.0
                    ),
                    "top10_hit_pairs": len(topk_positive_pairs),
                }
            )
        return pd.DataFrame(rows).sort_values("top10_hit_pairs", ascending=False)

    def _category_source_metrics(
        self,
        scored_candidates: pd.DataFrame,
        test_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        if scored_candidates.empty:
            return pd.DataFrame()
        positives = (
            test_interactions[test_interactions["interaction_label"] == 1][["user_id", "parent_asin", "interaction_category"]]
            .drop_duplicates()
            .rename(columns={"parent_asin": "candidate_parent_asin", "interaction_category": "candidate_category"})
        )
        topk = (
            scored_candidates.sort_values(["user_id", "ranking_score"], ascending=[True, False])
            .groupby("user_id")
            .head(10)
            .copy()
        )
        exploded = scored_candidates.copy()
        exploded["candidate_source"] = exploded["candidate_source"].fillna("unknown")
        exploded = exploded.assign(candidate_source=exploded["candidate_source"].str.split("|")).explode(
            "candidate_source"
        )
        topk_exploded = topk.copy()
        topk_exploded["candidate_source"] = topk_exploded["candidate_source"].fillna("unknown")
        topk_exploded = topk_exploded.assign(candidate_source=topk_exploded["candidate_source"].str.split("|")).explode(
            "candidate_source"
        )
        rows: list[dict[str, float | int | str]] = []
        for (category, source), group in exploded.groupby(["candidate_category", "candidate_source"]):
            category_positives = positives[positives["candidate_category"] == category]
            positive_group = group[group["label"] == 1]
            topk_group = topk_exploded[
                (topk_exploded["candidate_category"] == category) & (topk_exploded["candidate_source"] == source)
            ]
            topk_positive_pairs = topk_group[topk_group["label"] == 1][["user_id", "candidate_parent_asin"]].drop_duplicates()
            rows.append(
                {
                    "candidate_category": category,
                    "candidate_source": source,
                    "candidate_rows": len(group),
                    "positive_rows": int(group["label"].sum()),
                    "positive_rate": float(group["label"].mean()) if len(group) else 0.0,
                    "avg_ranking_score": float(group["ranking_score"].mean()) if len(group) else 0.0,
                    "avg_similarity_score": float(group["similarity_score"].mean()) if len(group) else 0.0,
                    "avg_collaborative_score": float(group["collaborative_score"].mean()) if len(group) else 0.0,
                    "covered_positive_users": positive_group["user_id"].nunique(),
                    "top10_hit_pairs": len(topk_positive_pairs),
                    "positive_pair_share_within_category": (
                        len(topk_positive_pairs) / len(category_positives) if len(category_positives) else 0.0
                    ),
                }
            )
        return pd.DataFrame(rows).sort_values(
            ["candidate_category", "top10_hit_pairs", "candidate_rows"],
            ascending=[True, False, False],
        )

    def _source_ablation_metrics(
        self,
        scored_candidates: pd.DataFrame,
        test_interactions: pd.DataFrame,
    ) -> pd.DataFrame:
        if scored_candidates.empty:
            return pd.DataFrame()
        exploded = scored_candidates.copy()
        exploded["candidate_source"] = exploded["candidate_source"].fillna("unknown")
        exploded = exploded.assign(candidate_source=exploded["candidate_source"].str.split("|")).explode("candidate_source")
        rows: list[dict[str, float | int | str]] = []
        for source, group in exploded.groupby("candidate_source"):
            rows.append(
                {
                    "candidate_source": source,
                    "candidate_coverage": self._candidate_coverage(group, test_interactions),
                    "recall_at_10": recall_at_k(group, 10),
                    "hit_rate_at_10": hit_rate_at_k(group, 10),
                    "ndcg_at_10": ndcg_at_k(group, 10),
                    "candidate_rows": len(group),
                    "positive_rows": int(group["label"].sum()) if "label" in group.columns else 0,
                }
            )
        return pd.DataFrame(rows).sort_values(["recall_at_10", "hit_rate_at_10"], ascending=False)

    def _build_top_recommendations(
        self,
        scored_candidates: pd.DataFrame,
        item_profiles: pd.DataFrame,
    ) -> pd.DataFrame:
        ranked = scored_candidates.sort_values(["user_id", "ranking_score"], ascending=[True, False]).copy()
        ranked["rank"] = ranked.groupby("user_id").cumcount() + 1
        ranked = ranked[ranked["rank"] <= self.config.recommender.top_k_recommendations]
        ranked = ranked.rename(
            columns={
                "product_title": "product_title",
                "store": "store",
                "categories_text": "categories_text",
                "price_bucket": "price_bucket",
                "quality_tier": "quality_tier",
            }
        )
        return ranked[
            [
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
                "label",
            ]
        ]

    def _save_cache_artifacts(
        self,
        raw_interactions: pd.DataFrame,
        interactions: pd.DataFrame,
        products: pd.DataFrame,
        train_interactions: pd.DataFrame,
        test_interactions: pd.DataFrame,
        user_profiles: pd.DataFrame,
        item_profiles: pd.DataFrame,
        similarity_table: pd.DataFrame,
        embedding_nn_table: pd.DataFrame,
        lexical_table: pd.DataFrame,
        bm25_table: pd.DataFrame,
        graph_table: pd.DataFrame,
        graph_expansion_table: pd.DataFrame,
        two_tower_table: pd.DataFrame,
        exact_attribute_table: pd.DataFrame,
        brand_family_table: pd.DataFrame,
        cointeraction_table: pd.DataFrame,
        sequence_table: pd.DataFrame,
        session_table: pd.DataFrame,
        collaborative_artifacts,
        sentiment_report: dict,
        stage_timings: dict[str, float],
    ) -> None:
        if not self.config.runtime.save_intermediate_artifacts:
            return
        cache_dir = self.output_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        parquet_frames = {
            "raw_interactions.parquet": raw_interactions,
            "interactions.parquet": interactions,
            "products.parquet": products,
            "train_interactions.parquet": train_interactions,
            "test_interactions.parquet": test_interactions,
            "user_profiles.parquet": user_profiles,
            "item_profiles.parquet": item_profiles,
            "similarity_table.parquet": similarity_table,
            "embedding_nn_table.parquet": embedding_nn_table,
            "lexical_table.parquet": lexical_table,
            "bm25_table.parquet": bm25_table,
            "graph_table.parquet": graph_table,
            "graph_expansion_table.parquet": graph_expansion_table,
            "two_tower_table.parquet": two_tower_table,
            "exact_attribute_table.parquet": exact_attribute_table,
            "brand_family_table.parquet": brand_family_table,
            "cointeraction_table.parquet": cointeraction_table,
            "sequence_table.parquet": sequence_table,
            "session_table.parquet": session_table,
        }
        for name, frame in parquet_frames.items():
            frame.to_parquet(cache_dir / name, index=False)
        joblib.dump(collaborative_artifacts, cache_dir / "collaborative_artifacts.joblib")
        with (cache_dir / "sentiment_report.json").open("w", encoding="utf-8") as handle:
            json.dump(sentiment_report, handle, indent=2)
        with (cache_dir / "cache_stage_timings.json").open("w", encoding="utf-8") as handle:
            json.dump(stage_timings, handle, indent=2)
        with (cache_dir / "cache_config.json").open("w", encoding="utf-8") as handle:
            json.dump(asdict(self.config), handle, indent=2, default=str)

    def _load_cache_artifacts(self, cache_dir: Path) -> dict[str, object]:
        resolved_dir = cache_dir / "cache" if (cache_dir / "cache").exists() else cache_dir

        def _read_parquet(name: str) -> pd.DataFrame:
            path = resolved_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Expected cached artifact at {path}")
            return pd.read_parquet(path)

        with (resolved_dir / "sentiment_report.json").open("r", encoding="utf-8") as handle:
            sentiment_report = json.load(handle)
        with (resolved_dir / "cache_stage_timings.json").open("r", encoding="utf-8") as handle:
            stage_timings = json.load(handle)

        return {
            "raw_interactions": _read_parquet("raw_interactions.parquet"),
            "interactions": _read_parquet("interactions.parquet"),
            "products": _read_parquet("products.parquet"),
            "train_interactions": _read_parquet("train_interactions.parquet"),
            "test_interactions": _read_parquet("test_interactions.parquet"),
            "user_profiles": _read_parquet("user_profiles.parquet"),
            "item_profiles": _read_parquet("item_profiles.parquet"),
            "similarity_table": _read_parquet("similarity_table.parquet"),
            "embedding_nn_table": _read_parquet("embedding_nn_table.parquet"),
            "lexical_table": _read_parquet("lexical_table.parquet"),
            "bm25_table": _read_parquet("bm25_table.parquet"),
            "graph_table": _read_parquet("graph_table.parquet"),
            "graph_expansion_table": _read_parquet("graph_expansion_table.parquet"),
            "two_tower_table": _read_parquet("two_tower_table.parquet"),
            "exact_attribute_table": _read_parquet("exact_attribute_table.parquet"),
            "brand_family_table": _read_parquet("brand_family_table.parquet"),
            "cointeraction_table": _read_parquet("cointeraction_table.parquet"),
            "sequence_table": _read_parquet("sequence_table.parquet"),
            "session_table": _read_parquet("session_table.parquet"),
            "collaborative_artifacts": joblib.load(resolved_dir / "collaborative_artifacts.joblib"),
            "sentiment_report": sentiment_report,
            "stage_timings": stage_timings,
        }

    def _save_artifacts(
        self,
        reviews: pd.DataFrame,
        products: pd.DataFrame,
        user_profiles: pd.DataFrame,
        item_profiles: pd.DataFrame,
        similarity_table: pd.DataFrame,
        recommendations: pd.DataFrame,
        top_recommendations: pd.DataFrame,
        metrics: dict[str, float],
        ranker_pipeline,
        segment_metrics: pd.DataFrame,
        category_retention_metrics: pd.DataFrame,
        category_performance_metrics: pd.DataFrame,
        candidate_source_metrics: pd.DataFrame,
        category_source_metrics: pd.DataFrame,
        source_ablation_metrics: pd.DataFrame,
        stage_timings: dict[str, float],
    ) -> None:
        if not self.config.runtime.save_intermediate_artifacts:
            return
        reviews.to_parquet(self.output_dir / "reviews.parquet", index=False)
        products.to_parquet(self.output_dir / "products.parquet", index=False)
        user_profiles.to_parquet(self.output_dir / "user_profiles.parquet", index=False)
        item_profiles.to_parquet(self.output_dir / "item_profiles.parquet", index=False)
        similarity_table.to_parquet(self.output_dir / "item_similarity.parquet", index=False)
        recommendations.sort_values(["user_id", "ranking_score"], ascending=[True, False]).to_parquet(
            self.output_dir / "recommendations_preview.parquet",
            index=False,
        )
        top_recommendations.to_parquet(self.output_dir / "top_recommendations.parquet", index=False)
        segment_metrics.to_parquet(self.output_dir / "segment_metrics.parquet", index=False)
        category_retention_metrics.to_parquet(self.output_dir / "category_retention_metrics.parquet", index=False)
        category_performance_metrics.to_parquet(self.output_dir / "category_performance_metrics.parquet", index=False)
        candidate_source_metrics.to_parquet(self.output_dir / "candidate_source_metrics.parquet", index=False)
        category_source_metrics.to_parquet(self.output_dir / "category_source_metrics.parquet", index=False)
        source_ablation_metrics.to_parquet(self.output_dir / "source_ablation_metrics.parquet", index=False)
        joblib.dump(ranker_pipeline, self.output_dir / "ranker.joblib")
        with (self.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        with (self.output_dir / "stage_timings.json").open("w", encoding="utf-8") as handle:
            json.dump(stage_timings, handle, indent=2)
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(asdict(self.config), handle, indent=2, default=str)

    def _save_candidate_only_artifacts(
        self,
        candidates: pd.DataFrame,
        candidate_source_metrics: pd.DataFrame,
        metrics: dict[str, float],
        stage_timings: dict[str, float],
    ) -> None:
        if not self.config.runtime.save_intermediate_artifacts:
            return
        candidates.to_parquet(self.output_dir / "candidate_pool.parquet", index=False)
        candidate_source_metrics.to_parquet(self.output_dir / "candidate_source_metrics.parquet", index=False)
        with (self.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        with (self.output_dir / "stage_timings.json").open("w", encoding="utf-8") as handle:
            json.dump(stage_timings, handle, indent=2)
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(asdict(self.config), handle, indent=2, default=str)
