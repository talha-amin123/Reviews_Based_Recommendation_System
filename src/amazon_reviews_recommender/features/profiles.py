from __future__ import annotations

import numpy as np
import pandas as pd


def build_item_profiles(products: pd.DataFrame, item_embeddings: np.ndarray) -> pd.DataFrame:
    item_profiles = products.copy()
    item_profiles["text_embedding"] = [row.astype(float).tolist() for row in item_embeddings]
    return item_profiles


def build_user_profiles(interactions: pd.DataFrame) -> pd.DataFrame:
    enriched = interactions.copy()
    if "price" not in enriched.columns:
        enriched["price"] = np.nan
    if "average_rating" not in enriched.columns:
        enriched["average_rating"] = np.nan
    if "store" not in enriched.columns:
        enriched["store"] = "unknown"
    grouped = interactions.groupby("user_id", dropna=False)
    grouped = enriched.groupby("user_id", dropna=False)
    base = grouped.agg(
        avg_rating=("rating", "mean"),
        review_count=("parent_asin", "count"),
        avg_helpful_vote=("helpful_vote", "mean"),
        verified_purchase_ratio=("verified_purchase", "mean"),
        avg_review_length=("review_length", "mean"),
        positive_ratio=("interaction_label", "mean"),
        first_interaction=("timestamp", "min"),
        last_interaction=("timestamp", "max"),
        avg_price_seen=("price", "mean"),
        avg_item_rating_seen=("average_rating", "mean"),
    )
    base["interaction_span_days"] = (
        (base["last_interaction"] - base["first_interaction"]).dt.days.fillna(0)
    )
    category_affinity = (
        enriched.groupby(["user_id", "categories_text"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["user_id", "count"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"categories_text": "top_category"})
        .set_index("user_id")[["top_category"]]
    )
    price_preference = (
        enriched.groupby(["user_id", "price_bucket"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["user_id", "count"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"price_bucket": "preferred_price_bucket"})
        .set_index("user_id")[["preferred_price_bucket"]]
    )
    sentiment_mix = (
        enriched.pivot_table(
            index="user_id",
            columns="sentiment_label",
            values="parent_asin",
            aggfunc="count",
            fill_value=0,
        )
        .add_prefix("sentiment_count_")
    )
    store_affinity = (
        enriched.groupby(["user_id", "store"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["user_id", "count"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"store": "top_store"})
        .set_index("user_id")[["top_store"]]
    )
    diversity = grouped.agg(
        category_diversity=("categories_text", "nunique"),
        store_diversity=("store", "nunique"),
        price_bucket_diversity=("price_bucket", "nunique"),
    )
    recent = (
        enriched.sort_values(["user_id", "timestamp"])
        .groupby("user_id")
        .tail(3)
    )
    recent_category = (
        recent.groupby(["user_id", "categories_text"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["user_id", "count"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"categories_text": "recent_top_category"})
        .set_index("user_id")[["recent_top_category"]]
    )
    recent_store = (
        recent.groupby(["user_id", "store"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["user_id", "count"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"store": "recent_top_store"})
        .set_index("user_id")[["recent_top_store"]]
    )
    recent_positive_ratio = (
        recent.groupby("user_id")["interaction_label"]
        .mean()
        .rename("recent_positive_ratio")
        .to_frame()
    )
    top_category_positive = (
        enriched.groupby(["user_id", "categories_text"])["interaction_label"]
        .mean()
        .rename("category_positive_ratio")
        .reset_index()
        .sort_values(["user_id", "category_positive_ratio"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"category_positive_ratio": "top_category_positive_ratio"})
        .set_index("user_id")[["top_category_positive_ratio"]]
    )
    top_store_positive = (
        enriched.groupby(["user_id", "store"])["interaction_label"]
        .mean()
        .rename("store_positive_ratio")
        .reset_index()
        .sort_values(["user_id", "store_positive_ratio"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"store_positive_ratio": "top_store_positive_ratio"})
        .set_index("user_id")[["top_store_positive_ratio"]]
    )
    user_profiles = base.join(category_affinity, how="left").join(price_preference, how="left").join(
        sentiment_mix, how="left"
    ).join(
        store_affinity, how="left"
    ).join(
        diversity, how="left"
    ).join(
        recent_category, how="left"
    ).join(
        recent_store, how="left"
    ).join(
        recent_positive_ratio, how="left"
    ).join(
        top_category_positive, how="left"
    ).join(
        top_store_positive, how="left"
    )
    user_profiles = user_profiles.reset_index()
    return user_profiles.fillna(
        {
            "top_category": "unknown",
            "preferred_price_bucket": "unknown",
            "top_store": "unknown",
            "recent_top_category": "unknown",
            "recent_top_store": "unknown",
        }
    )
