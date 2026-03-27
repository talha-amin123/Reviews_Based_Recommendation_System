from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from amazon_reviews_recommender.config import RecommenderConfig


SIZE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:fl oz|oz|ounce|ounces|ml|l|g|kg|count|ct|capsules|tablets|softgels)\b",
    flags=re.IGNORECASE,
)
PACK_PATTERN = re.compile(
    r"(?:pack of \d+|\b\d+\s*pack\b|\b\d+\s*count\b|\b\d+\s*pcs?\b)",
    flags=re.IGNORECASE,
)
FORM_PATTERN = re.compile(
    r"(?:item form:\s*([a-z]+)|\b(liquid|oil|cream|lotion|serum|spray|shampoo|conditioner|capsule|tablet|powder|gel|soap)\b)",
    flags=re.IGNORECASE,
)


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(flatten_text(item) for item in value if item is not None).strip()
    if isinstance(value, dict):
        return " ".join(f"{key}: {flatten_text(val)}" for key, val in value.items()).strip()
    return str(value).strip()


def normalize_products(products: pd.DataFrame) -> pd.DataFrame:
    normalized = products.copy()
    normalized["description_text"] = normalized["description"].map(flatten_text)
    normalized["features_text"] = normalized["features"].map(flatten_text)
    normalized["details_text"] = normalized["details"].map(flatten_text)
    if "bought_together" not in normalized.columns:
        normalized["bought_together"] = None
    normalized["categories_text"] = normalized["categories"].map(flatten_text)
    normalized["store"] = normalized["store"].fillna("").astype(str)
    normalized["product_title"] = normalized["product_title"].fillna("").astype(str)
    normalized["price"] = pd.to_numeric(normalized["price"], errors="coerce")
    normalized["average_rating"] = pd.to_numeric(normalized["average_rating"], errors="coerce")
    normalized["rating_number"] = pd.to_numeric(normalized["rating_number"], errors="coerce")
    normalized["item_text"] = (
        normalized["product_title"]
        + " "
        + normalized["description_text"]
        + " "
        + normalized["features_text"]
        + " "
        + normalized["details_text"]
        + " "
        + normalized["categories_text"]
    ).str.strip()
    normalized["size_token"] = normalized["item_text"].map(_extract_size_token)
    normalized["pack_token"] = normalized["item_text"].map(_extract_pack_token)
    normalized["form_token"] = normalized["item_text"].map(_extract_form_token)
    normalized["categories_text"] = normalized["categories_text"].replace("", "unknown")
    normalized["store"] = normalized["store"].replace("", "unknown")
    normalized["price_bucket"] = pd.cut(
        normalized["price"].fillna(-1),
        bins=[-np.inf, 0, 15, 50, 150, np.inf],
        labels=["unknown", "budget", "mid", "premium", "luxury"],
    ).astype(str)
    normalized["quality_tier"] = pd.cut(
        normalized["average_rating"].fillna(0),
        bins=[-np.inf, 2, 3.5, 4.2, np.inf],
        labels=["low", "mixed", "strong", "elite"],
    ).astype(str)
    normalized["attribute_signature"] = normalized.apply(_build_attribute_signature, axis=1)
    normalized["store_form_key"] = normalized.apply(_build_store_form_key, axis=1)
    normalized["text_embedding"] = None
    normalized["image_embedding"] = None
    normalized["video_embedding"] = None
    return normalized


def normalize_reviews(reviews: pd.DataFrame, recommender: RecommenderConfig) -> pd.DataFrame:
    normalized = reviews.copy()
    normalized["title"] = normalized["title"].fillna("").astype(str)
    normalized["text"] = normalized["text"].fillna("").astype(str)
    normalized["review_text"] = (normalized["title"] + " " + normalized["text"]).str.strip()
    normalized["rating"] = pd.to_numeric(normalized["rating"], errors="coerce")
    normalized["helpful_vote"] = pd.to_numeric(normalized["helpful_vote"], errors="coerce").fillna(0)
    normalized["verified_purchase"] = normalized["verified_purchase"].fillna(False).astype(int)
    normalized["review_length"] = normalized["review_text"].str.split().str.len().fillna(0)
    normalized["is_text_rich"] = (normalized["review_length"] >= recommender.min_review_length).astype(int)
    normalized["sentiment_label"] = normalized["rating"].map(
        lambda value: label_sentiment(value, recommender)
    )
    normalized["interaction_label"] = (
        normalized["rating"].fillna(0) >= recommender.positive_rating_threshold
    ).astype(int)
    normalized["review_month"] = normalized["timestamp"].dt.to_period("M").astype(str)
    return normalized


def label_sentiment(rating: float | int | None, recommender: RecommenderConfig) -> str:
    if rating is None or pd.isna(rating):
        return "unknown"
    if rating >= recommender.positive_rating_threshold:
        return "positive"
    if rating == recommender.neutral_rating:
        return "neutral"
    return "negative"


def export_jsonable(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if isinstance(value, list):
        return json.dumps(value)
    return json.dumps(value)


def _extract_size_token(text: str) -> str:
    match = SIZE_PATTERN.search(text or "")
    return match.group(0).lower().strip() if match else "unknown"


def _extract_pack_token(text: str) -> str:
    match = PACK_PATTERN.search(text or "")
    return match.group(0).lower().strip() if match else "unknown"


def _extract_form_token(text: str) -> str:
    match = FORM_PATTERN.search(text or "")
    if not match:
        return "unknown"
    token = next((group for group in match.groups() if group), "unknown")
    return token.lower().strip()


def _build_attribute_signature(row: pd.Series) -> str:
    store = str(row.get("store", "unknown")).strip().lower()
    size_token = str(row.get("size_token", "unknown")).strip().lower()
    pack_token = str(row.get("pack_token", "unknown")).strip().lower()
    form_token = str(row.get("form_token", "unknown")).strip().lower()
    if store == "unknown":
        return "unknown"
    informative = [token for token in [size_token, pack_token, form_token] if token != "unknown"]
    if not informative:
        return "unknown"
    return "|".join([store, *sorted(set(informative))])


def _build_store_form_key(row: pd.Series) -> str:
    store = str(row.get("store", "unknown")).strip().lower()
    form_token = str(row.get("form_token", "unknown")).strip().lower()
    if store == "unknown" or form_token == "unknown":
        return "unknown"
    return f"{store}|{form_token}"
