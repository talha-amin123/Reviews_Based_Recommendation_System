from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd

from amazon_reviews_recommender.config import DatasetConfig

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover - dependency may be absent locally
    load_dataset = None

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - dependency may be absent locally
    hf_hub_download = None


@dataclass(slots=True)
class LoadedTables:
    reviews: pd.DataFrame
    products: pd.DataFrame


REVIEW_COLUMNS = {
    "user_id": "user_id",
    "parent_asin": "parent_asin",
    "rating": "rating",
    "title": "title",
    "text": "text",
    "helpful_vote": "helpful_vote",
    "verified_purchase": "verified_purchase",
    "timestamp": "timestamp",
}

PRODUCT_COLUMNS = {
    "parent_asin": "parent_asin",
    "title": "product_title",
    "description": "description",
    "features": "features",
    "details": "details",
    "bought_together": "bought_together",
    "price": "price",
    "average_rating": "average_rating",
    "rating_number": "rating_number",
    "store": "store",
    "categories": "categories",
}


def _require_datasets() -> None:
    if load_dataset is None:
        raise ImportError(
            "The `datasets` package is required. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        )


def _to_pandas(dataset: Any, max_rows: int | None) -> pd.DataFrame:
    if max_rows is not None:
        dataset = dataset.select(range(min(max_rows, len(dataset))))
    return dataset.to_pandas()


def load_huggingface_tables(config: DatasetConfig) -> LoadedTables:
    review_configs = config.review_configs or [config.review_config]
    meta_configs = config.meta_configs or [config.meta_config]
    if len(review_configs) != len(meta_configs):
        raise ValueError("review_configs and meta_configs must have the same number of entries.")
    if len(review_configs) > 1:
        return _load_multiple_categories(config, review_configs, meta_configs)
    if _is_raw_amazon_category(config.review_config) and _is_raw_amazon_meta(config.meta_config):
        category_name = _category_from_review_config(config.review_config)
        reviews = _read_repo_jsonl(
            repo_id=config.reviews_dataset,
            repo_path=f"raw/review_categories/{_category_from_review_config(config.review_config)}.jsonl",
            max_rows=config.max_reviews,
        )
        review_item_ids = set(reviews["parent_asin"].dropna().astype(str).unique()) if "parent_asin" in reviews else None
        products = _read_repo_jsonl(
            repo_id=config.products_dataset,
            repo_path=f"raw/meta_categories/meta_{_category_from_meta_config(config.meta_config)}.jsonl",
            max_rows=config.max_products,
            keep_ids=review_item_ids,
            id_column="parent_asin",
        )
        reviews["source_category"] = category_name
        products["source_category"] = category_name
        return LoadedTables(
            reviews=_normalize_reviews(reviews),
            products=_normalize_products(products),
        )
    _require_datasets()
    reviews_ds = load_dataset(
        config.reviews_dataset,
        config.review_config,
        split=config.split,
    )
    products_ds = load_dataset(
        config.products_dataset,
        config.meta_config,
        split=config.split,
    )
    reviews = _to_pandas(reviews_ds, config.max_reviews)
    products = _to_pandas(products_ds, config.max_products)
    reviews["source_category"] = _category_from_review_config(config.review_config)
    products["source_category"] = _category_from_meta_config(config.meta_config)
    return LoadedTables(
        reviews=_normalize_reviews(reviews),
        products=_normalize_products(products),
    )


def _load_multiple_categories(
    config: DatasetConfig,
    review_configs: list[str],
    meta_configs: list[str],
) -> LoadedTables:
    review_limit = None if config.max_reviews is None else max(1, config.max_reviews // len(review_configs))
    product_limit = None if config.max_products is None else max(1, config.max_products // len(meta_configs))
    review_frames: list[pd.DataFrame] = []
    product_frames: list[pd.DataFrame] = []
    for review_config_name, meta_config_name in zip(review_configs, meta_configs, strict=False):
        category_name = _category_from_review_config(review_config_name)
        category_config = DatasetConfig(
            reviews_dataset=config.reviews_dataset,
            products_dataset=config.products_dataset,
            review_config=review_config_name,
            meta_config=meta_config_name,
            split=config.split,
            max_reviews=review_limit,
            max_products=product_limit,
        )
        loaded = load_huggingface_tables(category_config)
        loaded.reviews["source_category"] = category_name
        loaded.products["source_category"] = category_name
        review_frames.append(loaded.reviews)
        product_frames.append(loaded.products)
    reviews = pd.concat(review_frames, ignore_index=True).drop_duplicates()
    products = pd.concat(product_frames, ignore_index=True).drop_duplicates(subset=["parent_asin"])
    return LoadedTables(reviews=reviews, products=products)


def _is_raw_amazon_category(config_name: str) -> bool:
    return config_name.startswith("raw_review_")


def _is_raw_amazon_meta(config_name: str) -> bool:
    return config_name.startswith("raw_meta_")


def _category_from_review_config(config_name: str) -> str:
    return config_name.removeprefix("raw_review_")


def _category_from_meta_config(config_name: str) -> str:
    return config_name.removeprefix("raw_meta_")


def _read_repo_jsonl(
    repo_id: str,
    repo_path: str,
    max_rows: int | None,
    keep_ids: set[str] | None = None,
    id_column: str | None = None,
) -> pd.DataFrame:
    if hf_hub_download is None:
        raise ImportError(
            "The `huggingface_hub` package is required. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        )
    local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=repo_path)
    return _read_jsonl(Path(local_path), max_rows=max_rows, keep_ids=keep_ids, id_column=id_column)


def _read_jsonl(
    path: Path,
    max_rows: int | None,
    keep_ids: set[str] | None = None,
    id_column: str | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            if keep_ids is not None and id_column is not None:
                candidate_id = str(payload.get(id_column, ""))
                if candidate_id not in keep_ids:
                    continue
            rows.append(payload)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return pd.DataFrame(rows)


def _pick_existing_columns(frame: pd.DataFrame, column_map: dict[str, str]) -> pd.DataFrame:
    existing = {source: target for source, target in column_map.items() if source in frame.columns}
    normalized = frame[list(existing.keys())].rename(columns=existing)
    return normalized


def _normalize_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    normalized = _pick_existing_columns(reviews, REVIEW_COLUMNS)
    if "title" not in normalized.columns:
        normalized["title"] = ""
    if "text" not in normalized.columns:
        normalized["text"] = ""
    if "helpful_vote" not in normalized.columns:
        normalized["helpful_vote"] = 0
    if "verified_purchase" not in normalized.columns:
        normalized["verified_purchase"] = False
    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], unit="ms", errors="coerce")
    return normalized


def _normalize_products(products: pd.DataFrame) -> pd.DataFrame:
    normalized = _pick_existing_columns(products, PRODUCT_COLUMNS)
    for required in ["description", "features", "details", "bought_together", "store", "categories"]:
        if required not in normalized.columns:
            normalized[required] = None
    return normalized
