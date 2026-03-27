from __future__ import annotations

import json
from pathlib import Path

import typer

from amazon_reviews_recommender.config import AppConfig
from amazon_reviews_recommender.pipeline import AmazonReviewsPipeline
from amazon_reviews_recommender.service import RecommendationService

app = typer.Typer(help="Amazon Reviews sentiment-aware recommendation pipeline.")


@app.command()
def run(
    review_config: str = typer.Option("raw_review_All_Beauty", help="Hugging Face review config name."),
    meta_config: str = typer.Option("raw_meta_All_Beauty", help="Hugging Face metadata config name."),
    review_configs: str = typer.Option(
        "",
        help="Comma-separated review config names for multi-category runs.",
    ),
    meta_configs: str = typer.Option(
        "",
        help="Comma-separated metadata config names for multi-category runs.",
    ),
    output_dir: Path = typer.Option(Path("artifacts/run"), help="Directory for saved artifacts."),
    max_reviews: int = typer.Option(5000, help="Maximum number of reviews to load."),
    max_products: int = typer.Option(2000, help="Maximum number of products to load."),
    min_user_interactions: int = typer.Option(2, help="Minimum interactions required to keep a user."),
    min_item_interactions: int = typer.Option(2, help="Minimum interactions required to keep an item."),
    min_review_length: int = typer.Option(4, help="Minimum token count required to keep a review."),
    source_profile: str = typer.Option(
        "bm25_baseline",
        help="Candidate-source profile: bm25_baseline, two_tower_primary, or bm25_two_tower_only.",
    ),
    disable_sentence_transformer: bool = typer.Option(
        False,
        help="Use TF-IDF dense fallback instead of sentence-transformers.",
    ),
) -> None:
    config = AppConfig()
    config.dataset.review_config = review_config
    config.dataset.meta_config = meta_config
    if review_configs.strip():
        config.dataset.review_configs = [value.strip() for value in review_configs.split(",") if value.strip()]
    if meta_configs.strip():
        config.dataset.meta_configs = [value.strip() for value in meta_configs.split(",") if value.strip()]
    config.dataset.max_reviews = max_reviews
    config.dataset.max_products = max_products
    config.recommender.min_user_interactions = min_user_interactions
    config.recommender.min_item_interactions = min_item_interactions
    config.recommender.min_review_length = min_review_length
    config.recommender.source_profile = source_profile
    config.runtime.output_dir = output_dir
    config.runtime.use_sentence_transformer = not disable_sentence_transformer
    metrics = AmazonReviewsPipeline(config).run()
    typer.echo(json.dumps(metrics, indent=2))


@app.command("build-cache")
def build_cache(
    review_config: str = typer.Option("raw_review_All_Beauty", help="Hugging Face review config name."),
    meta_config: str = typer.Option("raw_meta_All_Beauty", help="Hugging Face metadata config name."),
    review_configs: str = typer.Option("", help="Comma-separated review config names for multi-category runs."),
    meta_configs: str = typer.Option("", help="Comma-separated metadata config names for multi-category runs."),
    output_dir: Path = typer.Option(Path("artifacts/run"), help="Directory for saved cache artifacts."),
    max_reviews: int = typer.Option(5000, help="Maximum number of reviews to load."),
    max_products: int = typer.Option(2000, help="Maximum number of products to load."),
    min_user_interactions: int = typer.Option(2, help="Minimum interactions required to keep a user."),
    min_item_interactions: int = typer.Option(2, help="Minimum interactions required to keep an item."),
    min_review_length: int = typer.Option(4, help="Minimum token count required to keep a review."),
    disable_sentence_transformer: bool = typer.Option(
        False,
        help="Use TF-IDF dense fallback instead of sentence-transformers.",
    ),
) -> None:
    config = AppConfig()
    config.dataset.review_config = review_config
    config.dataset.meta_config = meta_config
    if review_configs.strip():
        config.dataset.review_configs = [value.strip() for value in review_configs.split(",") if value.strip()]
    if meta_configs.strip():
        config.dataset.meta_configs = [value.strip() for value in meta_configs.split(",") if value.strip()]
    config.dataset.max_reviews = max_reviews
    config.dataset.max_products = max_products
    config.recommender.min_user_interactions = min_user_interactions
    config.recommender.min_item_interactions = min_item_interactions
    config.recommender.min_review_length = min_review_length
    config.runtime.output_dir = output_dir
    config.runtime.use_sentence_transformer = not disable_sentence_transformer
    timings = AmazonReviewsPipeline(config).build_cache()
    typer.echo(json.dumps(timings, indent=2))


@app.command("rerank-cache")
def rerank_cache(
    cache_dir: Path = typer.Option(..., help="Directory containing the saved cache artifacts."),
    output_dir: Path = typer.Option(Path("artifacts/run"), help="Directory for saved rerank artifacts."),
    source_profile: str = typer.Option(
        "bm25_baseline",
        help="Candidate-source profile: bm25_baseline, two_tower_primary, or bm25_two_tower_only.",
    ),
    rerank_user_batch_size: int = typer.Option(500, help="Users per rerank batch; lower reduces memory usage."),
) -> None:
    config = AppConfig()
    config.runtime.output_dir = output_dir
    config.recommender.source_profile = source_profile
    config.runtime.rerank_user_batch_size = rerank_user_batch_size
    metrics = AmazonReviewsPipeline(config).run_from_cache(cache_dir)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("candidate-cache")
def candidate_cache(
    cache_dir: Path = typer.Option(..., help="Directory containing the saved cache artifacts."),
    output_dir: Path = typer.Option(Path("artifacts/run"), help="Directory for saved candidate-only artifacts."),
    source_profile: str = typer.Option(
        "bm25_baseline",
        help="Candidate-source profile: bm25_baseline, two_tower_primary, or bm25_two_tower_only.",
    ),
    rerank_user_batch_size: int = typer.Option(300, help="Users per candidate batch; lower reduces memory usage."),
) -> None:
    config = AppConfig()
    config.runtime.output_dir = output_dir
    config.recommender.source_profile = source_profile
    config.runtime.rerank_user_batch_size = rerank_user_batch_size
    metrics = AmazonReviewsPipeline(config).candidate_only_from_cache(cache_dir)
    typer.echo(json.dumps(metrics, indent=2))


@app.command()
def recommend(
    artifact_dir: Path = typer.Option(Path("artifacts/run"), help="Directory with saved pipeline artifacts."),
    user_id: str = typer.Option(..., help="User identifier to fetch recommendations for."),
    top_k: int = typer.Option(10, help="Maximum number of recommendations to show."),
) -> None:
    service = RecommendationService(artifact_dir)
    records = service.recommend_for_user(user_id=user_id, top_k=top_k)
    typer.echo(records.to_json(orient="records", indent=2, date_format="iso"))


@app.command()
def similar(
    artifact_dir: Path = typer.Option(Path("artifacts/run"), help="Directory with saved pipeline artifacts."),
    parent_asin: str = typer.Option(..., help="Product parent_asin to query similar items for."),
    top_k: int = typer.Option(10, help="Maximum number of similar items to show."),
) -> None:
    service = RecommendationService(artifact_dir)
    records = service.similar_items(parent_asin=parent_asin, top_k=top_k)
    typer.echo(records.to_json(orient="records", indent=2, date_format="iso"))


if __name__ == "__main__":
    app()
