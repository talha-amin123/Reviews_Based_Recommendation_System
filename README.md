# Amazon Reviews Multimodal Recommender

This project implements a first-version hybrid recommendation engine for the
[McAuley Lab Amazon Reviews 2023 dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
The current version focuses on text and metadata under local CPU / small GPU
constraints, while keeping the data model ready for future image and video
embeddings.

## What This Builds

- Rating-derived sentiment labels from review text
- Canonical review, product, interaction, user-profile, and item-profile tables
- Text + metadata item embeddings for product similarity
- Co-interaction and collaborative-filtering recommendation signals
- User behavioral profiles and behavioral customer segments
- Two-stage recommendation flow:
  - candidate generation from similarity, co-interactions, and popularity
  - reranking from user/item/interaction/collaborative features
- Evaluation for sentiment classification, segmentation, similarity, and
  recommendation ranking
- Artifact-backed recommendation lookup and similar-item lookup

## Project Layout

```text
src/amazon_reviews_recommender/
  cli.py
  config.py
  data/
  features/
  models/
  pipeline.py
  evaluation.py
tests/
```

## Quick Start

1. Create a virtual environment.
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

3. Run a small pipeline on a Hugging Face category split:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli \
  --review-config raw_review_All_Beauty \
  --meta-config raw_meta_All_Beauty \
  --output-dir artifacts/all_beauty_demo \
  --max-reviews 5000 \
  --max-products 2000 \
  --min-user-interactions 2 \
  --min-item-interactions 2 \
  --min-review-length 4
```

For multi-category runs:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli \
  --review-configs raw_review_All_Beauty,raw_review_Beauty_and_Personal_Care \
  --meta-configs raw_meta_All_Beauty,raw_meta_Beauty_and_Personal_Care \
  --output-dir artifacts/beauty_multi \
  --max-reviews 26000 \
  --max-products 16000
```

4. Inspect artifacts in the output directory:

- `reviews.parquet`
- `products.parquet`
- `user_profiles.parquet`
- `item_profiles.parquet`
- `metrics.json`
- `recommendations_preview.parquet`
- `top_recommendations.parquet`
- `segment_metrics.parquet`

## Official Working Baseline

The current official retrieval baseline is the `120k / 6-category` BM25-led
candidate-generation setup built from:

- `All_Beauty`
- `Beauty_and_Personal_Care`
- `Health_and_Personal_Care`
- `Health_and_Household`
- `Baby_Products`
- `Grocery_and_Gourmet_Food`

Primary cached artifact:

- [artifacts/beauty_health_plus_120k_cache](/Users/talhaamin/Documents/Portfolio Projects/ML Projects/Amazon Reviews Sentiment Analysis/artifacts/beauty_health_plus_120k_cache)

Primary candidate-only retrieval benchmark:

- [artifacts/beauty_health_plus_120k_candidates_bm25](/Users/talhaamin/Documents/Portfolio Projects/ML Projects/Amazon Reviews Sentiment Analysis/artifacts/beauty_health_plus_120k_candidates_bm25)

Current retrieval-side baseline metrics:

- `candidate_coverage = 0.047010`
- `n_candidate_rows = 267,554`
- `n_candidate_users = 3,787`
- `n_test_interactions = 9,082`

This baseline is preferred over the `180k / 6-category` run because the larger
slice increased candidate volume but reduced coverage.

## Cache-First Workflow

Use a cache-first workflow for expensive experiments so you only pay the heavy
representation build once.

Build the cache:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli build-cache \
  --review-configs raw_review_All_Beauty,raw_review_Beauty_and_Personal_Care,raw_review_Health_and_Personal_Care,raw_review_Health_and_Household,raw_review_Baby_Products,raw_review_Grocery_and_Gourmet_Food \
  --meta-configs raw_meta_All_Beauty,raw_meta_Beauty_and_Personal_Care,raw_meta_Health_and_Personal_Care,raw_meta_Health_and_Household,raw_meta_Baby_Products,raw_meta_Grocery_and_Gourmet_Food \
  --output-dir artifacts/beauty_health_plus_120k_cache \
  --max-reviews 120000 \
  --max-products 120000 \
  --disable-sentence-transformer
```

Run candidate-only retrieval from cache:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli candidate-cache \
  --cache-dir artifacts/beauty_health_plus_120k_cache \
  --output-dir artifacts/beauty_health_plus_120k_candidates_bm25 \
  --source-profile bm25_baseline \
  --rerank-user-batch-size 300
```

Run full reranking from cache:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli rerank-cache \
  --cache-dir artifacts/beauty_health_plus_120k_cache \
  --output-dir artifacts/beauty_health_plus_120k_rerank_bm25 \
  --source-profile bm25_baseline \
  --rerank-user-batch-size 300
```

## Quality Controls In The Pipeline

The training pipeline now filters the interaction graph before modeling:

- minimum review length
- minimum user interaction count
- minimum item interaction count
- temporal train/test split for future-behavior evaluation

This is intentional. It reduces noisy rows and leakage, but it also means small
raw slices may shrink a lot after filtering. For meaningful recommendation
metrics, run larger slices such as `10k+` reviews per category.

## Query Recommendations

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli recommend \
  --artifact-dir artifacts/all_beauty_demo \
  --user-id YOUR_USER_ID \
  --top-k 5
```

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli similar \
  --artifact-dir artifacts/all_beauty_demo \
  --parent-asin YOUR_PARENT_ASIN \
  --top-k 5
```

Each recommendation row includes an `explanation` field so the V1 demo can show
why an item surfaced.

## Planned Extension For Visual Modalities

The schema already reserves:

- `image_embedding`
- `video_embedding`

in item profiles so CLIP or video embeddings can be plugged in later without
changing downstream ranking logic.

## Notes

- Sentiment labels are weak labels derived from star ratings.
- The recommendation target is positive interaction likelihood, not sentiment
  alone.
- Behavioral segments are used in place of direct demographics.
