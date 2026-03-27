# Reviews-Based Recommendation System

A portfolio machine learning project that builds a hybrid recommendation system
on top of the [Amazon Reviews 2023 dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).

The goal is not just to classify review sentiment, but to answer a more useful
product question:

`Given a user's past interactions, which products are most likely to fit their preferences next?`

This repository focuses on a practical recommender workflow using review text,
product metadata, behavioral user features, and multiple retrieval strategies.

## Project Goal

This system is designed to:

- learn user preferences from past reviews and ratings
- represent products through text and metadata
- retrieve plausible candidate products efficiently
- support future ranking and recommendation explanation

The current implementation is optimized for local experimentation under CPU /
small-GPU constraints, while keeping the architecture extensible for richer
multimodal features later.

## What This Project Includes

- sentiment modeling from review text using weak labels derived from ratings
- item representations built from product title, description, features, and details
- user behavioral profiles and segment-friendly aggregated features
- hybrid candidate generation using:
  - semantic similarity
  - lexical retrieval
  - BM25 retrieval
  - collaborative/co-interaction signals
  - store affinity
  - exact-attribute retrieval
- cache-first experimentation workflow for larger runs
- evaluation utilities for retrieval and recommendation analysis
- CLI commands for running pipelines, caching, reranking, and serving recommendations

## Why This Is Interesting

Many recommendation projects stop at collaborative filtering or simple
similarity matching. This project is different in that it explicitly combines:

- NLP on user reviews
- product understanding from metadata
- hybrid retrieval methods
- user preference summarization
- scalable experiment workflow through cached artifacts

That makes it closer to a real recommendation-engine prototype than a single
model notebook.

## Current Best Working Baseline

The strongest completed retrieval benchmark in this repository is the
`120k / 6-category` BM25-led hybrid retrieval setup.

Categories used:

- `All_Beauty`
- `Beauty_and_Personal_Care`
- `Health_and_Personal_Care`
- `Health_and_Household`
- `Baby_Products`
- `Grocery_and_Gourmet_Food`

Best completed retrieval-side result:

- `candidate_coverage = 0.047010`

In simple terms, this means the candidate-generation stage recovered about
`4.7%` of held-out positive future user-item pairs before ranking.

This is still an early-stage recommender benchmark, but it is the strongest and
most stable retrieval result produced so far in this project.

## Tech Stack

- Python
- Pandas
- scikit-learn
- Typer
- Hugging Face dataset loading
- parquet/joblib artifacts for reusable experimentation

## Repository Structure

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

Key files:

- pipeline orchestration: [`src/amazon_reviews_recommender/pipeline.py`](src/amazon_reviews_recommender/pipeline.py)
- CLI entrypoints: [`src/amazon_reviews_recommender/cli.py`](src/amazon_reviews_recommender/cli.py)
- ranking features: [`src/amazon_reviews_recommender/models/ranker.py`](src/amazon_reviews_recommender/models/ranker.py)
- retrieval/similarity helpers: [`src/amazon_reviews_recommender/models/similarity.py`](src/amazon_reviews_recommender/models/similarity.py)
- data loading: [`src/amazon_reviews_recommender/data/hf_loader.py`](src/amazon_reviews_recommender/data/hf_loader.py)

## How The System Works

At a high level, the pipeline follows this flow:

1. Load review and product metadata.
2. Clean and normalize the raw data.
3. Filter sparse or noisy interactions.
4. Split user interactions into train and future test periods.
5. Train a sentiment model on review text.
6. Build item representations from text and metadata.
7. Generate candidate products from multiple retrieval sources.
8. Train and evaluate ranking components on top of those candidates.

The most important design choice in this project is the `two-stage` recommender
setup:

- `Stage 1`: retrieve likely candidates
- `Stage 2`: rank those candidates

## Cache-First Workflow

Large runs are expensive, so the project now supports a cache-first workflow.
This avoids rebuilding the expensive representation stage every time.

Build a reusable cache:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli build-cache \
  --review-configs raw_review_All_Beauty,raw_review_Beauty_and_Personal_Care,raw_review_Health_and_Personal_Care,raw_review_Health_and_Household \
  --meta-configs raw_meta_All_Beauty,raw_meta_Beauty_and_Personal_Care,raw_meta_Health_and_Personal_Care,raw_meta_Health_and_Household \
  --output-dir artifacts/run_cache \
  --max-reviews 50000 \
  --max-products 50000 \
  --disable-sentence-transformer
```

Generate candidates from cache:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli candidate-cache \
  --cache-dir artifacts/run_cache \
  --output-dir artifacts/run_candidates \
  --source-profile bm25_baseline \
  --rerank-user-batch-size 300
```

Run reranking from cache:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli rerank-cache \
  --cache-dir artifacts/run_cache \
  --output-dir artifacts/run_rerank \
  --source-profile bm25_baseline \
  --rerank-user-batch-size 300
```

## Local Setup

1. Create a virtual environment.
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

3. Run a small end-to-end example:

```bash
PYTHONPATH=src python3 -m amazon_reviews_recommender.cli run \
  --review-config raw_review_All_Beauty \
  --meta-config raw_meta_All_Beauty \
  --output-dir artifacts/all_beauty_demo \
  --max-reviews 5000 \
  --max-products 2000 \
  --min-user-interactions 2 \
  --min-item-interactions 2 \
  --min-review-length 4
```

## Current Limitations

- full large-scale reranking is still more resource-intensive than retrieval-only benchmarking
- sentiment labels are weak labels derived from star ratings
- image and video embeddings are planned but not yet active in the main pipeline
- current retrieval coverage is still below production-grade recommender expectations

## Future Improvements

- improve end-to-end ranking on top of the best retrieval baseline
- add stronger retrieval evaluation and ranking diagnostics
- introduce visual embeddings for product images/video
- support larger-scale runs with more efficient batched ranking

## Recruiter-Friendly Summary

This project demonstrates:

- practical recommender-system design
- NLP feature extraction from reviews and metadata
- hybrid retrieval modeling
- experiment-driven ML iteration
- engineering work to make large runs cacheable and reusable

It is best viewed as a strong recommender-system prototype and portfolio
project, rather than a finished production recommendation service.
