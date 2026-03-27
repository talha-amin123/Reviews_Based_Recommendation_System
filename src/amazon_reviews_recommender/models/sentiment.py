from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from amazon_reviews_recommender.features.text import TextEmbeddingEncoder


@dataclass(slots=True)
class SentimentArtifacts:
    model: LogisticRegression
    report: dict


def train_sentiment_model(
    reviews: pd.DataFrame,
    encoder: TextEmbeddingEncoder,
    random_state: int,
) -> SentimentArtifacts:
    labeled = reviews[reviews["sentiment_label"].isin(["negative", "neutral", "positive"])].copy()
    if labeled["sentiment_label"].nunique() < 2:
        encoder.fit_tfidf(labeled["review_text"].tolist())
        model = DummyClassifier(strategy="most_frequent")
        X = encoder.tfidf(labeled["review_text"].tolist())
        y = labeled["sentiment_label"].tolist()
        model.fit(X, y)
        report = classification_report(y, model.predict(X), output_dict=True, zero_division=0)
        return SentimentArtifacts(model=model, report=report)
    X_train, X_test, y_train, y_test = train_test_split(
        labeled["review_text"].tolist(),
        labeled["sentiment_label"].tolist(),
        test_size=0.2,
        random_state=random_state,
        stratify=labeled["sentiment_label"],
    )
    encoder.fit_tfidf(X_train)
    X_train_matrix = encoder.tfidf(X_train)
    X_test_matrix = encoder.tfidf(X_test)
    model = LogisticRegression(max_iter=400, class_weight="balanced")
    model.fit(X_train_matrix, y_train)
    predictions = model.predict(X_test_matrix)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    return SentimentArtifacts(model=model, report=report)


def score_sentiment_probabilities(
    reviews: pd.DataFrame,
    encoder: TextEmbeddingEncoder,
    model: LogisticRegression,
) -> pd.DataFrame:
    transformed = encoder.tfidf(reviews["review_text"].tolist())
    probabilities = model.predict_proba(transformed)
    classes = list(model.classes_)
    scored = reviews.copy()
    for index, cls in enumerate(classes):
        scored[f"sentiment_prob_{cls}"] = probabilities[:, index]
    return scored
