from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.metrics import ndcg_score


def recall_at_k(scored: pd.DataFrame, k: int) -> float:
    recalls: list[float] = []
    for _, group in scored.groupby("user_id"):
        positives = group[group["label"] == 1]
        if positives.empty:
            continue
        top_k = group.sort_values("ranking_score", ascending=False).head(k)
        hit_count = top_k["label"].sum()
        recalls.append(float(hit_count / len(positives)))
    return float(sum(recalls) / len(recalls)) if recalls else 0.0


def hit_rate_at_k(scored: pd.DataFrame, k: int) -> float:
    hits: list[int] = []
    for _, group in scored.groupby("user_id"):
        if group["label"].sum() == 0:
            continue
        top_k = group.sort_values("ranking_score", ascending=False).head(k)
        hits.append(int(top_k["label"].sum() > 0))
    return float(sum(hits) / len(hits)) if hits else 0.0


def ndcg_at_k(scored: pd.DataFrame, k: int) -> float:
    values: list[float] = []
    for _, group in scored.groupby("user_id"):
        ranked = group.sort_values("ranking_score", ascending=False).head(k)
        if ranked["label"].sum() == 0 or len(ranked) < 2:
            continue
        values.append(float(ndcg_score([ranked["label"].tolist()], [ranked["ranking_score"].tolist()], k=k)))
    return float(sum(values) / len(values)) if values else 0.0


def summarize_metrics(metric_pairs: Iterable[tuple[str, float]]) -> dict[str, float]:
    return {name: round(float(value), 6) for name, value in metric_pairs}
