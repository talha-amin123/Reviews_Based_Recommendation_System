from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


@dataclass(slots=True)
class CollaborativeArtifacts:
    user_index: dict[str, int]
    item_index: dict[str, int]
    user_factors: np.ndarray
    item_factors: np.ndarray


def train_collaborative_factors(
    interactions: pd.DataFrame,
    n_factors: int,
) -> CollaborativeArtifacts | None:
    positives = interactions[interactions["interaction_label"] == 1][["user_id", "parent_asin"]].drop_duplicates()
    if positives.empty:
        return None
    user_ids = sorted(positives["user_id"].astype(str).unique().tolist())
    item_ids = sorted(positives["parent_asin"].astype(str).unique().tolist())
    if len(user_ids) < 2 or len(item_ids) < 2:
        return None
    user_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
    item_index = {item_id: idx for idx, item_id in enumerate(item_ids)}
    row_idx = positives["user_id"].map(user_index).to_numpy()
    col_idx = positives["parent_asin"].map(item_index).to_numpy()
    values = np.ones(len(positives), dtype=float)
    matrix = csr_matrix((values, (row_idx, col_idx)), shape=(len(user_ids), len(item_ids)))
    max_components = min(n_factors, matrix.shape[0] - 1, matrix.shape[1] - 1)
    if max_components < 1:
        return None
    svd = TruncatedSVD(n_components=max_components, random_state=42)
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_.T
    return CollaborativeArtifacts(
        user_index=user_index,
        item_index=item_index,
        user_factors=user_factors,
        item_factors=item_factors,
    )


def collaborative_score(
    user_id: str,
    item_id: str,
    artifacts: CollaborativeArtifacts | None,
) -> float:
    if artifacts is None:
        return 0.0
    if user_id not in artifacts.user_index or item_id not in artifacts.item_index:
        return 0.0
    user_vector = artifacts.user_factors[artifacts.user_index[user_id]]
    item_vector = artifacts.item_factors[artifacts.item_index[item_id]]
    return float(np.dot(user_vector, item_vector))


def add_collaborative_scores(
    candidates: pd.DataFrame,
    artifacts: CollaborativeArtifacts | None,
) -> pd.DataFrame:
    scored = candidates.copy()
    scored["collaborative_score"] = [
        collaborative_score(str(user_id), str(item_id), artifacts)
        for user_id, item_id in zip(scored["user_id"], scored["candidate_parent_asin"], strict=False)
    ]
    return scored


def build_cointeraction_similarity(
    interactions: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    positives = interactions[interactions["interaction_label"] == 1][["user_id", "parent_asin"]].drop_duplicates()
    rows: list[dict[str, float | str]] = []
    for _, group in positives.groupby("user_id"):
        items = sorted(group["parent_asin"].astype(str).tolist())
        for item in items:
            for other in items:
                if item == other:
                    continue
                rows.append(
                    {
                        "parent_asin": item,
                        "candidate_parent_asin": other,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "cointeraction_score"])
    counts = (
        pd.DataFrame(rows)
        .groupby(["parent_asin", "candidate_parent_asin"])
        .size()
        .rename("cointeraction_score")
        .reset_index()
    )
    item_support = positives.groupby("parent_asin")["user_id"].nunique().rename("item_support").reset_index()
    counts = counts.merge(item_support, on="parent_asin", how="left").merge(
        item_support.rename(columns={"parent_asin": "candidate_parent_asin", "item_support": "candidate_support"}),
        on="candidate_parent_asin",
        how="left",
    )
    counts["cointeraction_score"] = counts["cointeraction_score"] / np.sqrt(
        counts["item_support"].clip(lower=1) * counts["candidate_support"].clip(lower=1)
    )
    counts["rank"] = counts.groupby("parent_asin")["cointeraction_score"].rank(method="first", ascending=False)
    return counts[counts["rank"] <= top_k].drop(columns=["rank", "item_support", "candidate_support"])


def add_history_collaborative_signal(
    candidates: pd.DataFrame,
    interactions: pd.DataFrame,
    cointeraction_table: pd.DataFrame,
) -> pd.DataFrame:
    if candidates.empty:
        scored = candidates.copy()
        scored["history_collaborative_score"] = []
        return scored
    history = interactions[interactions["interaction_label"] == 1][["user_id", "parent_asin"]].drop_duplicates()
    if history.empty or cointeraction_table.empty:
        scored = candidates.copy()
        scored["history_collaborative_score"] = 0.0
        return scored
    similarity = cointeraction_table.rename(columns={"cointeraction_score": "history_similarity"})
    history_scores = history.merge(similarity, on="parent_asin", how="left")
    history_scores = history_scores.dropna(subset=["candidate_parent_asin"])
    if history_scores.empty:
        scored = candidates.copy()
        scored["history_collaborative_score"] = 0.0
        return scored
    history_scores = (
        history_scores.groupby(["user_id", "candidate_parent_asin"])["history_similarity"]
        .max()
        .rename("history_collaborative_score")
        .reset_index()
    )
    scored = candidates.drop(columns=["history_collaborative_score"], errors="ignore").merge(
        history_scores,
        on=["user_id", "candidate_parent_asin"],
        how="left",
    )
    scored["history_collaborative_score"] = scored["history_collaborative_score"].fillna(0.0)
    return scored


def build_sequence_transitions(
    interactions: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    positives = interactions[interactions["interaction_label"] == 1].copy()
    if positives.empty:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "sequence_score"])
    positives = positives.sort_values(["user_id", "timestamp"])
    positives["next_parent_asin"] = positives.groupby("user_id")["parent_asin"].shift(-1)
    transitions = positives.dropna(subset=["next_parent_asin"])
    if transitions.empty:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "sequence_score"])
    counts = (
        transitions.groupby(["parent_asin", "next_parent_asin"])
        .size()
        .rename("sequence_score")
        .reset_index()
        .rename(columns={"next_parent_asin": "candidate_parent_asin"})
    )
    counts["sequence_score"] = counts.groupby("parent_asin")["sequence_score"].transform(
        lambda series: series / series.max()
    )
    counts["rank"] = counts.groupby("parent_asin")["sequence_score"].rank(method="first", ascending=False)
    return counts[counts["rank"] <= top_k].drop(columns="rank")


def build_session_cooccurrence(
    interactions: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    required_columns = {"user_id", "session_id", "parent_asin", "interaction_label"}
    if not required_columns.issubset(interactions.columns):
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "session_score"])
    positives = interactions[interactions["interaction_label"] == 1][["user_id", "session_id", "parent_asin"]].drop_duplicates()
    rows: list[dict[str, float | str]] = []
    for _, group in positives.groupby(["user_id", "session_id"]):
        items = sorted(group["parent_asin"].astype(str).tolist())
        for item in items:
            for other in items:
                if item == other:
                    continue
                rows.append(
                    {
                        "parent_asin": item,
                        "candidate_parent_asin": other,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", "session_score"])
    counts = (
        pd.DataFrame(rows)
        .groupby(["parent_asin", "candidate_parent_asin"])
        .size()
        .rename("session_score")
        .reset_index()
    )
    counts["session_score"] = counts.groupby("parent_asin")["session_score"].transform(
        lambda series: series / series.max()
    )
    counts["rank"] = counts.groupby("parent_asin")["session_score"].rank(method="first", ascending=False)
    return counts[counts["rank"] <= top_k].drop(columns="rank")
