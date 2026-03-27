from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def build_item_similarity_table(item_profiles: pd.DataFrame, top_k: int) -> pd.DataFrame:
    embedding_matrix = item_profiles["text_embedding"].apply(pd.Series).to_numpy()
    return build_similarity_table_from_matrix(
        item_ids=item_profiles["parent_asin"].tolist(),
        similarity_input=embedding_matrix,
        top_k=top_k,
        score_name="similarity_score",
    )


def build_similarity_table_from_matrix(
    item_ids: list[str],
    similarity_input,
    top_k: int,
    score_name: str,
) -> pd.DataFrame:
    if top_k <= 0 or not item_ids:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", score_name])
    matrix = normalize(similarity_input)
    neighbor_count = min(top_k + 1, len(item_ids))
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=neighbor_count)
    nn.fit(matrix)
    distances, indices = nn.kneighbors(matrix, return_distance=True)
    rows: list[dict[str, float | str]] = []
    for row_idx, item_id in enumerate(item_ids):
        kept = 0
        for candidate_idx, distance in zip(indices[row_idx], distances[row_idx], strict=False):
            candidate_id = item_ids[int(candidate_idx)]
            if candidate_id == item_id:
                continue
            rows.append(
                {
                    "parent_asin": item_id,
                    "candidate_parent_asin": candidate_id,
                    score_name: float(1.0 - distance),
                }
            )
            kept += 1
            if kept >= top_k:
                break
    return pd.DataFrame(rows)


def build_bm25_similarity_table(
    item_ids: list[str],
    count_matrix,
    top_k: int,
    k1: float,
    b: float,
    score_name: str = "bm25_score",
) -> pd.DataFrame:
    n_docs = count_matrix.shape[0]
    if n_docs == 0:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", score_name])
    doc_lengths = np.asarray(count_matrix.sum(axis=1)).ravel().astype(float)
    avg_doc_length = float(doc_lengths.mean()) if len(doc_lengths) else 0.0
    avg_doc_length = avg_doc_length if avg_doc_length > 0 else 1.0
    df = np.asarray((count_matrix > 0).sum(axis=0)).ravel().astype(float)
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))

    bm25_matrix = count_matrix.tocsr(copy=True).astype(float)
    row_indices, col_indices = bm25_matrix.nonzero()
    if len(row_indices) == 0:
        return pd.DataFrame(columns=["parent_asin", "candidate_parent_asin", score_name])
    lengths = doc_lengths[row_indices]
    denom = bm25_matrix.data + k1 * (1 - b + b * lengths / avg_doc_length)
    bm25_matrix.data = idf[col_indices] * ((bm25_matrix.data * (k1 + 1)) / np.where(denom == 0, 1.0, denom))
    bm25_matrix = normalize(bm25_matrix)
    neighbor_count = min(top_k + 1, len(item_ids))
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=neighbor_count)
    nn.fit(bm25_matrix)
    distances, indices = nn.kneighbors(bm25_matrix, return_distance=True)
    rows: list[dict[str, float | str]] = []
    for row_idx, item_id in enumerate(item_ids):
        kept = 0
        for candidate_idx, distance in zip(indices[row_idx], distances[row_idx], strict=False):
            candidate_id = item_ids[int(candidate_idx)]
            if candidate_id == item_id:
                continue
            rows.append(
                {
                    "parent_asin": item_id,
                    "candidate_parent_asin": candidate_id,
                    score_name: float(1.0 - distance),
                }
            )
            kept += 1
            if kept >= top_k:
                break
    return pd.DataFrame(rows)


def build_two_tower_user_item_table(
    item_profiles: pd.DataFrame,
    interactions: pd.DataFrame,
    top_k: int,
    recency_length: int,
    score_name: str = "two_tower_score",
) -> pd.DataFrame:
    if top_k <= 0 or item_profiles.empty or interactions.empty:
        return pd.DataFrame(columns=["user_id", "candidate_parent_asin", score_name])
    positives = interactions[interactions["interaction_label"] == 1].copy()
    if positives.empty:
        return pd.DataFrame(columns=["user_id", "candidate_parent_asin", score_name])

    item_vectors = item_profiles["text_embedding"].apply(pd.Series).to_numpy(dtype=float)
    item_vectors = normalize(item_vectors)
    item_ids = item_profiles["parent_asin"].astype(str).tolist()
    item_index = {item_id: idx for idx, item_id in enumerate(item_ids)}

    positives = positives.sort_values(["user_id", "timestamp"])
    positives = positives.groupby("user_id").tail(max(1, recency_length * 2))
    rows: list[dict[str, str | float]] = []
    nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=min(top_k + recency_length, len(item_ids)))
    nn.fit(item_vectors)

    for user_id, group in positives.groupby("user_id"):
        group = group.sort_values("timestamp").tail(recency_length)
        vectors = []
        weights = []
        seen_items = set(group["parent_asin"].astype(str))
        for rank_idx, row in enumerate(group.itertuples(index=False), start=1):
            item_id = str(row.parent_asin)
            if item_id not in item_index:
                continue
            vectors.append(item_vectors[item_index[item_id]])
            rating = float(getattr(row, "rating", 0.0) or 0.0)
            recency_weight = 1.0 + (rank_idx / max(1, len(group)))
            rating_weight = max(0.5, rating / 5.0)
            weights.append(recency_weight * rating_weight)
        if not vectors:
            continue
        user_vector = np.average(np.vstack(vectors), axis=0, weights=np.asarray(weights))
        user_vector = normalize(user_vector.reshape(1, -1))
        distances, indices = nn.kneighbors(user_vector, return_distance=True)
        kept = 0
        for candidate_idx, distance in zip(indices[0], distances[0], strict=False):
            candidate_id = item_ids[int(candidate_idx)]
            if candidate_id in seen_items:
                continue
            rows.append(
                {
                    "user_id": str(user_id),
                    "candidate_parent_asin": candidate_id,
                    score_name: float(1.0 - distance),
                }
            )
            kept += 1
            if kept >= top_k:
                break
    return pd.DataFrame(rows)
