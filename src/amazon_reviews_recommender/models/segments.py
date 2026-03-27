from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(slots=True)
class SegmentArtifacts:
    pipeline: Pipeline
    labels: pd.Series


def train_user_segments(user_profiles: pd.DataFrame, n_segments: int, random_state: int) -> SegmentArtifacts:
    feature_frame = user_profiles.copy()
    categorical_columns = [
        col
        for col in feature_frame.columns
        if col not in {"user_id", "first_interaction", "last_interaction"}
        and not is_numeric_dtype(feature_frame[col])
    ]
    numeric_columns = [
        col
        for col in feature_frame.columns
        if col not in {"user_id", "first_interaction", "last_interaction", *categorical_columns}
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("cluster", KMeans(n_clusters=n_segments, n_init=10, random_state=random_state)),
        ]
    )
    labels = pd.Series(pipeline.fit_predict(feature_frame), index=feature_frame.index, name="segment_id")
    return SegmentArtifacts(pipeline=pipeline, labels=labels)
