from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ProfileColumnSet:
    user_id: str = "user_id"
    item_id: str = "parent_asin"
    rating: str = "rating"
    timestamp: str = "timestamp"
    sentiment_label: str = "sentiment_label"
    interaction_label: str = "interaction_label"


PROFILE_COLUMNS = ProfileColumnSet()


ITEM_PROFILE_OPTIONAL_EMBEDDINGS = [
    "text_embedding",
    "image_embedding",
    "video_embedding",
]
