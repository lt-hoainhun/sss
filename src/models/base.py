"""Base classes and shared ranking utilities for content-based recommenders."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class Recommendation:
    """Single recommended item with score and human-readable explanation."""

    news_id: str
    score: float
    reason: str = ""


def compute_recency_weights(num_items: int, decay: float = 0.85) -> np.ndarray:
    """Compute normalized exponential recency weights (most recent item last)."""
    if num_items <= 0:
        return np.array([], dtype=np.float32)
    exponents = np.arange(num_items - 1, -1, -1, dtype=np.float32)
    weights = np.power(decay, exponents)
    total = weights.sum()
    return weights / total if total > 0 else np.ones(num_items, dtype=np.float32) / num_items


def mmr_rerank(
    candidate_indices: np.ndarray,
    relevance_scores: np.ndarray,
    item_embeddings: np.ndarray,
    top_k: int,
    mmr_lambda: float = 0.7,
) -> List[int]:
    """Maximal Marginal Relevance (MMR) re-ranking for relevance-diversity trade-off.

    Assumes ``item_embeddings`` rows are L2-normalized.
    """
    if len(candidate_indices) == 0 or top_k <= 0:
        return []
    if mmr_lambda >= 1.0 or len(candidate_indices) <= 1:
        order = np.argsort(-relevance_scores)[:top_k]
        return candidate_indices[order].tolist()

    # Pre-slice pool embeddings for fast vectorized similarity updates
    pool_size = min(len(candidate_indices), max(top_k * 8, 120))
    top_order = np.argsort(-relevance_scores)[:pool_size]
    pool_idx = candidate_indices[top_order]
    pool_rel = relevance_scores[top_order]
    pool_emb = item_embeddings[pool_idx]

    selected_positions: List[int] = []
    remaining = np.ones(len(pool_idx), dtype=bool)

    # First item is always the highest-relevance item
    first_pos = 0
    selected_positions.append(first_pos)
    remaining[first_pos] = False

    max_sim_to_selected = pool_emb @ pool_emb[first_pos]

    while len(selected_positions) < min(top_k, len(pool_idx)):
        mmr_scores = mmr_lambda * pool_rel - (1.0 - mmr_lambda) * max_sim_to_selected
        mmr_scores[~remaining] = -np.inf
        next_pos = int(np.argmax(mmr_scores))
        selected_positions.append(next_pos)
        remaining[next_pos] = False

        # Update running max similarity to selected set
        sim_to_new = pool_emb @ pool_emb[next_pos]
        max_sim_to_selected = np.maximum(max_sim_to_selected, sim_to_new)

    return [int(pool_idx[pos]) for pos in selected_positions]


class BaseRecommender(ABC):
    """Abstract interface shared by baseline and transformer-based recommenders."""

    name: str = "base"

    def __init__(self, catalog_df: pd.DataFrame) -> None:
        self.catalog_df = catalog_df.reset_index(drop=True)
        self.news_ids: List[str] = self.catalog_df["news_id"].tolist()
        self.id_to_idx: Dict[str, int] = {nid: idx for idx, nid in enumerate(self.news_ids)}

    @abstractmethod
    def recommend_for_user(
        self,
        history_ids: Sequence[str],
        top_k: int = 10,
        exclude_ids: Optional[Sequence[str]] = None,
        candidate_ids: Optional[Sequence[str]] = None,
        mmr_lambda: Optional[float] = None,
    ) -> List[Recommendation]:
        """Recommend top-k items given a user's interaction history."""

    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> List[Recommendation]:
        """Retrieve top-k catalog items matching a natural-language query."""
