"""Ranking, coverage, and diversity metrics for recommender evaluation."""

import math
from typing import Dict, List, Sequence, Set

import numpy as np


def precision_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    """Compute Precision@k for a single user's ranked recommendation list."""
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return hits / float(k)


def ndcg_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@k) with binary relevance."""
    if k <= 0 or not relevant:
        return 0.0
    top_k = recommended[:k]
    dcg = 0.0
    for rank, item_id in enumerate(top_k, start=1):
        if item_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage(all_recommendations: Sequence[Sequence[str]], total_catalog_items: int, k: int) -> float:
    """Compute fraction of catalog items recommended at least once across all users."""
    if total_catalog_items <= 0 or k <= 0:
        return 0.0
    unique_items: Set[str] = set()
    for recs in all_recommendations:
        unique_items.update(recs[:k])
    return len(unique_items) / float(total_catalog_items)


def intra_list_diversity(
    recommended: Sequence[str],
    id_to_idx: Dict[str, int],
    normalized_embeddings: np.ndarray,
    k: int,
) -> float:
    """Compute average pairwise cosine distance (1 - cosine_similarity) in top-k list."""
    top_k_indices = [id_to_idx[nid] for nid in recommended[:k] if nid in id_to_idx]
    n = len(top_k_indices)
    if n < 2:
        return 0.0

    emb = normalized_embeddings[top_k_indices]
    sim_matrix = emb @ emb.T
    # Sum upper triangle excluding diagonal
    upper_sum = float(np.triu(1.0 - sim_matrix, k=1).sum())
    num_pairs = n * (n - 1) / 2.0
    return upper_sum / num_pairs


def evaluate_recommendations(
    user_recs: Sequence[Sequence[str]],
    user_ground_truth: Sequence[Set[str]],
    id_to_idx: Dict[str, int],
    normalized_embeddings: np.ndarray,
    total_catalog_items: int,
    k_values: Sequence[int] = (5, 10, 20),
) -> Dict[str, float]:
    """Compute Precision@k, NDCG@k, Coverage@k, and Diversity@k across users."""
    results: Dict[str, float] = {}
    num_users = len(user_recs)
    if num_users == 0:
        return results

    for k in k_values:
        precisions = [
            precision_at_k(recs, gt, k)
            for recs, gt in zip(user_recs, user_ground_truth)
        ]
        ndcgs = [
            ndcg_at_k(recs, gt, k)
            for recs, gt in zip(user_recs, user_ground_truth)
        ]
        diversities = [
            intra_list_diversity(recs, id_to_idx, normalized_embeddings, k)
            for recs in user_recs
        ]
        cov = catalog_coverage(user_recs, total_catalog_items, k)

        results[f"Precision@{k}"] = round(float(np.mean(precisions)), 5)
        results[f"NDCG@{k}"] = round(float(np.mean(ndcgs)), 5)
        results[f"Coverage@{k}"] = round(float(cov), 5)
        results[f"Diversity@{k}"] = round(float(np.mean(diversities)), 5)

    return results
