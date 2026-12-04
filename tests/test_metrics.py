"""Unit tests for evaluation metrics."""

import math
import numpy as np
import pytest

from src.evaluation.metrics import (
    catalog_coverage,
    evaluate_recommendations,
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
)


def test_precision_at_k() -> None:
    recs = ["a", "b", "c", "d", "e"]
    gt = {"b", "d", "z"}
    assert precision_at_k(recs, gt, k=2) == pytest.approx(0.5)
    assert precision_at_k(recs, gt, k=5) == pytest.approx(0.4)
    assert precision_at_k(recs, set(), k=5) == pytest.approx(0.0)


def test_ndcg_at_k() -> None:
    recs = ["a", "b", "c", "d"]
    gt = {"b", "d"}
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k(recs, gt, k=4) == pytest.approx(expected_dcg / expected_idcg, rel=1e-6)
    assert ndcg_at_k(["b", "d"], gt, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(recs, set(), k=4) == pytest.approx(0.0)


def test_catalog_coverage() -> None:
    recs = [["a", "b", "c"], ["b", "d", "e"]]
    assert catalog_coverage(recs, total_catalog_items=10, k=2) == pytest.approx(0.3)
    assert catalog_coverage(recs, total_catalog_items=10, k=3) == pytest.approx(0.5)


def test_intra_list_diversity() -> None:
    emb = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    id_to_idx = {"x1": 0, "x2": 1, "x3": 2}
    # Identical vectors -> diversity = 0.0
    assert intra_list_diversity(["x1", "x2"], id_to_idx, emb, k=2) == pytest.approx(0.0)
    # Orthogonal vectors -> cosine = 0 -> distance = 1.0
    assert intra_list_diversity(["x1", "x3"], id_to_idx, emb, k=2) == pytest.approx(1.0)


def test_evaluate_recommendations_bundle() -> None:
    emb = np.eye(4, dtype=np.float32)
    id_to_idx = {"i0": 0, "i1": 1, "i2": 2, "i3": 3}
    res = evaluate_recommendations(
        user_recs=[["i0", "i1"], ["i2", "i3"]],
        user_ground_truth=[{"i0"}, {"i3"}],
        id_to_idx=id_to_idx,
        normalized_embeddings=emb,
        total_catalog_items=4,
        k_values=[2],
    )
    assert res["Precision@2"] == pytest.approx(0.5)
    assert res["Coverage@2"] == pytest.approx(1.0)
    assert res["Diversity@2"] == pytest.approx(1.0)
    assert 0.0 < res["NDCG@2"] < 1.0
