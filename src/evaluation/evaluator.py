"""Benchmarking pipeline comparing Baseline vs Main Model on Warm and Cold-Start splits."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_recommendations
from src.models.base import BaseRecommender
from src.models.cold_start import ColdStartHandler
from src.models.neural_recommender import NeuralContentRecommender
from src.models.tfidf_baseline import TfidfRecommender


def _collect_warm_predictions(
    model: BaseRecommender,
    records: Sequence[Dict[str, Any]],
    max_k: int,
    mmr_lambda: Optional[float] = None,
    use_candidates: bool = False,
) -> tuple[List[List[str]], List[Set[str]]]:
    all_recs: List[List[str]] = []
    all_gt: List[Set[str]] = []
    for rec in records:
        cand = rec["candidates"] if use_candidates and rec.get("candidates") else None
        preds = model.recommend_for_user(
            history_ids=rec["history"],
            top_k=max_k,
            candidate_ids=cand,
            mmr_lambda=mmr_lambda,
        )
        all_recs.append([p.news_id for p in preds])
        all_gt.append(set(rec["positives"]))
    return all_recs, all_gt


def _collect_cold_predictions(
    handler: ColdStartHandler,
    catalog_df: pd.DataFrame,
    records: Sequence[Dict[str, Any]],
    max_k: int,
    onboarding_categories: bool = False,
) -> tuple[List[List[str]], List[Set[str]]]:
    id_to_cat = dict(zip(catalog_df["news_id"], catalog_df["category"]))
    all_recs: List[List[str]] = []
    all_gt: List[Set[str]] = []

    for rec in records:
        prefs = None
        if onboarding_categories and rec["positives"]:
            # Simulate selecting the topic of the user's initial interest
            first_cat = id_to_cat.get(rec["positives"][0])
            if first_cat:
                prefs = [first_cat]
        preds = handler.recommend(
            preferred_categories=prefs,
            top_k=max_k,
        )
        all_recs.append([p.news_id for p in preds])
        all_gt.append(set(rec["positives"]))
    return all_recs, all_gt


def _format_comparison_markdown(summary: Dict[str, Dict[str, float]], primary_k: int = 10) -> str:
    cols = [
        f"Precision@{primary_k}",
        f"NDCG@{primary_k}",
        f"Coverage@{primary_k}",
        f"Diversity@{primary_k}",
    ]
    header = "| Model / Setting | " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * (len(cols) + 1)) + "|"
    lines = [header, sep]
    for model_name, metrics in summary.items():
        vals = " | ".join(f"{metrics.get(c, 0.0):.4f}" for c in cols)
        lines.append(f"| {model_name} | {vals} |")
    return "\n".join(lines) + "\n"


def _save_comparison_chart(
    warm_results: Dict[str, Dict[str, float]],
    primary_k: int,
    output_path: Path,
) -> None:
    metrics_to_plot = [
        f"Precision@{primary_k}",
        f"NDCG@{primary_k}",
        f"Coverage@{primary_k}",
        f"Diversity@{primary_k}",
    ]
    model_names = list(warm_results.keys())
    x = np.arange(len(metrics_to_plot))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    palette = ["#64748b", "#2563eb", "#059669"]

    for i, name in enumerate(model_names):
        vals = [warm_results[name].get(m, 0.0) for m in metrics_to_plot]
        offset = (i - (len(model_names) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=palette[i % len(palette)], alpha=0.92)
        for bar, v in zip(bars, vals):
            ax.annotate(
                f"{v:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(f"So sánh mô hình trên tập Test (k={primary_k})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot, fontsize=10)
    ax.set_ylabel("Giá trị chỉ số", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_benchmark(
    catalog_df: pd.DataFrame,
    item_embeddings: np.ndarray,
    splits: Dict[str, List[Dict[str, Any]]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run full Validation and Test evaluation across Baseline, Main Model, and Cold Start."""
    eval_cfg = cfg["evaluation"]
    model_cfg = cfg["model"]
    cold_cfg = cfg["cold_start"]
    k_values = eval_cfg["k_values"]
    primary_k = int(eval_cfg["primary_k"])
    max_k = max(k_values)

    reports_dir = Path(eval_cfg["reports_dir"])
    figures_dir = Path(eval_cfg["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Initialize models
    baseline = TfidfRecommender(
        catalog_df=catalog_df,
        max_features=model_cfg["tfidf_max_features"],
        ngram_range=tuple(model_cfg["tfidf_ngram_range"]),
        recency_decay=model_cfg["recency_decay"],
    )
    neural = NeuralContentRecommender(
        catalog_df=catalog_df,
        item_embeddings=item_embeddings,
        recency_decay=model_cfg["recency_decay"],
        default_mmr_lambda=model_cfg["mmr_lambda"],
        popularity_weight=cold_cfg["popularity_weight"],
    )
    cold_handler = ColdStartHandler(
        recommender=neural,
        popularity_weight=cold_cfg["popularity_weight"],
        mmr_lambda=cold_cfg["mmr_lambda"],
    )

    id_to_idx = neural.id_to_idx
    norm_emb = neural.item_embeddings
    total_items = len(catalog_df)

    # 1. Validation Split (used to validate MMR diversity vs pure cosine)
    val_warm = splits.get("val_warm", [])
    val_summary: Dict[str, Dict[str, float]] = {}
    if val_warm:
        for label, model, lam in [
            ("TF-IDF Baseline", baseline, None),
            ("Transformer (Cosine)", neural, 1.0),
            (f"Transformer + MMR (lambda={model_cfg['mmr_lambda']})", neural, model_cfg["mmr_lambda"]),
        ]:
            recs, gt = _collect_warm_predictions(model, val_warm, max_k=max_k, mmr_lambda=lam)
            val_summary[label] = evaluate_recommendations(
                recs, gt, id_to_idx, norm_emb, total_items, k_values
            )

    # 2. Test Split — Warm Users (Full-Catalog Ranking)
    test_warm = splits.get("test_warm", [])
    test_warm_summary: Dict[str, Dict[str, float]] = {}
    test_predictions: Dict[str, List[List[str]]] = {}

    if test_warm:
        for label, model, lam in [
            ("TF-IDF Baseline", baseline, None),
            ("Transformer (Cosine)", neural, 1.0),
            (f"Transformer + MMR (lambda={model_cfg['mmr_lambda']})", neural, model_cfg["mmr_lambda"]),
        ]:
            recs, gt = _collect_warm_predictions(model, test_warm, max_k=max_k, mmr_lambda=lam)
            test_predictions[label] = recs
            test_warm_summary[label] = evaluate_recommendations(
                recs, gt, id_to_idx, norm_emb, total_items, k_values
            )

    # 3. Test Split — Cold-Start Users
    test_cold = splits.get("test_cold", [])
    cold_summary: Dict[str, Dict[str, float]] = {}
    if test_cold:
        b_recs, b_gt = _collect_warm_predictions(baseline, test_cold, max_k=max_k)
        cold_summary["Cold-Start Baseline (Popularity)"] = evaluate_recommendations(
            b_recs, b_gt, id_to_idx, norm_emb, total_items, k_values
        )
        z_recs, z_gt = _collect_cold_predictions(cold_handler, catalog_df, test_cold, max_k=max_k, onboarding_categories=False)
        cold_summary["Cold-Start Zero-Signal (Pop + MMR)"] = evaluate_recommendations(
            z_recs, z_gt, id_to_idx, norm_emb, total_items, k_values
        )
        o_recs, o_gt = _collect_cold_predictions(cold_handler, catalog_df, test_cold, max_k=max_k, onboarding_categories=True)
        cold_summary["Cold-Start Topic Onboarding + MMR"] = evaluate_recommendations(
            o_recs, o_gt, id_to_idx, norm_emb, total_items, k_values
        )

    full_summary = {
        "validation_warm": val_summary,
        "test_warm": test_warm_summary,
        "test_cold_start": cold_summary,
    }

    with open(reports_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    md_parts = ["# Báo cáo So sánh Mô hình\n"]
    if val_summary:
        md_parts.append(f"## Tập Validation — Người dùng có lịch sử (n={len(val_warm)})\n")
        md_parts.append(_format_comparison_markdown(val_summary, primary_k=primary_k))
    if test_warm_summary:
        md_parts.append(f"## Tập Test — Người dùng có lịch sử (n={len(test_warm)})\n")
        md_parts.append(_format_comparison_markdown(test_warm_summary, primary_k=primary_k))
        _save_comparison_chart(
            test_warm_summary,
            primary_k=primary_k,
            output_path=figures_dir / "model_comparison_test.png",
        )
    if cold_summary:
        md_parts.append(f"## Tập Test — Người dùng mới Cold-Start (n={len(test_cold)})\n")
        md_parts.append(_format_comparison_markdown(cold_summary, primary_k=primary_k))

    with open(reports_dir / "comparison_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_parts))

    return {
        "summary": full_summary,
        "test_predictions": test_predictions,
    }
