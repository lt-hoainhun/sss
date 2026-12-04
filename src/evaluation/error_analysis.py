"""Qualitative and quantitative error analysis on test predictions."""

from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

from src.evaluation.metrics import precision_at_k


def generate_error_analysis(
    catalog_df: pd.DataFrame,
    test_records: Sequence[Dict[str, Any]],
    baseline_preds: Sequence[Sequence[str]],
    main_preds: Sequence[Sequence[str]],
    output_path: str | Path,
    k: int = 10,
    max_cases: int = 5,
) -> Dict[str, Any]:
    """Compare Baseline vs Main Model misses and write illustrative failure cases."""
    id_to_row = catalog_df.set_index("news_id").to_dict(orient="index")

    main_zero_cases = []
    main_wins_over_baseline = 0
    baseline_wins_over_main = 0
    both_zero = 0

    for rec, b_rec, m_rec in zip(test_records, baseline_preds, main_preds):
        gt = set(rec["positives"])
        b_p = precision_at_k(b_rec, gt, k)
        m_p = precision_at_k(m_rec, gt, k)

        if m_p > b_p:
            main_wins_over_baseline += 1
        elif b_p > m_p:
            baseline_wins_over_main += 1

        if b_p == 0 and m_p == 0:
            both_zero += 1

        if m_p == 0 and len(main_zero_cases) < max_cases:
            hist_cats = [id_to_row[h]["category"] for h in rec["history"] if h in id_to_row]
            pos_cats = [id_to_row[p]["category"] for p in rec["positives"] if p in id_to_row]
            pred_cats = [id_to_row[p]["category"] for p in m_rec[:5] if p in id_to_row]
            main_zero_cases.append(
                {
                    "user_id": rec["user_id"],
                    "history_titles": [
                        f"[{id_to_row[h]['category']}] {id_to_row[h]['title']}"
                        for h in rec["history"][-3:]
                        if h in id_to_row
                    ],
                    "actual_titles": [
                        f"[{id_to_row[p]['category']}] {id_to_row[p]['title']}"
                        for p in rec["positives"][:3]
                        if p in id_to_row
                    ],
                    "top_predicted_titles": [
                        f"[{id_to_row[p]['category']}] {id_to_row[p]['title']}"
                        for p in m_rec[:3]
                        if p in id_to_row
                    ],
                    "topic_drift": not bool(set(hist_cats) & set(pos_cats)),
                    "distinct_hist_categories": len(set(hist_cats)),
                    "predicted_categories_top5": pred_cats,
                }
            )

    summary = {
        "total_evaluated_users": len(test_records),
        "main_wins_over_baseline": main_wins_over_baseline,
        "baseline_wins_over_main": baseline_wins_over_main,
        "both_zero_hits_at_k": both_zero,
        "sample_failure_cases": main_zero_cases,
    }

    lines = [
        f"# Phân tích lỗi dự đoán (Tập Test Warm Users, k={k})\n",
        f"- Tổng số người dùng đánh giá: **{len(test_records)}**",
        f"- Số người dùng Mô hình chính > Baseline (Precision@{k}): **{main_wins_over_baseline}**",
        f"- Số người dùng Baseline > Mô hình chính (Precision@{k}): **{baseline_wins_over_main}**",
        f"- Số người dùng cả hai mô hình không trúng Top-{k}: **{both_zero}**\n",
        "## Một số trường hợp dự đoán chưa trúng tiêu biểu\n",
    ]
    for i, case in enumerate(main_zero_cases, start=1):
        lines.append(f"### Trường hợp {i}: Người dùng `{case['user_id']}`")
        lines.append(f"- **Số chuyên mục khác nhau trong lịch sử:** {case['distinct_hist_categories']}")
        lines.append(f"- **Chuyển dịch chủ đề (click sang chuyên mục chưa đọc):** {case['topic_drift']}")
        lines.append("- **Lịch sử đọc gần đây:**")
        for t in case["history_titles"]:
            lines.append(f"  - {t}")
        lines.append("- **Bài viết người dùng thực sự chọn:**")
        for t in case["actual_titles"]:
            lines.append(f"  - {t}")
        lines.append("- **Top-3 bài viết mô hình chính gợi ý:**")
        for t in case["top_predicted_titles"]:
            lines.append(f"  - {t}")
        lines.append("")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return summary
